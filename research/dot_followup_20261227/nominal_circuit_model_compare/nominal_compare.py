"""No-MC nominal Task2/4/5 comparison of already-frozen CP carriers.

The caller supplies two fitted callables carrier(d, polarity, var=None)->CP dict.
Only deterministic starter-kit compact methods are called, never variation helpers.
All results are OWNER-PRIVATE model-conditioned diagnostics, not official scores.
"""
from __future__ import annotations

import csv
import hashlib
import math
import time
from pathlib import Path

import numpy as np

WIDTHS = {"Task4": ("Wn", "Wp"), "Task5": ("W_PU", "W_PD", "W_PG")}
FILES = {"Task4": "task4_stdcell.csv", "Task5": "task5_sram.csv"}
T2_METRICS = ("Ieff", "Ioff", "Cgg", "Rs", "tpd_iso")
SCORE_SCOPE = "OWNER_PRIVATE_NOMINAL_ONLY_DIAGNOSTIC_NOT_OFFICIAL_SCORE_OR_TAIL_SAFETY"


def scalar(x):
    a = np.asarray(x, dtype=float)
    if a.size != 1 or not np.isfinite(a).all():
        raise ValueError("expected finite scalar")
    return float(a.reshape(-1)[0])


def positive(x):
    a = scalar(x)
    if a <= 0:
        raise ValueError("expected positive scalar")
    return a


def verify_owner_manifest(folder):
    """Verify only the two necessary private candidate files."""
    folder = Path(folder)
    parsed = {}
    for line in (folder / "MANIFEST.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        if name in parsed:
            raise ValueError("duplicate manifest path")
        parsed[name] = digest.lower()
    for name in FILES.values():
        f = folder / name
        if parsed.get(name) != hashlib.sha256(f.read_bytes()).hexdigest():
            raise ValueError("candidate file fingerprint mismatch")


def load_candidates(folder, kit, *, verify_manifest=True):
    """Read geometry and rank columns only; stored p99/margin predictions ignored."""
    folder = Path(folder)
    if verify_manifest:
        verify_owner_manifest(folder)
    out = {}
    for task, file in FILES.items():
        columns = (*kit.DEV_KEYS, *WIDTHS[task])
        with (folder / file).open(encoding="utf-8-sig", newline="") as fh:
            rd = csv.DictReader(fh)
            if not rd.fieldnames or len(set(rd.fieldnames)) != len(rd.fieldnames):
                raise ValueError("invalid CSV header")
            if not {"rank", *columns}.issubset(rd.fieldnames):
                raise ValueError("missing candidate columns")
            rows = [dict(rank=int(z["rank"]), **{k: scalar(float(z[k])) for k in columns})
                    for z in rd]
        if sorted(z["rank"] for z in rows) != list(range(1, 6)):
            raise ValueError("expected five fixed unique ranks")
        out[task] = sorted(rows, key=lambda z: z["rank"])
    return out


def legal(kit, d, widths):
    try:
        v = {k: scalar(d[k]) for k in kit.DEV_KEYS}
        return (all(kit.BOUNDS[k][0] <= v[k] <= kit.BOUNDS[k][1] for k in kit.DEV_KEYS)
                and all(kit.BOUNDS["W"][0] <= scalar(w) <= kit.BOUNDS["W"][1]
                        for w in widths)
                and bool(np.asarray(kit.process_ok(v)).item()))
    except (ValueError, TypeError, KeyError, OverflowError):
        return False


class Nominal:
    def __init__(self, carrier, kit, shape_checks=True):
        self.carrier, self.kit = carrier, kit
        self.cache = {}
        self.calls = self.shape_calls = self.shape_violations = 0
        self.checked = set()
        self.shape_checks = shape_checks
        self.seconds = 0.0

    def cp(self, d, width, p, *, shape=False):
        k = self.kit
        d = {x: scalar(d[x]) for x in k.DEV_KEYS}
        width = scalar(width)
        key = (p, *((d[x]) for x in k.DEV_KEYS), width)
        if key not in self.cache:
            t = time.perf_counter()
            self.calls += 1
            # var is always None. Never generate perturbations or invoke MC.
            v = self.carrier(dict(d, W=width), p, None)
            if not isinstance(v, dict):
                raise ValueError("carrier output must be CP dict")
            raw = {q: positive(v[q]) for q in k.CP_KEYS}
            if raw["n"] < 1.0:
                raise ValueError("invalid ideality factor")
            cp = k.finalize(raw, width)
            for q in ("Rs", "Cside", "Cj"):
                positive(cp[q])
                # If carrier already provided total, do not silently repair
                # inconsistent CP contract.
                if q in v and not math.isclose(scalar(v[q]), scalar(cp[q]),
                                                rel_tol=1e-10, abs_tol=0.0):
                    raise ValueError("inconsistent carrier derived totals")
            self.cache[key] = cp
            self.seconds += time.perf_counter() - t
        cp = self.cache[key]
        if shape and self.shape_checks and key not in self.checked:
            self.checked.add(key)
            self.shape_calls += 1
            self.shape_violations += not self.curves_ok(cp)
        return cp

    def curves_ok(self, cp):
        k = self.kit
        low, high = [np.asarray(k.idvg(cp, d)) for d in (0.05, k.VDD)]
        half, full = [np.asarray(k.idvd(cp, g)) for g in (k.VDD / 2, k.VDD)]
        cap = np.asarray(k.cvg(cp))
        if (low.shape != k.VG_GRID.shape or high.shape != k.VG_GRID.shape
                or half.shape != k.VD_GRID.shape or full.shape != k.VD_GRID.shape
                or cap.shape != k.VG_GRID.shape):
            return False
        if (half[0] != 0 or full[0] != 0 or
                not all(np.isfinite(a).all() and (a > 0).all()
                        for a in (low, high, half[1:], full[1:], cap))):
            return False
        ll, lh, lhalf, lfull, lc = [np.log10(a) for a in (low, high, half[1:], full[1:], cap)]
        return (all(np.all(np.diff(a) >= -1e-10) for a in (ll, lh, lhalf, lfull, lc))
                and np.all(lh >= ll - 1e-10)
                and np.all(lfull >= lhalf - 1e-10)
                and abs(lfull[-1] - lh[-1]) <= 1e-8)

    def logic(self, d, wn, wp, *, shape=False):
        k = self.kit
        n, p = self.cp(d, wn, "n", shape=shape), self.cp(d, wp, "p", shape=shape)
        v = k.logic_metrics(n, p)
        return dict(delay_s=positive(v["tpd"]), leak_A=positive(v["leak"])), n

    def t2(self, d, w):
        lm, n = self.logic(d, w, w, shape=True)
        ex = self.kit.extract(n)
        return {**lm, "Ieff": positive(ex["Ieff"]), "Ioff": positive(ex["Ioff"]),
                "Cgg": positive(self.kit.cgg(n, self.kit.VDD)),
                "Rs": positive(n["Rs"])}

    def sram(self, d, wpu, wpd, wpg):
        k = self.kit
        pg = self.cp(d, wpg, "n", shape=True)
        pd = self.cp(d, wpd, "n", shape=True)
        pu = self.cp(d, wpu, "p", shape=True)
        # Five roles have the same appropriate nominal CP on matching type and width.
        # No independent mismatch samples are manufactured.
        v = k.sram_metrics(pg, pd, pu, pd, pu)
        return dict(RM_mV=1000 * scalar(v["rm"]), WM_mV=1000 * scalar(v["wm"]),
                    Iread_uA=1e6 * positive(v["iread"]))

    def counters(self):
        return dict(nominal_cp_calls=self.calls, carrier_cp_seconds=self.seconds,
                    shape_checks=self.shape_calls, shape_violations=self.shape_violations,
                    direct_evaluator_mc_calls=0, direct_evaluator_mc_draws=0)


def root_same_leak(ev, d, width, target, *, allow_outside_nominal=False):
    """Same leakage on a common retuned Vth0. Unsupported root -> explicit HOLD.
    Default bracket is the declared nominal domain, not the wider historical
    [0.2, 0.7] baseline search. Extrapolate only with explicit caller decision.
    """
    bounds = tuple(ev.kit.BOUNDS["Vth0"])
    lo, hi = (0.2, 0.7) if allow_outside_nominal else bounds
    def point(x):
        lm, _ = ev.logic(dict(d, Vth0=x), width, width)
        return math.log(lm["leak_A"] / target), lm["delay_s"]
    grid = np.linspace(lo, hi, 9)
    vals = [point(float(x))[0] for x in grid]
    # Grid monotonicity diagnostic, not proof on the continuum.
    if np.any(np.diff(vals) > 1e-9):
        return {"status": "HOLD_NONMONOTONE_GRID"}
    if vals[0] < 0 or vals[-1] > 0:
        return {"status": "HOLD_NOT_BRACKETED"}
    for _ in range(40):
        mid = (lo + hi) / 2
        e, _ = point(mid)
        if e > 0:
            lo = mid
        else:
            hi = mid
    x = (lo + hi) / 2
    e, delay = point(x)
    if abs(e) > 1e-6:
        return {"status": "HOLD_LEAKAGE_ROOT_RESIDUAL"}
    return {"status": "MATCHED_MODEL_LEAKAGE", "root_V": x, "abs_log_leak_error": abs(e),
            "root_in_nominal_bounds": bool(bounds[0] <= x <= bounds[1]),
            "delay_s": delay}


def task2(ev, *, allow_outside_nominal=False):
    k = ev.kit
    ref, width = dict(k.SPEC["reference_device"]), 20.0
    if not legal(k, ref, (width,)):
        return {"status": "HOLD_REFERENCE_GEOMETRY"}
    base = ev.t2(ref, width)
    out = []
    for s in k.SPEC["knob_steps"]:
        d, w = dict(ref), width
        if s["knob"] == "W":
            w += float(s["step"])
        else:
            d[s["knob"]] += float(s["step"])
        row = {"knob": s["label"], "legal_nominal_geometry": legal(k, d, (w,))}
        if not row["legal_nominal_geometry"]:
            row["status"] = "HOLD_NOMINAL_GEOMETRY"
        else:
            try:
                current = ev.t2(d, w)
                row.update({m + "_change_pct": 100 * (current[m] / base[m] - 1)
                            for m in T2_METRICS[:-1]})
                root = root_same_leak(ev, d, w, base["leak_A"],
                                      allow_outside_nominal=allow_outside_nominal)
                row.update(root)
                if root["status"] == "MATCHED_MODEL_LEAKAGE":
                    row["tpd_iso_change_pct"] = 100 * (row.pop("delay_s") / base["delay_s"] - 1)
            except (ValueError, KeyError, TypeError, ArithmeticError, AssertionError):
                row["status"] = "HOLD_INVALID_CARRIER_OR_HELPER"
        out.append(row)
    complete = all(r["status"] == "MATCHED_MODEL_LEAKAGE" for r in out)
    ranking = ([r["knob"] for r in sorted(out, key=lambda z: z["tpd_iso_change_pct"])]
               if complete else None)
    return {"status": "COMPLETE_NOMINAL_MATCHING" if complete else "HOLD_PARTIAL_RANK",
            "matched_roots": sum(r["status"] == "MATCHED_MODEL_LEAKAGE" for r in out),
            "expected_roots": len(out), "rank_all": ranking,
            "rows": out}


def circuit_fixed(ev, task, rows):
    k = ev.kit
    out = []
    ref_delay = None
    if task == "Task4":
        ref = dict(k.SPEC["reference_device"], Vth0=k.SPEC["reference_logic"]["Vth0"])
        w0 = [k.SPEC["reference_logic"][x] for x in WIDTHS[task]]
        if not legal(k, ref, w0):
            return {"status": "HOLD_REFERENCE_GEOMETRY"}
        ref_delay = ev.logic(ref, *w0, shape=True)[0]["delay_s"]
    else:
        ref_area = positive(k.sram_area(*(k.SPEC["reference_sram"][x] for x in WIDTHS[task])))
    for r in rows:
        d = {x: r[x] for x in k.DEV_KEYS}
        w = [r[x] for x in WIDTHS[task]]
        row = {"rank_slot": r["rank"], "legal_geometry": legal(k, d, w)}
        if not row["legal_geometry"]:
            row["status"] = "HOLD_ILLEGAL_GEOMETRY"
        else:
            try:
                if task == "Task4":
                    v = ev.logic(d, *w, shape=True)[0]
                    row.update(delay_ps=1e12 * v["delay_s"], leak_nA=1e9 * v["leak_A"],
                               nominal_reference_delay_gain_pct=100 * (1 - v["delay_s"] / ref_delay))
                else:
                    v = ev.sram(d, *w)
                    area = positive(k.sram_area(*w))
                    row.update(v, area_um2=area, area_reduction_pct=100 * (1 - area / ref_area))
                row["status"] = "NOMINAL_ONLY"
            except (ValueError, KeyError, TypeError, ArithmeticError, AssertionError):
                row["status"] = "HOLD_INVALID_CARRIER_OR_HELPER"
        out.append(row)
    return {"status": "NOMINAL_ONLY_DIAGNOSTIC", "rows": out,
            "nominal_completed": sum(r["status"] == "NOMINAL_ONLY" for r in out)}


def sign(x, eps=1e-10):
    return 0 if abs(x) <= eps else (1 if x > 0 else -1)


def t2_comparison(a, b):
    aa, bb = [{x["knob"]:x for x in v.get("rows", [])} for v in (a,b)]
    out = {}
    for m in T2_METRICS:
        k = m + "_change_pct"
        pairs = [(r[k], bb[x][k]) for x,r in aa.items() if x in bb and k in r and k in bb[x]]
        out[m] = {"compared": len(pairs), "sign_agree": sum(sign(u)==sign(v) for u,v in pairs),
                  "mean_abs_model_difference_pp": (float(np.mean([abs(u-v) for u,v in pairs]))
                                                    if pairs else None)}
    out["all_rank_equal"] = (a["rank_all"] == b["rank_all"]
                             if a.get("rank_all") is not None and b.get("rank_all") is not None
                             else None)
    common = [(x["tpd_iso_change_pct"], bb[k]["tpd_iso_change_pct"]) for k,x in aa.items()
              if k in bb and "tpd_iso_change_pct" in x and "tpd_iso_change_pct" in bb[k]]
    pairs = [(sign(common[i][0]-common[j][0]),sign(common[i][1]-common[j][1]))
             for i in range(len(common)) for j in range(i+1,len(common))]
    out["common_root_pair_rank_agreement"] = {"pairs": len(pairs), "agree": sum(x==y for x,y in pairs)}
    return out


def fixed_comparison(a, b, fields):
    aa, bb = [{r["rank_slot"]:r for r in v.get("rows", [])} for v in (a,b)]
    out = {}
    for field in fields:
        ds = [bb[k][field]-v[field] for k,v in aa.items() if k in bb and field in v and field in bb[k]]
        out[field] = dict(paired_rows=len(ds), second_minus_first_mean=float(np.mean(ds)) if ds else None,
                          max_abs=float(np.max(np.abs(ds))) if ds else None)
    return out


def compare(carrier_a, carrier_b, candidates, kit, *, shape_checks=True, allow_outside_nominal=False):
    """Pure evaluation. No training; no model loading; no private file creation.

    Candidates must be a frozen dict from load_candidates (or equivalent).
    The first and second labels denote the callables supplied by the caller.
    """
    for t in WIDTHS:
        if sorted(r["rank"] for r in candidates[t]) != list(range(1,6)):
            raise ValueError("invalid fixed candidate panel")
    duplicate_rows = {}
    for task, width_keys in WIDTHS.items():
        keys = [tuple(scalar(r[k]) for k in (*kit.DEV_KEYS, *width_keys))
                for r in candidates[task]]
        duplicate_rows[task] = len(keys)-len(set(keys))
    result = {"exact_candidate_input_duplicates": duplicate_rows, "scope": SCORE_SCOPE, "direct_evaluator_mc_calls":0, "direct_evaluator_mc_draws":0,
              "carrier_contract": "caller must supply already-frozen deterministic CP functions; no MC may occur inside them",
              "warning": "No p99, 6-sigma, median-under-variation, official pass/score, actual yield or candidate optimization.",
              "task2_rule": ("explicit wider historical retune bracket, root domain reported"
                             if allow_outside_nominal else
                             "nominal bracket; unbracketed HOLD is not official disqualification")}
    for label, fn in (("first",carrier_a),("second",carrier_b)):
        t0 = time.perf_counter()
        ev = Nominal(fn, kit, shape_checks)
        arm = {}
        for task in ("Task2","Task4","Task5"):
            try:
                arm[task] = task2(ev, allow_outside_nominal=allow_outside_nominal) if task=="Task2" else circuit_fixed(ev, task, candidates[task])
            except (ValueError, KeyError, TypeError, ArithmeticError, AssertionError):
                arm[task] = {"status":"HOLD_INVALID_REFERENCE_OR_CARRIER"}
        arm["runtime"] = {**ev.counters(), "elapsed_s": time.perf_counter()-t0}
        result[label] = arm
    a,b = result["first"],result["second"]
    result["paired"] = {"Task2":t2_comparison(a["Task2"],b["Task2"]),
                        "Task4":fixed_comparison(a["Task4"],b["Task4"],
                                ("delay_ps","leak_nA","nominal_reference_delay_gain_pct")),
                        "Task5":fixed_comparison(a["Task5"],b["Task5"],
                                ("RM_mV","WM_mV","Iread_uA","area_um2","area_reduction_pct"))}
    return result

