"""Read-only admission dry-run for the older fixed-candidate native helper replay.

No model, kit Python module, RNG, solver, or training code is imported or called.
The original runner is parsed as AST only. This module never creates/registers,
reserves, or mutates a ledger. Output counts/reasons, not private fields/keys.
"""
from collections import Counter
from contextlib import contextmanager
import argparse
import ast
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import stat
import sys

from src.mc_budget_guard import LIMIT, KNOBS, FIELDS, BudgetError, canonical_design

class PreflightError(ValueError):
    pass

def need(ok, code):
    if not ok:
        raise PreflightError(code)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def private_file(path):
    st = path.lstat()
    need(stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode) & 0o077 == 0, "PRIVATE_FILE_MODE")

def load_json(path):
    def unique(pairs):
        out = {}
        for k,v in pairs:
            need(k not in out,"DUPLICATE_JSON_KEY")
            out[k] = v
        return out
    def reject(_):
        raise PreflightError("NONFINITE_JSON")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique, parse_constant=reject)

def bind_pack(pack):
    """Verify only the required two private CSVs and their lineage file."""
    needed = {"PRIVATE_MANIFEST.json","task4_stdcell.csv","task5_sram.csv"}
    private_file(pack/"MANIFEST.sha256")
    entries = {}
    for ln in (pack/"MANIFEST.sha256").read_text().splitlines():
        dg,nm = ln.split(maxsplit=1)
        need(re.fullmatch("[0-9a-f]{64}",dg) and re.fullmatch("[A-Za-z0-9_.-]+",nm)
             and nm not in (".","..") and nm not in entries,"PACK_MANIFEST_MALFORMED")
        entries[nm] = dg
    need(needed <= entries.keys(),"REQUIRED_PACK_MEMBERS_MISSING")
    for nm in needed:
        private_file(pack/nm)
        need(entries[nm] == sha(pack/nm),"PACK_DIGEST_MISMATCH")
    lin = load_json(pack/"PRIVATE_MANIFEST.json")
    need(all(lin.get(k) is False for k in ("submission_ready","adopted","submitted","official_score_verified")),
         "PACK_NOT_OWNER_REVIEW")
    return lin["files"]

@dataclass(frozen=True)
class InputRow:
    kind: str
    fields: dict

def fixed_rows(pack, kit):
    """Reconstruct original runner mappings without importing it or kit Python."""
    lineage = bind_pack(pack)
    rows = []
    for name,kind in (("task4_stdcell.csv","logic"),("task5_sram.csv","sram")):
        fp = pack/name
        need(lineage[name]["origin_member_sha256"] == sha(fp)
             and lineage[name]["status"].startswith("HOLD") and lineage[name]["rows"] == 5,
             "CANDIDATE_LINEAGE_MISMATCH")
        with (kit/"submission_templates"/name).open(newline="") as f:
            header = next(csv.reader(f))
        need(len(header)==len(set(header)) and set(FIELDS[kind]) <= set(header),
             "TEMPLATE_SCHEMA")
        with fp.open(newline="") as f:
            reader = csv.DictReader(f)
            need(reader.fieldnames == header,"TEMPLATE_HEADER_MISMATCH")
            records = list(reader)
        need(len(records)==5 and [r.get("rank") for r in records]==list(map(str,range(1,6))),
             "ROW_COUNT_OR_RANK")
        keys=[]
        for record in records:
            need(None not in record and all(record[k] is not None for k in header),"MALFORMED_CSV")
            fields={k:record[k] for k in FIELDS[kind]}
            key,_=canonical_design(kind,fields)
            keys.append(key)
            rows.append(InputRow(kind,fields))
        need(len(set(keys))==5,"DUPLICATE_CANONICAL_ROWS_IN_PACK")
    # Original fixed replay includes the official logic reference as an extra row.
    spec = load_json(kit/"data/spec.json")
    ref = spec["reference_logic"]
    d=dict(spec["reference_device"],Vth0=ref["Vth0"],Wn=ref["Wn"],Wp=ref["Wp"])
    canonical_design("logic",d)
    rows.append(InputRow("logic",d))
    return rows

def _name(node, label):
    return isinstance(node,ast.Name) and node.id==label

def _tuple_constants(node):
    need(isinstance(node,ast.Tuple) and all(isinstance(x,ast.Constant) for x in node.elts),
         "RUNNER_LOOP_SHAPE_CHANGED")
    return [x.value for x in node.elts]

def legacy_schedule(source):
    """Fail closed if the known original static call topology has changed.

    Recognizes the older reproduction's 2 carrier loop x 2 literal tapes per
    circuit kind x 2000 native helper request. Never evaluates AST expressions.
    """
    tree=ast.parse(source.read_text(encoding="utf-8"))
    main=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main"]
    need(len(main)==1,"RUNNER_MAIN_SHAPE_CHANGED")
    main=main[0]
    native=[n for n in ast.walk(tree) if isinstance(n,ast.Call)
            and isinstance(n.func,ast.Name) and n.func.id in ("logic_mc","sram_mc")]
    need(len(native)==2,"RUNNER_NATIVE_CALL_SHAPE_CHANGED")
    models=[n for n in ast.walk(main) if isinstance(n,ast.Assign)
            and any(_name(t,"models") for t in n.targets)]
    need(len(models)==1 and isinstance(models[0].value,ast.ListComp),"RUNNER_CARRIER_SHAPE_CHANGED")
    comp=models[0].value
    need(len(comp.generators)==1 and not comp.generators[0].ifs
         and _tuple_constants(comp.generators[0].iter)==[False,True],"RUNNER_CARRIER_SHAPE_CHANGED")
    outer=[n for n in main.body if isinstance(n,ast.For) and _name(n.target,"m") and _name(n.iter,"models")]
    need(len(outer)==1,"RUNNER_LOOP_SHAPE_CHANGED")
    inner=[n for n in outer[0].body if isinstance(n,ast.For) and _name(n.target,"seed")]
    need(len(inner)==2,"RUNNER_LOOP_SHAPE_CHANGED")
    out={}
    for loop in inner:
        seeds=_tuple_constants(loop.iter)
        need(len(seeds)==2 and all(type(s) is int for s in seeds) and len(set(seeds))==2,
             "RUNNER_TAPE_SHAPE_CHANGED")
        calls=[n for n in ast.walk(loop) if n in native]
        need(len(calls)==1,"RUNNER_NATIVE_CALL_SHAPE_CHANGED")
        call=calls[0]
        kind="logic" if call.func.id=="logic_mc" else "sram"
        need(kind not in out and len(call.args)==4 and not call.keywords
             and _name(call.args[0],"m") and isinstance(call.args[1],ast.Starred)
             and _name(call.args[1].value,"d") and isinstance(call.args[2],ast.Constant)
             and type(call.args[2].value) is int and call.args[2].value==2000,
             "RUNNER_NATIVE_SIGNATURE_CHANGED")
        comp=[n for n in ast.walk(loop) if isinstance(n,ast.ListComp) and n.elt is call]
        need(len(comp)==1 and len(comp[0].generators)==1 and not comp[0].generators[0].ifs
             and _name(comp[0].generators[0].target,"d")
             and _name(comp[0].generators[0].iter,"d4" if kind=="logic" else "d5"),
             "RUNNER_DESIGN_LOOP_CHANGED")
        out[kind]=[2000]*4
    need(set(out)=={"logic","sram"},"RUNNER_NATIVE_CALL_SHAPE_CHANGED")
    return out

@contextmanager
def prior_snapshot(path):
    """Read an existing *private* authoritative ledger once, never write or create."""
    if path is None:
        yield lambda key: None
        return
    path=Path(path).absolute()
    private_file(path)
    db=sqlite3.connect(path.as_uri()+"?mode=ro",uri=True,timeout=30)
    try:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        triggers={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
        need(tables=={"designs","historical","reservations","outcomes"} and
             triggers=={f"no_{m}_{t}" for t in tables for m in ("update","delete","replace")}
             and db.execute("PRAGMA user_version").fetchone()[0]==1,
             "LEDGER_SCHEMA_OR_GUARDS")
        def used(key):
            hist=list(db.execute("SELECT draws FROM historical h JOIN designs d ON d.key=h.design_key WHERE d.key=?",(key,)))
            if not hist:
                return None
            reservations=list(db.execute("SELECT draws FROM reservations WHERE design_key=?",(key,)))
            need(all(type(r[0]) is int and r[0]>=0 for r in hist+reservations),"LEDGER_COUNT_INVALID")
            return sum(r[0] for r in hist+reservations)
        yield used
    finally:
        db.close()

def summarize(rows, allocations, history, reported_prior_min):
    """Per-design admission snapshot only; group aliases before summing requests."""
    need(set(allocations)==set(reported_prior_min)=={"logic","sram"},"PLAN_KIND_CONTRACT")
    for a in allocations.values():
        need(isinstance(a,list) and bool(a) and all(type(n) is int and n>0 for n in a),
             "ALLOCATION_INVALID")
    need(all(type(n) is int and n>=0 for n in reported_prior_min.values()),"LOWER_BOUND_INVALID")
    grouped={}
    for row in rows:
        key,_=canonical_design(row.kind,row.fields)
        g=grouped.setdefault(key,{"kind":row.kind,"rows":0,"requested":0,"reported_min":0})
        g["rows"]+=1
        g["requested"]+=sum(allocations[row.kind])
        # Alias rows may describe the same past evaluations; without explicit
        # disjointness receipts, max (not sum) is the defensible lower bound.
        g["reported_min"]=max(g["reported_min"],reported_prior_min[row.kind])
    reasons=Counter()
    by_kind={}
    known=0
    over_report=0
    for key,g in grouped.items():
        u=history(key)  # private key stays local
        need(u is None or (type(u) is int and u>=0),"LEDGER_COUNT_INVALID")
        known+=u is not None
        lb=g["reported_min"]
        over_report+=lb>LIMIT
        if u is not None and u<lb:
            reason="HOLD_LEDGER_BELOW_REPORTED_PRIOR_MIN"
        elif lb>LIMIT:
            reason="HOLD_REPORTED_PRIOR_MIN_EXCEEDS_LIMIT"
        elif u is None:
            reason="HOLD_EXACT_PRIOR_UNKNOWN"
        elif g["requested"]>LIMIT:
            reason="HOLD_REQUEST_EXCEEDS_LIMIT"
        elif u+g["requested"]>LIMIT:
            reason="HOLD_CUMULATIVE_LIMIT"
        else:
            reason="SNAPSHOT_ADMISSIBLE_NOT_RESERVED"
        reasons[reason]+=1
        by_kind.setdefault(g["kind"],Counter())[reason]+=1
    return dict(dry_run_only=True, official_score_verified=False, actual_mc_calls=0,
                source_runner_executed=False, ledger_mutated=False,
                input_rows=len(rows),canonical_designs=len(grouped),
                exact_prior_known_in_ledger=known,exact_prior_unknown=len(grouped)-known,
                report_bound_above_limit=over_report,
                planned_allocations_per_row=allocations,
                reported_prior_lower_bound_per_row=reported_prior_min,
                planned_total_draws=sum(v["requested"] for v in grouped.values()),
                admission_counts=dict(reasons),admission_counts_by_kind={k:dict(v) for k,v in by_kind.items()},
                snapshot_admissible=reasons["SNAPSHOT_ADMISSIBLE_NOT_RESERVED"],
                entire_plan_admissible_on_snapshot=bool(grouped) and
                    reasons["SNAPSHOT_ADMISSIBLE_NOT_RESERVED"]==len(grouped))

def read_report_bound(path, report, owner_pack, kit, source, legacy):
    """Bind an independently prepared, *private* lower-bound assertion.

    A receipt digest detects mismatched input bytes, not the report's truth.
    The caller must independently establish the reported complete replay count.
    This is never treated as an exact lifetime history or ledger registration.
    """
    private_file(path)
    m=load_json(path)
    need(set(m)=={"schema","scope","reported_complete_replays","runner_sha256",
                  "pack_manifest_sha256","spec_sha256","evidence_report_sha256"}
         and m["schema"]=="ask-track1-report-bound-v1"
         and m["scope"]=="reported_lower_bound_exact_lifetime_unknown",
         "REPORT_BOUND_MANIFEST_SCHEMA")
    n=m["reported_complete_replays"]
    need(type(n) is int and n>=1,"REPORT_BOUND_REPLAY_COUNT_INVALID")
    for k,fp in (("runner_sha256",source),("pack_manifest_sha256",owner_pack/"MANIFEST.sha256"),
                 ("spec_sha256",kit/"data/spec.json"),("evidence_report_sha256",report)):
        need(m[k]==sha(fp),"REPORT_BOUND_INPUT_MISMATCH")
    return {kind:n*sum(counts) for kind,counts in legacy.items()}

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--owner-pack",required=True,type=Path)
    ap.add_argument("--kit",required=True,type=Path)
    ap.add_argument("--runner-source",required=True,type=Path)
    ap.add_argument("--history-bound",required=True,type=Path,help="private separately audited report-bound manifest")
    ap.add_argument("--history-report",required=True,type=Path,help="report bound by that manifest")
    ap.add_argument("--ledger",type=Path,help="existing private ledger only (otherwise prior unknown)")
    ap.add_argument("--allocation",nargs="+",type=int,help="optional bounded prospective counts per row; default original schedule")
    args=ap.parse_args(argv)
    try:
        legacy=legacy_schedule(args.runner_source)
        rows=fixed_rows(args.owner_pack,args.kit)
        lower=read_report_bound(args.history_bound,args.history_report,args.owner_pack,
                                args.kit,args.runner_source,legacy)
        allocations=legacy if args.allocation is None else {k:list(args.allocation) for k in legacy}
        with prior_snapshot(args.ledger) as history:
            out=summarize(rows,allocations,history,lower)
    except (PreflightError,BudgetError,KeyError,IndexError,TypeError,ValueError,
            OSError,sqlite3.Error,SyntaxError):
        print(json.dumps({"dry_run_only":True,"status":"HOLD_INPUT_OR_LEDGER_INVALID",
                          "actual_mc_calls":0,"ledger_mutated":False}),file=sys.stderr)
        return 2
    print(json.dumps(out,sort_keys=True,indent=2,allow_nan=False))
    return 0
if __name__=="__main__":
    raise SystemExit(main())
