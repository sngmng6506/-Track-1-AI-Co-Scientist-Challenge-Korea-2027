"""Conservative *prospective* 2,000-evaluation ledger for ASK Track1.

This is an opt-in accounting guard, not official rule interpretation, truth
evaluation, process legality check, or historical compliance certification.
Use a single authoritative private ledger and send every evaluation through
reserve()/guarded_call(). Reservations are charged even if work fails or
crashes. No refunds or reset API. Caller must supply complete provenance and
correct counts. Never publish a ledger containing actual candidate hashes.
"""
from contextlib import contextmanager
from decimal import Context, Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
import hashlib
import json
import numbers
import os
from pathlib import Path
import re
import sqlite3
import stat
from datetime import datetime, timezone

LIMIT = 2000
KNOBS = ("Lg", "Tsh", "Tis", "Tsp", "ksp", "logN", "Vth0")
FIELDS = {
    "device_n": KNOBS + ("W",),
    "device_p": KNOBS + ("W",),
    "logic": KNOBS + ("Wn", "Wp"),
    "sram": KNOBS + ("W_PU", "W_PD", "W_PG"),
}
Q = Decimal("0.000000001")
PHASES = frozenset({"proposal", "explore", "confirm", "replay", "diagnostic"})
METHODS = frozenset({"native", "iid", "qmc", "antithetic", "importance", "deterministic", "other"})
SCHEMA = """
PRAGMA user_version=1;
CREATE TABLE designs (key TEXT PRIMARY KEY);
CREATE TABLE historical (
    design_key TEXT NOT NULL REFERENCES designs(key),
    source_sha256 TEXT NOT NULL,
    draws INTEGER NOT NULL CHECK(draws>=0),
    at_utc TEXT NOT NULL,
    PRIMARY KEY(design_key,source_sha256)
);
CREATE TABLE reservations (
    receipt TEXT PRIMARY KEY, design_key TEXT NOT NULL REFERENCES designs(key),
    draws INTEGER NOT NULL CHECK(draws>0 AND draws<=2000),
    phase TEXT NOT NULL, method TEXT NOT NULL,
    call_sha256 TEXT NOT NULL, at_utc TEXT NOT NULL
);
CREATE INDEX reservations_design ON reservations(design_key);
CREATE TABLE outcomes (
    receipt TEXT PRIMARY KEY REFERENCES reservations(receipt),
    status TEXT NOT NULL CHECK(status IN ('completed','failed')),
    at_utc TEXT NOT NULL
);
"""

class BudgetError(ValueError):
    pass

def _require(condition, reason):
    if not condition:
        raise BudgetError(reason)

def _count(x, allow_zero=False):
    _require(isinstance(x, numbers.Integral) and not isinstance(x, bool),
             "draw count must be an integer")
    x = int(x)
    _require((0 if allow_zero else 1) <= x <= 2**63 - 1, "invalid draw count")
    return x

def _digest(x):
    _require(isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) is not None,
             "expected a lowercase SHA-256 digest")
    return x

def _receipt(x):
    _require(isinstance(x, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", x) is not None,
             "invalid receipt ID")
    return x

def _now():
    return datetime.now(timezone.utc).isoformat()

def _coordinate(x):
    """Quantize in the declared starter-kit units; use these exact values for calls."""
    _require(not isinstance(x, bool) and isinstance(x, (str, Decimal, numbers.Real)),
             "non-numeric design coordinate")
    try:
        with localcontext(Context(prec=50, rounding=ROUND_HALF_EVEN)):
            val = Decimal(str(x))
            _require(val.is_finite() and abs(val) <= 1_000_000, "invalid design coordinate")
            val = val.quantize(Q, rounding=ROUND_HALF_EVEN)
            if not val:
                val = abs(val)  # merge signed zero
            return format(val, "f")
    except (InvalidOperation, ValueError, OverflowError) as e:
        raise BudgetError("invalid design coordinate") from e

def canonical_design(kind, fields):
    """Return (SHA-256 key, canonical float mapping).

    Strict keys and fixed 1e-9 resolution in starter-kit units. Numeric strings,
    float reprs and alternate mapping order share a canonical key. This locked
    input convention (not a proof of physical equality) must also be used for
    evaluation and export; do not round/relabel later or choose new precision to
    evade budget. Model, seed, role, stage, and variation law are intentionally
    not part of the design key.
    """
    _require(isinstance(kind, str) and kind in FIELDS, "unknown design kind")
    _require(hasattr(fields, "keys") and set(fields.keys()) == set(FIELDS[kind]),
             "all and only physical design fields are required")
    items = [(k, _coordinate(fields[k])) for k in FIELDS[kind]]
    encoded = json.dumps(["ask-track1-design-v1", kind, items], separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest(), {k: float(v) for k, v in items}

class BudgetLedger:
    """One private, persistent SQLite database per competition accounting scope.

    Creation is explicit and exclusive. A new database is not permission to
    forget past evaluations. To register a design, evidence must establish the
    known prior count (even zero); unknown history is a hard stop. Additional
    recovered history is charged, never subtracted. SQLite serializes writes
    and rolls back unfinished transactions. Protect and retain this file.
    """
    def __init__(self, path):
        self.path = Path(path).absolute()
        try:
            st = self.path.lstat()
        except FileNotFoundError as e:
            raise BudgetError("authoritative ledger missing") from e
        _require(stat.S_ISREG(st.st_mode) and (stat.S_IMODE(st.st_mode) & 0o077) == 0,
                 "ledger must be a private regular file")
        with self._connection() as db:
            _require(db.execute("PRAGMA user_version").fetchone()[0] == 1,
                     "unrecognized ledger schema")
            table_names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            _require(table_names == {"designs", "historical", "reservations", "outcomes"},
                     "unrecognized ledger tables")
            triggers = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
            _require(triggers == {f"no_{op}_{table}" for table in table_names
                                  for op in ("update","delete","replace")},
                     "ledger guards missing or unrecognized")

    @classmethod
    def create(cls, path):
        """Create only if absent. Never overwrite or silently initialize on open."""
        path = Path(path).absolute()
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as e:
            raise BudgetError("ledger already exists; reopen it") from e
        os.close(fd)
        db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)
        try:
            db.executescript("BEGIN IMMEDIATE;" + SCHEMA)
            # Immutability in ordinary SQL use. Does not authenticate a hostile
            # process that can edit/delete/replace its own database.
            keys = {"designs": ("key",), "historical": ("design_key", "source_sha256"),
                    "reservations": ("receipt",), "outcomes": ("receipt",)}
            for name, pk in keys.items():
                for op in ("UPDATE", "DELETE"):
                    db.execute(f"CREATE TRIGGER no_{op.lower()}_{name} BEFORE {op} ON {name} "
                               "BEGIN SELECT RAISE(ABORT,'append-only ledger'); END")
                # OR REPLACE can bypass DELETE triggers when recursive_triggers
                # is off. Reject conflicting inserts before SQLite's conflict handler.
                same_key = " AND ".join(f"{col}=NEW.{col}" for col in pk)
                db.execute(f"CREATE TRIGGER no_replace_{name} BEFORE INSERT ON {name} "
                           f"WHEN EXISTS (SELECT 1 FROM {name} WHERE {same_key}) "
                           "BEGIN SELECT RAISE(ABORT,'append-only ledger'); END")
            db.commit()
        finally:
            db.close()
        return cls(path)

    @contextmanager
    def _connection(self, write=False):
        db = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=30)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _known(db, key):
        _require(db.execute("SELECT 1 FROM designs d JOIN historical h ON h.design_key=d.key "
                            "WHERE d.key=? LIMIT 1", (key,)).fetchone() is not None,
                 "unregistered design / unknown prior history")

    @staticmethod
    def _used(db, key):
        # Python integers avoid SQL SUM overflow when preserving severe historical overruns.
        prior = sum(r[0] for r in db.execute("SELECT draws FROM historical WHERE design_key=?", (key,)))
        reserved = sum(r[0] for r in db.execute("SELECT draws FROM reservations WHERE design_key=?", (key,)))
        return prior, reserved

    def register(self, kind, fields, *, prior_draws, history_sha256):
        """Register known prior draw count, with an external private evidence digest.

        Unknown prior_draws is rejected. Counts above the limit are retained for
        honest history, but cannot authorize any further evaluation.
        """
        key, _ = canonical_design(kind, fields)
        prior, source = _count(prior_draws, allow_zero=True), _digest(history_sha256)
        with self._connection(write=True) as db:
            _require(db.execute("SELECT 1 FROM designs WHERE key=?", (key,)).fetchone() is None,
                     "design already registered; use original history")
            db.execute("INSERT INTO designs VALUES(?)", (key,))
            db.execute("INSERT INTO historical VALUES(?,?,?,?)", (key, source, prior, _now()))
        return key

    def add_late_history(self, kind, fields, *, additional_draws, history_sha256):
        """Charge newly recovered disjoint historic evaluations, not a replacement total."""
        key, _ = canonical_design(kind, fields)
        n, source = _count(additional_draws), _digest(history_sha256)
        with self._connection(write=True) as db:
            self._known(db, key)
            _require(db.execute("SELECT 1 FROM historical WHERE design_key=? AND source_sha256=?",
                                (key, source)).fetchone() is None, "history receipt already charged")
            db.execute("INSERT INTO historical VALUES(?,?,?,?)", (key, source, n, _now()))

    def reserve(self, kind, fields, *, receipt, draws, phase, method, call_sha256):
        """Reserve full evaluation count atomically BEFORE dispatch. Duplicate IDs fail.

        All methods/phases and model/tape changes charge the same physical key.
        `call_sha256` should bind code, surrogate, perturbation law, tape and
        frozen protocol. The guard cannot inspect completeness of that contract.
        """
        key, _ = canonical_design(kind, fields)
        n, receipt, contract = _count(draws), _receipt(receipt), _digest(call_sha256)
        _require(n <= LIMIT, "request exceeds per-design limit")
        _require(isinstance(phase, str) and phase in PHASES, "unknown phase")
        _require(isinstance(method, str) and method in METHODS, "unknown method")
        with self._connection(write=True) as db:
            self._known(db, key)
            _require(db.execute("SELECT 1 FROM reservations WHERE receipt=?", (receipt,)).fetchone() is None,
                     "receipt already exists; do not replay")
            p, r = self._used(db, key)
            _require(p + r + n <= LIMIT, "cumulative per-design budget exceeded")
            db.execute("INSERT INTO reservations VALUES(?,?,?,?,?,?,?)",
                       (receipt, key, n, phase, method, contract, _now()))
        return receipt

    def finish(self, receipt, *, success):
        """Record outcome without refund. Missing outcome after crash remains charged."""
        receipt = _receipt(receipt)
        _require(type(success) is bool, "success must be bool")
        with self._connection(write=True) as db:
            _require(db.execute("SELECT 1 FROM reservations WHERE receipt=?", (receipt,)).fetchone() is not None,
                     "unreserved receipt")
            _require(db.execute("SELECT 1 FROM outcomes WHERE receipt=?", (receipt,)).fetchone() is None,
                     "outcome already recorded")
            db.execute("INSERT INTO outcomes VALUES(?,?,?)",
                       (receipt, "completed" if success else "failed", _now()))

    def guarded_call(self, kind, fields, *, receipt, draws, phase, method, call_sha256, work):
        """Call work(canonical_fields, draws) after reservation, never on denied requests.

        Work must not perform unreported extra evaluations. A callback exception
        marks failed, but does not refund. A process crash leaves pending receipt.
        """
        _require(callable(work), "work must be callable")
        _, coords = canonical_design(kind, fields)
        n = _count(draws)
        self.reserve(kind, coords, receipt=receipt, draws=n, phase=phase,
                     method=method, call_sha256=call_sha256)
        try:
            value = work(coords, n)
        except BaseException:
            self.finish(receipt, success=False)
            raise
        self.finish(receipt, success=True)
        return value

    def status(self, kind, fields):
        key, _ = canonical_design(kind, fields)
        with self._connection() as db:
            db.execute("BEGIN")  # consistent read snapshot across both tables
            self._known(db, key)
            p, r = self._used(db, key)
            rows = db.execute("SELECT r.draws,o.status FROM reservations r "
                              "LEFT JOIN outcomes o ON r.receipt=o.receipt WHERE r.design_key=?",
                              (key,))
            outcomes = {"completed": 0, "failed": 0, "pending": 0}
            for n, s in rows:
                outcomes[s or "pending"] += n
            return dict(prior=p, reserved=r, used=p+r, remaining=max(0,LIMIT-p-r),
                        over_limit=p+r>LIMIT, **outcomes)

def _cell_inputs(d, **widths):
    _require(hasattr(d, "keys") and set(d.keys()) == set(KNOBS),
             "cell geometry must contain exactly the seven common knobs")
    return {**d, **widths}

def guarded_logic_mc(ledger, native_logic_mc, devfn, d, wn, wp, nmc, rng, *,
                     receipt, phase, call_sha256):
    """Opt-in adapter for the supplied logic_mc(devfn,d,wn,wp,nmc,rng)."""
    fields = _cell_inputs(d, Wn=wn, Wp=wp)
    def work(c, count):
        return native_logic_mc(devfn, {k:c[k] for k in KNOBS}, c["Wn"], c["Wp"], count, rng)
    return ledger.guarded_call("logic", fields, receipt=receipt, draws=nmc, phase=phase,
                               method="native", call_sha256=call_sha256, work=work)

def guarded_sram_mc(ledger, native_sram_mc, devfn, d, wpu, wpd, wpg, nmc, rng, *,
                    receipt, phase, call_sha256):
    """Opt-in adapter for the supplied sram_mc(devfn,d,wpu,wpd,wpg,nmc,rng)."""
    fields = _cell_inputs(d, W_PU=wpu, W_PD=wpd, W_PG=wpg)
    def work(c, count):
        return native_sram_mc(devfn, {k:c[k] for k in KNOBS},
                              c["W_PU"], c["W_PD"], c["W_PG"], count, rng)
    return ledger.guarded_call("sram", fields, receipt=receipt, draws=nmc, phase=phase,
                               method="native", call_sha256=call_sha256, work=work)
