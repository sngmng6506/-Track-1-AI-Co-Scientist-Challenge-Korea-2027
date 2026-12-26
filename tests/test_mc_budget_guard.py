"""Synthetic accounting fixtures only. No simulated labels, devices, or MC."""
import concurrent.futures
from decimal import Inexact, ROUND_DOWN, ROUND_UP, localcontext
from pathlib import Path
import sqlite3
import tempfile
import unittest
from src.mc_budget_guard import (BudgetError, BudgetLedger, canonical_design, LIMIT,
    guarded_logic_mc, guarded_sram_mc, KNOBS)

def fixture(**changes):
    # These are bookkeeping tokens, not evaluated or selected circuit candidates.
    d = dict(Lg=1, Tsh=2, Tis=3, Tsp=4, ksp=5, logN=6, Vth0=.3, Wn=7, Wp=8)
    d.update(changes)
    return d

def reserve_worker(path, receipt):
    l = BudgetLedger(path)
    try:
        l.reserve("logic", fixture(), receipt=receipt, draws=300, phase="explore",
                  method="native", call_sha256="b"*64)
        return True
    except BudgetError:
        return False

class TestBudgetLedger(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "account.sqlite"
        self.ledger = BudgetLedger.create(self.path)
        self.d = fixture()
    def tearDown(self):
        self.tmp.cleanup()

    def register(self, d=None, prior=0):
        self.ledger.register("logic", d or self.d, prior_draws=prior, history_sha256="a"*64)

    def reserve(self, receipt, n, d=None, method="native", phase="explore", digest="b"*64):
        return self.ledger.reserve("logic", d or self.d, receipt=receipt, draws=n,
                                   phase=phase, method=method, call_sha256=digest)

    def status(self, d=None):
        return self.ledger.status("logic", d or self.d)

    def test_missing_ledger_and_exclusive_creation(self):
        with self.assertRaises(BudgetError):
            BudgetLedger(self.path.parent / "missing")
        with self.assertRaises(BudgetError):
            BudgetLedger.create(self.path)

    def test_unknown_history_is_blocked(self):
        with self.assertRaises(BudgetError): self.reserve("id", 1)
        with self.assertRaises(BudgetError): self.register(prior=None)
        with self.assertRaises(BudgetError): self.status()

    def test_incomplete_history_fails_closed(self):
        key = canonical_design("logic",self.d)[0]
        with sqlite3.connect(self.path) as db:
            db.execute("INSERT INTO designs VALUES(?)", (key,))
        with self.assertRaises(BudgetError): self.reserve("unknown",1)

    def test_reopen_rejects_missing_guard(self):
        with sqlite3.connect(self.path) as db:
            db.execute("DROP TRIGGER no_replace_historical")
        with self.assertRaises(BudgetError): BudgetLedger(self.path)

    def test_exact_limit_with_prior(self):
        self.register(prior=500)
        self.reserve("id1", 128, method="qmc", phase="proposal")
        self.reserve("id2", 1372, method="native", phase="confirm", digest="c"*64)
        self.assertEqual(self.status()["used"], LIMIT)
        self.assertEqual(self.status()["remaining"], 0)
        self.assertEqual(self.status()["pending"], 1500)
        with self.assertRaises(BudgetError): self.reserve("id3", 1)

    def test_single_request_over_limit(self):
        self.register()
        with self.assertRaises(BudgetError): self.reserve("id", 2001)
        self.assertEqual(self.status()["used"], 0)

    def test_prior_overrun_preserved(self):
        self.register(prior=30_000_000)
        self.assertTrue(self.status()["over_limit"])
        self.assertEqual(self.status()["prior"], 30_000_000)
        with self.assertRaises(BudgetError): self.reserve("id", 1)

    def test_late_history_append(self):
        self.register(prior=100)
        self.reserve("id", 1800)
        self.ledger.add_late_history("logic", self.d, additional_draws=200, history_sha256="d"*64)
        self.assertEqual(self.status()["used"], 2100)
        with self.assertRaises(BudgetError):
            self.ledger.add_late_history("logic", self.d, additional_draws=200, history_sha256="d"*64)
        with self.assertRaises(BudgetError): self.reserve("new", 1)

    def test_duplicate_and_failed_or_crashed_calls_never_refund(self):
        self.register()
        self.reserve("first", 500)
        with self.assertRaises(BudgetError): self.reserve("first", 500)
        self.ledger.finish("first", success=False)
        with self.assertRaises(BudgetError): self.ledger.finish("first", success=True)
        self.reserve("crash", 1500)  # deliberately no outcome
        reopened = BudgetLedger(self.path)
        s = reopened.status("logic", self.d)
        self.assertEqual((s["used"], s["failed"], s["pending"]), (2000,500,1500))
        with self.assertRaises(BudgetError): self.reserve("new", 1)

    def test_canonical_identity_and_distinct_width(self):
        self.register()
        alias = dict(reversed(list(fixture(Vth0=.1+.2, Wn="7.000000000").items())))
        self.assertEqual(canonical_design("logic", self.d)[0],
                         canonical_design("logic", alias)[0])
        with self.assertRaises(BudgetError): self.register(alias)
        self.reserve("id", 2000, d=alias)
        with self.assertRaises(BudgetError): self.reserve("again", 1)
        other = fixture(Wn=9)
        self.register(other)
        self.reserve("distinct", 2000, d=other)
        self.assertEqual(self.status(other)["used"], 2000)

    def test_canonical_key_independent_of_current_decimal_context(self):
        d = fixture(Wn="1.0000000002")
        expected = canonical_design("logic", d)
        for rounding in (ROUND_DOWN, ROUND_UP):
            with localcontext() as ctx:
                ctx.rounding = rounding
                ctx.traps[Inexact] = True
                self.assertEqual(canonical_design("logic", d), expected)

    def test_alias_metadata_not_design_identity(self):
        self.register()
        self.reserve("native", 1200, method="native")
        with self.assertRaises(BudgetError):
            self.reserve("antithetic", 801, method="antithetic", phase="diagnostic", digest="c"*64)
        self.reserve("importance", 800, method="importance", phase="proposal")
        self.assertEqual(self.status()["used"], 2000)

    def test_other_kind_contracts(self):
        d = {k:v for k,v in self.d.items() if k not in ("Wn", "Wp")}
        n = dict(d, W=7)
        self.assertNotEqual(canonical_design("device_n", n)[0], canonical_design("device_p", n)[0])
        s = dict(d, W_PU=7, W_PD=8, W_PG=9)
        self.ledger.register("sram", s, prior_draws=0, history_sha256="a"*64)
        self.assertEqual(self.ledger.status("sram", s)["remaining"], 2000)

    def test_bad_values_and_fields(self):
        for d in [fixture(Wn=float("nan")),fixture(Wn=float("inf")),fixture(Wn=True),fixture(seed=1)]:
            with self.subTest(d=d), self.assertRaises(BudgetError):
                canonical_design("logic", d)
        with self.assertRaises(BudgetError): canonical_design("bogus", self.d)
        self.register()
        for n in [True, 1.5, 0, -1, "1"]:
            with self.subTest(n=n), self.assertRaises(BudgetError): self.reserve("bad", n)
        with self.assertRaises(BudgetError): self.reserve("invalid", 1, digest="fake")
        self.assertEqual(self.status()["used"], 0)

    def test_guarded_call_canonical_input_and_no_call_on_denial(self):
        self.register()
        seen = []
        def work(coords, count):
            seen.append((coords, count))
            return "accounting token only"
        def run(id, n):
            return self.ledger.guarded_call("logic", fixture(Vth0=.1+.2), receipt=id,
                            draws=n, phase="confirm", method="native", call_sha256="b"*64, work=work)
        self.assertEqual(run("ok", 2000), "accounting token only")
        self.assertEqual(seen, [(self.d, 2000)])
        with self.assertRaises(BudgetError): run("denied", 1)
        self.assertEqual(len(seen), 1)
        self.assertEqual(self.status()["completed"], 2000)

    def test_logic_helper_signature_adapter(self):
        self.register(prior=1999)
        d = {k:self.d[k] for k in KNOBS}
        token_model, token_rng = object(), object()
        seen = []
        def mock(devfn, geometry, wn, wp, count, rng):
            seen.append((devfn, geometry, wn, wp, count, rng))
            return "accounting token only"
        def run(receipt):
            return guarded_logic_mc(self.ledger, mock, token_model, d, 7, 8, 1, token_rng,
                                receipt=receipt, phase="confirm", call_sha256="b"*64)
        self.assertEqual(run("adapter"), "accounting token only")
        self.assertEqual(seen, [(token_model,d,7.,8.,1,token_rng)])
        with self.assertRaises(BudgetError): run("denied")
        self.assertEqual(len(seen), 1)

    def test_sram_helper_signature_adapter(self):
        d = {k:self.d[k] for k in KNOBS}
        self.ledger.register("sram", dict(d,W_PU=7,W_PD=8,W_PG=9), prior_draws=1500,
                             history_sha256="a"*64)
        seen = []
        def mock(devfn, geometry, wpu, wpd, wpg, count, rng):
            seen.append((geometry,wpu,wpd,wpg,count))
            return "accounting token only"
        self.assertEqual(guarded_sram_mc(self.ledger,mock,None,d,7,8,9,500,None,
                        receipt="sram",phase="confirm",call_sha256="b"*64), "accounting token only")
        self.assertEqual(seen, [(d,7.,8.,9.,500)])
        with self.assertRaises(BudgetError):
            guarded_sram_mc(self.ledger,mock,None,d,7,8,9,1,None,
                            receipt="sram2",phase="confirm",call_sha256="b"*64)
        self.assertEqual(len(seen), 1)

    def test_failure_in_callback_still_charged(self):
        self.register()
        def fail(coords, n):
            raise RuntimeError("synthetic callback failure")
        with self.assertRaises(RuntimeError):
            self.ledger.guarded_call("logic", self.d, receipt="failed", draws=500,
                        phase="proposal", method="deterministic", call_sha256="b"*64, work=fail)
        self.assertEqual(self.status()["failed"], 500)
        self.assertEqual(self.status()["remaining"],1500)

    def test_private_mode_and_no_ordinary_mutation(self):
        self.register()
        self.reserve("id", 50)
        self.assertEqual(self.path.stat().st_mode & 0o077, 0)
        with sqlite3.connect(self.path) as db:
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("DELETE FROM reservations")
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE historical SET draws=0")

    def test_sql_replace_cannot_rewrite_records(self):
        self.register(prior=1500)
        self.reserve("id", 500)
        self.ledger.finish("id", success=False)
        key = canonical_design("logic", self.d)[0]
        with sqlite3.connect(self.path) as db:
            db.execute("PRAGMA recursive_triggers=OFF")
            attempts = [
                ("INSERT OR REPLACE INTO designs VALUES(?)", (key,)),
                ("INSERT OR REPLACE INTO historical VALUES(?,?,?,?)", (key,"a"*64,0,"t")),
                ("INSERT OR REPLACE INTO reservations VALUES(?,?,?,?,?,?,?)",
                    ("id",key,1,"explore","native","b"*64,"t")),
                ("INSERT OR REPLACE INTO outcomes VALUES(?,?,?)", ("id","completed","t")),
            ]
            for sql, args in attempts:
                with self.subTest(sql=sql), self.assertRaises(sqlite3.IntegrityError):
                    db.execute(sql,args)
        self.assertEqual(self.status()["used"], 2000)
        self.assertEqual(self.status()["failed"], 500)

    def test_multiprocess_atomicity(self):
        self.register(prior=100)
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
            result = list(pool.map(reserve_worker, [str(self.path)]*8, [f"r{i}" for i in range(8)]))
        self.assertEqual(sum(result), 6)
        self.assertEqual(self.status()["used"], 1900)
        self.assertEqual(self.status()["remaining"], 100)
        self.reserve("final", 100)
        with self.assertRaises(BudgetError): self.reserve("over", 1)

if __name__ == "__main__":
    unittest.main()
