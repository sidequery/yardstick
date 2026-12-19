"""Integration checks for the differential runner, using real DuckDB comparisons."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from fuzz_measures import Case, DuckDB, compare_batch, difference, generate, minimize, parse_rows


class DistinctSum(Case):
    """Deliberate wrong answer to exercise reduction even on a correct build."""

    def view(self):
        return Case.view(replace(self, formula="sum(distinct x)"))


class MeasureFuzzTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        extension = os.environ.get("YARDSTICK_EXTENSION")
        if not extension:
            raise unittest.SkipTest("Set YARDSTICK_EXTENSION to a DuckDB 2.0.1 build")
        cls.db = DuckDB(os.environ.get("YARDSTICK_DUCKDB_CLI", "duckdb"), extension)

    def test_seeded_campaign_and_replay(self):
        runner = Path(__file__).with_name("fuzz_measures.py")
        for args, comparisons, rewrites in (
            (["--cases", "10"], 59, 49),
            (["--case", "2", "--variant", "cte", "--rows", "[]"], 1, 0),
            (["--expanded", "--cases", "25", "--jobs", "2", "--seed", "123"], 290, 240),
        ):
            result = subprocess.run(
                [sys.executable, runner, "--seed", "42", *args],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(f"Oracle comparisons={comparisons}, failures=0", result.stdout)
            self.assertIn(f"Metamorphic comparisons={rewrites}, differences=0", result.stdout)

    def test_batch_isolation_and_error_recovery(self):
        first = generate(314159, 5, expanded=True).sql("direct")
        last = generate(314159, 6, expanded=True).sql("direct")
        expected = [self.db.run(q, True) for q in (first, last)]
        self.assertTrue(all(r.effects and not r.error for r in expected))
        self.assertEqual(self.db.run_many([first, last, first], True), [*expected, expected[0]])
        results = self.db.run_many([first, "select * from missing_table;\n", last], True)
        self.assertIn("missing_table", results[1].error)
        self.assertEqual([results[0], results[2]], expected)

    def test_reduce_wrong_values_and_replay(self):
        case = DistinctSum("groups", ((1, 1, 7), (2, 0, 2), (1, None, 7), (1, 0, None)),
                           "sum(x)", "{y}", 0, 1, "true", "asc")

        def check(test):
            return difference(self.db.run(test.sql(None), False), self.db.run(test.sql("direct"), True))

        self.assertEqual(check(case), "values")
        results = compare_batch(self.db, [(42, 0, case), (42, 1, generate(42, 1))], "direct")
        for (_, _, _, expected, answers, transient), category in zip(results, ("values", "")):
            self.assertFalse(transient)
            self.assertEqual(difference(expected, answers["direct"]), category)
        small = minimize(self.db, case, "direct", "values")
        self.assertEqual(small.rows, ((1, 1, 7), (1, None, 7)))
        self.assertEqual(check(replace(case, rows=parse_rows(json.dumps(small.rows)))), "values")
        for row in small.rows:
            self.assertFalse(check(replace(case, rows=(row,))))

    def test_duplicate_rows_nulls_and_effects(self):
        case = replace(generate(42, 5), rows=((1, 0, None), (1, 0, None)), formula="sum(x)")
        expected = self.db.run(case.sql(None), False)
        sql = case.sql("direct")
        actual = self.db.run(sql, True)
        self.assertFalse(expected.error)
        self.assertEqual(expected, actual)
        self.assertEqual(actual.rows[0][1:], ("NULL", "2"))
        duplicate = self.db.run(sql + "select k, v, c from sink;\n", True)
        self.assertEqual(difference(expected, duplicate), "cardinality")
        extra = self.db.run(sql.replace("nextval('ticks')", "nextval('ticks') + nextval('ticks')"), True)
        self.assertEqual(difference(expected, extra), "side effects")
        self.assertEqual(extra.rows, expected.rows)


if __name__ == "__main__":
    unittest.main()
