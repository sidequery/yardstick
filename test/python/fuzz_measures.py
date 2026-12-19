"""Seeded measure differential tests. See test/python/fuzz_measures.md for replay."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass, replace
import io
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys


FAMILIES = (
    "groups", "context", "join", "retained", "window", "insert", "choice",
    "rollup", "having", "subset",
)
EXPANDED_FAMILIES = FAMILIES + (
    "join_filter", "outer", "self_join", "siblings", "group_frame",
    "peers", "dimensions", "overlap", "union", "predicate",
    "capture", "expanded_rows", "filtered_window", "top_groups", "offset",
)
WINDOW_FAMILIES = ("window", "group_frame", "peers", "filtered_window")
FORMULAS = (
    "sum(x)", "count(distinct x)", "min(x)", "max(x)", "count(x)",
    "sum(x) filter (where x >= 0)", "sum(x * 2) - count(x)",
)
VARIANTS = ("direct", "renamed", "qualified", "cte", "derived", "implicit")
Row = tuple[int | None, int | None, int | None]


@dataclass(frozen=True)
class Case:
    family: str
    rows: tuple[Row, ...]
    formula: str
    key: str
    pivot: int
    width: int
    predicate: str
    ordering: str
    expanded: bool = False

    def setup(self):
        # The 2.0.1 shell otherwise mixes warning text into its CSV stream.
        sql = ["set enable_logging=false", "set threads=1", "create table facts(id int, y int, r int, x int)"]
        if self.rows:
            values = ", ".join(
                "(" + ", ".join("null" if v is None else str(v) for v in (i, *row)) + ")"
                for i, row in enumerate(self.rows)
            )
            sql.append("insert into facts values " + values)
        if self.family in ("insert", "choice"):
            sql.append("create sequence ticks")
        if self.family == "insert":
            sql.append("create table sink(k int, v hugeint, c bigint, ticket bigint)")
        return sql

    def view(self):
        dimensions = "id, y, r" if self.family in ("window", "subset", "peers", "filtered_window") else "y, r"
        suffix = ""
        if self.family == "retained":
            dimensions = "distinct y"
            suffix = f" order by y {self.ordering} nulls last limit {self.width}"
        elif self.family == "group_frame":
            dimensions = "y"
            suffix = " group by y"
        elif self.family == "overlap":
            dimensions = "y, r, grouping(y,r) as level_id"
            suffix = self.group_selection()
        elif self.family == "expanded_rows":
            dimensions = f"unnest([y, r, y + {self.pivot}]) as u"
        elif self.family == "offset":
            dimensions = "y"
            suffix = self.offset_selection()
        columns = f"{dimensions}, {self.formula} as measure m, count(*) as measure n"
        if self.family == "siblings":
            columns += f", coalesce(m, 0) - {self.width} * n as measure net"
        if self.family == "union":
            suffix = (f" where y <= {self.pivot} union all "
                      f"select {columns} from facts where r is distinct from {self.pivot}")
        return f"create view metrics as select {columns} from facts{suffix}"

    def group_selection(self):
        return (f" group by rollup(y, r) having count(*) >= {self.width} "
                f"order by y {self.ordering} nulls last, grouping(y,r) {self.ordering}, "
                f"r nulls last limit {self.width + 1}")

    def offset_selection(self):
        return (f" group by y having count(*) >= {self.width} "
                f"order by count(*) {self.ordering}, y nulls last limit {self.width} offset 1")

    def source(self, variant):
        # None runs in a process without Yardstick. Each other spelling consumes
        # exactly the same input bag. Only the view carries measure declarations.
        oracle = variant is None
        alias = '"renamed source"' if variant == "renamed" else "a"
        source = "facts" if oracle else "metrics"
        prefix = ""
        if variant == "qualified":
            source = "main.metrics"
        elif variant == "cte" and self.family != "subset":
            prefix = "with passed as (select * from metrics) "
            source = "passed"
        elif variant == "derived":
            source = "(select * from metrics)"
        return prefix, source, alias

    def query(self, variant):
        oracle = variant is None
        prefix, source, alias = self.source(variant)
        relation = f"{source} as {alias}"
        y = f"{alias}.y"
        key = self.key.format(y=y)
        formula = self.formula
        p = self.pivot
        where = self.predicate.format(r=f"{alias}.r", p=p)

        def measure(name, modifier=""):
            ref = f"{alias}.{name}"
            if variant == "implicit":
                # Bare measures ignore visible filters without explicit VISIBLE.
                return f"{ref} at ({modifier or 'visible'})"
            return f"aggregate({ref})" + (f" at ({modifier})" if modifier else "")

        m = formula if oracle else measure("m")
        n = "count(*)" if oracle else measure("n")
        r = f"{alias}.r"
        if self.family == "capture":
            # The nested alias shadows the relation and its dimensions. Only
            # m and n are captured from the enclosing scope.
            if oracle:
                return f"select {y}, {m}, {n} from facts as {alias} group by {y}"
            inner = f"(select {p} as y, {self.width} as r) as {alias}"
            value = "m" if variant == "implicit" else "aggregate(m)"
            return (f"{prefix}select {y}, (select {value} from {inner}), "
                    f"(select n from {inner}) from {relation} group by {y}")

        if self.family == "expanded_rows":
            if oracle:
                # Each occurrence contributes to count(*), but repeated copies
                # of one fact within a group contribute only once to a measure.
                return (f"with exploded as (select id,x,unnest([y,r,y + {p}]) as u from facts), "
                        "once_per_fact as (select distinct u,id,x from exploded) "
                        "select a.u,(select count(*) from exploded e where e.u is not distinct from a.u), "
                        f"{formula}, count(*) from once_per_fact a group by a.u")
            return f"{prefix}select {alias}.u, count(*), {m}, {n} from {relation} group by {alias}.u"

        if self.family == "filtered_window":
            frame = (f"filter(where {y} is distinct from {p}) over (partition by {r} "
                     f"order by {alias}.id {self.ordering} rows between {self.width} preceding "
                     "and 1 following exclude current row)")
            return f"{prefix}select {alias}.id, {m} {frame}, {n} {frame} from {relation}"

        if self.family == "top_groups":
            if oracle:
                return (f"with scores as (select {y} as k, {m} as v, {n} as c from {relation} "
                        f"where {where} group by {y} order by k {self.ordering} nulls last "
                        f"limit {self.width}) select * from scores where v + c > {p}")
            return (f"{prefix}select {y}, {m} as v, {n} as c from {relation} where {where} "
                    f"group by {y} qualify row_number() over (order by {y} {self.ordering} "
                    f"nulls last) <= {self.width} and v + c > {p}")

        if self.family == "offset":
            if oracle:
                return (f"with kept as (select y from facts{self.offset_selection()}) "
                        f"select (select count(*) from kept), {m}, {n} from facts "
                        "semi join kept on facts.y is not distinct from kept.y")
            return f"{prefix}select count(*), {m}, {n} from {relation}"

        if self.family == "join_filter":
            keys = f"(values ({p},1), ({p},1), ({p},0), ({p + 1},0), (null,1)) as d(k,flag)"
            condition = f"{y} is not distinct from d.k"
            if oracle:
                return (f"select (select count(*) from {relation} join {keys} on {condition}), "
                        f"{m}, {n} from {relation} where exists "
                        f"(select 1 from {keys} where {condition} and d.flag=1)")
            return (f"{prefix}select count(*), {m} filter(where d.flag=1), {n} filter(where d.flag=1) "
                    f"from {relation} join {keys} on {condition}")

        if self.family == "outer":
            keys = f"(values ({p}), ({p}), ({p + 1}), (null)) as d(k)"
            op = "=" if self.ordering == "asc" else "is not distinct from"
            if oracle:
                # NULL extension contributes an ordinary row, never a fact.
                m = f"(select {formula} from facts where y {op} d.k)"
                n = f"(select count(*) from facts where y {op} d.k)"
            return (f"{prefix}select d.k, count(*), {m}, {n} from {keys} "
                    f"left join {relation} on {y} {op} d.k group by d.k")

        if self.family == "self_join":
            # Deduplicate by right-hand fact identity *within* each left key.
            lhs = y if self.ordering == "asc" else f"abs({y})"
            joined = f"{relation} join {source} b on {lhs}=b.y + {p}"
            if oracle:
                return (f"with matched as (select distinct {key} as k, b.id, b.x from {joined}) "
                        f"select k, {formula}, count(*) from matched group by k")
            right = ("b.m at (visible), b.n at (visible)" if variant == "implicit"
                     else "aggregate(b.m), aggregate(b.n)")
            return f"{prefix}select {key}, {right} from {joined} group by {key}"

        if self.family == "siblings":
            net = f"coalesce({formula},0) - {self.width} * count(*)" if oracle else measure("net")
            return f"{prefix}select {key}, {net}, {m}, {n} from {relation} where {where} group by {key}"

        if self.family == "group_frame":
            order = f"order by y {self.ordering} nulls last"
            if oracle:
                # Rank the original facts. Each peer group occupies one frame slot.
                return (f"with ranked as (select *, dense_rank() over ({order}) as pos from facts), "
                        "slots as (select distinct y, pos from ranked) "
                        f"select s.y, {formula}, count(*) from slots s join ranked f "
                        f"on f.pos between s.pos - {self.width} and s.pos group by s.y")
            frame = f"over ({order} rows between {self.width} preceding and current row)"
            return f"{prefix}select {y}, {m} {frame}, {n} {frame} from {relation}"

        if self.family == "peers":
            exclusion = "ties" if p > 0 else "group"
            frame = (f"over (partition by {r} order by {y} {self.ordering} nulls last "
                     f"groups between {self.width} preceding and current row exclude {exclusion})")
            return f"{prefix}select {alias}.id, {m} {frame}, {n} {frame} from {relation}"

        if self.family == "dimensions":
            if oracle:
                by_y = f"(select {formula} from facts where y is not distinct from {y})"
                by_r = f"(select {formula} from facts where r is not distinct from {r})"
                choices = (f"(select count(*) from facts where r is not distinct from {r} "
                           f"and y in ({p}, {p+1}, null))")
            else:
                by_y, by_r = measure("m", "all r"), measure("m", "all y")
                choices = measure("n", f"set y in ({p}, {p+1}, null)")
            return (f"{prefix}select {y}, {r}, {by_y}, {by_r}, {choices} from {relation} "
                    f"group by {y}, {r}")

        if self.family == "overlap":
            if oracle:
                # A subtotal and its children can cover the same physical row.
                return (f"with kept as (select y,r,grouping(y,r) as g from facts{self.group_selection()}) "
                        f"select (select count(*) from kept), {m}, {n} from facts f where exists "
                        "(select 1 from kept k where (g=3 or k.y is not distinct from f.y) "
                        "and (g>0 or k.r is not distinct from f.r))")
            return f"{prefix}select count(*), {m}, {n} from {relation}"

        if self.family == "union":
            if oracle:
                relation = (f"(select * from facts where y <= {p} union all "
                            f"select * from facts where r is distinct from {p}) as {alias}")
            return f"{prefix}select {key}, {m}, {n} from {relation} group by {key}"

        if self.family == "predicate":
            if oracle:
                score = (f"(select {formula} + count(*) from facts f "
                         f"where f.r is not distinct from {r})")
            elif variant == "implicit":
                score = f"({alias}.m + {alias}.n) at (all y)"
            else:
                score = f"({alias}.m at (all y) + {alias}.n at (all y))"
            return f"{prefix}select {y}, {r} from {relation} where {score} > {p}"

        if self.family == "groups":
            group = "" if variant == "implicit" else f" group by {key}"
            return f"{prefix}select {key}, {m}, {n} from {relation} where {where}{group}"

        if self.family == "rollup":
            return (f"{prefix}select {key}, {alias}.r, grouping({key}, {alias}.r), {m}, {n} "
                    f"from {relation} where {where} group by rollup({key}, {alias}.r)")

        if self.family == "having":
            return (f"{prefix}select {key} as k, {m} as v, {n} as c from {relation} "
                    f"where {where} group by {key} having v + c > {p} "
                    f"order by v {self.ordering} nulls last, k nulls last limit {self.width}")

        if self.family == "subset":
            # LIMIT has a total order. ALL must still respect this boundary.
            selected = (f"select * from {source} as {alias} where {where} "
                        f"order by id {self.ordering} limit {self.width}")
            if variant == "cte":
                prefix = f"with picked as ({selected}) "
                relation = f"picked as {alias}"
            else:
                relation = f"({selected}) as {alias}"
            total = formula if oracle else measure("m", "all")
            return f"{prefix}select count(*), {total}, {n} from {relation}"

        if self.family == "context":
            if oracle:
                # Build the output keys from visible rows, then independently
                # select each contributing bag. SET compares NULLs as keys too.
                visible = self.predicate.format(r="f.r", p=p)
                values = (
                    f"{formula}, (select {formula} from facts where y is not distinct from {y}), "
                    f"(select {formula} from facts), "
                    f"(select {formula} from facts where y is not distinct from {y} + {p}), "
                    f"(select {formula} from facts f where f.y is not distinct from {y} + {p} "
                    f"and {visible}), "
                    f"(select count(*) from facts where r = {p})"
                )
            else:
                shift = f"set y = current y + {p}"
                # Separate AT clauses compose from the outside inward.
                visible_shift = measure("m", f"visible {shift}")
                if variant == "implicit":
                    visible_shift = f"{measure('m', shift)} at (visible)"
                values = (f"{m}, {alias}.m, {measure('m', 'all')}, {measure('m', shift)}, {visible_shift}, "
                          f"{measure('n', f'where r = {p}')}")
            return f"{prefix}select {y}, {values} from {relation} where {where} group by {y}"

        if self.family == "join":
            # Repeated matches multiply ordinary rows but not contributing facts.
            keys = f"(values ({p}), ({p}), ({p + 1}), (null)) as d(k)"
            on = f"{y} is not distinct from d.k"
            if oracle:
                return (f"select (select count(*) from {relation} join {keys} on {on}), "
                        f"{m}, {n} from {relation} where exists (select 1 from {keys} where {on})")
            return f"{prefix}select count(*), {m}, {n} from {relation} join {keys} on {on}"

        if self.family == "retained":
            if oracle:
                return (f"with kept as (select distinct y from facts order by y {self.ordering} "
                        f"nulls last limit {self.width}) select (select count(*) from kept), "
                        f"{m}, {n} from facts semi join kept on facts.y is not distinct from kept.y")
            return f"{prefix}select count(*), {m}, {n} from {relation}"

        if self.family == "window":
            frame = (f"over (partition by {alias}.r order by {alias}.id {self.ordering} "
                     f"rows between {self.width} preceding and current row)")
            return f"{prefix}select {alias}.id, {m} {frame}, {n} {frame} from {relation} where {where}"

        if self.family == "insert":
            return (f"insert into sink {prefix}select {key}, {m}, {n}, nextval('ticks') "
                    f"from {relation} group by {key}")

        assert self.family == "choice"
        # Group enumeration order is unspecified. Compare the bag of counts
        # chosen by successive ticks, without associating a tick with a key.
        choice = f"nextval('ticks') % {self.width + 1}"
        if oracle:
            return (f"with picks as materialized (select {choice} as k from facts group by y) "
                    "select (select count(*) from facts where y = k) from picks")
        return f"{prefix}select {measure('n', 'set y = ' + choice)} from {relation} group by {y}"

    def overlap_window(self, variant):
        # Detail NULLs and rolled-up NULLs must sort into distinct slots.
        order = "order by y nulls last, level_id, r nulls last"
        if variant is None:
            members = (f"from facts f where exists (select 1 from slots k "
                       f"where k.pos between s.pos - {self.width} and s.pos "
                       "and (k.level_id=3 or k.y is not distinct from f.y) "
                       "and (k.level_id>0 or k.r is not distinct from f.r))")
            return (f"with kept as (select y,r,grouping(y,r) as level_id from facts{self.group_selection()}), "
                    f"slots as (select *,row_number() over ({order}) as pos from kept) "
                    f"select s.y,s.r,s.level_id,(select {self.formula} {members}), "
                    f"(select count(*) {members}) from slots s")
        frame = f"over ({order} rows between {self.width} preceding and current row)"
        prefix, source, alias = self.source(variant)
        return (f"{prefix}select y,r,level_id,aggregate({alias}.m) {frame}, "
                f"aggregate({alias}.n) {frame} from {source} as {alias}")

    def sql(self, variant):
        statements = self.setup()
        if variant is not None:
            statements.append(self.view())
        statements.append(self.query(variant))
        if self.family == "overlap":
            statements.append(self.overlap_window(variant))
        if self.family == "insert":
            statements.extend(["select k, v, c from sink", "select 'ticket', ticket from sink"])
        if self.family in ("insert", "choice"):
            statements.append("select 'next', nextval('ticks')")
        return ";\n".join(statements) + ";\n"


def generate(seed, index, expanded=False):
    rng = random.Random(f"{seed}/{index}")
    families = EXPANDED_FAMILIES if expanded else FAMILIES
    family = families[index % len(families)]
    rows = []
    size = rng.randint(5, 15) if expanded else rng.randrange(11)
    for _ in range(size):
        if rows and rng.randrange(4) == 0:
            rows.append(rng.choice(rows))
        else:
            rows.append((rng.choice((None, -1, 0, 1, 2)), rng.choice((None, 0, 1, 2)),
                         rng.choice((None, -7, -1, 0, 1, 2, 9, 23))))
    formulas = FORMULAS[:-1] if family in WINDOW_FAMILIES else FORMULAS
    if expanded:
        formulas += ("sum(distinct x)", "median(x)", "count_if(x > 0)", "quantile_disc(x, 0.25)")
        if family == "filtered_window":
            formulas = tuple(f for f in formulas if "filter" not in f)
    return Case(family, tuple(rows), rng.choice(formulas),
                rng.choice(("{y}", "abs({y})", "{y} % 2", "{y} + 1")),
                rng.choice((-1, 0, 1, 2)), rng.randint(1, 3),
                rng.choice(("{r} is distinct from {p}", "{r} >= {p}", "{r} is null", "true")),
                rng.choice(("asc", "desc")), expanded)


def variants(case):
    # Window and FILTER syntax require explicit AGGREGATE.
    if case.family in WINDOW_FAMILIES or case.family == "join_filter":
        return VARIANTS[:-1]
    return VARIANTS


@dataclass(frozen=True)
class Result:
    rows: tuple = ()
    effects: tuple = ()
    error: str = ""


class DuckDB:
    def __init__(self, cli, extension):
        self.args = [cli, "-no-agent", "-init", os.devnull, "-batch", "-bail",
                     "-csv", "-noheader", "-nullvalue", "NULL"]
        self.load = "load '" + str(Path(extension).resolve(strict=True)).replace("'", "''") + "'"
        result = self.run("select version();\n", False)
        if result.rows != (("v2.0.1",),):
            raise ValueError(f"expected DuckDB v2.0.1, got {result}")
        result = self.run("select 1;\n", True)
        if result.rows != (("1",),):
            raise ValueError(f"cannot load Yardstick: {result}")

    def run(self, sql, load):
        output, error = self.execute(sql, load)
        return Result(error=error) if error else self.parse(output)

    def execute(self, sql, load):
        args = self.args + (["-unsigned", "-cmd", self.load] if load else [])
        try:
            proc = subprocess.run(args, input=sql, capture_output=True, text=True, timeout=15)
        except subprocess.TimeoutExpired:
            return "", "timeout"
        if proc.returncode:
            return "", f"exit {proc.returncode}: {proc.stderr.strip()}"
        return proc.stdout, ""

    def run_many(self, scripts, load):
        if len(scripts) == 1:
            return [self.run(scripts[0], load)]
        # Test rows are numeric/NULL with two known effect tags, so no result
        # can contain this marker. A failed batch is bisected for isolation.
        marker = "__end_fixture__"
        batch = "".join(f"begin;\n{sql}rollback;\n.print {marker}\n" for sql in scripts)
        output, error = self.execute(batch, load)
        parts = output.split(marker + "\n")
        if error or len(parts) != len(scripts) + 1 or parts[-1]:
            mid = len(scripts) // 2
            return self.run_many(scripts[:mid], load) + self.run_many(scripts[mid:], load)
        return [self.parse(part) for part in parts[:-1]]

    @staticmethod
    def parse(output):
        rows, effects = [], []
        for row in csv.reader(io.StringIO(output)):
            (effects if row[0] in ("next", "ticket") else rows).append(tuple(row))
        return Result(tuple(sorted(rows)), tuple(sorted(effects)))


def difference(expected, actual):
    if expected.error:
        return "oracle error"
    if actual.error:
        return actual.error.splitlines()[0]
    failures = []
    if actual.effects != expected.effects:
        failures.append("side effects")
    if len(actual.rows) != len(expected.rows):
        failures.append("cardinality")
    elif actual.rows != expected.rows:
        failures.append("values")
    return " + ".join(failures)


def minimize(db, case, variant, signature):
    """Delete rows to a fixed point without turning a mismatch into an error."""
    while True:
        for i in range(len(case.rows)):
            candidate = replace(case, rows=case.rows[:i] + case.rows[i + 1:])
            expected = db.run(candidate.sql(None), False)
            if expected.error:
                continue
            actual = db.run(candidate.sql(variant), True)
            if difference(expected, actual) == signature:
                case = candidate
                break
        else:
            return case


def report(db, case, seed, index, variant, expected, actual, reduce):
    replay = f"uv run test/python/fuzz_measures.py --seed {seed} --case {index} --variant {variant}"
    if case.expanded:
        replay += " --expanded"

    def command(test):
        rows = json.dumps(test.rows, separators=(",", ":"))
        return f"{replay} --rows {shlex.quote(rows)} --no-minimize"

    print(f"  replay: {replay if case == generate(seed, index, case.expanded) else command(case)}")
    if reduce:
        signature = difference(expected, actual)
        small = minimize(db, case, variant, signature)
        if small != case:
            print(f"  original expected: {expected}\n  original actual: {actual}")
            case = small
            expected = db.run(case.sql(None), False)
            actual = db.run(case.sql(variant), True)
            print(f"  reduced to {len(case.rows)} rows")
    print(f"  exact input: {command(case)}")
    print(f"  plain DuckDB:\n{case.sql(None)}  expected: {expected}")
    print(f"  with Yardstick:\n{case.sql(variant)}  actual: {actual}", flush=True)


def parse_rows(value):
    rows = json.loads(value)
    if not isinstance(rows, list) or not all(
        isinstance(row, list) and len(row) == 3
        and all(v is None or type(v) is int for v in row) for row in rows
    ):
        raise argparse.ArgumentTypeError("expected a JSON array of [y,r,x] integer/null triples")
    return tuple(tuple(row) for row in rows)


def compare_batch(db, cases, variant):
    oracles = db.run_many([case.sql(None) for _, _, case in cases], False)
    forms = [[variant] if variant else variants(case) for _, _, case in cases]
    scripts = [case.sql(v) for (_, _, case), names in zip(cases, forms) for v in names]
    answers = (iter(db.run_many(scripts, True)) if len(cases) > 1
               else (db.run(script, True) for script in scripts))
    results = []
    for (seed, index, case), expected, names in zip(cases, oracles, forms):
        actual = {name: next(answers) for name in names}
        # Confirm differences outside a transaction, including the baseline
        # used for metamorphic comparisons. Never silently discard transient failures.
        transient = False
        if len(cases) > 1 and any(a != expected for a in actual.values()):
            fresh = db.run(case.sql(None), False)
            isolated = {name: db.run(case.sql(name), True) for name in names}
            transient = (fresh, isolated) != (expected, actual)
            expected, actual = fresh, isolated
        results.append((seed, index, case, expected, actual, transient))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, action="append", help="repeat for independent streams")
    parser.add_argument("--expanded", action="store_true", help="exercise 25 families and larger bags")
    parser.add_argument("--jobs", type=int, default=1, help="parallel CLI workers with transaction batching")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cases", type=int, default=30)
    group.add_argument("--case", type=int, help="zero-based case index")
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--rows", type=parse_rows, help="override a single case's rows for replay")
    parser.add_argument("--no-minimize", action="store_true")
    args = parser.parse_args()
    seeds = args.seed or [42]
    if len(set(seeds)) != len(seeds) or args.jobs < 1:
        parser.error("specify distinct seeds and a positive job count")
    if args.cases < 1 or (args.case is not None and args.case < 0):
        parser.error("use a positive case count and a nonnegative index")
    if args.case is None and (args.rows is not None or args.variant):
        parser.error("--rows and --variant require --case")
    extension = os.environ.get("YARDSTICK_EXTENSION")
    if not extension:
        parser.error("set YARDSTICK_EXTENSION to the built extension path")
    try:
        db = DuckDB(os.environ.get("YARDSTICK_DUCKDB_CLI", "duckdb"), extension)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    indices = [args.case] if args.case is not None else range(args.cases)
    cases = []
    for seed in seeds:
        for index in indices:
            case = generate(seed, index, args.expanded)
            if args.rows is not None:
                case = replace(case, rows=args.rows)
            if args.variant and args.variant not in variants(case):
                parser.error(f"{args.variant} is not applicable to {case.family}")
            cases.append((seed, index, case))
    size = 10 if args.jobs > 1 else 1
    batches = [cases[i:i + size] for i in range(0, len(cases), size)]
    print(f"DuckDB 2.0.1 seeds={seeds} cases={len(cases)}", flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        results = pool.map(lambda batch: compare_batch(db, batch, args.variant), batches)
        return summarize(db, (row for batch in results for row in batch), args.no_minimize)


def summarize(db, results, no_minimize):
    tested = Counter()
    failures = Counter()
    rewrites = divergences = unstable = invalid = silent = errors = 0
    for done, (seed, index, case, expected, answers, transient) in enumerate(results, 1):
        label = f"seed={seed} case={index}"
        if transient:
            unstable += 1
            print(f"Unstable batch result at {label}", flush=True)
        if expected.error:
            invalid += 1
            print(f"Invalid oracle at {label}: {expected.error}\n{case.sql(None)}")
            continue
        direct = answers.get("direct")
        for variant, actual in answers.items():
            tested[case.family] += 1
            signature = difference(expected, actual)
            if signature:
                if actual.error:
                    errors += 1
                else:
                    silent += 1
                key = (case.family, variant, signature)
                failures[key] += 1
                print(f"FAIL {label} {case.family}/{variant}: {signature}", flush=True)
                if failures[key] == 1:
                    report(db, case, seed, index, variant, expected, actual, not no_minimize)
            if direct is not None and variant != "direct":
                rewrites += 1
                if direct != actual:
                    divergences += 1
                    print(f"  {label} {variant} differs from direct", flush=True)
        if done % 500 == 0:
            print(f"Completed {done} cases, silent={silent}, errors={errors}", flush=True)
    print(f"Oracle comparisons={sum(tested.values())}, failures={sum(failures.values())}. "
          f"Metamorphic comparisons={rewrites}, differences={divergences}.")
    print(", ".join(f"{k}={v}" for k, v in tested.items()))
    print(f"Silent={silent}, errors={errors}, invalid oracles={invalid}, unstable cases={unstable}")
    return 2 if invalid else int(bool(failures or divergences or unstable))


if __name__ == "__main__":
    sys.exit(main())
