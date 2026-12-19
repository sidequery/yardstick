# Differential measure tests

Use a local DuckDB 2.0.1 CLI, a matching native Yardstick build, and Python 3.10 or newer.
Run from the repository root. The runner uses only the Python standard library.

```sh
export YARDSTICK_DUCKDB_CLI="$(command -v duckdb)"
export YARDSTICK_EXTENSION="$PWD/build/release/extension/yardstick/yardstick.duckdb_extension"
uv run test/python/test_fuzz_measures.py
uv run test/python/fuzz_measures.py --seed 20261219 --cases 200
```

The runner defaults to seed 42 and 30 cases. Each case uses its own random stream
keyed by seed and zero-based index. The original ten-family generator remains
the default so existing replay commands keep their meaning. The SQL oracle runs
without Yardstick. Each measure query runs with the local unsigned extension.
Use a trusted build.

## Expanded campaign

Run 2,000 cases per seed for 10,000 total. Each block of 25 covers all families.
The expanded generator uses five to fifteen facts and adds distinct sums,
medians, conditional counts and discrete quantiles. A case includes the
fixture, ordinary SQL reference and every applicable rewrite. Counts refer to
comparisons of complete outputs, including any follow-up queries.

```sh
uv run test/python/fuzz_measures.py --expanded --jobs 14 --cases 2000 \
  --seed 314159 --seed 271828 --seed 161803 --seed 141421 --seed 173205
```

By default each script runs in its own in-memory CLI process. With more than
one worker, the runner batches ten cases and rolls back each script in its own
transaction. Oracle and candidate processes remain separate. A process has
a 15-second timeout. Failed batches split recursively down to individual
scripts. A difference triggers an isolated replay of the whole case.
The runner reports inconsistent replays as unstable and exits unsuccessfully.
To reproduce one expanded case in fresh processes, keep the generator flag.

```sh
uv run test/python/fuzz_measures.py --expanded --seed 314159 --case 17
```

## Replay and reduction

```sh
uv run test/python/fuzz_measures.py --seed 42 --case 3
uv run test/python/fuzz_measures.py --seed 42 --case 3 --variant direct --rows '[[null,1,23],[1,1,23],[0,null,0]]' --no-minimize
```

A run lists every failing index. The first failure per family, variant and
failure category prints both SQL scripts and results, plus commands to replay
the original and reduced inputs. The reducer removes one fact at a time until
no single deletion preserves the category, including a possible empty input.
It keeps the query shape fixed, renumbers row IDs in input order and rejects
invalid oracles. A reduced case can expose a different defect in the same
category, so compare it with the original. Save the printed SQL for replay
across generator changes. Each statement should be submitted separately.

Exit status 1 means a difference or Yardstick execution failure. Status 2
indicates invalid configuration, arguments or oracle SQL. Use `--no-minimize`
for a faster sweep when testing builds with many known failures.

## What the suite checks

The original fixtures contain zero to ten facts. Both generators use nullable
integer dimensions and values, including duplicate facts. The runner compares unordered rows with
multiplicity and keeps SQL NULL distinct from zero. It checks every variant
against the oracle and compares the rewrites to the direct measure query.
Variants rename a relation with a quoted alias, qualify its schema, use a CTE
or derived table, and replace explicit aggregation with shorthand where valid.
Window and filtered aggregate calls keep explicit `AGGREGATE`.

| Family | Ordinary SQL reference |
| --- | --- |
| groups | Filtered groups over direct or computed keys, including inferred grouping in the shorthand variant |
| context | Separate aggregations for visible rows, bare references, ALL, SET with CURRENT, VISIBLE SET and WHERE |
| join | A join counts matches and an EXISTS predicate counts each contributing fact once |
| retained | A semi join recovers facts behind the distinct keys selected by a sorted limit |
| window | Native aggregate windows over bounded frames ordered by unique row ID |
| insert | Read back inserted values, the bag of sequence tickets and the next ticket |
| choice | Materialize one volatile choice per group and check both counts and the next sequence value |
| rollup | Ordinary ROLLUP with grouping bits distinguishing subtotals from real NULLs |
| having | Filter aggregate aliases and select a deterministic top group set with a tie breaker |
| subset | Apply a filter and ordered limit before aggregation, including ALL |
| join_filter | Apply a foreign-side filter before collapsing repeated join matches by fact |
| outer | Compare ordinary and null-safe left joins with a count of the original matching facts |
| self_join | Deduplicate right-hand facts by ID within each computed left-hand key |
| siblings | Evaluate a declared sibling formula against direct aggregate arithmetic |
| group_frame | Match grouped frame slots to the dense ranks of original facts |
| peers | Exclude ties or entire peer groups in bounded GROUPS frames |
| dimensions | Compute marginal totals and SET membership including NULL choices |
| overlap | Reconstruct facts covered by retained ROLLUP rows, both globally and inside each bounded window frame |
| union | Combine overlapping filtered branches with UNION ALL before grouping |
| predicate | Keep each original row whose shifted compound measure passes a threshold |
| capture | Shadow a relation alias and its dimensions inside a correlated scalar subquery |
| expanded_rows | Count UNNEST occurrences and independently deduplicate fact IDs within output groups |
| filtered_window | Filter frame members and exclude the current row |
| top_groups | Select the first groups in key order before filtering score aliases in QUALIFY |
| offset | Reconstruct original contributors after grouped HAVING, ordering, LIMIT and OFFSET |

The suite targets native measure semantics, including forwarding through
filtered and limited relations. Earlier builds may reject those cases. It
does not check column names or types, output order beyond row selection,
floating-point tolerance, persistent catalogs, concurrent sessions or the
legacy parser. Sequence checks avoid assuming any particular group evaluation
order. The integration tests also exercise known-bad SQL for value, multiplicity
and side-effect detection and verify a reduced counterexample.
