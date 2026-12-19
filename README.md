# Yardstick

A DuckDB extension implementing [Measures in SQL](https://arxiv.org/abs/2406.00251) by Julian Hyde and John Fremlin.

## What is this?

Yardstick adds **measure-aware SQL** to DuckDB. Measures are aggregations that know how to re-aggregate themselves when the query context changes. This enables:

- **Percent of total** calculations without CTEs or window functions
- **Year-over-year comparisons** with simple syntax
- **Drill-down analytics** that automatically adjust aggregation context

## How can I use this with any database?

[Sidemantic](https://github.com/sidequery/sidemantic) is a fully featured semantic layer from [Sidequery](https://sidequery.dev) that supports the yardstick syntax across many different databases. Even mix and match yardstick syntax with your existing semantic model definitions.

## Quick Start & Demo

```sql
-- Load the extension
INSTALL yardstick FROM community;
LOAD yardstick;

-- Create the sales table
CREATE TABLE sales (
    id INTEGER PRIMARY KEY,
    year INTEGER,
    region VARCHAR(50),
    amount DECIMAL(10, 2)
);

-- Insert sample data
INSERT INTO sales (id, year, region, amount) VALUES
    (1, 2023, 'North', 15000.00),
    (2, 2023, 'North', 22000.00),
    (3, 2023, 'South', 18000.00),
    (4, 2023, 'South', 12000.00),
    (5, 2023, 'East', 25000.00),
    (6, 2023, 'West', 19000.00),
    (7, 2024, 'North', 28000.00),
    (8, 2024, 'North', 31000.00),
    (9, 2024, 'South', 21000.00),
    (10, 2024, 'South', 16000.00),
    (11, 2024, 'East', 33000.00),
    (12, 2024, 'East', 29000.00),
    (13, 2024, 'West', 24000.00),
    (14, 2024, 'West', 27000.00);

-- Create a view with measures
CREATE VIEW sales_v AS
SELECT
    year,
    region,
    SUM(amount) AS MEASURE revenue,
    COUNT(*) AS MEASURE order_count
FROM sales;

-- Query with AGGREGATE() and AT modifiers
SELECT
    year,
    region,
    AGGREGATE(revenue) AS revenue,
    AGGREGATE(revenue) AT (ALL region) AS year_total,
    AGGREGATE(revenue) / AGGREGATE(revenue) AT (ALL region) AS pct_of_year
FROM sales_v;

-- Variance from the global average
SELECT
    region,
    AGGREGATE(revenue) AS revenue,
    AGGREGATE(revenue) AT (ALL) / 4.0 AS expected_if_equal,  -- 4 regions
    AGGREGATE(revenue) - (AGGREGATE(revenue) AT (ALL) / 4.0) AS variance
FROM sales_v;

-- Nested percentages (% of year, and that year's % of total)
SELECT
    year,
    region,
    AGGREGATE(revenue) AS revenue,
    100.0 * AGGREGATE(revenue) / AGGREGATE(revenue) AT (ALL region) AS pct_of_year,
    100.0 * AGGREGATE(revenue) AT (ALL region) / AGGREGATE(revenue) AT (ALL) AS year_pct_of_total
FROM sales_v;

-- Compare 2024 performance to 2023 baseline for each region
SELECT
    region,
    AGGREGATE(revenue) AT (SET year = 2024) AS rev_2024,
    AGGREGATE(revenue) AT (SET year = 2023) AS rev_2023,
    AGGREGATE(revenue) AT (SET year = 2024) - AGGREGATE(revenue) AT (SET year = 2023) AS growth
FROM sales_v;

-- Filter to specific segments
SELECT
    year,
    AGGREGATE(revenue) AS total_revenue,
    AGGREGATE(revenue) AT (SET region = 'North') AS north_revenue,
    AGGREGATE(revenue) AT (SET region IN ('North', 'South')) AS north_south_combined
FROM sales_v;
```

## Notebooks

Notebooks embed their dependencies via juv metadata.

```bash
uv tool install juv
# or run without install
uvx juv run docs/yardstick_adtech_kitchen_sink.ipynb
uvx juv run docs/yardstick_looker_demo.ipynb
```

These notebooks load the local extension if it exists at:
`build/release/extension/yardstick/yardstick.duckdb_extension`
and fall back to `INSTALL yardstick FROM community`.

## Syntax

### Defining Measures

```sql
CREATE VIEW view_name AS
SELECT
    dimension1,
    dimension2,
    AGG(expr) AS MEASURE measure_name
FROM table;
```

Without an explicit grouping clause, adding a measure preserves the source rows. This includes distinct counts, medians, percentiles, quantiles and modes. Recomputing these from their contributing rows can cost more than evaluating a sum.

On the native frontend, a SELECT can declare measures for a CTE or derived table. A formula may use other measures from the same projection, including quoted names and context shifts. Cycles are rejected.

```sql
WITH yearly AS (
    SELECT year,
           SUM(amount) AS MEASURE revenue,
           COUNT(*) AS MEASURE orders,
           ROUND(revenue / orders, 2) AS MEASURE average_order,
           revenue AT (SET year = CURRENT year - 1) AS MEASURE prior_revenue
    FROM sales
)
SELECT year, revenue, average_order, prior_revenue, revenue / revenue AT (ALL) AS share
FROM yearly
GROUP BY year ORDER BY year;
```

### Querying Measures

```sql
SELECT
    dimensions,
    AGGREGATE(measure_name) [AT modifier]
FROM view_name;
```

A bare measure uses the grouping context. `AGGREGATE(m)` also applies the query's visible filters. Use `m AT (VISIBLE)` to request that behavior explicitly. Native SQL also accepts expressions such as `(revenue - cost) AT (ALL)` and `AGGREGATE(revenue - cost)`. A terminal projection star evaluates exposed measures. A projection passed to an enclosing query can carry the measures forward for later evaluation.

When a scalar query has no matching rows, a count measure returns zero. A sum over an empty input returns NULL. `AT (ALL)` still computes over the defining rows.

### Choosing Where Definitions Are Stored

Set a fully qualified table name to keep semantic view definitions in any writable
DuckDB attachment:

```sql
-- Attach your database or lake using its normal DuckDB extension first.
SET yardstick_definition_table = 'lake.semantic.yardstick_views';

CREATE VIEW sales_v AS
SELECT region, SUM(amount) AS MEASURE revenue
FROM lake.sales.orders;

SELECT region, AGGREGATE(revenue) FROM sales_v;
```

The setting selects the **attachment, schema, and table**. The schema must already
exist; Yardstick creates the definitions table on the first permanent measure-view
declaration. It uses four `VARCHAR` columns: `view_catalog`, `view_schema`,
`view_name`, and `definition_sql`.
One reserved row has empty catalog, schema, and view names and holds the
transaction concurrency guard. To list only view definitions, filter with
`WHERE view_name <> ''`.

The selected table is the sole source of truth. `CREATE VIEW ... AS MEASURE`
inserts a definition, `CREATE OR REPLACE VIEW` updates it, and `DROP VIEW` removes
it. Replacing a managed view with an ordinary view definition keeps that definition
in the selected table. These writes use ordinary attachment table operations in
the caller's transaction, so `ROLLBACK` also rolls back definition changes. Source
data is never copied or materialized.

On the native frontend, Yardstick binds the expanded formulas before writing
a definition. If a replacement fails validation, the previous definition
remains available. An ordinary view that selects only dimensions from a
managed view stays in DuckDB’s catalog and retains its original source.

Definition writes update and verify that guard in the same transaction before
changing a view. Competing writers can receive a transaction conflict and should
retry in a fresh transaction. The attachment must provide atomic transactions,
read its own writes, and prevent two transactions that update the same guard
version from both committing. No UNIQUE constraint is required. Direct external
edits to the table bypass this protection.

An existing definitions table without a guard remains readable. Before writing,
initialize its guard once with exclusive writer access:

```sql
INSERT INTO lake.semantic.yardstick_views
    (view_catalog, view_schema, view_name, definition_sql)
VALUES ('', '', '', 'yardstick_guard_v1:' || uuid()::VARCHAR);
```

In a later session, attach the same databases and set the same
`yardstick_definition_table`; queries resolve the stored definitions automatically.
The setting is session-local. Reattach source catalogs under the same names:
Yardstick qualifies table and macro references when saving definitions so later
`USE` or `search_path` changes do not redirect them. Names inside a macro body
still follow DuckDB's own lookup rules. Qualify tables inside the macro too
if its callers use different schemas.

Configured definitions are resolved during binding, without creating duplicate
native view entries. Inspect the selected table to list them; they do not appear
in `duckdb_views()`. Ordinary unmanaged DuckDB views keep their usual behavior.

This also applies to managed views that forward measures. Native
`ALTER VIEW ... RENAME TO` requires a DuckDB catalog entry. To rename a
managed view, create the new definition and drop the old one in the same
transaction. Drop managed definitions explicitly before removing their
schema or detaching their catalog. Those operations do not remove the
rows in the definitions table.

DuckDB searches its native catalog before Yardstick looks up a stored
definition. This applies to both reads and drops. For example, with
`search_path = 'main,aux'`, a native `aux.sales_v` wins over a stored
`main.sales_v` for an unqualified `sales_v`. Use `main.sales_v` explicitly
to select or drop the stored view. On the native frontend, views that call
`AGGREGATE` resolve their inputs again after a replacement, including when
read through a prepared statement.

For a completely session-local store, use the temporary catalog:

```sql
SET yardstick_definition_table = 'temp.main.yardstick_views';
```

Queries that use stored definitions read the table during binding, using the
caller's attachment transaction and DuckDB's existing file/catalog caches.
Yardstick does not maintain a separate durable copy or a TTL cache. Simple queries
that directly read native tables skip the definitions scan. Prepared semantic
queries rebind so replacements and drops are visible on subsequent executions.

`RESET yardstick_definition_table` returns to the in-memory catalog. Each native
view version carries its own measure definitions for the lifetime of that
database instance. Native views resolve their source tables when created, so
changing `search_path` or switching databases leaves existing totals intact.
Use a definitions table to keep measures across restarts.

The `yardstick(sql)` table function accepts one SELECT and reads the caller's
transaction, including temporary objects and uncommitted rows. Run DDL and
writes directly on the connection.

On DuckDB 1.5+, queries containing `AGGREGATE()` are automatically intercepted by the extension's parser override, so no special prefix is needed. On older versions, the `SEMANTIC` prefix is still supported as a fallback.

The native frontend also supports measures directly in `PIVOT`:

```sql
PIVOT sales_v ON region USING AGGREGATE(revenue) GROUP BY year;
```

When `GROUP BY` is omitted, exposed dimensions other than the pivot inputs form
the groups; unused measure columns are excluded. Each measure is recomputed at
the final cell grain, preserving averages, distinct counts, and `AT` contexts.

### AT Modifiers

| Modifier | Description | Example |
|----------|-------------|---------|
| `AT (ALL)` | Grand total across all dimensions | `AGGREGATE(revenue) AT (ALL)` |
| `AT (ALL dim)` | Total excluding specific dimension | `AGGREGATE(revenue) AT (ALL region)` |
| `AT (ALL expr)` | Total excluding ad hoc dimension | `AGGREGATE(revenue) AT (ALL MONTH(date))` |
| `AT (SET dim = val)` | Fix dimension to specific value | `AGGREGATE(revenue) AT (SET year = 2022)` |
| `AT (SET dim = expr)` | Fix dimension to expression | `AGGREGATE(revenue) AT (SET year = year - 1)` |
| `AT (SET dim IN (...))` | Replace a dimension's restriction with membership in a list | `AGGREGATE(revenue) AT (SET region IN ('North', 'South'))` |
| `AT (SET expr = val)` | Fix ad hoc dimension to value | `AGGREGATE(revenue) AT (SET MONTH(date) = 6)` |
| `AT (WHERE cond)` | Pre-aggregation filter | `AGGREGATE(revenue) AT (WHERE region = 'US')` |
| `AT (VISIBLE)` | Apply WHERE and join membership | `AGGREGATE(revenue) AT (VISIBLE)` |

Modifiers within one `AT (...)` transform the context in written order.
Separate `AT` clauses compose from the outside inward: `m AT (A B)` is
equivalent to `m AT (B) AT (A)`. `WHERE` replaces the context, while `VISIBLE`
adds the query's filters. An inner join removes unmatched rows from a visible
measure. Repeated matches still count each original source row once.

Computed dimensions work in ALL, SET and CURRENT. For example,
`AT (SET month(event_day) = CURRENT month(event_day) - 1)` shifts a month
number. Use `CURRENT(y + 1)` for an arithmetic expression. CURRENT preserves
the dimension's type and yields NULL if Yardstick cannot establish a single
value. It recognizes equality, singleton IN, equal BETWEEN bounds and
repeated equal alternatives. Contradictory restrictions yield NULL in
either order. A SET IN list with one distinct non-null value supplies
that value to a later CURRENT, even if different expressions produced it.
Choice comparisons use the dimension's collation and DuckDB's numeric
conversions. For example, if two integers compare equal to one FLOAT,
that comparison alone cannot supply a unique current integer. A rollup
subtotal has no current value for a dimension it omits.

A volatile SET choice belongs to the original group, even when SET
replaces the last grouping key. Repeated uses of the same measure in
one shifted expression share that choice. Yardstick rejects a shift
that would distribute a volatile choice across independent evaluations.

To retain unrelated query filters while shifting a dimension with `SET`, include
`VISIBLE` explicitly:

```sql
SELECT year,
       AGGREGATE(revenue) AT (VISIBLE SET year = year - 1) AS prior_revenue
FROM sales_v
WHERE year = 2024 AND region = 'North';
-- 2024, 37000.00
```

`SET` replaces the visible year restriction while retaining the North filter.
Without `VISIBLE`, an `AT (SET ...)` expression uses the grouping context rather
than carrying over filters on ungrouped dimensions. Yardstick warns when that
drops a filter, as it does for `AT (ALL ...)`.

## Building

On DuckDB builds with grammar-extension support, Yardstick recognizes `AS MEASURE`, `AT (...)`, and `CURRENT dimension` / `CURRENT(dimension)` through native PEG grammar rules. `LOAD yardstick` enables this adapter without setting `active_grammar_extensions`. Native references retain their expression spans and local relation scope, including quoted identifiers and CTE shadowing. `CURRENT` belongs to an AT SET or WHERE expression. Ordinary SQL aliases and nested queries keep their own scope. See [DuckDB 1.5.5 compatibility](LIMITATIONS.md#3-relation-boundaries-and-compatibility) for the narrower legacy syntax.

Native query traversal lowers CTE bodies, subqueries, and set-operation operands independently. Aggregate calls are discovered from expression nodes, including parenthesized `AT` operands and queries inside INSERT, UPDATE, DELETE, CREATE VIEW, CREATE TABLE AS, EXPLAIN, and COPY statements. Visible filters retain outer query correlations. Subquery projections group their outer column dependencies, while implicit measure projections preserve their column names. DuckDB 1.5.5 retains the compatibility parser; native forms whose source spans cannot be represented also use that path.

The native frontend supports `DISTINCT`, `FILTER`, argument `ORDER BY`, `OVER`, and `EXPORT_STATE` on `AGGREGATE()` calls naming a single measure. For a compound expression, decorate each call separately, as in `AGGREGATE(revenue) FILTER (WHERE region = 'US') - AGGREGATE(cost) FILTER (WHERE region = 'US')`. These call decorations require the native frontend. DuckDB's multiargument `aggregate(list, function_name)` remains ordinary DuckDB syntax.

```sql
SELECT AGGREGATE(DISTINCT revenue),
       AGGREGATE(revenue) FILTER (WHERE region = 'US')
FROM sales;

SELECT year, AGGREGATE(revenue) OVER (
    ORDER BY year ROWS BETWEEN 1 PRECEDING AND CURRENT ROW
) AS rolling_revenue
FROM sales_by_year;
```

Call decorations operate on the aggregate functions in the measure definition. For a derived measure such as `SUM(amount) / COUNT(amount)`, `DISTINCT` applies separately to both aggregate inputs, and `FILTER` restricts the base rows for both sides. Scalar arithmetic, casts, and wrappers remain intact. A call filter is combined with an existing definition filter using `AND`. Argument ordering, as in `AGGREGATE(labels ORDER BY priority DESC NULLS LAST)`, takes precedence over definition ordering; the definition's ordering remains as tie breakers. Filter and ordering expressions can reference exposed dimension aliases, including computed dimensions.

Window partitions and `ROWS`, `RANGE`, or `GROUPS` frames select visible rows, then recompute the measure from their original base rows. This preserves averages and derived ratios when visible rows represent groups of unequal size. A window call's `FILTER` selects frame input rows, so it can reference joined relations; filters in the measure definition still apply to aggregate leaves. Frames retain DuckDB's peer, exclusion, and empty-frame behavior; repeated references introduced by joins do not duplicate the same base row. Window calls also support `AT` context modifiers, which transform the context selected by the filtered frame.

Window argument ordering can mix source and joined input fields. When a join repeats a base row, its first occurrence under the caller's ordering supplies the joined keys; definition ordering still breaks ties. If `AT` expands the context to a base row absent from the frame, its joined keys are `NULL`, while its source keys are recomputed.

`AGGREGATE(measure) EXPORT_STATE` exports sufficient aggregate state for later finalization. A single aggregate produces DuckDB's native state; a derived measure produces a composite state carrying its aggregate leaves and scalar formula. `yardstick_finalize(state)` accepts either form. `yardstick_combine(left, right)` combines two states with matching formulas and aggregate types, then `yardstick_finalize` evaluates the result. DuckDB's own aggregate-specific export restrictions still apply.

New composite states use the `yardstick_state_v2` layout. CASE, UNION and
INSERT reject incompatible formulas even when the aggregates have identical
types. Finalize each state first to mix the resulting values. Existing
`yardstick_state_v1` columns remain readable and can be combined with
matching v1 states. Re-export from the original inputs to use the new
layout and its compatibility checks.

```sql
SELECT yardstick_finalize(state)
FROM (SELECT AGGREGATE(revenue) EXPORT_STATE AS state FROM sales);
```

For a formula that combines current and prior periods, each aggregate state
retains its own context. Finalization evaluates the formula after combining
the matching states. Direct `yardstick_finalize(AGGREGATE(revenue) EXPORT_STATE)`
also works. You can select a state with `CASE`, `IF` or `COALESCE`
before passing it to `yardstick_finalize` or `yardstick_combine`.

DuckDB 2.0.1 rejects `EXPORT_STATE` on aggregates with `DISTINCT`, including `AGGREGATE(DISTINCT measure) EXPORT_STATE`. DuckDB 2.0.0 allowed these exports, and combining the states counted values shared by multiple shards once per shard. Recompute from the combined base rows when global distinctness is required.

The native frontend also supports full and partial `CREATE VIEW` column lists for measure views. Header names apply to both dimensions and measures, while derived measures retain their declaration dependencies. Star projections are expanded against the originating session before header positions are mapped. Temporary definitions stay session-local; a single statement cannot combine temporary and permanent measure views with the same name.

If other grammar extensions are active, include `yardstick` alongside them in `active_grammar_extensions` to use that combined grammar. Rewritten parses and the internal execution connection preserve it. Otherwise Yardstick keeps its legacy frontend for that connection.

This is a staged frontend migration: forms the native grammar cannot parse retain the legacy path. Brace shorthand remains a separate Rust helper, not a fully supported SQL frontend.

For the combined-grammar regression suite, configure with `-DYARDSTICK_BUILD_GRAMMAR_TEST_EXTENSION=ON`, build `yardstick_test_grammar_loadable_extension`, and run the SQL tests with `YARDSTICK_NATIVE_PEG=1` and `YARDSTICK_GRAMMAR_TEST_EXTENSION` set to the fixture extension's absolute path. The fixture is excluded from normal builds.

Supported build targets are DuckDB **v2.0.1**, **v2.0.0**, and legacy **v1.5.5**. The submodule and release build use v2.0.1 at `8d78114e90a53823803660bf821f6073ac87da8c`. CI builds and tests all three targets. DuckDB `main` runs separately as a scheduled, advisory canary.

Prerequisites:
- CMake 3.12+
- C++17 compiler
- Cargo

```bash
git submodule update --init --recursive
make release  # builds Rust library and DuckDB extension
make test     # builds release and runs tests
```

Use `make release` explicitly: plain `make` only builds the Rust library. To build another supported target, check out that ref in the `duckdb` submodule and use a fresh build directory.

The extension will be at `build/release/extension/yardstick/yardstick.duckdb_extension`

The [TLA+ models](formal/README.md) check catalog transactions, temporary view
cleanup, prepared statement resolution, and modifier composition with TLC.

## Limitations

See [known limits](LIMITATIONS.md), the [issue ledger](docs/measure-issues.md)
and the [paper parity matrix](docs/measures-sql-paper-parity.md).

Key limitations:
- Window-defined measures with `AT (...)` must evaluate to a single value per context, or they error

## Testimonials

"I used this to integrate into a copilotkit chat interface serving graphs, works really well for the llm." - [JFox, DuckDB Discord](https://discord.com/channels/909674491309850675/1009741727600484382/1452672154620530749)

## References

- Julian Hyde and John Fremlin, "Measures in SQL" (2024). [arXiv:2406.00251](https://arxiv.org/abs/2406.00251)
- [DuckDB Extension Template](https://github.com/duckdb/extension-template)

## License

MIT
