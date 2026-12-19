# Yardstick: Known Limitations

Implementation of [Measures in SQL](https://arxiv.org/abs/2406.00251) by Julian Hyde and John Fremlin.

## Working Features

- `AS MEASURE` in CREATE VIEW and in native SELECT, CTE and derived-table projections
- `AGGREGATE(measure)` function to evaluate measures
- `AT (ALL)` - grand total (removes all dimensions)
- `AT (ALL dim)` - removes specific dimension from context
- Chained AT modifiers: `AT (ALL dim1) AT (ALL dim2)` correctly correlates on remaining dimensions
- `AT (SET dim = expr)` - fixes dimension to specific value (e.g., YoY comparisons)
- Ad hoc dimensions: `AT (ALL MONTH(date))` and `AT (SET MONTH(date) = 6)` for computed dimensions
- `AT (WHERE condition)` - filters before aggregation
- `AT (VISIBLE)` - applies WHERE and join membership once per original source row
- Multiple measures in same view
- Arithmetic with AGGREGATE results (ratios, percentages, differences)
- DuckDB aggregate functions (SUM, COUNT, AVG, MIN, MAX, STDDEV, MEDIAN, PERCENTILE, MODE, etc.)
- Non-decomposable aggregates (COUNT(DISTINCT), MEDIAN, PERCENTILE_*, QUANTILE_*, MODE) recompute from base rows and support AT modifiers
  - Recompute is correct but can be more expensive than decomposable measures
- Derived measures such as `revenue - cost AS MEASURE profit` use each sibling's defining formula
- Multi-fact JOINs: measures from different views can be queried together in a single JOIN
- Direct `PIVOT ... USING AGGREGATE(measure)` with implicit or explicit grouping on the native frontend

## Known Limitations

### 1. Ambiguous AT Contexts for Window Measures

```sql
-- Supported: window measures in view definitions
CREATE VIEW v AS
SELECT year,
  SUM(revenue) OVER (ORDER BY year) AS MEASURE running_total
FROM t;

-- Supported: direct query and AGGREGATE() without AT
SELECT year, AGGREGATE(running_total)
FROM v
GROUP BY year;

-- Supported: AT modifiers when the evaluated window result is single-valued
SELECT AGGREGATE(running_total) AT (WHERE year = 2024) FROM v;

-- Error: AT context produced multiple distinct window values
SELECT year, AGGREGATE(running_total) AT (ALL) FROM v GROUP BY year;
```

### 2. SET with Mixed VISIBLE Predicates

`AT (VISIBLE SET year = year - 1)` preserves independent visible predicates,
such as `year = 2024 AND region = 'North'`, while replacing the year restriction.
Separable boolean expressions are normalized first, including negated
disjunctions and factored predicates. If a predicate still combines the shifted
dimension with another dimension, such as `year = 2024 OR region = 'North'`,
Yardstick rejects the rewrite because it cannot remove just the year
restriction. Use `AT (WHERE ...)` to state the intended filter explicitly.
Normalization that could duplicate or merge volatile function calls is rejected
as well; independent predicates retain their original calls.

Scalar measures can reconstruct a projected input or a join to determine
which facts are visible. Yardstick rejects volatile projections that require
recomputation, even through a MATERIALIZED CTE. When a binding context is
available, the join check inspects views and expanded macros. Parser-only
checks recognize known volatile built-ins by name. Store the input in a
table first if it must be evaluated exactly once.

Equal keys cannot identify the individual occurrence chosen by a POSITIONAL
join or the right side of an ASOF join. Yardstick rejects visible measures
that would replay those inputs. The left side of an ASOF join is supported.
An unrestricted `AT (ALL)` does not need to reconstruct join membership.

Sampling changes which physical rows contribute. A scalar measure that
would replay a sample is rejected even with `REPEATABLE`. This also applies
to sampled inputs and volatile filters or ordering in the declaring view.
Yardstick checks table function arguments before probing joined inputs,
because DuckDB can evaluate those arguments during binding. This check
conservatively rejects subquery arguments and functions with a volatile
overload. Materialize the chosen rows in a table to reuse them across
evaluations.

Use literal SQL with `query` and literal table names with `query_table`
when Yardstick needs to inspect the source. Parameters and computed names
can hide both measure definitions and table function side effects. When a
measure view is live or a definition store is configured, this check can
reject a computed source even if it ultimately names an ordinary table.
Expanded query sources do not support `WITH ORDINALITY`.

Use a single macro signature when the body reads measures. Yardstick
substitutes arguments before it resolves those inputs, including literal
table names passed to `query_table`. Put AT in a view or a parameterless
macro. A parameterized macro cannot retain an AT modifier in its body.

### 3. Relation boundaries and compatibility

The native frontend supports inline declarations and grouped measures through
single-source projections, including CTEs, derived tables and ordinary views.
Filters and limits inside those relations restrict the rows available to the
consumer, including its ALL totals. DISTINCT and grouping retain the identities
of contributing rows. The implementation can materialize those identities in
memory. This can be expensive for large intermediate relations. A local
aggregate over a grouped input counts exposed groups. An inherited measure
counts contributing facts. A declaration mixing both over overlapping
grouping sets or rows expanded by UNNEST is rejected. Evaluate them in
separate projections. Window shifts over a limited or grouped input may
also materialize the defining projection to preserve its row selection.

Parameterized statements that require measure expansion bind with the
supplied values at `EXECUTE`. Some binding errors therefore surface at
`EXECUTE`. Replacing an ordinary input view with a measure view can
change how a prepared statement evaluates its columns. For time travel
in an UPDATE, DELETE or MERGE source, use an explicit SELECT. Direct write
sources evaluate the referenced measures at the grain of the requested
dimensions. A dimension-only write retains duplicate source rows.

Give same-named relations from different schemas distinct aliases when
evaluating their measures. For example, use `FROM main.sales a JOIN
archive.sales b USING (year)` and refer to `a.revenue` and `b.revenue`.
An ordinary aggregate in a declaration over a join can use qualified
inputs exposed by the join's `SELECT *`. Project any omitted inputs under
distinct names before declaring the measure.

An alias on a parenthesized join can carry measures from one contributing
relation. A scalar `AGGREGATE` filter can refer to the other side of a
visible join. It filters matching rows before Yardstick counts each
contributing fact once. A separate derived SELECT over an arbitrary join
still falls outside single-source forwarding.
Evaluate a bare measure in a separate SELECT before using its value in
`JOIN ON`, `USING` or a `NATURAL` join key. Explicit AGGREGATE calls
remain available in `ON`.

Scalar expressions such as `COLUMNS('^revenue$') + 1` expand each selected
column. Use explicit measure names when applying AT inside such an
expression. A top-level `COLUMNS(* REPLACE (revenue AT (ALL) AS revenue))`
can apply the shift directly.

Selecting a relation as a struct evaluates all exposed fields, including
its measures. A static field reference such as `v['revenue']` requests just
that field. Inside a measure declaration, a `COLUMNS` expression supplying
an aggregate input must expand to a single expression.

Use CREATE VIEW to carry measure declarations through UNION. An inline
UNION can return scalar values but does not expose a measure to an outer
AGGREGATE. A measure UNION view needs simple branches with compatible
projections and matching formulas. Branches cannot also read a bare
inherited measure. Identifier case and formatting may differ. Algebraic
equivalence and renamed lambda parameters are outside this comparison.
Each branch binds its own inputs. Use unqualified dimension names in
UNION measure modifiers. Both WHERE and SET can refer to input columns
omitted from the output. The output aligns by
position, including columns introduced by a star. Use UNION ALL to retain
duplicate rows. For different formulas, branch-specific grouping, windows
or subqueries in a formula, combine the inputs before declaring the measure.
Arbitrary combinations of nested joins and set operations are outside the
tested propagation cases.

At query time, a decorated AGGREGATE call requires a single measure reference.
Apply FILTER or OVER to individual calls before combining the results.
Nested AGGREGATE calls and bare measures inside ordinary aggregates or window
functions such as SUM and LAG are unsupported. Evaluate the measure in a
separate SELECT first. Inside an AS MEASURE declaration, FILTER, DISTINCT
and argument ordering can decorate sibling formulas. Decorated inherited
formulas, AGGREGATE OVER and AGGREGATE EXPORT_STATE are rejected there.

Measure expressions cannot be grouping keys. To group by a computed
result, evaluate it in a separate query first. A reference to a measure
alias that would inline a volatile expression is rejected to avoid
repeating side effects. Calls lifted out of a lambda cannot depend on
its parameters. The lambda can still combine a parameter with an
independent measure call. In a correlated subquery, use separate
`AGGREGATE` calls for local and outer measures. An alias expansion that
would lose both the original column and its qualifier to shadowing is
rejected.

An AGGREGATE filter can refer to an earlier scalar SELECT alias. An alias
that contains an aggregate, subquery or volatile expression is rejected
there because substitution would change its evaluation context.

DuckDB 1.5.5 uses a compatibility parser. Use CREATE VIEW and explicit
AGGREGATE calls for portable queries. The legacy CLI supports direct implicit
projections, including simple arithmetic and a plain star on one measure view.
Use the native frontend for inline declarations, compound AT operands,
implicit references across clauses, and projected measure lineage. Legacy
queries outside these projection cases can expose NULL placeholders. On
empty inputs the legacy parser recognizes independent literal SELECTs in SET.
Use the native frontend for subqueries with their own FROM scope.

### 4. Temporary declarations

A simple temporary measure view is local to its statement batch. Consume it in
a statement such as CREATE TABLE AS SELECT in that batch. A direct result
SELECT is rejected. On the native frontend, a temporary view with an explicit
column list lives for the session. A projection star can consume a temporary
measure if it selects that column. Batch validation follows renames and
correlated references through CTEs, aliased joins and literal query sources.
Views and macros cannot retain a reference to a batch-local measure view.
Use CREATE TABLE AS to keep the evaluated results beyond the batch.
Validation checks repeatable COLUMNS selectors against
the available names. A lambda parameter alone does not count as a use.
When the declaration includes a star of unknown width, validation uses
the column positions bound by CREATE before the consumer runs. Use a
literal pattern for a filtered star such as `* LIKE 'rev%'`.
Use a CTE for a single result query.

### 5. Security model

The embedded test environment does not exercise separate SQL privileges for
a view owner and a reader. The paper's §5.5 guarantee remains unverified.
See the [issue ledger](docs/measure-issues.md) for the full audit.
