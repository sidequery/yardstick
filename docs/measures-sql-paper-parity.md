# Measures in SQL paper parity

The reference is Julian Hyde and John Fremlin, [Measures in SQL, revision 2](https://arxiv.org/pdf/2406.00251v2). This matrix describes DuckDB’s native grammar frontend. The [issue ledger](measure-issues.md) distinguishes implementation defects, dialect extensions, and deliberate limits. See [compatibility notes](../LIMITATIONS.md) for DuckDB 1.5.

**Covered** means the linked tests exercise the stated behavior. **Partial** identifies a narrower implementation or example. **Open** means the property has no direct proof in the suite. The SQL fixtures adapt table names and values so failures are easy to distinguish.

| Paper reference | Behavior | Status | SQL regressions |
|---|---|---|---|
| §3.2, Listing 3 | An ungrouped measure view retains its source row count, including distinct counts and ordered statistics | Covered | [Cardinality](../test/sql/issue_scalar_measure_scan.test), [percentiles](../test/sql/percentile.test) |
| §§3.2–3.3 | DISTINCT, DISTINCT ON, grouping sets and ordinary global aggregates select visible rows. Empty groups survive. Combined totals count each contributing fact once. | Covered | [Visible rows and facts](../test/sql/repair_fact_grain.test), [selection and ordering](../test/sql/native_second_grain.test), [empty and expanded results](../test/sql/native_second_lineage.test) |
| §§3.2–3.3 | Grouped DISTINCT and expanded rows retain contributing facts. Ordering applies before selecting one occurrence per fact. | Covered | [Direct declarations and UNNEST](../test/sql/native_third_rows.test), [overlapping groups, empty results and ordering](../test/sql/native_third_lineage.test) |
| §§3.2–3.3 | An implicit global group retains its contributing facts. Row expansion in sort keys or macros can repeat visible rows without duplicating a fact. | Covered | [Global groups, hidden keys and aliases](../test/sql/native_fourth_grain.test) |
| §§3.2–3.3 | Independent scalar subqueries preserve the outer row count. Filtering, expansion and ordering select the same facts with FROM-first syntax or an implicit single row. | Covered | [Row selection and hidden sort keys](../test/sql/native_fifth_grain.test) |
| §§3.2–3.3, Listings 3–5 | Grouped AGGREGATE recomputes from the measure definition | Covered | [Measures](../test/sql/measures.test) |
| §3.4 | Bare measures in arithmetic, scalar functions, filters, HAVING and ordering, including SELECT aliases and nested captures | Covered | [Expressions](../test/sql/native_measure_expressions.test), [scope](../test/sql/native_query_scopes.test), [row predicates](../test/sql/native_repair_predicates.test) |
| §3.4 | Grouping inference with aliases, IN subqueries, outer aggregates and correlated keys | Covered | [Grouping](../test/sql/native_repair_grouping.test), [binding and ambiguity](../test/sql/native_repair_ownership.test), [correlation and captures](../test/sql/native_second_captures.test), [alias precedence](../test/sql/native_second_aliases.test) |
| §3.4 | Correlated calls use the grouping and filters of the SELECT that supplies the measure. Local names keep their bindings. | Covered | [Captures and lambda scope](../test/sql/native_third_scopes.test), [HAVING, ordering and row predicates](../test/sql/native_third_clauses.test) |
| §3.4 | Explicit AGGREGATE arguments keep their input bindings across alias collisions. Nested calls preserve local filter and assignment values. | Covered | [Clause precedence and correlation](../test/sql/native_fourth_scopes.test), [outer fields](../test/sql/native_fourth_columns.test) |
| §3.4 | Captured measures use the owning group. Local scalars, lambdas and nested predicates keep their own bindings. Row-independent expressions do not add dimensions. | Covered | [Captures, aliases and grouping](../test/sql/native_fifth_scopes.test), [field selection and expressions](../test/sql/native_fifth_columns.test) |
| §3.4 | Implicit evaluation in ordinary aggregates and window functions | Partial | [Unsupported nesting](../test/sql/native_repair_grouping.test). Use a direct AGGREGATE call for a measure window. |
| §3.4 | Grouping by a measure, reusing a volatile alias, or evaluating a lifted measure call that depends on lambda parameters | Partial | These forms are rejected. See [grouping keys and aggregate inputs](../test/sql/native_third_clauses.test) and [unsafe substitutions](../test/sql/native_third_scopes.test). |
| §3.5, Table 3 | Global, single- and multi-dimension ALL, SET, WHERE, and chained contexts | Covered | [Modifiers](../test/sql/measures.test), [composition](../test/sql/native_modifier_composition.test) |
| §3.5, Table 3 | CURRENT preserves the dimension type for grouped values and recognized singleton restrictions. Contradictory restrictions give NULL. | Covered | [CURRENT](../test/sql/native_current.test), [computed dimensions](../test/sql/measure_context_expressions.test), [predicate order, IN, BETWEEN, repeated OR and scalar constants](../test/sql/second_current.test) |
| §3.5, Table 3 | A later shift preserves an earlier CURRENT capture. SET and WHERE use the exposed expression for a computed dimension. | Covered | [Chained restrictions and types](../test/sql/native_third_current.test), [projected and structured dimensions](../test/sql/native_third_dimensions.test) |
| §3.5, Table 3 | CURRENT respects grouping levels, collations and numeric conversions. A finite restriction can include a key absent from the data. | Covered | [Typed scalar choices and contradictions](../test/sql/native_fourth_current.test), [window choices and field paths](../test/sql/native_fourth_windows.test) |
| §3.5, Table 3 | CURRENT requires one possible dimension value after conversion. A lossy comparison can narrow an exact restriction without proving uniqueness on its own. | Covered | [Conjunctions, alternatives, decimal and floating-point comparisons](../test/sql/native_fifth_current.test) |
| §3.5, Table 3 | Inferring a unique CURRENT value from arbitrary predicates | Partial | [Singleton proofs](../test/sql/second_current.test) cover a subset of predicates. A scalar subquery used for this proof must be repeatable and have no FROM input. |
| §3.5, Table 3 | SET with a quoted dimension or a scalar subquery independent of an empty outer input | Covered | [Quoted dimensions](../test/sql/repair_modifiers.test), [subquery scope](../test/sql/native_repair_modifiers.test) |
| §3.5, Listing 6 | Inline declaration, bare numerator and shifted denominator | Covered | [Inline queries](../test/sql/native_measure_relations.test) |
| §3.5, Listing 7 and §5.1 | SET reaches the prior year despite an outer filter | Covered | [Inline queries](../test/sql/native_measure_relations.test) |
| §3.5, Listing 8 | Rollup distinguishes bare, visible and aggregate totals | Covered | [Inline queries](../test/sql/native_measure_relations.test) |
| §3.5, Table 3 and §3.6, Listing 9 | Join membership and WHERE constrain VISIBLE. Duplicate matches do not multiply a measure. | Covered | [CTE and join](../test/sql/native_measure_relations.test), [join types](../test/sql/measure_join_visibility.test) |
| §3.5, Table 3 | ALL can clear an equivalent grouping key independently of VISIBLE. A window shift respects rows retained by the defining query. | Covered | [Merged and foreign keys](../test/sql/native_third_joins.test), [limits, HAVING and rollups](../test/sql/native_third_lineage.test) |
| §3.5 | Replacing a dimension inside a mixed visible predicate or reconstructing visibility when execution order affects membership | Partial | [Separable terms](../test/sql/review_modifier_regressions.test), [volatile views and macros](../test/sql/second_replay_volatility.test), [positional and ASOF joins](../test/sql/second_replay.test), [volatile projections](../test/sql/native_second_lineage.test) |
| §3.5 | Reconstructing a sample or an input that can change on repeated evaluation | Partial | Unsafe replay is rejected. See [table function arguments and samples](../test/sql/native_third_replay.test) and [declaration filters and ordering](../test/sql/native_third_rows.test). |
| §4.2, Listings 10–11 | Year-over-year ratio using a bare measure and CURRENT. Scalar COUNT and ALL on empty outer inputs. | Covered | [Ratios](../test/sql/native_measure_expressions.test), [empty inputs](../test/sql/issue_scalar_measure_scan.test) |
| §5.1, Listing 12 | Correlated, self-join, window and measure equivalents | Covered | [Four forms](../test/sql/measures.test) |
| §5.3 | Fan-out protection for wide tables, self-joins, merged keys, grouped dimensions and joins with table functions | Covered | [Joins](../test/sql/measure_join_visibility.test), [membership and CURRENT](../test/sql/repair_join_visibility.test), [grouping by join keys](../test/sql/second_joins.test), [multi-fact examples](../test/sql/measures.test) |
| §5.3 | Duplicate matches through NATURAL joins, transitive equalities, lateral projections and whole-join aliases | Covered | [Join grouping, filtering and identity](../test/sql/native_third_joins.test) |
| §5.3 | FILTER tests matching rows before deduplication. Equivalent grouping keys support shifts. Equality across types need not preserve a computed key. | Covered | [Filtered matches, merged keys and conversions](../test/sql/native_fourth_joins.test) |
| §5.3 | A fact-only filter tests the shifted fact. A filter on a joined input retains the matching condition. Computed lateral keys partition visible matches. | Covered | [Shifted filters, nested joins and lateral keys](../test/sql/native_fifth_joins.test) |
| §5.4 | Same-SELECT formulas including quoted names, multiple hops, context shifts and cycle rejection | Covered | [Sibling formulas](../test/sql/native_derived_measures.test), [catalog aggregates](../test/sql/native_repair_formulas.test), [dimension aliases and nested captures](../test/sql/native_second_formulas.test), [stored definitions](../test/sql/derived_measure_context.test) |
| §5.4 | Decorations on captured formulas and computed dimensions, including per-branch projections | Covered | [Sibling and UNION inputs](../test/sql/native_third_declarations.test), [nested captures and shifts](../test/sql/native_third_states.test) |
| §5.4 | Inline and saved projections apply the same inherited filters and ordering. Captured sibling formulas retain their decorations. | Covered | [Inheritance, lambda scope and compound calls](../test/sql/native_fourth_formulas.test), [stored sibling validation and failed replacement](../test/sql/native_definition_store.test) |
| §5.4 | Sibling formulas retain declaration inputs through nested scopes, duplicate output names and compatible UNION branches. Stored definitions resolve forward and inherited references before replacement. | Covered | [Declaration scope and branch inputs](../test/sql/native_fifth_formulas.test), [stored formula validation](../test/sql/native_fifth_validation.test) |
| §5.4 | Forwarding a measure through a filtered or grouped projection, renaming a dimension, composing shifts, and then ranking or limiting the result | Covered | [CTEs and views](../test/sql/native_repair_lineage.test), [inherited measures](../test/sql/native_repair_inheritance.test), [HAVING and ranked aliases](../test/sql/native_second_aliases.test), [order and CTE scope](../test/sql/native_second_lineage.test) |
| §5.4 | General composition of measure-bearing relations | Partial | [Single-source inputs](../test/sql/native_measure_relations.test), [compatible UNION arms](../test/sql/native_repair_unions.test), [formula equivalence](../test/sql/native_second_unions.test). Mixing local and inherited aggregates over overlapping groups or expanded rows is unsupported. |
| §5.5 | A restricted reader can evaluate permitted measures with no access to the underlying table | Open | The embedded harness lacks independently permissioned SQL principals. Catalog isolation tests establish transaction behavior only. |

## Interpretation

The implementation distinguishes the grouping context of a bare measure from the visibility applied by AGGREGATE. A join filters VISIBLE by membership. A grouping key from an unrelated table does not automatically become a dimension of the measure. The Listing 9 fixture includes an unmatched adult and repeated orders to distinguish these cases.

The [follow-up review](measure-issues.md#follow-up-review) also tracks implementation and dialect behavior outside the paper. This includes [SET with IN](../test/sql/repair_modifiers.test), [compound AGGREGATE arguments](../test/sql/native_measure_expressions.test), [projection stars and COLUMNS](../test/sql/native_repair_stars.test), [temporary-view lifetimes](../test/sql/native_repair_grouping.test) and [catalog rebinding](../test/sql/native_repair_catalog.test). These tests do not establish additional paper coverage.

The [second review](measure-issues.md#second-review) extends those checks to
[catalog and schema identity](../test/sql/native_second_catalog.test),
[parameters and output names](../test/sql/native_second_stars.test),
[TEMP consumers](../test/sql/native_second_temporary.test),
[computed SET IN choices](../test/sql/native_second_current.test) and
[row filters and shifted state export](../test/sql/native_second_evaluation.test).

The [third review](measure-issues.md#third-review) was tested on DuckDB 2.0.1.
Its dialect and integration checks cover [statement routing and parameters](../test/sql/native_third_routing.test),
[replacement and macro lookup](../test/sql/native_third_catalog.test),
[TEMP batch validation](../test/sql/native_third_temporary.test),
[stars, structs and COLUMNS](../test/sql/native_third_columns.test),
[window SET IN choices](../test/sql/native_third_choices.test) and
[combining exported states](../test/sql/native_third_states.test).

The [fourth review](measure-issues.md#fourth-review) on DuckDB 2.0.1 also
tests [catalog identity and replacement](../test/sql/native_fourth_catalog.test),
[prepared statements and writes](../test/sql/native_fourth_routing.test),
[literal SQL inputs and macro replay](../test/sql/native_fourth_replay.test),
[TEMP consumers](../test/sql/native_fourth_temporary.test),
[conditional state operands](../test/sql/native_fourth_states.test) and
[volatile choices per group](../test/sql/native_fourth_volatile.test).
General composition remains partial. Compatible UNION branches can declare
measures in a view. A branch that also depends on a bare inherited measure
is [rejected](../test/sql/native_fourth_formulas.test). Inline UNION results
do not expose those declarations for an outer AGGREGATE.

The [fifth review](measure-issues.md#fifth-review) on DuckDB 2.0.1 corrects
the mixed-type IN example in F47. The same FLOAT can match two distinct
integers, so the subsequent CURRENT has no unique value. The review also
tests dialect features outside the paper, including [catalog ownership](../test/sql/native_fifth_catalog.test),
[writes, COPY and summaries](../test/sql/native_fifth_routing.test),
[literal queries and macros](../test/sql/native_fifth_replay.test),
[batch-local views](../test/sql/native_fifth_temporary.test) and
[formula compatibility in exported states](../test/sql/native_fifth_states.test).
