# Measure implementation issues

This ledger tracks the December audit against [Measures in SQL, revision 2](https://arxiv.org/pdf/2406.00251v2). The baseline is `553142e`. The [paper matrix](measures-sql-paper-parity.md) tracks the language examples separately. A passing example establishes only the behavior it exercises.

| ID | Behavior at baseline | Disposition | Evidence |
|---|---|---|---|
| M01 | A measure could only be declared in the outer projection of a view | [Fixed on native frontend](../test/sql/native_measure_relations.test) | Listings 6–9 |
| M02 | Plain temporary measure declarations require a same-batch consumer | Retained batch lifetime. A native view with a column list has session lifetime. Implicit consumption also works. | [Lifetime](../test/sql/native_temp_lifecycle.test), [implicit consumption](../test/sql/catalog_view_identity.test) |
| M03 | A declared ratio or prior-period measure containing AT failed at use | [Fixed](../test/sql/native_derived_measures.test) | §3.5 and §5.4 |
| M04 | Function-wrapped, quoted and multi-hop sibling references failed without a view column list | [Fixed](../test/sql/native_derived_measures.test) | §5.4 |
| M05 | DISTINCT, median, mode and percentile measures implicitly grouped rows | [Fixed](../test/sql/issue_scalar_measure_scan.test) | §3.2 |
| M06 | AT and AGGREGATE rejected compound measure expressions | [Fixed on native frontend](../test/sql/native_measure_expressions.test) | §3.5 specifies AT on context-sensitive expressions. Compound AGGREGATE is a dialect feature. |
| M07 | Bare measures inside expressions, predicates and stars exposed placeholders | [Fixed on native frontend](../test/sql/native_measure_expressions.test). Direct single-view projections also work in the [legacy CLI](../test/python/test_definition_store.py). | §3.4, Listing 10 |
| M08 | The README's SET ... IN example failed to parse | [Fixed](../test/sql/measure_context_expressions.test) | Dialect feature. Table 3 specifies equality. |
| M09 | CURRENT only accepted column references | [Fixed](../test/sql/measure_context_expressions.test) | Ad hoc dimensions, §3.5 |
| M10 | Arithmetic ALL and SET targets required extra parentheses | [Fixed](../test/sql/measure_context_expressions.test) | Dialect convenience |
| M11 | Empty scalar COUNT and AT (ALL) returned NULL | [Fixed](../test/sql/issue_scalar_measure_scan.test) | Scalar expansion, §4.2 |
| M12 | VISIBLE ignored rows excluded solely by a join | [Fixed](../test/sql/measure_join_visibility.test) | Table 3 |
| M13 | Grouped measures could not cross filtered CTEs, derived tables or ordinary views | [Fixed on native frontend](../test/sql/native_measure_relations.test) | §5.4 |
| M14 | Replacing one dimension of an inseparable disjunction or duplicating volatile calls is ambiguous | Keep the diagnostic. Use AT (WHERE ...) to specify the intended predicate. | [Mixed predicates](../test/sql/review_modifier_regressions.test), [volatile calls](../test/sql/native_modifier_dimensions.test) |
| M15 | A shifted window measure can have multiple distinct values | Keep the diagnostic. The caller must select a single-valued context. | [Window measures](../test/sql/measures.test) |
| M16 | Schema collisions and lost definitions after rename on `c7f34d1` | Fixed in #79. Verified distinct totals and renamed views on `553142e`. | [View identity](../test/sql/catalog_view_identity.test) |
| M17 | No privilege-based validation of the paper's security model | Open verification gap. The embedded test harness has no separate view owner and restricted reader. | [§5.5 acceptance criteria](#privilege-boundary) |

## Follow-up review

R01–R38 refer to the review of the first repair pass. Each row links to an
executable regression labeled with the same ID. The cases cover the native
frontend unless explicitly marked as shared or legacy. A rejection means the
query now fails deliberately before it can return misleading data.

| ID | Failure | Resolution and regression |
|---|---|---|
| R01 | Unrelated stars and multiplication changed TEMP precedence | [Keep DuckDB's lookup for unrelated views][catalog] |
| R02 | Changing the current schema changed the facts read by a projection | [Resolve plain and inline view inputs in their defining scope][catalog] |
| R03 | A derived measure retained its input's old formula or filter | [Rebind the saved declaration, including on prepared execution][catalog] |
| R04 | Stored definitions relied on table scan order | [Load dependencies first and reject cycles][catalog] |
| R05 | Configuring the store broke inline CTAS and nested or UNION views | [Lower CTAS and retain rebindable view definitions][catalog] |
| R06 | A projected group became several rows under LIMIT or a window | [Keep one visible row per group and carry its contributing identities][lineage] |
| R07 | A declaration lost measures passed through the same projection | [Apply input restrictions to both forwarded and derived measures][inheritance] |
| R08 | Mixing local and inherited formulas changed aggregate inputs | [Use exposed values and row counts for local leaves][inheritance] |
| R09 | Renaming a dimension broke prior-period results | [Remap AT and CURRENT references across the projection][lineage] |
| R10 | Stored WITH queries lost earlier CTEs | [Preserve the enclosing WITH and preceding sibling bindings][lineage] |
| R11 | A missing input on one UNION arm became NULL | [Bind dimensions, aggregate arguments and filters on each arm][unions] |
| R12 | HAVING or ORDER BY consumed a forwarded measure | [Keep projected measures available to the next query][lineage] |
| R13 | Missing qualifiers succeeded and relation aliases disappeared | [Check inherited references and overlay caller aliases by position][inheritance]. [Preserve qualified base columns and struct fields][grouping]. |
| R14 | An inherited shift could not be shifted again | [Apply the caller's context before the inherited shift][inheritance] |
| R15 | UNION reordered star columns or grouped by hidden inputs | [Align visible positions, keep branch scope and reject grouped arms][unions] |
| R16 | Hidden values changed DISTINCT, ROLLUP and global aggregates | [Select visible rows first and count each contributing fact once, including equal-valued duplicates][grain] |
| R17 | Computed self-join keys incorrectly constrained the opposite side | [Correlate using the relations referenced by the key][joins] and [preserve the selected side under FILTER](../test/sql/native_repair_join_visibility.test) |
| R18 | Joined VISIBLE lost the filter establishing CURRENT | [Keep that evidence when replacing a visible restriction][joins] |
| R19 | Parentheses and comma joins changed membership | [Include nested joins and table functions][joins] |
| R20 | Computed, grouped and window dimensions lost join membership | [Match the actual projected values][joins] |
| R21 | A volatile join condition ran once per rewrite | [Reject unsafe replay before the first sequence call][joins] |
| R22 | An independent scalar SET subquery needed an outer row | [Evaluate it on empty input][modifiers] and [distinguish shadowing from capture][subqueries] |
| R23 | Repeated values and NULL in SET IN obscured CURRENT | [Recognize one distinct non-null literal choice][modifiers] |
| R24 | Quoted dots split a dimension name | [Preserve quoted identifier parts in SET and CURRENT][modifiers] |
| R25 | A bare expression hid ambiguity or ignored a qualifier | [Resolve qualified names and reject competing bindings][ownership]. Use distinct aliases for same-named inputs across schemas. |
| R26 | Relation column lists reused stale measure names | [Map slots by ordinal, including partial lists][ownership] and [check separate CLI submissions](../test/python/test_definition_store.py) |
| R27 | Shifted predicates collapsed rows or ignored row dimensions | [Evaluate WHERE leaves per row without adding outer groups][predicates] |
| R28 | A SELECT alias changed a predicate's context or sort order | [Resolve aliases in the consuming clause and preserve each shift][predicates] |
| R29 | A row predicate missed an unnamed computed dimension | [Use the exposed expression name][predicates] |
| R30 | Star replacements and COLUMNS exposed placeholders | [Evaluate the referenced inputs and preserve AT across expansion][stars] |
| R31 | Outer measures disappeared in subqueries, lambdas and list functions | [Rewrite captures while respecting local names][predicates] |
| R32 | IN, output aliases and correlated subqueries lost grouping keys | [Visit the left operand and retain local and captured keys][grouping] |
| R33 | Unsupported compositions leaked NULLs or internal diagnostics | [Reject nested calls, decorated compound arguments and bare measures in ordinary aggregates or windows][grouping] |
| R34 | Shifts vanished on aggregates outside a short list | [Use native catalog lookup for aggregate identity][formulas] |
| R35 | Sibling expansion dropped call decorations or broke compound arguments | [Keep FILTER, DISTINCT, ordering and AT on the aggregate leaves and reject unsupported forms][formulas] |
| R36 | An inline batch TEMP view survived or replaced a session view | [Restore the previous binding when the batch ends][grouping] |
| R37 | Preflight missed a TEMP measure consumed by a star | [Check the actual columns selected by the consumer][stars] |
| R38 | Legacy scanning mistook aggregate syntax for sibling references | [Keep FILTER inputs in row scope on both frontends][modifiers]. The [legacy parser tests](../yardstick-rs/src/sql/measures.rs) also cover OVER, WITHIN GROUP and CAST. |

[catalog]: ../test/sql/native_repair_catalog.test
[lineage]: ../test/sql/native_repair_lineage.test
[inheritance]: ../test/sql/native_repair_inheritance.test
[unions]: ../test/sql/native_repair_unions.test
[grain]: ../test/sql/repair_fact_grain.test
[joins]: ../test/sql/repair_join_visibility.test
[modifiers]: ../test/sql/repair_modifiers.test
[subqueries]: ../test/sql/native_repair_modifiers.test
[ownership]: ../test/sql/native_repair_ownership.test
[predicates]: ../test/sql/native_repair_predicates.test
[stars]: ../test/sql/native_repair_stars.test
[grouping]: ../test/sql/native_repair_grouping.test
[formulas]: ../test/sql/native_repair_formulas.test

## Second review

S01–S47 cover the second review of the uncommitted changes. Each link points
to a regression labeled with its review ID. The tests exercise DuckDB 2.0.1
and 2.0.0. Files without the `native_` prefix also run on 1.5.5. Rows that
say “reject” describe an explicit error and the reason for it.

| ID | Failure | Resolution and regression |
|---|---|---|
| S01 | Two inline views shared a formula, depending on join order | [Give each declaration its own identity across rebinds][saved] |
| S02 | One stale store dependency blocked unrelated queries and repair DDL | [Bind the dependencies needed by the statement and permit repair][saved] |
| S03 | A saved ordinary view switched to a measure view in the caller's schema | [Resolve inputs in the defining schema][saved] |
| S04 | A qualified table borrowed a same-named view's measure | [Preserve ordinary bindings even across derived tables][saved] and [qualified stars][slots] |
| S05 | Parameters in an inline declaration exposed placeholder NULLs | [Retain parameter scope during projection resolution][slots] |
| S06 | Renamed views resolved differently for stars and ordinary columns | [Use current catalog identity and respect TEMP shadowing][saved] |
| S07 | Batch TEMP preflight missed renamed columns and nested declarations | [Track the exposed measure positions and check each consumer before execution][batch] |
| S08 | A stored predicate read a table in place of its sibling CTE | [Preserve lexical WITH dependencies in the retained query][rows] |
| S09 | A MATERIALIZED predicate advanced a sequence repeatedly | [Reject volatile projection replay before any call][rows] |
| S10 | HAVING and ranked LIMIT evaluated an alias or ordinal as NULL | [Evaluate the measure in the owning group before forwarding it][aliases] |
| S11 | LIMIT selected different rows for display and recomputation | [Preserve order across the projection boundary][rows] |
| S12 | A struct field inherited an unrelated measure of the same name | [Distinguish field access from relation qualification][slots] |
| S13 | Duplicate names assigned a measure to the wrong output | [Map the deduplicated output names by position][slots] |
| S14 | A short relation alias list erased the rest of a CTE header | [Overlay only the renamed positions][slots] |
| S15 | A grand total with no input facts vanished | [Keep one exposed group with zero contributing facts][rows] |
| S16 | UNNEST multiplied measures | [Count expanded rows separately from the original facts][rows] |
| S17 | A generated aggregate triggered the user nesting diagnostic | [Validate user calls separately from grouped declaration expansion][aliases] |
| S18 | A view's input qualifier captured a caller's join alias | [Keep defining and calling scopes separate][bindings] |
| S19 | Schema qualification changed self-join totals | [Identify the two relation instances independently of spelling][bindings] |
| S20 | Renaming a foreign grouping key changed partitions | [Correlate keys used by the join and leave unrelated columns independent][bindings] |
| S21 | Replay invoked volatile views and macros, including one named median | [Inspect bound expressions and reject unsafe replay before evaluation][volatile] |
| S22 | A caller's `_inner` alias captured generated references | [Isolate recomputation aliases on both join sides][bindings] |
| S23 | Row-selecting joins admitted every occurrence of an equal key | [Reject positional and right-side ASOF replay, retain left ASOF and unrestricted ALL][occurrences] |
| S24 | SEMI and ANTI joins sometimes picked the hidden side | [Resolve result measures only against visible inputs][bindings] |
| S25 | Reversing a USING join broke grouping | [Keep the merged key through inner and outer joins][bindings] |
| S26 | WHERE lost FILTER, DISTINCT or argument ordering | [Apply the same aggregate decorations during row evaluation][evaluation] |
| S27 | Inputs of ordinary aggregates became grouping keys | [Use catalog aggregate identity for grouping inference][selection] |
| S28 | A correlated aggregate grouped by its outer argument | [Assign the aggregate to its owning SELECT][captures] |
| S29 | An outer alias displaced local structs and lambda parameters | [Respect nearer bindings][captures] |
| S30 | AGGREGATE over an earlier SELECT alias summed a repeated value | [Expand preceding aliases in order, preserving input-column precedence][aliases] |
| S31 | A lateral FROM prevented valid outer captures | [Resolve local inputs with the outer scope available][captures] |
| S32 | Lambda captures lost empty groups and failed on rollups | [Evaluate captures for each result group][captures] |
| S33 | Nested lambdas and explicit calls inside lambdas skipped evaluation | [Lift captured measures with their context intact][captures] |
| S34 | Parentheses, aliases and FROM-first projections changed star expansion | [Preserve projection shape and names, expand scalar COLUMNS and reject ambiguous combinations with AT][slots] |
| S35 | UNION treated a lambda parameter as a fact column | [Track lexical lambda scope within each arm][arms] |
| S36 | A comment between DISTINCT and ON changed the selected facts | [Recognize the clause across comments][selection] |
| S37 | Adding hidden facts broke ordinary global aggregates | [Preserve the single visible group, including with LIMIT][selection] |
| S38 | DISTINCT moved sort keys outside the SELECT that bound them | [Retain qualified, aggregate and window sort keys in scope][selection] |
| S39 | Case or whitespace alone made UNION formulas incompatible | [Compare normalized formulas while preserving literals and shifts][arms] |
| S40 | Contradictory equalities gave order-dependent CURRENT results | [Intersect restrictions before inferring a single value][choices] |
| S41 | Scalar and window SET IN disagreed on computed choices | [Compare evaluated non-null choices][choices] and [share values with CURRENT and windows][windowchoices] |
| S42 | SUM and COUNT read a virtual measure as NULL inside a declaration | [Reject measure inputs and retain qualified ordinary inputs by join position][siblings] |
| S43 | Sibling FILTER read the underlying column instead of the exposed dimension | [Resolve filters and ordering against projected expressions][siblings] |
| S44 | A scalar subquery lost a sibling measure | [Capture the outer formula unless a local column shadows it][siblings] |
| S45 | Declaration expansion rewrote a lambda parameter | [Expand only free sibling references][siblings] |
| S46 | Shifted compound exports tried to add state objects | [Export each context separately, combine matching states and evaluate arithmetic on finalization][evaluation] |
| S47 | CURRENT missed singleton predicates or used the literal's type | [Recognize tested singleton forms and preserve the dimension type][choices] |

[saved]: ../test/sql/native_second_catalog.test
[slots]: ../test/sql/native_second_stars.test
[batch]: ../test/sql/native_second_temporary.test
[rows]: ../test/sql/native_second_lineage.test
[aliases]: ../test/sql/native_second_aliases.test
[bindings]: ../test/sql/second_joins.test
[volatile]: ../test/sql/second_replay_volatility.test
[occurrences]: ../test/sql/second_replay.test
[evaluation]: ../test/sql/native_second_evaluation.test
[selection]: ../test/sql/native_second_grain.test
[captures]: ../test/sql/native_second_captures.test
[arms]: ../test/sql/native_second_unions.test
[choices]: ../test/sql/second_current.test
[windowchoices]: ../test/sql/native_second_current.test
[siblings]: ../test/sql/native_second_formulas.test

## Third review

T01–T63 cover the third review of the working tree on DuckDB 2.0.1. Search
the linked test for its ID. A rejection prevents an unsafe rewrite or an
invalid reference. It does not add support for that expression.

| ID | Failure | Resolution and regression |
|---|---|---|
| T01 | Prepared reads and writes lost native names or parameter inference | [Leave unrelated SQL to DuckDB and bind semantic writes with supplied parameters][third-routing] |
| T02 | Stored projections switched inputs with the caller’s schema | [Save the resolved identity of each dependency][third-catalog] |
| T03 | A qualified permanent view could target a TEMP shadow | [Use consistent qualification in view bodies, DDL and writes][third-catalog] |
| T04 | Stored replacements discarded their input measures | [Bind both forwarding projections and explicit calls when replacing definitions][third-catalog] |
| T05 | Saved calls reused obsolete formulas | [Rebind calls against current definitions, including at EXECUTE][third-catalog] |
| T06 | A schema change redirected macros | [Qualify table and scalar macros in the defining scope][third-catalog] |
| T07 | TABLE and FROM shorthand materialized NULLs | [Expand implicit stars in each query block, including CTAS and CTEs][third-routing] |
| T08 | Stored CREATE statements failed to parse AT | [Use the same modifier grammar as SELECT][third-catalog] |
| T09 | An attached catalog’s stored input failed validation | [Resolve catalog and schema before checking dependencies][third-catalog] |
| T10 | TEMP validation missed consumers and counted unrelated calls | [Follow renamed slots through expressions, subqueries, set arms and whole rows. Bind filtered stars and unknown widths before consumption][third-temporary] |
| T11 | Unrelated table functions ran during detection | [Check referenced relations before binding and handle SHOW wrappers][third-routing] |
| T12 | Safety checks executed volatile table arguments | [Reject unsafe replay before probing the table function][third-replay] |
| T13 | Equivalent foreign keys lost grouping | [Follow NATURAL, transitive and projected lateral equalities][third-joins] |
| T14 | USING order changed bare totals | [Map merged keys to each participating source][third-joins] |
| T15 | ALL retained a foreign grouping key | [Separate grouping restrictions from joined membership][third-joins] |
| T16 | A hidden qualifier captured filters or groups | [Resolve exposed aliases and reject hidden table names][third-joins] |
| T17 | Sampling changed the contributing rows on replay | [Reject sampled membership replay, including seeded samples][third-replay] |
| T18 | A join probe lost outer references | [Bind with the enclosing query’s correlated inputs][third-replay] |
| T19 | An alias for a join exposed placeholders | [Preserve one measure source through a join alias and apply joined filters before deduplication][third-joins] |
| T20 | Direct declarations repeated volatile predicates or ordering | [Reject unsafe scalar replay before evaluating the declaration][third-rows] |
| T21 | Renamed groups disappeared beside ordinary aggregates | [Keep public group keys separate from internal expressions][third-rows] |
| T22 | DISTINCT compared hidden fact identifiers | [Deduplicate visible rows and retain the contributing facts of each row][third-lineage] |
| T23 | DISTINCT lost overlapping groups and empty results | [Preserve expansion and empty-group metadata across projection layers][third-lineage] |
| T24 | A declaring UNNEST duplicated or retained excluded facts | [Assign identities before expansion and restrict them to surviving rows][third-rows] |
| T25 | An arbitrary occurrence won before ORDER BY | [Rank the occurrences of each fact using the caller’s ordering][third-lineage] |
| T26 | Window AT escaped the defining SELECT | [Apply shifts within the retained row set using exposed dimensions][third-lineage] |
| T27 | QUALIFY and WHERE aliases bound outside their projection | [Resolve aliases in their declaring scope][third-rows] |
| T28 | Generated fields collided with user names | [Keep source names distinct from internal lineage fields][third-lineage] |
| T29 | Later shifts discarded a captured CURRENT | [Freeze the earlier value before tracking dependencies of the new predicate][third-current] |
| T30 | A fractional choice rounded to an integer key | [Require an exact match before narrowing a singleton][third-current] |
| T31 | Null-safe alternatives lost computed NULLs | [Distinguish null-safe comparisons from ordinary equality][third-current] |
| T32 | VISIBLE skipped competing restrictions | [Intersect finite choices with applicable range and null constraints][third-current] |
| T33 | Volatile SET IN choices ran per fact | Evaluate choices once per [scalar context][third-current] or [window output][third-choices] |
| T34 | Window CURRENT inferred choices from matching rows | [Retain the choice set independently of fact availability][third-choices] |
| T35 | SET expressions read raw columns | [Resolve targets against the projected dimension][third-dimensions] |
| T36 | SET IN changed comparison types | [Preserve DuckDB’s comparison semantics for mixed types][third-current] |
| T37 | An inner fact captured an outer key | [Resolve free choice expressions in the caller’s scope][third-current] |
| T38 | Out-of-range values raised conversion errors | [Treat unrepresentable choices as nonmatches][third-current] |
| T39 | Grouping expressions lost computed columns and struct roots | [Bind dimension expressions through their projected root][third-dimensions] |
| T40 | Partial alias lists revived duplicate CTE names | [Deduplicate each relation’s outputs before the next rename][third-columns] |
| T41 | Struct expansion displaced a suffixed measure | [Expand fields before assigning unique output names][third-columns] |
| T42 | Pattern stars projected NULLs | [Expand LIKE, ILIKE, GLOB and SIMILAR TO as column selections][third-columns] |
| T43 | COLUMNS read placeholders in predicates and ordering | [Evaluate each expanded predicate at row grain and retain sort direction][third-columns] |
| T44 | Star replacements lost earlier aliases | [Resolve preceding SELECT aliases in expanded expressions][third-columns] |
| T45 | UNPACK lost struct argument labels | [Preserve each selected column’s name][third-columns] |
| T46 | Alias reuse repeated side effects | [Reject reuse of volatile measure expressions before execution][third-scopes] |
| T47 | Locals captured free names in an alias | [Resolve the alias’s inputs before substitution][third-scopes] |
| T48 | Lifted calls misread lambda parameters as columns | [Reject measure calls that depend on the lambda parameter][third-scopes] |
| T49 | Correlated calls used the inner grouping context | [Evaluate captures under the owning SELECT’s grouping and filters][third-scopes] |
| T50 | Invalid group keys and aggregate inputs went unchecked | [Reject measure keys and bare measures in filters, ordering and window specifications][third-clauses] |
| T51 | Forwarded sort keys and HAVING read NULLs | [Resolve aliases and ordinal positions before choosing rows][third-clauses] |
| T52 | Row predicates ignored aggregate and window dimensions | [Evaluate the predicate using the full exposed row][third-clauses] |
| T53 | Later aliases suppressed real input dimensions | [Respect alias order and lambda scope in grouping inference][third-scopes] |
| T54 | Ordinary aggregates accepted virtual siblings | [Reject sibling measures as row inputs while preserving real columns of the same name][third-declarations] |
| T55 | UNION decorations read raw inputs | [Bind each branch’s projected dimensions by position for FILTER and ordering][third-declarations] |
| T56 | UNION bypassed inherited input checks | [Validate every arm before generating payload columns][third-declarations] |
| T57 | Dynamic UNION inputs included generated constants | [Expand COLUMNS against the original branch schema][third-declarations] |
| T58 | REPLACE discarded computed dimensions | [Preserve the replacement expression even without a view header][third-declarations] |
| T59 | Windows accepted virtual row inputs | [Validate arguments and window keys in the declaring scope][third-declarations] |
| T60 | Chained aliases failed in dimension formulas | [Resolve earlier aliases in order, giving FROM columns precedence][third-declarations] |
| T61 | Captured formulas dropped decorations | [Apply decorations to parsed calls inside subqueries, including shifted siblings][third-states] |
| T62 | Literal marker text changed formula classification | [Count parsed calls instead of searching SQL text][third-states] |
| T63 | Direct state helpers failed to bind nested exports | [Project exported states before combining and finalizing simple and composite results][third-states] |

[third-catalog]: ../test/sql/native_third_catalog.test
[third-choices]: ../test/sql/native_third_choices.test
[third-clauses]: ../test/sql/native_third_clauses.test
[third-columns]: ../test/sql/native_third_columns.test
[third-current]: ../test/sql/native_third_current.test
[third-declarations]: ../test/sql/native_third_declarations.test
[third-dimensions]: ../test/sql/native_third_dimensions.test
[third-joins]: ../test/sql/native_third_joins.test
[third-lineage]: ../test/sql/native_third_lineage.test
[third-replay]: ../test/sql/native_third_replay.test
[third-routing]: ../test/sql/native_third_routing.test
[third-rows]: ../test/sql/native_third_rows.test
[third-scopes]: ../test/sql/native_third_scopes.test
[third-states]: ../test/sql/native_third_states.test
[third-temporary]: ../test/sql/native_third_temporary.test

Two additional checks define the limits of name resolution. A native object
on the search path takes precedence over a stored definition for unqualified
reads and drops [in the catalog test][third-catalog]. A reference to a
[whole row][third-columns] includes its measures. Selecting one field
uses only the dimensions requested by the query.

## Fourth review

F01–F68 cover the fourth review on DuckDB 2.0.1. The priorities are from
the review. Each link points to a suite with the matching ID. A rejection
means the query fails before it can return a wrong answer or perform the
reported side effect.

| ID | Priority | Failure | Resolution and regression |
|---|---|---|---|
| F01 | P1 | A stored DROP can delete multiple views | [Match stored names with DuckDB identifier comparison, including non-ASCII names][fourth-catalog] |
| F02 | P1 | Private catalog keys override public names | [Keep user-visible names separate from internal definition slots][fourth-catalog] |
| F03 | P1 | A forwarding view can read a different database | [Preserve the attached catalog through forwarding projections][fourth-catalog] |
| F04 | P1 | An ordinary prepared read or write becomes stale when the source gains a measure | [Recheck the input at EXECUTE, even when PREPARE saw only ordinary columns][fourth-routing] |
| F05 | P1 | DML treats a terminal input as a forwarding projection | [Evaluate measure inputs at the boundary of UPDATE, DELETE and MERGE][fourth-routing] |
| F06 | P1 | A view can use two versions of the same measure | [Rebind forwarded and explicit references together on replacement and rollback][fourth-catalog] |
| F07 | P1 | AT dependencies follow the caller's schema | [Resolve relations and functions inside AT with the declaring view][fourth-catalog] |
| F08 | P1 | A forwarding view replays a different macro | [Use the same resolved macro to compute projected values and retained rows][fourth-catalog] |
| F09 | P1 | Method-call macros escape qualification | [Resolve method syntax with the receiver as the first argument][fourth-catalog] |
| F10 | P1 | Dynamic SQL table functions run side effects during safety checks | [Inspect nested SQL before probing any table function arguments][fourth-replay] |
| F11 | P2 | Ordinary query and query_table inputs fail or expose placeholders | [Expand literal query and query_table inputs with their aliases and lineage][fourth-replay] |
| F12 | P1 | Substituting a volatile argument into a macro defeats preflight | [Check actual arguments at each macro invocation before replay][fourth-replay] |
| F13 | P1 | Built-in functions can be redirected too | [Keep built-in calls bound to the original function across schema changes][fourth-catalog] |
| F14 | P2 | Native replacement fails with a store configured | [Leave unmanaged ordinary replacements with DuckDB][fourth-catalog] |
| F15 | P1 | Mixed parameter styles reuse a slot | [Number anonymous parameters after preceding explicit slots][fourth-routing] |
| F16 | P2 | A constant parameter becomes a grouping key | [Exclude constant parameter expressions from grouping inference][fourth-routing] |
| F17 | P1 | JOIN ON reads virtual columns as NULL | [Reject bare measures in ON, USING and NATURAL join keys before they can read placeholders][fourth-joins] |
| F18 | P1 | TEMP checks miss nested captures | [Resolve correlated references across nested SELECT scopes before executing the batch][fourth-temporary] |
| F19 | P1 | TEMP preflight loses renamed views | [Track ALTER VIEW renames through the rest of the batch][fourth-temporary] |
| F20 | P1 | Unvisited clauses and selectors bypass the TEMP check | [Inspect grouping keys, DISTINCT ON, filtered stars and COLUMNS selectors][fourth-temporary] |
| F21 | P1 | A lambda parameter alone authorizes a TEMP write | [Exclude bound lambda parameters when looking for a TEMP consumer][fourth-temporary] |
| F22 | P1 | Generated state columns capture caller inputs | [Bind caller operands before introducing generated state names][fourth-states] |
| F23 | P2 | Direct state helpers still reject conditional arguments | [Project each complete conditional state operand at its original grain][fourth-states] |
| F24 | P1 | The joined FILTER can turn into an uncorrelated existence test | [Filter matching occurrences independently of dimension replacement][fourth-joins] |
| F25 | P1 | Equivalent grouping keys disagree after shifts | [Map equivalent keys to the original grouping context before ALL, CURRENT or SET][fourth-joins] |
| F26 | P1 | FULL JOIN merged keys lose equivalence downstream | [Carry merged keys through subsequent NATURAL and USING joins][fourth-joins] |
| F27 | P1 | Lateral projection order changes totals | [Track every lateral projection of an equivalent key][fourth-joins] |
| F28 | P1 | Implicit coercion invalidates computed key substitution | [Keep computed foreign keys separate when equality requires a lossy conversion][fourth-joins] |
| F29 | P2 | A whole-join alias changes the measure boundary | [Preserve the contributing relation and its dimensions under the join alias][fourth-joins] |
| F30 | P1 | Hidden sorting and DISTINCT keys multiply facts | [Account for row expansion in hidden ORDER BY and DISTINCT ON expressions][fourth-grain] |
| F31 | P1 | Positional renaming changes which rows survive | [Bind local aliases before applying positional output names][fourth-grain] |
| F32 | P1 | Hidden source fields override private fact identity | [Reserve internal names against the full source payload][fourth-grain] |
| F33 | P1 | Macro-introduced operators escape row analysis | [Include macro expansions when identifying aggregates, windows and row expansion][fourth-grain] |
| F34 | P2 | Implicit global groups lose forwarded measures | [Retain the contributing facts of an implicit global group][fourth-grain] |
| F35 | P1 | GROUP BY ALL duplicates totals through star replacement | [Expand earlier aliases inside REPLACE before inferring groups][fourth-columns] |
| F36 | P1 | Negated stars expose NULLs | [Expand negated star predicates with the selected measure expressions][fourth-columns] |
| F37 | P1 | Field access inside stars reads placeholders | [Resolve static fields inside star replacements and scalar COLUMNS][fourth-columns] |
| F38 | P1 | Struct references bypass unsupported-context validation | [Apply aggregate and grouping checks to static measure fields][fourth-columns] |
| F39 | P1 | Explicit grouping breaks on a static field | [Normalize field references consistently in projections and grouping keys][fourth-columns] |
| F40 | P2 | Field normalization drops the original header | [Retain the original DuckDB field label at the projection boundary][fourth-columns] |
| F41 | P2 | UNPACK loses labels on computed replacements | [Keep each replacement’s label when unpacking into a struct][fourth-columns] |
| F42 | P2 | Decorations and AT break on static fields | [Bind each selected measure field before applying decorations and AT][fourth-columns] |
| F43 | P2 | Computed COLUMNS loses the enclosing expression's header | [Keep the enclosing expression’s output names after COLUMNS expansion][fourth-columns] |
| F44 | P1 | A compound shift evaluates one volatile choice per leaf | [Share a volatile choice within its original group or reject unsafe distribution][fourth-volatile] |
| F45 | P1 | A rollup subtotal inherits an arbitrary grouped value | [Read the grouped expression at the current grouping level][fourth-current] |
| F46 | P1 | Collation is lost during choice intersection | [Compare and deduplicate choices with the dimension’s collation][fourth-current] · [Window case][fourth-windows] |
| F47 | P1 | A single float can select multiple integer keys | [Check whether numeric promotion admits multiple source keys][fourth-current] · [Window case][fourth-windows] |
| F48 | P1 | Window WHERE infers values from existing facts | [Derive window choices from predicates even when a candidate has no facts][fourth-windows] |
| F49 | P1 | A window shift removes a different computed dimension | [Replace only the specified dimension, including computed keys][fourth-windows] |
| F50 | P1 | Window key normalization folds string literals | [Normalize identifier case while preserving literal values][fourth-windows] |
| F51 | P1 | Window struct paths select an unrelated column | [Resolve the full field path when matching window dimensions][fourth-windows] |
| F52 | P1 | A relation qualifier breaks scalar struct CURRENT | [Separate the relation qualifier from nested fields][fourth-current] |
| F53 | P1 | Unknown CURRENT discards type and validation | [Bind the expression and return a typed NULL when no unique value is known][fourth-current] |
| F54 | P2 | A singleton subquery triggers an internal cast error | [Evaluate a single subquery choice as a scalar with its cardinality check][fourth-windows] |
| F55 | P2 | Equivalent BETWEEN bounds fail to establish a singleton | [Compare evaluated bounds, including captured expressions][fourth-current] |
| F56 | P2 | Frozen window captures look like extra dimensions | [Keep captured values independent of later window candidates][fourth-windows] |
| F57 | P1 | A SELECT alias redirects an explicit aggregate | [Bind explicit AGGREGATE arguments to input measures even under a colliding alias][fourth-scopes] |
| F58 | P1 | Volatile subqueries are repeated through an alias | [Check views and table macros for volatility before reusing an alias][fourth-scopes] |
| F59 | P1 | Correlated decorations rebind local columns | [Resolve filter and assignment operands in the child’s lexical scope][fourth-scopes] |
| F60 | P1 | Nested captures stop at the next SELECT | [Resolve captures at the SELECT that supplies each measure][fourth-scopes] |
| F61 | P1 | Nested struct fields bypass capture evaluation | [Bind the complete outer field access while respecting local shadowing][fourth-columns] |
| F62 | P2 | A separate subquery loses a grouping dependency | [Infer grouping dependencies for unqualified correlated columns][fourth-scopes] |
| F63 | P2 | QUALIFY treats colliding compound aliases inconsistently | [Use grouped inputs first and otherwise honor the QUALIFY output alias][fourth-scopes] |
| F64 | P1 | UNION arms discard inherited measures | [Reject unsupported inherited measure inputs in a declaring UNION][fourth-formulas] |
| F65 | P1 | Inline and saved inherited formulas disagree | [Apply inherited expressions consistently to executable and retained projections][fourth-formulas] |
| F66 | P1 | Dimension aliases capture lambda parameters | [Protect the original input from lambda parameter shadowing][fourth-formulas] |
| F67 | P1 | Nested FILTER substitution drops the struct root | [Preserve full field paths and source qualifiers through nested decorations][fourth-formulas] |
| F68 | P2 | Captured compound sibling calls leak parser errors | [Expand the complete captured formula with its FILTER or AT context][fourth-formulas] and [bind the decorated formula before storing a definition](../test/sql/native_definition_store.test) |

[fourth-catalog]: ../test/sql/native_fourth_catalog.test
[fourth-columns]: ../test/sql/native_fourth_columns.test
[fourth-current]: ../test/sql/native_fourth_current.test
[fourth-formulas]: ../test/sql/native_fourth_formulas.test
[fourth-grain]: ../test/sql/native_fourth_grain.test
[fourth-joins]: ../test/sql/native_fourth_joins.test
[fourth-replay]: ../test/sql/native_fourth_replay.test
[fourth-routing]: ../test/sql/native_fourth_routing.test
[fourth-scopes]: ../test/sql/native_fourth_scopes.test
[fourth-states]: ../test/sql/native_fourth_states.test
[fourth-temporary]: ../test/sql/native_fourth_temporary.test
[fourth-volatile]: ../test/sql/native_fourth_volatile.test
[fourth-windows]: ../test/sql/native_fourth_windows.test

The review also raised three boundary cases. A [constant contradiction][fourth-current]
invalidates a singleton even on empty input. A [volatile assignment][fourth-volatile]
belongs to the original group, even if SET removes its last grouping key.
Use a [UNION view](../LIMITATIONS.md#3-relation-boundaries-and-compatibility)
to expose a measure across compatible branches. An inline UNION can return
scalar results without carrying a measure definition into the outer SELECT.

## Fifth review

V01–V69 cover 44 P1 and 25 P2 findings on DuckDB 2.0.1. The last column
links each resolution to its numbered regression. V43 corrects the earlier
F47 expectation for a mixed-type IN list. V19 and V20 reject combining
incompatible formulas into a single typed column.

| ID | Priority | Failure | Resolution and regression |
|---|---|---|---|
| V01 | P1 | An internal table macro can redirect an entire read | [Resolve saved and scoped wrappers in system.main][fifth-catalog] |
| V02 | P1 | An ordinary table can acquire another relation’s measure | [Resolve ordinary source names independently of stored definition slots][fifth-catalog] |
| V03 | P1 | Literal query sources follow the caller’s schema | [Qualify tables inside literal query and query_table inputs when saving the definition][fifth-replay] |
| V04 | P1 | A dimension-only projection loses its stored dependency | [Pin ordinary projections and counts to the originating schema and catalog][fifth-catalog] |
| V05 | P2 | Ordinary view replacement changes ownership rules | [Use the same projected measure lineage for CREATE and REPLACE][fifth-catalog] |
| V06 | P1 | Configuring an attached store can break unrelated DDL | [Initialize the definition table only on the first managed write][fifth-catalog] |
| V07 | P2 | A store rule rejects an unmanaged view over a TEMP table | [Apply temporary dependency checks only to persistent managed definitions][fifth-catalog] |
| V08 | P1 | MERGE drops duplicate source rows when only a dimension is needed | [Keep source multiplicity when MERGE reads only dimensions][fifth-routing] |
| V09 | P1 | DELETE evaluates an unused measure | [Project the dimensions and measures referenced by the write][fifth-routing] |
| V10 | P2 | DML loses catalog and schema qualifiers | [Preserve source identity when rewriting qualified write references][fifth-routing] |
| V11 | P1 | COPY exports physical NULLs | [Expand relation-form COPY TO with the requested column order][fifth-routing] |
| V12 | P2 | SUMMARIZE reports statistics for placeholder columns | [Evaluate measure projections before SUMMARIZE and DESCRIBE][fifth-routing] |
| V13 | P1 | Macros keep obsolete measure definitions across replacement | [Rebind macro queries after input replacement, including at EXECUTE][fifth-replay] |
| V14 | P1 | Table macros can hide a literal query_table input | [Resolve literal macro arguments before inspecting the expanded body][fifth-replay] |
| V15 | P2 | Static query expansion ignores invalid argument names | [Validate argument names before replacing query functions][fifth-replay] |
| V16 | P1 | A second CTE hides a TEMP read | [Resolve preceding CTEs in the scope that declared them][fifth-temporary] |
| V17 | P1 | A join alias hides a TEMP read | [Follow the exposed join alias after checking its input predicates][fifth-temporary] |
| V18 | P1 | Static query sources bypass TEMP preflight | [Expand literal queries before preflight and prevent saved views or macros from retaining batch-local inputs][fifth-temporary] |
| V19 | P1 | A conditional state silently adopts the other arm’s formula | [Encode the formula in the composite layout so CASE rejects incompatible branches][fifth-states] |
| V20 | P1 | UNION and INSERT can silently change an exported state | [Require matching composite layouts before UNION or INSERT can coerce states][fifth-states] |
| V21 | P1 | A saved query_table read misses a new measure | [Recheck saved literal sources when ordinary views gain measures][fifth-replay] |
| V22 | P2 | Replay preflight ignores CTE shadowing | [Resolve nested static queries with the caller’s visible CTEs][fifth-replay] |
| V23 | P2 | Literal sources inside AT miss expansion | [Expand and validate literal sources inside SET and WHERE][fifth-replay] |
| V24 | P1 | Row-independent scalars become dimensions | [Compute row-independent scalar expressions once per output group][fifth-scopes] |
| V25 | P1 | A fact-only FILTER can suppress a shifted fact | [Apply fact-only filters to the shifted fact key][fifth-joins] |
| V26 | P1 | A WHERE join edge disappears under a foreign FILTER | [Retain WHERE join equalities when filtering foreign matches][fifth-joins] |
| V27 | P1 | A second input restricts the domain of a whole-join alias | [Keep the original fact domain behind a nested join alias][fifth-joins] |
| V28 | P1 | Computed lateral keys repeat totals across groups | [Partition visible matches by the lateral expression without inferring key equality][fifth-joins] |
| V29 | P1 | An independent scalar subquery hides row expansion | [Follow the row-producing input past scalar and existence subqueries][fifth-grain] |
| V30 | P1 | Alias expansion changes which row wins | [Resolve nested sort expressions against input columns][fifth-grain] |
| V31 | P1 | FROM-first declarations bypass row selection | [Normalize FROM-first syntax before selecting contributing rows][fifth-grain] |
| V32 | P1 | A declaration without FROM can invent facts | [Preserve the implicit single row before filtering or expansion][fifth-grain] |
| V33 | P2 | A hidden input field captures the generated order key | [Reserve the generated order-key names along with fact identities][fifth-grain] |
| V34 | P2 | Hidden DISTINCT sort keys split in the middle of literals | [Keep each nested ordering expression intact][fifth-grain] |
| V35 | P1 | DISTINCT ON sees placeholder values through selectors | [Evaluate selected measure keys before DISTINCT ON][fifth-columns] |
| V36 | P1 | Filtered stars bypass WHERE and ORDER BY | [Expand selected keys in their clause and preserve sort direction][fifth-columns] |
| V37 | P1 | Constant field access can request the whole row | [Resolve constant names and ordinals before choosing dimensions][fifth-columns] |
| V38 | P1 | Computed COLUMNS loses dependencies inside REPLACE | [Carry replacement dependencies through computed and unpacked selectors][fifth-columns] |
| V39 | P2 | Parenthesized fields put the alias inside parentheses | [Place generated aliases outside the full projection][fifth-columns] |
| V40 | P2 | Computed output names expose rewritten SQL | [Keep DuckDB’s original output name across expression rewriting][fifth-columns] |
| V41 | P2 | struct_pack loses inferred labels | [Retain inferred struct_pack field names][fifth-columns] |
| V42 | P2 | Implicit grouping can emit unbalanced arithmetic | [Use complete operator expressions as grouping keys][fifth-columns] |
| V43 | P1 | The F47 test expects a false singleton | [Use the common IN comparison type for every choice and correct F47][fifth-current] |
| V44 | P1 | OR and AND treat uncertainty as a NULL key | [Distinguish ambiguous comparisons from empty choices when combining restrictions][fifth-current] |
| V45 | P1 | Decimal and FLOAT collisions evade uniqueness checks | [Check neighboring decimal keys at the declared scale after conversion][fifth-current] |
| V46 | P1 | Omitting the projected grouping key repeats volatile work | [Use the actual group even when its key is absent from the projection][fifth-current] |
| V47 | P1 | A constant subquery hides a contradiction | [Apply repeatable scalar bounds when checking contradictions][fifth-current] |
| V48 | P2 | SET treats lambda locals as free columns | [Exclude lambda parameters when identifying row-dependent assignments][fifth-current] |
| V49 | P2 | Lambda parameters prevent replacement of a WHERE key | [Track free columns when replacing a WHERE restriction][fifth-current] |
| V50 | P1 | An inner relation captures the generated outer key | [Protect the owning row from child relation aliases][fifth-scopes] |
| V51 | P1 | A macro over a computed alias disables measure evaluation | [Resolve earlier SELECT aliases before probing scalar macros][fifth-scopes] |
| V52 | P1 | Lambda alias resolution repeats a volatile projection | [Respect grouped input precedence inside lambdas without replaying side effects][fifth-scopes] |
| V53 | P1 | Qualification stops one SELECT too early | [Track local names through nested FILTER and SET subqueries][fifth-scopes] |
| V54 | P2 | A measure on each side of a lambda boundary fails | [Resolve the list input and lambda body in their respective scopes][fifth-scopes] |
| V55 | P2 | A local scalar breaks a captured compound call | [Retain local scalar inputs alongside captured measures][fifth-scopes] |
| V56 | P2 | An earlier SELECT alias in a FILTER is treated as a fact column | [Bind eligible earlier scalar aliases inside FILTER][fifth-scopes] |
| V57 | P1 | Store replacement accepts a broken AT body | [Bind expanded AT formulas before publishing a replacement][fifth-validation] |
| V58 | P1 | A nested sibling formula captures the caller’s alias | [Evaluate sibling recomputations in their owning scope][fifth-formulas] |
| V59 | P1 | A struct field matching a relation loses its parent | [Preserve the bound root of a nested field path][fifth-formulas] |
| V60 | P1 | A declaration can lift a lambda-dependent filter | [Reject lifted calls that depend on a lambda parameter][fifth-formulas] |
| V61 | P1 | Aggregate inputs can bind to unrelated caller columns | [Bind aggregate arguments and decorations against declaration inputs][fifth-formulas] |
| V62 | P1 | A duplicate output name overwrites an ordinary column | [Map deduplicated output names to their declaration positions][fifth-formulas] |
| V63 | P2 | A static inherited field is not recognized | [Resolve static field access on inherited measures][fifth-formulas] |
| V64 | P2 | Stored validation lacks inherited measure context | [Validate local and inherited leaves against their own inputs][fifth-validation] |
| V65 | P2 | Stored validation treats forward siblings as ordinary aliases | [Resolve forward siblings before binding stored expressions][fifth-validation] |
| V66 | P2 | Nested stored FILTER loses its recomputation scope | [Bind decorated sibling references with their recomputation dimensions][fifth-validation] |
| V67 | P2 | One window disables validation of an ordinary aggregate | [Validate ordinary aggregate leaves even beside a window][fifth-validation] |
| V68 | P2 | UNION mistakes an ordinary field for a whole row | [Distinguish ordinary row fields from whole-row reads in each arm][fifth-formulas] |
| V69 | P2 | UNION omits hidden AT inputs | [Carry unprojected WHERE and SET inputs into each branch][fifth-formulas] |

[fifth-catalog]: ../test/sql/native_fifth_catalog.test
[fifth-columns]: ../test/sql/native_fifth_columns.test
[fifth-current]: ../test/sql/native_fifth_current.test
[fifth-formulas]: ../test/sql/native_fifth_formulas.test
[fifth-grain]: ../test/sql/native_fifth_grain.test
[fifth-joins]: ../test/sql/native_fifth_joins.test
[fifth-replay]: ../test/sql/native_fifth_replay.test
[fifth-routing]: ../test/sql/native_fifth_routing.test
[fifth-scopes]: ../test/sql/native_fifth_scopes.test
[fifth-states]: ../test/sql/native_fifth_states.test
[fifth-temporary]: ../test/sql/native_fifth_temporary.test
[fifth-validation]: ../test/sql/native_fifth_validation.test

## Privilege boundary

The embedded DuckDB 2.0.0 CLI rejected both `CREATE ROLE` and `GRANT SELECT` in
the validation run. Two connections to the same database can test transaction
isolation but cannot establish the paper's privilege guarantee.

To close M17, run the following checks on a host that enforces SQL privileges.

1. As the owner, create a table with two permitted amounts (10 and 20) and
   one excluded amount (100). Define a measure view that filters out the
   excluded row and exposes only a grouping key and the sum measure.
2. Grant a separate reader access to the view alone. Verify that the reader
   cannot query the table or project the hidden amount column through the view.
3. As the reader, verify that the permitted total and its `AT (ALL)` value
   are both 30. Repeat through a prepared statement and a new connection.
4. Revoke access to the view and verify that subsequent executions are denied.
