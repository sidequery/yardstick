---------------------- MODULE ModifierComposition ----------------------
EXTENDS Naturals, Sequences

\* Enumerate written SQL, e.g. << <<"SET y=1">>, <<"ALL y","VISIBLE">> >>.
\* Check grouped recomputation before aggregation. This model omits parsing,
\* warnings, CURRENT, joins, volatile expressions and SQL three-valued logic.
\* Each row stands for a distinct fact. An empty result differs from an error.
CONSTANT MaxModifiers
ASSUME MaxModifiers \in Nat /\ MaxModifiers > 0
VARIABLES clauses, grouped, visible
vars == <<clauses, grouped, visible>>

Dims == {"y", "r"}
Rows == [Dims -> {0, 1}]
Ops == {"ALL", "ALL y", "ALL r", "SET y=0", "SET y=1", "SET r=1",
        "WHERE r=1", "VISIBLE"}

\* Implementation abstraction. frontend_peg.cpp prepends each AT clause
\* without reversing its members. measures.rs::expand_non_decomposable_to_sql
\* starts with group correlations, then edits dimension terms and defers
\* exclusions from general predicates until the final SQL is emitted.
\* Identical terms may be deduplicated in this deterministic fragment.
RECURSIVE Normalize(_)
Normalize(cs) ==
    IF cs = <<>> THEN <<>> ELSE Normalize(Tail(cs)) \o cs[1]

Term(key, value) == [key |-> key, value |-> value, excluded |-> {}]
Remove(terms, d) ==
    {IF t.key = "filter" THEN [t EXCEPT !.excluded = @ \cup {d}] ELSE t
       : t \in {u \in terms : u.key # d}}

Apply(terms, op) ==
    CASE op = "ALL"       -> {}
      [] op = "ALL y"     -> Remove(terms, "y")
      [] op = "ALL r"     -> Remove(terms, "r")
      [] op = "SET y=0"   -> Remove(terms, "y") \cup {Term("y", 0)}
      [] op = "SET y=1"   -> Remove(terms, "y") \cup {Term("y", 1)}
      [] op = "SET r=1"   -> Remove(terms, "r") \cup {Term("r", 1)}
      [] op = "WHERE r=1" -> {Term("filter", "r=1")}
      [] op = "VISIBLE"   -> IF visible = "none" THEN terms
                             ELSE terms \cup {Term("filter", visible)}

RECURSIVE Lower(_, _)
Lower(terms, ops) ==
    IF ops = <<>> THEN terms ELSE Lower(Apply(terms, ops[1]), Tail(ops))

\* yardstick_parser_ffi.cpp::DropContextDimensions drops overridden
\* conjuncts, but cannot split a disjunction across retained and removed
\* dimensions. A later reset or a second exclusion may avoid that error.
Matches(t, row) ==
    CASE t.key \in Dims -> row[t.key] = t.value
      [] t.value = "r=1" -> "r" \in t.excluded \/ row["r"] = 1
      [] t.value = "and" -> \A d \in Dims \ t.excluded : row[d] = 0
      [] t.value = "or"  -> t.excluded = Dims \/ row["y"] = 0 \/ row["r"] = 0

Implementation ==
    LET terms == Lower({Term(d, 0) : d \in grouped}, Normalize(clauses))
        mixed == \E t \in terms :
            /\ t.key = "filter" /\ t.value = "or"
            /\ t.excluded # {} /\ t.excluded # Dims
    IN [error |-> mixed, rows |-> IF mixed THEN {}
                                  ELSE {row \in Rows : \A t \in terms : Matches(t, row)}]

\* Independent oracle. Each restriction denotes a relation. Read precedence
\* directly from written positions, without flattening or editing a context.
\* A later reset discards the entire restriction. A later dimension override
\* projects out that coordinate, independently for each restriction (even if
\* the intersection of several restrictions was empty).
Input == Append(clauses, <<"GROUP">>)
Positions == UNION {{<<i, j>> : j \in DOMAIN Input[i]} : i \in DOMAIN Input}
At(p) == Input[p[1]][p[2]]
Later(p, q) == q[1] < p[1] \/ (q[1] = p[1] /\ q[2] > p[2])
Live == {p \in Positions :
    /\ At(p) \notin {"ALL", "ALL y", "ALL r"}
    /\ ~(\E q \in Positions : Later(p, q) /\ At(q) \in {"ALL", "WHERE r=1"})}
Replaced(p) ==
    {d \in Dims : \E q \in Positions :
        /\ Later(p, q)
        /\ IF d = "y" THEN At(q) \in {"ALL y", "SET y=0", "SET y=1"}
           ELSE At(q) \in {"ALL r", "SET r=1"}}

Relation(op) ==
    CASE op = "GROUP"   -> {a \in Rows : \A d \in grouped : a[d] = 0}
      [] op = "VISIBLE" -> (CASE visible = "none" -> Rows
                              [] visible = "and"  -> {[y |-> 0, r |-> 0]}
                              [] visible = "or"   -> Rows \ {[y |-> 1, r |-> 1]})
      [] op = "SET y=0" -> {a \in Rows : a.y = 0}
      [] op = "SET y=1" -> {a \in Rows : a.y = 1}
      [] op \in {"SET r=1", "WHERE r=1"} -> {a \in Rows : a.r = 1}

Project(rel, keep) ==
    {a \in Rows : \E b \in rel : \A d \in keep : a[d] = b[d]}

\* A predicate is separable iff it is the product of its two projections
\* for this split. The supported predicates contain no redundant clauses.
Oracle ==
    LET live == Live
        rel == [p \in live |-> Relation(At(p))]
        drop == [p \in live |-> Replaced(p)]
        kept == [p \in live |-> Project(rel[p], Dims \ drop[p])]
        mixed == \E p \in live : rel[p] # kept[p] \cap Project(rel[p], drop[p])
    IN [error |-> mixed, rows |-> IF mixed THEN {}
                                  ELSE {a \in Rows : \A p \in live : a \in kept[p]}]

SameOutcome == Implementation = Oracle

Init ==
    /\ grouped \in SUBSET Dims
    /\ visible \in {"none", "and", "or"}
    /\ \E op \in Ops : clauses = << <<op>> >>

Next ==
    /\ UNCHANGED <<grouped, visible>>
    /\ IF Len(Normalize(clauses)) = MaxModifiers THEN UNCHANGED clauses
       ELSE \E op \in Ops :
           \/ clauses' = Append(clauses, <<op>>)
           \/ clauses' = [clauses EXCEPT ![Len(clauses)] = Append(@, op)]

Spec == Init /\ [][Next]_vars
=========================================================================
