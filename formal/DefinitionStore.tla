-------------------------- MODULE DefinitionStore --------------------------
EXTENDS FiniteSets, Naturals, Sequences

\* Two transactions, each with one or two DDLs. A conflict retries the whole
\* transaction from a fresh snapshot. A bind error rolls the transaction back.
\* Keys represent case-folded (catalog, schema, name) tuples. No external edits.
CONSTANTS DetectGuardConflicts, ReadOwnRows
Writers == {"A", "B"}
Keys == {"sales", "cost"}
Commands == [key : Keys, op : {"create", "replace", "drop"}]
Programs == [1..1 -> Commands] \cup [1..2 -> Commands]
Seed == [key |-> "sales", sql |-> "original"]
Absent == [guard |-> "absent", rows |-> {}]

VARIABLES request, store, tx, serial, staleCommit
vars == <<request, store, tx, serial, staleCommit>>

\* Each statement has a distinct definition and guard token. Tokens discarded
\* on abort can be reused because no other transaction observes them.
Token(w, i) == w \o IF i = 1 THEN "1" ELSE "2"
Statement(w) == request[w][tx[w].step]
Matching(rows, key) == {r \in rows : r.key = key}

\* Sequential oracle: apply DDL by key to a map, independently of the
\* storage protocol's physical row identities, guard, and staged write set.
InitialMap == [k \in Keys |-> IF k = "sales" THEN "original" ELSE ""]
EmptyMap == [k \in Keys |-> ""]
Rows(m) == {[key |-> k, sql |-> m[k]] : k \in {j \in Keys : m[j] # ""}}
Apply(m, w, i) ==
    LET cmd == request[w][i]
    IN [m EXCEPT ![cmd.key] = IF cmd.op = "drop" THEN "" ELSE Token(w, i)]
Replay(m, w) ==
    LET first == Apply(m, w, 1)
    IN IF Len(request[w]) = 1 THEN first ELSE Apply(first, w, 2)

Idle(phase) == [phase |-> phase, step |-> 1, base |-> Absent, local |-> Absent,
                old |-> {}, expected |-> EmptyMap]
Init ==
    /\ request \in [Writers -> Programs]
    /\ store \in {Absent, [guard |-> "legacy", rows |-> {Seed}],
                  [guard |-> "seed", rows |-> {Seed}]}
    /\ tx = [w \in Writers |-> Idle("start")]
    /\ serial = [guard |-> store.guard,
                 defs |-> IF store = Absent THEN EmptyMap ELSE InitialMap]
    /\ staleCommit = FALSE

\* Distinct INSERTs have no conflicting physical rows except the guard.
RacingInserts ==
    /\ request = [w \in Writers |-> <<[key |-> "cost", op |-> "create"]>>]
    /\ store = [guard |-> "seed", rows |-> {Seed}]
    /\ Init

\* If the second bind misses an earlier INSERT it will bind another INSERT
\* for REPLACE, instead of targeting the first row with UPDATE.
StaleScan ==
    /\ request = [w \in Writers |-> <<[key |-> "cost", op |-> "create"],
                                     [key |-> "cost", op |-> "replace"]>>]
    /\ store = [guard |-> "seed", rows |-> {Seed}]
    /\ Init

Start(w) ==
    /\ tx[w].phase = "start"
    /\ tx' = [tx EXCEPT ![w].phase = "bind", ![w].base = store,
                         ![w].local = store, ![w].expected = serial.defs]
    /\ UNCHANGED <<request, store, serial, staleCommit>>

\* BindYardstickDefinitionStatement creates the initial guard in the caller's
\* transaction. An existing table with no guard stays read-only.
Bind(w) ==
    /\ tx[w].phase = "bind"
    /\ LET visible == IF ReadOwnRows THEN tx[w].local.rows ELSE tx[w].base.rows
           old == Matching(visible, Statement(w).key)
           op == Statement(w).op
           guard == tx[w].local.guard
           reject == \/ guard = "legacy"
                     \/ (op = "drop" /\ old = {})
                     \/ (op = "create" /\ old # {})
       IN tx' = IF reject THEN [tx EXCEPT ![w] = Idle("done")]
                ELSE [tx EXCEPT ![w].phase = "update", ![w].old = old,
                                ![w].local.guard = IF guard = "absent" THEN "seed" ELSE guard]
    /\ UNCHANGED <<request, store, serial, staleCommit>>

\* DefinitionWriteSource: the first conditional UPDATE can match a stale
\* snapshot or affect zero rows. Later UPDATEs match the previous local UUID.
Update(w) ==
    /\ tx[w].phase = "update"
    /\ LET token == Token(w, tx[w].step)
           stale == tx[w].step = 1 /\ tx[w].base.guard \notin {store.guard, "absent"}
       IN \E observed \in IF stale THEN {token, tx[w].local.guard} ELSE {token} :
              tx' = [tx EXCEPT ![w].phase = "verify", ![w].local.guard = observed]
    /\ UNCHANGED <<request, store, serial, staleCommit>>

Verify(w) ==
    /\ tx[w].phase = "verify"
    /\ tx' = IF tx[w].local.guard = Token(w, tx[w].step)
             THEN [tx EXCEPT ![w].phase = "mutate"]
             ELSE [tx EXCEPT ![w] = Idle("start")]
    /\ UNCHANGED <<request, store, serial, staleCommit>>

Mutate(w) ==
    /\ tx[w].phase = "mutate"
    /\ LET i == tx[w].step
           more == i < Len(request[w])
           added == IF Statement(w).op = "drop" THEN {}
                    ELSE {[key |-> Statement(w).key, sql |-> Token(w, i)]}
       IN tx' = [tx EXCEPT ![w].local.rows = (@ \ tx[w].old) \cup added,
                           ![w].expected = Apply(@, w, i), ![w].old = {},
                           ![w].step = IF more THEN i + 1 ELSE i,
                           ![w].phase = IF more THEN "bind" ELSE "commit"]
    /\ UNCHANGED <<request, store, serial, staleCommit>>

\* Table creation always conflicts. For an existing table, vary whether
\* competing guard writes conflict. Early conflicts have the same effect as
\* a conflict at commit: discard all changes and retry from a fresh snapshot.
Conflict(w) ==
    /\ tx[w].base.guard # store.guard
    /\ \/ tx[w].base.guard = "absent"
       \/ (DetectGuardConflicts /\ tx[w].local.guard # tx[w].base.guard)

Commit(w) ==
    /\ tx[w].phase = "commit"
    /\ IF Conflict(w)
       THEN /\ tx' = [tx EXCEPT ![w] = Idle("start")]
            /\ UNCHANGED <<store, serial, staleCommit>>
       ELSE /\ tx' = [tx EXCEPT ![w] = Idle("done")]
            /\ LET before == tx[w].base.rows
                   after == tx[w].local.rows
               IN store' = [guard |-> tx[w].local.guard,
                            rows |-> (store.rows \ (before \ after)) \cup (after \ before)]
            /\ staleCommit' = (tx[w].base.guard # serial.guard)
            /\ serial' = [guard |-> Token(w, Len(request[w])), defs |-> Replay(serial.defs, w)]
    /\ UNCHANGED request

Rollback(w) ==
    /\ tx[w].phase \notin {"start", "done"}
    /\ tx' = [tx EXCEPT ![w] = Idle("done")]
    /\ UNCHANGED <<request, store, serial, staleCommit>>

Finished == \A w \in Writers : tx[w].phase = "done"
Next ==
    \/ \E w \in Writers : Start(w) \/ Bind(w) \/ Update(w) \/ Verify(w)
                         \/ Mutate(w) \/ Commit(w) \/ Rollback(w)
    \/ Finished /\ UNCHANGED vars

\* With finite requests and continued execution, conflict retries terminate.
\* Completion includes bind rejection and an explicit ROLLBACK.
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
EventuallyFinished == <>Finished

UniqueDefinitions == \A key \in Keys : Cardinality(Matching(store.rows, key)) <= 1
NoStaleCommit == ~staleCommit
AtomicDefinitions == store.guard = serial.guard /\ store.rows = Rows(serial.defs)
ReadOwnDefinitions == \A w \in Writers : tx[w].local.rows = Rows(tx[w].expected)
VerifiedBeforeMutation ==
    \A w \in Writers : tx[w].phase \in {"mutate", "commit"} =>
                      tx[w].local.guard = Token(w, tx[w].step)
=============================================================================
