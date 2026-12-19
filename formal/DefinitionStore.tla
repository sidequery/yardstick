-------------------------- MODULE DefinitionStore --------------------------
EXTENDS FiniteSets, Naturals

\* One managed DDL operation per writer, with retries in fresh transactions.
\* Keys stand for case-folded (catalog, schema, name) tuples. Each writer
\* commits at most once, so its name represents both a fresh UUID and a
\* distinguishable SQL definition. No external writes or malformed rows.
CONSTANT DetectGuardConflicts
Writers == {"A", "B"}
Keys == {"sales", "cost"}
Commands == [key : Keys, op : {"create", "replace", "drop"}]
Seed == [key |-> "sales", sql |-> "original"]

VARIABLES request, store, tx, serial, staleCommit
vars == <<request, store, tx, serial, staleCommit>>

\* Rows have distinct identities. Concurrent inserts must be able to create
\* duplicates even though TLA+ sets collapse equal elements.
Matching(rows, key) == {r \in rows : r.key = key}
NewRows(w) == IF request[w].op = "drop" THEN {}
              ELSE {[key |-> request[w].key, sql |-> w]}

Idle(phase) == [phase |-> phase, base |-> "", local |-> "", old |-> {}, added |-> {}]
Init ==
    /\ request \in [Writers -> Commands]
    /\ store \in {[guard |-> "absent", rows |-> {}],
                  [guard |-> "legacy", rows |-> {Seed}],
                  [guard |-> "seed",   rows |-> {Seed}]}
    /\ tx = [w \in Writers |-> Idle("bind")]
    /\ serial = store
    /\ staleCommit = FALSE

\* Isolate the dependency on guard conflicts. These two INSERTs target
\* distinct physical rows, so no other write/write conflict can save us.
RacingInserts ==
    /\ Init
    /\ store.guard = "seed"
    /\ \A w \in Writers : request[w] = [key |-> "cost", op |-> "create"]

\* BindYardstickDefinitionStatement: CREATE TABLE IF NOT EXISTS AS SELECT
\* creates the initial guard transaction-locally. It cannot repair a legacy
\* table. An existing key binds REPLACE to UPDATE, an absent one to INSERT.
Bind(w) ==
    LET old == Matching(store.rows, request[w].key)
        op == request[w].op
        reject == \/ store.guard = "legacy"
                  \/ (op = "drop" /\ old = {})
                  \/ (op = "create" /\ old # {})
        guard == IF store.guard = "absent" THEN "seed" ELSE store.guard
    IN  /\ tx[w].phase = "bind"
        /\ tx' = [tx EXCEPT ![w] =
                   IF reject THEN Idle("done")
                   ELSE [phase |-> "update", base |-> store.guard,
                         local |-> guard, old |-> old, added |-> {}]]
        /\ UNCHANGED <<request, store, serial, staleCommit>>

\* DefinitionWriteSource: an UPDATE predicated on the observed UUID can
\* match the transaction snapshot or affect zero rows after a concurrent
\* commit. The following SELECT is rebound and reads our own writes.
Update(w) ==
    /\ tx[w].phase = "update"
    /\ \E token \in IF tx[w].base \in {store.guard, "absent"}
                     THEN {w} ELSE {w, tx[w].local} :
           tx' = [tx EXCEPT ![w].phase = "verify", ![w].local = token]
    /\ UNCHANGED <<request, store, serial, staleCommit>>

Verify(w) ==
    /\ tx[w].phase = "verify"
    /\ tx' = IF tx[w].local = w THEN [tx EXCEPT ![w].phase = "mutate"]
             ELSE [tx EXCEPT ![w] = Idle("bind")]
    /\ UNCHANGED <<request, store, serial, staleCommit>>

Mutate(w) ==
    /\ tx[w].phase = "mutate"
    /\ tx' = [tx EXCEPT ![w].added = NewRows(w), ![w].phase = "commit"]
    /\ UNCHANGED <<request, store, serial, staleCommit>>

\* The backend atomically publishes a write set or discards it. Concurrent
\* creation of the same physical table always conflicts. For an existing
\* table, vary whether competing writes to the guard conflict at commit.
\* Earlier write conflicts have the same durable outcome as aborting here.
Conflict(w) ==
    /\ tx[w].base # store.guard
    /\ \/ tx[w].base = "absent"
       \/ (DetectGuardConflicts /\ tx[w].local # tx[w].base)

Commit(w) ==
    /\ tx[w].phase = "commit"
    /\ IF Conflict(w)
       THEN /\ tx' = [tx EXCEPT ![w] = Idle("bind")]
            /\ UNCHANGED <<store, serial, staleCommit>>
       ELSE /\ tx' = [tx EXCEPT ![w] = Idle("done")]
            /\ store' = [guard |-> tx[w].local,
                         rows |-> (store.rows \ tx[w].old) \cup tx[w].added]
            /\ staleCommit' = (tx[w].base # serial.guard)
            \* Independent sequential oracle uses the current committed key,
            \* never the old row identities captured by the binding.
            /\ serial' = [guard |-> w,
                          rows |-> (serial.rows \ Matching(serial.rows, request[w].key))
                                   \cup NewRows(w)]
    /\ UNCHANGED request

Rollback(w) ==
    /\ tx[w].phase \in {"update", "verify", "mutate", "commit"}
    /\ tx' = [tx EXCEPT ![w] = Idle("done")]
    /\ UNCHANGED <<request, store, serial, staleCommit>>

Finished == \A w \in Writers : tx[w].phase = "done"
Next ==
    \/ \E w \in Writers : Bind(w) \/ Update(w) \/ Verify(w) \/ Mutate(w)
                         \/ Commit(w) \/ Rollback(w)
    \/ Finished /\ UNCHANGED vars

\* With finite requests and continued execution, conflict retries terminate.
\* Completion includes bind rejection and an explicit ROLLBACK.
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
EventuallyFinished == <>Finished

UniqueDefinitions == \A key \in Keys : Cardinality(Matching(store.rows, key)) <= 1
NoStaleCommit == ~staleCommit
AtomicDefinitions == store = serial
VerifiedBeforeMutation ==
    \A w \in Writers : tx[w].phase \in {"mutate", "commit"} => tx[w].local = w
=============================================================================
