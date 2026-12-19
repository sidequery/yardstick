------------------------- MODULE CatalogIsolation -------------------------
EXTENDS FiniteSets, Naturals

\* Historical comparison of the two in-memory map protocols. See
\* CatalogLifecycle for native version ownership and non-atomic callbacks.
\* DuckDB 2.0 deferred binding, yardstick_definition_table unset. Excludes
\* parser-only paths, earlier DuckDB releases and temporary shadows. Each
\* transaction may replace one of two existing views, preserving its schema
\* (e.g. a column list over SELECT *, SUM(...) AS MEASURE m). Distinct names
\* exercise commit merging, and the same name exercises native conflicts.
\* PrivateCatalog = FALSE reproduces the old process-global mutation path.
CONSTANT PrivateCatalog
Clients == {"A", "B"}
Names == {"v", "w"}
Versions == Clients \cup {"original"}
Original == [k \in Names |-> "original"]

\* committed and snapshot model the native catalog. Begin includes the first
\* deferred semantic access. We assume a matching native snapshot is pinned
\* there and native commit + its extension callback are atomic. The real
\* callback gap and earlier native-only snapshot acquisition are outside this
\* model. Assume a single native writer per name and stale-write rejection.
\* metadata models the Rust MEASURE_VIEWS map, local the private namespaces.
VARIABLES committed, snapshot, metadata, local, target, saved, phase, observation
vars == <<committed, snapshot, metadata, local, target, saved, phase, observation>>

Writers(k) == {c \in Clients : phase[c] = "applied" /\ target[c] = k}
Lookup(c, k) == IF PrivateCatalog THEN local[c][k] ELSE metadata[k]
Terminal == {"committed", "failed", "conflict", "rolled back"}
Idle == \A c \in Clients : phase[c] \in ({"new"} \cup Terminal)
Finished == \A c \in Clients : phase[c] \in Terminal

Init ==
    /\ committed = Original
    /\ metadata = committed
    /\ phase = [c \in Clients |-> "new"]
    /\ snapshot = [c \in Clients |-> Original]
    /\ local = snapshot
    /\ target = [c \in Clients |-> "none"]
    /\ saved = [c \in Clients |-> "original"]
    /\ observation = [actual |-> "original", expected |-> "original", dirty |-> FALSE]

Begin(c) ==
    /\ phase[c] = "new"
    /\ phase' = [phase EXCEPT ![c] = "open"]
    /\ snapshot' = [snapshot EXCEPT ![c] = committed]
    /\ local' = IF PrivateCatalog THEN [local EXCEPT ![c] = metadata] ELSE local
    /\ UNCHANGED <<committed, metadata, target, saved, observation>>

\* The AGGREGATE lowerer should see its own edits over its original snapshot.
Read(c, k) ==
    /\ phase[c] \in {"open", "applied"}
    /\ observation' = [actual |-> Lookup(c, k),
                       expected |-> IF c \in Writers(k) THEN c ELSE snapshot[c][k],
                       dirty |-> Lookup(c, k) \in (Writers(k) \ {c})]
    /\ UNCHANGED <<committed, snapshot, metadata, local, target, saved, phase>>

\* Select the target of BindDeferredMeasureStatement. Only the old path
\* saves a per-view undo entry. Both call process_create_view to register
\* the measure before binder->Bind.
Save(c, k) ==
    /\ phase[c] = "open"
    /\ target' = [target EXCEPT ![c] = k]
    /\ saved' = IF PrivateCatalog THEN saved ELSE [saved EXCEPT ![c] = metadata[k]]
    /\ phase' = [phase EXCEPT ![c] = "saved"]
    /\ UNCHANGED <<committed, snapshot, metadata, local, observation>>

Stage(c) ==
    /\ phase[c] = "saved"
    /\ local' = IF PrivateCatalog THEN [local EXCEPT ![c][target[c]] = c] ELSE local
    /\ metadata' = IF PrivateCatalog THEN metadata ELSE [metadata EXCEPT ![target[c]] = c]
    /\ phase' = [phase EXCEPT ![c] = "binding"]
    /\ UNCHANGED <<committed, snapshot, target, saved, observation>>

\* Native checks after lowering affect only the target view.
Conflict(c) ==
    LET k == target[c] IN Writers(k) # {} \/ snapshot[c][k] # committed[k]
Apply(c) ==
    /\ phase[c] = "binding"
    /\ ~Conflict(c)
    /\ phase' = [phase EXCEPT ![c] = "applied"]
    /\ UNCHANGED <<committed, snapshot, metadata, local, target, saved, observation>>

\* Fold rollback after an error into the failing statement. Private edits
\* are discarded. The old path restored the saved entry in the global map.
Restore(c, outcome) ==
    /\ metadata' = IF PrivateCatalog THEN metadata ELSE [metadata EXCEPT ![target[c]] = saved[c]]
    /\ local' = [local EXCEPT ![c] = Original]
    /\ phase' = [phase EXCEPT ![c] = outcome]
    /\ UNCHANGED <<committed, snapshot, target, saved, observation>>

WriteConflict(c) == phase[c] = "binding" /\ Conflict(c) /\ Restore(c, "conflict")
BindFailure(c) == phase[c] = "binding" /\ ~Conflict(c) /\ Restore(c, "failed")
Rollback(c) == phase[c] = "applied" /\ Restore(c, "rolled back")

\* The callback merges only changed keys under the mutex. With one successful
\* DDL statement, the write set is {target[c]}. Read-only commit publishes
\* nothing. The old path freed its snapshot without republishing.
Commit(c) ==
    /\ phase[c] \in {"open", "applied"}
    /\ committed' = IF phase[c] = "applied" THEN [committed EXCEPT ![target[c]] = c] ELSE committed
    /\ metadata' = IF PrivateCatalog /\ phase[c] = "applied"
                   THEN [metadata EXCEPT ![target[c]] = local[c][target[c]]]
                   ELSE metadata
    /\ local' = [local EXCEPT ![c] = Original]
    /\ phase' = [phase EXCEPT ![c] = "committed"]
    /\ UNCHANGED <<snapshot, target, saved, observation>>

Next ==
    \/ \E c \in Clients :
        \/ Begin(c) \/ Stage(c) \/ Apply(c)
        \/ \E k \in Names : Read(c, k) \/ Save(c, k)
        \/ WriteConflict(c) \/ BindFailure(c) \/ Rollback(c) \/ Commit(c)
    \/ Finished /\ UNCHANGED vars

TypeOK ==
    /\ phase \in [Clients -> {"new", "open", "saved", "binding", "applied"} \cup Terminal]
    /\ committed \in [Names -> Versions] /\ metadata \in [Names -> Versions]
    /\ local \in [Clients -> [Names -> Versions]]
    /\ snapshot \in [Clients -> [Names -> Versions]]
    /\ target \in [Clients -> Names \cup {"none"}]
    /\ saved \in [Clients -> Versions]
    /\ observation \in [actual : Versions, expected : Versions, dirty : BOOLEAN]

SingleNativeWriter == \A k \in Names : Cardinality(Writers(k)) <= 1
NoDirtyReads == ~observation.dirty
SnapshotReads == observation.actual = observation.expected
CommittedOnly == metadata = committed
ConsistentAtRest == Idle => metadata = committed

\* Isolate the native write-conflict case from two failed binders that
\* restore out of order, which also violates ConsistentAtRest.
CommitSurvivesConflict ==
    (Finished /\ committed # Original /\ (\E c \in Clients : phase[c] = "conflict"))
    => metadata = committed
=============================================================================
