----------------------- MODULE DefinitionResolution -----------------------
\* One SQL PREPARE of an unqualified measure view. Two definition tables
\* share an attachment. RESET selects the native catalog. A name can move
\* between native and stored definitions by dropping the native view first.
\* Exclude simultaneous native permanent and configured store collisions.
CONSTANTS RequireRebind, KeepSemanticBody
Stores == {"A", "B"}
Namespaces == Stores \cup {"reset"}
Versions(s) == CASE s = "A" -> {"a0", "a1", "missing"}
                 [] s = "B" -> {"b0", "missing"}
                 [] s = "reset" -> {"native0", "native1", "missing"}

VARIABLES committed, selected, shadow, txn, visible, prepared, execution
Idle == [active |-> FALSE, rows |-> [s \in {} |-> "missing"], dirty |-> FALSE]
NoQuery == [actual |-> "idle", expected |-> "idle"]

Init ==
    /\ selected \in {"A", "reset"}
    /\ committed = [A |-> "a0", B |-> "b0",
                     reset |-> IF selected = "reset" THEN "native0" ELSE "missing"]
    /\ shadow = FALSE
    /\ txn = Idle
    /\ visible = committed
    /\ prepared = [version |-> "none", semantic |-> TRUE]
    /\ execution = NoQuery

\* DefinitionScope reads the caller's transaction and hydrates a fresh
\* namespace. YardstickStoredRelationName does not substitute a stored key
\* when FindNativeEntry sees a temporary view. The session overlay supplies
\* its definition on both the configured and unstored paths.
Hydrate == IF txn.active THEN txn.rows ELSE committed
StoredKey == selected \in Stores /\ ~shadow
Bind == IF StoredKey THEN Hydrate[selected]
        ELSE IF shadow THEN "temp" ELSE Hydrate["reset"]

\* Reference model: maintain the reader's visible rows incrementally on
\* write and transaction events, independently of the binder's row source.
Expected == IF shadow THEN "temp" ELSE visible[selected]

SwitchStore ==
    /\ selected' \in Namespaces
    /\ selected' = "reset" \/ (Hydrate["reset"] = "missing" /\ committed["reset"] = "missing")
    /\ UNCHANGED <<committed, shadow, txn, visible, prepared, execution>>

\* Session TEMP DDL in autocommit. TemporaryViews covers its rollback.
ToggleShadow ==
    /\ ~txn.active
    /\ shadow' = ~shadow
    /\ UNCHANGED <<committed, selected, txn, visible, prepared, execution>>

\* BEGIN followed by first attachment access, when the snapshot is pinned.
BeginRead ==
    /\ ~txn.active
    /\ txn' = [active |-> TRUE, rows |-> committed, dirty |-> FALSE]
    /\ UNCHANGED <<committed, selected, shadow, visible, prepared, execution>>

\* A second connection replaces, drops or recreates the definition. It may
\* commit between binding EXECUTE and returning its result. Exclude writer
\* conflicts here (see DefinitionStore) but allow stale read snapshots.
OtherCommit ==
    /\ ~txn.dirty
    /\ \E s \in Stores : \E v \in Versions(s) :
          /\ committed' = [committed EXCEPT ![s] = v]
          /\ visible' = IF txn.active THEN visible ELSE [visible EXCEPT ![s] = v]
    /\ UNCHANGED <<selected, shadow, txn, prepared, execution>>

LocalWrite ==
    /\ txn.active
    /\ txn.dirty \/ txn.rows = committed
    /\ ~shadow
    /\ \E v \in Versions(selected) :
          /\ txn' = [txn EXCEPT !.dirty = TRUE, !.rows[selected] = v]
          /\ visible' = [visible EXCEPT ![selected] = v]
    /\ UNCHANGED <<committed, selected, shadow, prepared, execution>>

EndRead(commit) ==
    /\ txn.active
    /\ committed' = IF commit /\ txn.dirty THEN txn.rows ELSE committed
    /\ visible' = IF commit /\ txn.dirty THEN visible ELSE committed
    /\ txn' = Idle
    /\ UNCHANGED <<selected, shadow, prepared, execution>>

\* SQL EXECUTE re-plans a copy without changing the original entry.
\* Two failure modes are distinct: skipping the rebind, and rebinding
\* SQL that had already expanded the original measure at PREPARE time.
Prepare ==
    /\ Bind # "missing"
    /\ prepared' = [version |-> Bind, semantic |-> selected \in Stores \/ KeepSemanticBody]
    /\ UNCHANGED <<committed, selected, shadow, txn, visible, execution>>

\* Rebinding even expanded SQL rejects a missing FROM source. If a new
\* definition exists, the old expanded aggregate is still baked into it.
ExecuteVersion ==
    IF ~RequireRebind THEN prepared.version
    ELSE IF prepared.semantic \/ Bind = "missing" THEN Bind ELSE prepared.version

BindExecute ==
    /\ prepared.version # "none"
    /\ execution' = [actual |-> ExecuteVersion, expected |-> Expected]
    /\ UNCHANGED <<committed, selected, shadow, txn, visible, prepared>>

ReturnResult ==
    /\ execution # NoQuery
    /\ execution' = NoQuery
    /\ UNCHANGED <<committed, selected, shadow, txn, visible, prepared>>

Next ==
    \/ OtherCommit
    \/ ReturnResult
    \/ /\ execution = NoQuery
       /\ \/ SwitchStore \/ ToggleShadow \/ BeginRead \/ LocalWrite
          \/ EndRead(TRUE) \/ EndRead(FALSE) \/ Prepare \/ BindExecute

CorrectResolution == execution.actual = execution.expected
=============================================================================
