----------------------- MODULE DefinitionResolution -----------------------
\* One SQL PREPARE of an unqualified measure view. Two definition tables
\* share an attachment and hold distinguishable definitions of the same
\* name. There is no same-name native permanent view. RESET must therefore
\* see either the session TEMP view or a binding error, never a stored row.
CONSTANT RequireRebind
Stores == {"A", "B"}
Versions(s) == IF s = "A" THEN {"a0", "a1", "missing"} ELSE {"b0", "missing"}

VARIABLES committed, selected, shadow, txn, visible, prepared, execution
Idle == [active |-> FALSE, rows |-> [s \in {} |-> "missing"], dirty |-> FALSE]
NoQuery == [actual |-> "idle", expected |-> "idle"]

Init ==
    /\ committed = [s \in Stores |-> IF s = "A" THEN "a0" ELSE "b0"]
    /\ selected = "A"
    /\ shadow = FALSE
    /\ txn = Idle
    /\ visible = committed
    /\ prepared = "none"
    /\ execution = NoQuery

\* DefinitionScope reads the caller's transaction and hydrates a fresh
\* namespace. YardstickStoredRelationName does not substitute a stored key
\* when FindNativeEntry sees a temporary view. The session overlay supplies
\* its definition on both the configured and unstored paths.
Hydrate == IF txn.active THEN txn.rows ELSE committed
StoredKey == selected \in Stores /\ ~shadow
Bind == IF StoredKey THEN Hydrate[selected]
        ELSE IF shadow THEN "temp" ELSE "missing"

\* Reference model: maintain the reader's visible rows incrementally on
\* write and transaction events, independently of the binder's row source.
Expected == CASE shadow -> "temp"
              [] ~shadow /\ selected = "reset" -> "missing"
              [] OTHER -> visible[selected]

SwitchStore ==
    /\ selected' \in Stores \cup {"reset"}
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
    /\ selected \in Stores /\ ~shadow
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

\* PREPARE is routed through YardstickDefinitionStatement while configured.
\* DuckDB's SQL EXECUTE re-plans a copy without changing the original
\* entry. The negative control suppresses always_require_rebind, allowing
\* reuse without other invalidation (e.g. definition DML).
Prepare ==
    /\ selected \in Stores
    /\ Bind # "missing"
    /\ prepared' = Bind
    /\ UNCHANGED <<committed, selected, shadow, txn, visible, execution>>

BindExecute ==
    /\ prepared # "none"
    /\ execution' = [actual |-> IF RequireRebind THEN Bind ELSE prepared,
                     expected |-> Expected]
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
