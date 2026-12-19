--------------------------- MODULE TemporaryViews ---------------------------
EXTENDS Naturals, Sequences

\* DeferredMeasureCatalogState in src/yardstick_extension.cpp. One connection,
\* one name with a permanent fallback. "absent" reveals it, "plain" masks it,
\* "session" is a header/star measure and "batch" is a simple TEMP measure.
\* Compare definition contents. Ignore OIDs, conflicting non-view objects,
\* invalidated transactions, and transaction control inside a two-query batch.
\* RetryLocal = TRUE replays even the aborted transaction's own cleanups.
CONSTANT RetryLocal

SessionValues == {"absent", "plain", "session"}
Writes == SessionValues \cup {"batch"}  \* absent = DROP
NoBatch == [overlay |-> "none", native |-> "none"]
NoTx == [mode |-> "none", native |-> "none", desired |-> "none"]

VARIABLES phase, tx, desired, native, overlay, pending, undo, batch, queue, op, ok
vars == <<phase, tx, desired, native, overlay, pending, undo, batch, queue, op, ok>>

\* desired is the reference session state, changed only by successful session
\* DDL and transaction rollback. native is DuckDB's transactional TEMP catalog.
Init ==
    /\ phase = "next" /\ tx = NoTx
    /\ desired = "absent" /\ native = "absent" /\ overlay = "absent"
    /\ pending = "none" /\ undo = "none" /\ batch = NoBatch
    /\ queue = <<>> /\ op = "none" /\ ok = TRUE

\* QueryBegin applies outstanding snapshots in order before the binder runs.
\* With one view name, only the final unapplied snapshot determines the value.
\* Each cleanup remembers if it originated in the still-open transaction.
QueryBegin ==
    /\ phase = "next"
    /\ IF tx = NoTx THEN
          \E mode \in (IF batch = NoBatch THEN {"auto", "explicit"} ELSE {"auto"}):
              tx' = [mode |-> mode, native |-> native, desired |-> desired]
       ELSE tx' = tx
    /\ LET todo == SelectSeq(queue, LAMBDA c : ~c.applied)
       IN native' = IF todo = <<>> THEN native ELSE todo[Len(todo)].view
    /\ queue' = [i \in DOMAIN queue |-> [queue[i] EXCEPT !.applied = TRUE]]
    /\ phase' = "bind"
    /\ UNCHANGED <<desired, overlay, pending, undo, batch, op, ok>>

\* EnterTemporaryBatch and BeginTemporaryChange. An explicit transaction can
\* contain multiple batches. Bound the outstanding cleanup queue to two.
Bind(action) ==
    /\ phase = "bind"
    /\ IF batch # NoBatch THEN action = "consume"
       ELSE action \in Writes /\ (action # "batch" \/ Len(queue) < 2)
    /\ op' = action
    /\ batch' = IF action = "batch" THEN [overlay |-> overlay, native |-> native]
                ELSE batch
    /\ pending' = IF action \in Writes THEN overlay ELSE "none"
    /\ undo' = IF action \in Writes /\ undo = "none" THEN overlay ELSE undo
    /\ overlay' = IF action \in Writes THEN action ELSE overlay
    /\ phase' = "execute"
    /\ UNCHANGED <<tx, desired, native, queue, ok>>

\* A failed statement leaves no native DDL effects. An explicit transaction
\* may continue after a recoverable error or roll back on its next query.
Execute(success) ==
    /\ phase = "execute"
    /\ ok' = success
    /\ native' = IF success /\ op \in Writes THEN op ELSE native
    /\ desired' = IF success /\ op \in SessionValues THEN op ELSE desired
    /\ phase' = "finish"
    /\ UNCHANGED <<tx, overlay, pending, undo, batch, queue, op>>

\* Explicit COMMIT / ROLLBACK or a successful read-only autocommit query at
\* the bind boundary. For autocommit DDL the callback precedes QueryEnd.
AtBoundary == phase = "bind" /\ batch = NoBatch
ResetTransaction ==
    /\ tx' = NoTx /\ pending' = "none" /\ undo' = "none"
    /\ phase' = IF AtBoundary THEN "next" ELSE "settled"
    /\ UNCHANGED <<batch, op, ok>>

Commit ==
    /\ AtBoundary \/ (phase = "finish" /\ tx.mode = "auto" /\ ok)
    /\ ResetTransaction
    /\ queue' = SelectSeq(queue, LAMBDA c : ~c.applied)
    /\ UNCHANGED <<desired, native, overlay>>

Rollback ==
    /\ (AtBoundary /\ tx.mode = "explicit")
        \/ (phase = "finish" /\ tx.mode = "auto" /\ ~ok)
    /\ ResetTransaction
    /\ native' = tx.native /\ desired' = tx.desired
    /\ overlay' = IF undo = "none" THEN overlay ELSE undo
    \* Retrying a cleanup inherited from a previous commit is necessary.
    \* Retrying a snapshot created inside the aborted transaction may restore
    \* a view whose creation has just been rolled back.
    /\ LET replay == SelectSeq(queue, LAMBDA c : RetryLocal \/ ~c.local)
       IN queue' = [i \in DOMAIN replay |->
                      [replay[i] EXCEPT !.applied = FALSE, !.local = FALSE]]

\* QueryEnd and RestoreTemporaryBatch. Fold the error cleanup from the bind
\* catch or rollback callback into this step. No new query can observe the gap.
QueryEnd ==
    /\ phase = "settled" \/ (phase = "finish" /\ tx.mode = "explicit")
    /\ LET restore == batch # NoBatch /\ (~ok \/ op = "consume")
           afterError == IF ~ok /\ pending # "none" THEN pending ELSE overlay
       IN /\ overlay' = IF restore THEN batch.overlay ELSE afterError
          /\ queue' = IF restore THEN Append(queue,
                       [view |-> batch.native, applied |-> FALSE, local |-> tx.mode = "explicit"])
                      ELSE queue
          /\ batch' = IF restore THEN NoBatch ELSE batch
    /\ phase' = "next" /\ pending' = "none" /\ op' = "none" /\ ok' = TRUE
    /\ UNCHANGED <<tx, desired, native, undo>>

Next ==
    \/ QueryBegin
    \/ \E action \in Writes \cup {"consume"} : Bind(action)
    \/ \E success \in BOOLEAN : Execute(success)
    \/ Commit \/ Rollback \/ QueryEnd

\* Assume the connection continues issuing queries, callbacks progress and
\* recurring opportunities to commit eventually succeed. Idle sessions and
\* perpetual rollbacks cannot guarantee that cleanup will be retired.
Spec == Init /\ [][Next]_vars /\ WF_vars(Next) /\ SF_vars(Commit)

SessionRestored ==
    phase \in {"next", "bind"} =>
        overlay = (IF batch = NoBatch THEN desired ELSE "batch")

CatalogMatchesOverlay == phase = "bind" => native = overlay
CleanupProgress == (queue # <<>>) ~> (queue = <<>>)
=============================================================================
