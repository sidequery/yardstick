--------------------------- MODULE TemporaryViews ---------------------------
\* DeferredMeasureCatalogState in src/yardstick_extension.cpp. One session,
\* one name, a permanent fallback, two distinguishable simple TEMP versions.
\* Observe view definitions, abstract away OIDs and non-view objects.
\* RetryLocal = TRUE replays even an aborted transaction's own cleanup.
CONSTANTS RetryLocal, ExpireOnRollback

SessionViews == {"plain", "session"}
SimpleViews == {"batch1", "batch2"}
Writes == SessionViews \cup SimpleViews \cup {"absent"}  \* absent = DROP
NoShadow == [overlay |-> "none", native |-> "none"]
NoTx == [mode |-> "none", native |-> "none", replay |-> "none",
         shadow |-> NoShadow, sameBatch |-> FALSE, base |-> "none", top |-> "none"]

VARIABLES phase, tx, native, overlay, pending, undo, shadow, cleanup, op, outcome,
          base, top
vars == <<phase, tx, native, overlay, pending, undo, shadow, cleanup, op, outcome,
          base, top>>

\* Independent scope oracle: session DDL changes base, simple declarations
\* change top. Dropping the shadow reveals the permanent view until batch end.
Visible == IF top = "none" THEN base ELSE top
Init ==
    /\ phase = "next" /\ tx = NoTx
    /\ native = "absent" /\ overlay = "absent"
    /\ base = "absent" /\ top = "none"
    /\ pending = "none" /\ undo = "none" /\ shadow = NoShadow
    /\ cleanup = "none" /\ op = "none" /\ outcome = "ok"

\* TransactionBegin checkpoints the outstanding cleanup and the current
\* batch. QueryBegin applies the cleanup in the caller's transaction.
QueryBegin ==
    /\ phase = "next"
    /\ IF tx = NoTx THEN
          \E mode \in {"auto", "explicit"}:
              tx' = [mode |-> mode, native |-> native, replay |-> cleanup,
                     shadow |-> shadow, sameBatch |-> shadow # NoShadow,
                     base |-> base, top |-> top]
       ELSE tx' = tx
    /\ native' = IF cleanup = "none" THEN native ELSE cleanup
    /\ cleanup' = "none" /\ phase' = "bind"
    /\ UNCHANGED <<overlay, pending, undo, shadow, op, outcome, base, top>>

\* BeginTemporaryCreate captures the value immediately before the first
\* simple declaration. Replacements in that batch reuse the same snapshot.
Bind(action) ==
    /\ phase = "bind"
    /\ action = "consume" => shadow # NoShadow
    /\ op' = action
    /\ shadow' = IF action \in SimpleViews /\ shadow = NoShadow
                 THEN [overlay |-> overlay, native |-> native] ELSE shadow
    /\ pending' = IF action \in Writes THEN overlay ELSE "none"
    /\ undo' = IF action \in Writes /\ undo = "none" THEN overlay ELSE undo
    /\ overlay' = IF action \in Writes THEN action ELSE overlay
    /\ phase' = "execute"
    /\ UNCHANGED <<tx, native, cleanup, outcome, base, top>>

\* A recoverable failure leaves the transaction usable. Invalidation skips
\* the next cleanup and forces rollback, even if the caller requests COMMIT.
Execute(result) ==
    /\ phase = "execute"
    /\ result = "invalid" => tx.mode = "explicit"
    /\ outcome' = result
    /\ native' = IF result = "ok" /\ op \in Writes THEN op ELSE native
    /\ LET writesBase == op \in SessionViews \/ (op = "absent" /\ top = "none")
       IN /\ base' = IF result = "ok" /\ writesBase THEN op ELSE base
          /\ top' = IF result # "ok" \/ writesBase \/ op = "consume" THEN "none" ELSE op
    /\ phase' = "finish"
    /\ UNCHANGED <<tx, overlay, pending, undo, shadow, cleanup, op>>

\* A transaction command can occur inside a batch. Autocommit calls its
\* transaction callback before QueryEnd. A read-only query can also commit
\* directly at the bind boundary without altering the view.
ResetTransaction ==
    /\ tx' = NoTx /\ pending' = "none" /\ undo' = "none"
    /\ phase' = IF phase = "finish" THEN "settled" ELSE "next"
    /\ UNCHANGED <<op, outcome>>

Commit ==
    /\ phase = "bind" \/ (phase = "finish" /\ tx.mode = "auto" /\ outcome = "ok")
    /\ ResetTransaction
    /\ UNCHANGED <<cleanup, native, overlay, shadow, base, top>>

Rollback ==
    /\ (phase = "bind" /\ tx.mode = "explicit") \/ phase = "invalid"
        \/ (phase = "finish" /\ tx.mode = "auto" /\ outcome # "ok")
    /\ ResetTransaction
    /\ native' = tx.native /\ base' = tx.base
    /\ top' = IF tx.sameBatch THEN tx.top ELSE "none"
    \* Restore the transaction checkpoint. A previously committed simple
    \* view is still usable by its batch. If the batch ended during the
    \* transaction, restore the underlying session view instead.
    /\ LET expired == tx.shadow # NoShadow /\ ~tx.sameBatch
           \* Negative control: eagerly clean up a committed producer on
           \* explicit rollback even though its batch still has a consumer.
           early == ExpireOnRollback /\ tx.sameBatch /\ phase = "bind" /\ undo # "none"
           previous == IF undo = "none" THEN overlay ELSE undo
       IN /\ shadow' = IF expired \/ early THEN NoShadow ELSE tx.shadow
          /\ cleanup' = IF expired \/ early THEN tx.shadow.native ELSE tx.replay
          /\ overlay' = IF expired THEN tx.shadow.overlay ELSE previous

\* Session replacements here are the last statement of their batch. On
\* error, restoring the shadow takes precedence over the statement snapshot.
QueryEnd ==
    /\ phase = "settled" \/ (phase = "finish" /\ tx.mode = "explicit")
    /\ LET close == outcome # "ok" \/ op = "consume" \/ op \in SessionViews
           restore == shadow # NoShadow /\ (outcome # "ok" \/ op = "consume")
           previous == IF outcome # "ok" /\ pending # "none" THEN pending ELSE overlay
       IN /\ overlay' = IF restore THEN shadow.overlay ELSE previous
          /\ cleanup' = IF restore THEN shadow.native ELSE cleanup
          /\ shadow' = IF close THEN NoShadow ELSE shadow
          /\ tx' = IF tx = NoTx THEN NoTx ELSE
                    [tx EXCEPT !.sameBatch = @ /\ ~close,
                               !.replay = IF RetryLocal /\ restore THEN shadow.native ELSE @]
    /\ phase' = IF outcome = "invalid" THEN "invalid" ELSE "next"
    /\ pending' = "none" /\ op' = "none" /\ outcome' = "ok"
    /\ top' = IF outcome # "ok" THEN "none" ELSE top
    /\ UNCHANGED <<native, undo, base>>

Next ==
    \/ QueryBegin
    \/ \E action \in Writes \cup {"consume"} : Bind(action)
    \/ \E result \in {"ok", "error", "invalid"} : Execute(result)
    \/ Commit \/ Rollback \/ QueryEnd

\* Assume continued queries, callback progress and eventual success of
\* recurring commit opportunities. Idle sessions need not run cleanup.
Spec == Init /\ [][Next]_vars /\ WF_vars(Next) /\ SF_vars(Commit)

SessionRestored == phase \in {"next", "bind"} => overlay = Visible
CatalogMatchesOverlay == phase = "bind" => native = overlay
CleanupProgress == (cleanup # "none") ~> (cleanup = "none" /\ tx.replay = "none")
=============================================================================
