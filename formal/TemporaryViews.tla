--------------------------- MODULE TemporaryViews ---------------------------
\* DeferredMeasureCatalogState in src/yardstick_extension.cpp. One session,
\* one name, a permanent fallback, two distinguishable simple TEMP versions.
\* Each native view version carries its own measure definition. A value here
\* identifies both the query and its metadata. Ignore OIDs and non-view objects.
\* RetryLocal = TRUE replays even an aborted transaction's own cleanup.
CONSTANTS RetryLocal, ExpireOnRollback

SessionViews == {"plain", "session"}
SimpleViews == {"batch1", "batch2"}
Writes == SessionViews \cup SimpleViews \cup {"absent"}  \* absent = DROP
NoTx == [mode |-> "none", native |-> "none", replay |-> "none",
         shadow |-> "none", sameBatch |-> FALSE, base |-> "none", top |-> "none"]

VARIABLES phase, tx, native, shadow, cleanup, op, outcome, base, top
vars == <<phase, tx, native, shadow, cleanup, op, outcome, base, top>>

\* Independent scope oracle: session DDL changes base, simple declarations
\* change top. Dropping the shadow reveals the permanent view until batch end.
Visible == IF top = "none" THEN base ELSE top
Init ==
    /\ phase = "next" /\ tx = NoTx
    /\ native = "absent" /\ shadow = "none"
    /\ base = "absent" /\ top = "none"
    /\ cleanup = "none" /\ op = "none" /\ outcome = "ok"

\* TransactionBegin checkpoints the outstanding cleanup and the current
\* batch. QueryBegin applies the cleanup in the caller's transaction.
QueryBegin ==
    /\ phase = "next"
    /\ IF tx = NoTx THEN
          \E mode \in {"auto", "explicit"}:
              tx' = [mode |-> mode, native |-> native, replay |-> cleanup,
                     shadow |-> shadow, sameBatch |-> shadow # "none",
                     base |-> base, top |-> top]
       ELSE tx' = tx
    /\ native' = IF cleanup = "none" THEN native ELSE cleanup
    /\ cleanup' = "none" /\ phase' = "bind"
    /\ UNCHANGED <<shadow, op, outcome, base, top>>

\* Binding produces a candidate query. Catalog lookup must still see the
\* old version while this plan is pending, including for plan-only calls.
Bind(action) ==
    /\ phase = "bind"
    /\ action = "consume" => shadow # "none"
    /\ op' = action
    /\ phase' = "execute"
    /\ UNCHANGED <<tx, native, shadow, cleanup, outcome, base, top>>

DiscardPlan ==
    /\ phase = "execute" /\ op \in Writes
    /\ phase' = "finish" /\ op' = "none"
    /\ UNCHANGED <<tx, native, shadow, cleanup, outcome, base, top>>

\* A recoverable failure leaves the transaction usable. Invalidation skips
\* the next cleanup and forces rollback, even if the caller requests COMMIT.
Execute(result) ==
    /\ phase = "execute"
    /\ result = "invalid" => tx.mode = "explicit"
    /\ outcome' = result
    \* Capture the pre-DDL version on the first simple declaration. Later
    \* replacements in this batch keep the same restoration target.
    /\ shadow' = IF op \in SimpleViews /\ shadow = "none" THEN native ELSE shadow
    /\ native' = IF result = "ok" /\ op \in Writes THEN op ELSE native
    /\ LET writesBase == op \in SessionViews \/ (op = "absent" /\ top = "none")
       IN /\ base' = IF result = "ok" /\ writesBase THEN op ELSE base
          /\ top' = IF result # "ok" \/ writesBase \/ op = "consume" THEN "none" ELSE op
    /\ phase' = "finish"
    /\ UNCHANGED <<tx, cleanup, op>>

\* A transaction command can occur inside a batch. Autocommit calls its
\* transaction callback before QueryEnd. A read-only query can also commit
\* directly at the bind boundary without altering the view.
ResetTransaction ==
    /\ tx' = NoTx
    /\ phase' = IF phase = "finish" THEN "settled" ELSE "next"
    /\ UNCHANGED <<op, outcome>>

Commit ==
    /\ phase = "bind" \/ (phase = "finish" /\ tx.mode = "auto" /\ outcome = "ok")
    /\ ResetTransaction
    /\ UNCHANGED <<cleanup, native, shadow, base, top>>

Rollback ==
    /\ (phase = "bind" /\ tx.mode = "explicit") \/ phase = "invalid"
        \/ (phase = "finish" /\ tx.mode = "auto" /\ outcome # "ok")
    /\ ResetTransaction
    /\ native' = tx.native /\ base' = tx.base
    /\ top' = IF tx.sameBatch THEN tx.top ELSE "none"
    \* Restore the transaction checkpoint. A previously committed simple
    \* view is still usable by its batch. If the batch ended during the
    \* transaction, restore the underlying session view instead.
    /\ LET expired == tx.shadow # "none" /\ ~tx.sameBatch
           \* Negative control: eagerly clean up a committed producer on
           \* explicit rollback even though its batch still has a consumer.
           early == ExpireOnRollback /\ tx.sameBatch /\ phase = "bind" /\ native # tx.native
       IN /\ shadow' = IF expired \/ early THEN "none" ELSE tx.shadow
          /\ cleanup' = IF expired \/ early THEN tx.shadow ELSE tx.replay

\* A successful final session replacement supersedes the shadow. An error
\* or final consumer queues restoration in the next valid transaction.
QueryEnd ==
    /\ phase = "settled" \/ (phase = "finish" /\ tx.mode = "explicit")
    /\ LET close == outcome # "ok" \/ op = "consume" \/ op \in SessionViews
           restore == shadow # "none" /\ (outcome # "ok" \/ op = "consume")
       IN /\ cleanup' = IF restore THEN shadow ELSE cleanup
          /\ shadow' = IF close THEN "none" ELSE shadow
          /\ tx' = IF tx = NoTx THEN NoTx ELSE
                    [tx EXCEPT !.sameBatch = @ /\ ~close,
                               !.replay = IF RetryLocal /\ restore THEN shadow ELSE @]
    /\ phase' = IF outcome = "invalid" THEN "invalid" ELSE "next"
    /\ op' = "none" /\ outcome' = "ok"
    /\ top' = IF outcome # "ok" THEN "none" ELSE top
    /\ UNCHANGED <<native, base>>

Next ==
    \/ QueryBegin
    \/ \E action \in Writes \cup {"consume"} : Bind(action)
    \/ \E result \in {"ok", "error", "invalid"} : Execute(result)
    \/ DiscardPlan \/ Commit \/ Rollback \/ QueryEnd

\* Assume continued queries, callback progress and eventual success of
\* recurring commit opportunities. Idle sessions need not run cleanup.
Spec == Init /\ [][Next]_vars /\ WF_vars(Next) /\ SF_vars(Commit)

SessionRestored ==
    /\ phase = "next" /\ shadow # "none" => shadow = base
    /\ phase = "next" /\ shadow = "none" /\ cleanup = "none" => native = base

\* "Overlay" is the reference scoping rule (top over base), independent of
\* the native catalog implementation. Check both sides of plan construction.
CatalogMatchesOverlay == phase \in {"bind", "execute"} => native = Visible
CleanupProgress == (cleanup # "none") ~> (cleanup = "none" /\ tx.replay = "none")
=============================================================================
