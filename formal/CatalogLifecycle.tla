------------------------- MODULE CatalogLifecycle -------------------------
EXTENDS Naturals, FiniteSets, Sequences

\* DuckDB 2.0, one attachment, two existing permanent measure views. Each
\* connection runs one transaction and attempts up to two changes (CREATE
\* OR REPLACE or DROP). A deleted revision still participates in conflicts.
\* A version number identifies both a native view revision
\* and the expression that should be bound for it. Version 0 is the seed.
\* NativeMetadata = FALSE models d6c0321's independent callback-published map.
CONSTANT NativeMetadata
Clients == 1..2
Names == {"v", "w"}
Versions == 0..4
Absent == 5
Definitions == Versions \cup {Absent}
InitialViews == [k \in Names |-> [revision |-> 0, deleted |-> FALSE, definition |-> 0]]
Expected(views) == [k \in Names |-> IF views[k].deleted THEN Absent ELSE views[k].revision]
Attached(views) == [k \in Names |-> views[k].definition]
Merge(base, changes, keys) == [k \in Names |-> IF k \in keys THEN changes[k] ELSE base[k]]

\* Independent oracle: replay the ordered successful DDL statements at
\* native commit, without using the implementation's writes set or metadata.
RECURSIVE Replay(_, _)
Replay(base, log) ==
    IF log = <<>> THEN base
    ELSE Replay([base EXCEPT ![Head(log).key] = Head(log).value], Tail(log))

\* Native catalog entries own their definitions. The model assumes lossless
\* encoding and correct qualified-name lookup. It excludes TEMP shadows,
\* prepared plans, configured stores, restarts and other parser paths.
VARIABLES native, published, tx, oracle
vars == <<native, published, tx, oracle>>
Empty == [phase |-> "new", visible |-> InitialViews, local |-> Attached(InitialViews),
          writes |-> {}, attempts |-> 0, key |-> "none", pending |-> 0, log |-> <<>>]
Done == [Empty EXCEPT !.phase = "done"]
Active == {"bound", "binding"}
Writers(k) == {c \in Clients : tx[c].phase \in Active /\ k \in tx[c].writes}
Callbacks == {c \in Clients : tx[c].phase = "callback"}
Finished == \A c \in Clients : tx[c].phase = "done"
Lookup(views) == IF NativeMetadata THEN Attached(views) ELSE published

Init ==
    /\ native = InitialViews
    /\ published = Attached(InitialViews)
    /\ oracle = Expected(InitialViews)
    /\ tx = [c \in Clients |-> Empty]

\* MetaTransaction::GetTransaction can pin the attachment on an ordinary
\* SELECT (or at BEGIN in immediate mode) well before the first measure.
PinNativeSnapshot(c) ==
    /\ tx[c].phase = "new"
    /\ tx' = [tx EXCEPT ![c].phase = "pinned", ![c].visible = native]
    /\ UNCHANGED <<native, published, oracle>>

\* Binding an AGGREGATE here is an observable read. Between statements
\* local holds the definitions available to this connection's next read.
FirstBind(c) ==
    /\ tx[c].phase = "pinned"
    /\ tx' = [tx EXCEPT ![c].phase = "bound", ![c].local = Lookup(tx[c].visible)]
    /\ UNCHANGED <<native, published, oracle>>

NextRevision(c) == 2 * (c - 1) + tx[c].attempts
Stage(c, k, drop) ==
    /\ tx[c].phase = "bound"
    /\ tx[c].attempts < 2
    /\ ~drop \/ ~tx[c].visible[k].deleted
    /\ tx' = [tx EXCEPT ![c].phase = "binding", ![c].key = k,
                         ![c].attempts = @ + 1, ![c].pending = IF drop THEN Absent ELSE NextRevision(c) + 1]
    /\ UNCHANGED <<native, published, oracle>>

\* CatalogSet::HasConflict rejects another transaction's active writer and
\* a revision committed outside this snapshot. A second write to our own
\* already-modified name is legal.
CanApply(c, k) ==
    \/ k \in tx[c].writes
    \/ Writers(k) = {} /\ tx[c].visible[k].revision = native[k].revision

Apply(c) ==
    LET k == tx[c].key
        entry == [revision |-> NextRevision(c), deleted |-> tx[c].pending = Absent,
                  definition |-> tx[c].pending]
    IN
    /\ tx[c].phase = "binding"
    /\ CanApply(c, k)
    /\ tx' = [tx EXCEPT ![c].phase = "bound", ![c].visible[k] = entry,
                         ![c].log = Append(@, [key |-> k, value |-> tx[c].pending]),
                         ![c].writes = @ \cup {k}, ![c].local[k] = tx[c].pending,
                         ![c].key = "none", ![c].pending = 0]
    /\ UNCHANGED <<native, published, oracle>>

\* Recoverable binder error discards only the staged definition. The
\* connection can still read or commit a previous successful replacement.
BindFailure(c) ==
    /\ tx[c].phase = "binding"
    /\ tx' = [tx EXCEPT ![c].phase = "bound", ![c].key = "none", ![c].pending = 0]
    /\ UNCHANGED <<native, published, oracle>>

\* Explicit rollback, abort on a native write conflict, or failed commit.
\* None reaches the successful commit callback.
Abort(c) ==
    /\ \/ tx[c].phase = "bound"
       \/ tx[c].phase = "binding" /\ ~CanApply(c, tx[c].key)
    /\ tx' = [tx EXCEPT ![c] = Done]
    /\ UNCHANGED <<native, published, oracle>>

\* TransactionContext::Commit calls MetaTransaction::Commit before client
\* state callbacks. DuckTransactionManager has released its transaction
\* lock, so another client can read, write, and even finish its callback.
NativeCommit(c) ==
    /\ tx[c].phase = "bound"
    /\ native' = Merge(native, tx[c].visible, tx[c].writes)
    /\ oracle' = Replay(oracle, tx[c].log)
    /\ tx' = [tx EXCEPT ![c].phase = "callback"]
    /\ UNCHANGED published

CommitCallback(c) ==
    /\ c \in Callbacks
    /\ published' = IF NativeMetadata THEN published
                    ELSE Merge(published, tx[c].local, tx[c].writes)
    /\ tx' = [tx EXCEPT ![c] = Done]
    /\ UNCHANGED <<native, oracle>>

Next ==
    \/ \E c \in Clients :
        \/ PinNativeSnapshot(c) \/ FirstBind(c)
        \/ \E k \in Names, drop \in BOOLEAN : Stage(c, k, drop)
        \/ Apply(c) \/ BindFailure(c) \/ Abort(c)
        \/ NativeCommit(c) \/ CommitCallback(c)
    \/ Finished /\ UNCHANGED vars

Catalog == [Names -> [revision : Versions, deleted : BOOLEAN, definition : Definitions]]
TypeOK ==
    /\ native \in Catalog /\ published \in [Names -> Definitions] /\ oracle \in [Names -> Definitions]
    /\ tx \in [Clients -> [phase : Active \cup {"new", "pinned", "callback", "done"},
                          visible : Catalog, local : [Names -> Definitions], writes : SUBSET Names,
                          attempts : 0..2, key : Names \cup {"none"}, pending : Definitions,
                          log : Seq([key : Names, value : Definitions])]]
ExclusiveWrites == \A k \in Names : Cardinality(Writers(k)) <= 1
CommitMatchesReplay == Expected(native) = oracle
ReadMatches(c) == tx[c].local = Expected(tx[c].visible)
SnapshotAndOwnWrites == \A c \in Clients : tx[c].phase = "bound" => ReadMatches(c)

\* Distinguish the three failures of a separately published map. All three
\* controls use the same actions as the normal model, including rollback.
GapReadMatchesNative ==
    \A c \in Clients : (tx[c].phase = "bound" /\ tx[c].visible = native /\ Callbacks # {})
                      => ReadMatches(c)
FirstBindMatchesSnapshot ==
    \A c \in Clients : (tx[c].phase = "bound" /\ tx[c].attempts = 0 /\ Callbacks = {}
                        /\ tx[c].visible # native) => ReadMatches(c)
LatestCommitWins == Finished => Lookup(native) = oracle
=============================================================================
