# Checking Yardstick with TLC

Run the six bounded models and twelve negative controls from the repository root
with Java and the [TLA+ tools 1.8.0 jar](https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar).
The [CI workflow](../.github/workflows/Formal.yml) pins the jar checksum.

```sh
TLA2TOOLS_JAR=/path/to/tla2tools.jar sh formal/check.sh
```

Each default configuration checks all reachable states within its bounds.
The controls deliberately change a protocol assumption or restore old behavior.
The runner requires each control to violate its designated invariant. To see a
trace, run a control directly in a scratch directory, for example

```sh
scratch=$(mktemp -d)
cp formal/CatalogIsolation.tla formal/CatalogIsolationDirtyRead.cfg "$scratch/"
(cd "$scratch" && java -cp /path/to/tla2tools.jar tlc2.TLC -workers 1 \
    -config CatalogIsolationDirtyRead.cfg CatalogIsolation.tla)
```

## What the checks establish

| Model | Bounds and contract | Counterexample |
| --- | --- | --- |
| [DefinitionStore](DefinitionStore.tla) | Two writers, one or two create, replace or drop operations each, two case-folded keys, missing guard, competing initialization and fresh retries. Check each local and committed result against sequential replay. | `DefinitionStoreWeak` permits conflicting guard commits. `DefinitionStoreStale` misses a local insert on the second scan. |
| [CatalogIsolation](CatalogIsolation.tla) | Historical comparison of global and private metadata maps. Two writers can each replace one of two views. Native commit and callback are atomic here. | `CatalogIsolationDirtyRead` exposes an uncommitted replacement. `CatalogIsolationRollback` restores stale metadata over a winner. |
| [CatalogLifecycle](CatalogLifecycle.tla) | Two clients, two views, up to two DDL attempts per client. Separate native snapshot acquisition, semantic binding, failure, commit and callback. Compare reads and commits with ordered DDL replay. | With separate publication, `CatalogLifecycleLate` binds a newer definition than the reader's snapshot, `CatalogLifecycleGap` reads old metadata after native commit and `CatalogLifecycleReorder` overwrites a newer commit. |
| [TemporaryViews](TemporaryViews.tla) | One session, one name, a permanent fallback, session views and two batch versions. Check cleanup across transaction boundaries, replacement, invalidation and rollback. | `TemporaryViewsReplay` restores an aborted view. `TemporaryViewsExpired` discards a committed shadow before the same batch consumes it. |
| [DefinitionResolution](DefinitionResolution.tla) | One prepared reader, one unqualified name, two stores on one attachment, native definitions, RESET, TEMP shadows and local or external changes. | `DefinitionResolutionCached` reuses a stale plan. `DefinitionResolutionLowered` rebinds SQL that already contains the old expression. |
| [ModifierComposition](ModifierComposition.tla) | All clause partitions of one to three operations, four groupings, three visible filters and nine rows including NULLs. Compare CURRENT, SET, ALL, WHERE and VISIBLE with a row-set oracle. | `ModifierCompositionNullSafe` fails to recognize a null-safe equality as evidence for CURRENT. |

## Implementation boundaries

These are hand-written models. The SQL tests exercise the corresponding implementation paths.

- [Definition writes](../src/definition_store.cpp) need atomic commits, read-your-writes,
  conflicting table creation and guard updates, fresh tokens and no direct external edits.
  Progress assumes continued execution and finite requests. See the [guard tests](../test/sql/definition_guard_transactions.test)
  and [DuckLake tests](../test/sql/definition_ducklake_transactions.test). The latter require
  a matching DuckLake extension in `YARDSTICK_DUCKLAKE_EXTENSION` and Parquet.
- The [in-memory catalog](../src/definition_store.cpp) attaches the definition to DuckDB's
  version of the view query. CatalogLifecycle assumes lossless metadata copies and correct
  lookup within one attachment. It excludes serialization and restart. The callback schedules
  are model traces. [Snapshot](../test/sql/native_catalog_snapshot.test), [isolation](../test/sql/native_catalog_isolation.test),
  [mixed batch](../test/sql/native_mixed_transactions.test) and [compatibility](../test/sql/legacy_catalog_transactions.test)
  tests check observable reads, writes and failures across parser paths.
- [TEMP cleanup](../test/sql/native_temp_lifecycle.test) assumes continued queries and eventual
  successful commits. Each native version owns its metadata. The model checks it against
  an independent scope calculation and covers discarded plans. It excludes competing
  non-view objects and multiple names. [SQL tests](../test/sql/catalog_view_identity.test)
  cover rename, mixed native and stored measures, and attachment shorthand.
- [Prepared queries](../test/sql/native_prepared_resolution.test) and [configured stores](../test/python/test_definition_store.py)
  cover rebinding and parameters. DefinitionResolution excludes simultaneous permanent
  native and stored namesakes, conflicting writes and transactional TEMP DDL.
- The [modifier tests](../test/sql/native_modifier_composition.test) exercise SQL parsing.
  The oracle models deterministic predicates, omitting joins, warnings, volatility
  and general expression evaluation. The native frontend prepends each AT clause
  while preserving the order within a clause.
