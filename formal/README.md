# Checking Yardstick with TLC

Run the five bounded models and five negative controls from the repository root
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
| [DefinitionStore](DefinitionStore.tla) | Two writers each attempt one create, replace or drop with fresh retries over two case-folded keys. Compare commits with a sequential store, including initial creation, rollback, and a missing guard. | `DefinitionStoreWeak` allows two writers to verify their own private guard changes and both insert the same key. |
| [CatalogIsolation](CatalogIsolation.tla) | Two transactions can each replace one of two views. Readers see their snapshot plus local edits. Committing a change preserves other keys. | `CatalogIsolationDirtyRead` exposes a speculative replacement. `CatalogIsolationRollback` lets the losing writer restore stale metadata over a winning update. |
| [TemporaryViews](TemporaryViews.tla) | One session and name, a permanent fallback, plain and measure shadows, a two-statement batch and up to two queued cleanups. The native catalog and semantic overlay must agree at bind time. | `TemporaryViewsReplay` restores a view created inside an aborted transaction. |
| [DefinitionResolution](DefinitionResolution.tla) | One prepared reader, two stores on one attachment, one unqualified name, TEMP shadowing, RESET, and local and external changes. Execute must bind the visible definition. | `DefinitionResolutionCached` returns the prepared version after another session replaces it. |
| [ModifierComposition](ModifierComposition.tla) | All partitions of one to three operations across AT clauses, four groupings, three visible filters and four rows. Compare context edits with projection and intersection of row sets, including mixed-predicate rejection. | The row-set oracle checks each chain directly. It excludes NULLs, volatility, CURRENT, joins and parser behavior. |

## Implementation boundaries

The models describe selected behavior by hand. They do not execute the extension.
Keep the corresponding SQL regressions in sync when changing a transition.

- [Definition writes](../src/definition_store.cpp) assume atomic commits,
  read-your-writes, conflicting table creation and guard updates, fresh tokens
  and no direct external edits. The weak control identifies a requirement
  for attachments. It does not establish a DuckLake failure. Progress assumes
  continued execution and finite requests. See [store tests](../test/sql/definition_store.test).
- The [in-memory catalog](../src/yardstick_extension.cpp) takes a private
  snapshot on first deferred binding and publishes changed keys under the
  [Rust catalog mutex](../yardstick-rs/src/sql/measures.rs) on commit.
  The model assumes that first access matches the native snapshot and treats
  native commit and its callback as atomic. Earlier native-only snapshot
  acquisition, the interval before the callback, parser-only batches and
  DuckDB 1.5's compatibility path are outside this check.
- [Native regressions](../test/sql/native_catalog_isolation.test) cover dirty
  reads, failed competing DDL, snapshot reads, unrelated commits and TEMP
  rollback after successful and failed batches. The exact interleaving of
  two binders in the lost-update control is a model trace. Cleanup progress
  assumes continued queries and eventual successful commits. The model
  excludes transaction control inside a batch and invalidated transactions.
- [Prepared statement tests](../test/python/test_definition_store.py) exercise
  the configured store. The resolution model starts with a configured SQL
  PREPARE, assumes no native permanent namesake, and leaves write conflicts
  and TEMP rollback to the other models.
- For [modifier regressions](../test/sql/review_modifier_regressions.test),
  keep the oracle independent of the lowering algorithm. The native frontend
  prepends each AT clause and preserves order within a clause.
