#!/bin/sh
set -eu

jar=${TLA2TOOLS_JAR:?Set TLA2TOOLS_JAR to the path to tla2tools.jar}
case "$jar" in
    /*) ;;
    *) jar="$PWD/$jar" ;;
esac
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cp "$(dirname "$0")"/*.tla "$(dirname "$0")"/*.cfg "$scratch/"
cd "$scratch"

check() {
    module=$1
    config=${2:-$module}
    expected=${3:-}
    echo "Checking $config"
    status=0
    java -Xmx512m -XX:+UseParallelGC -cp "$jar" tlc2.TLC -workers 1 \
        -config "$config.cfg" "$module.tla" > "$config.log" 2>&1 || status=$?
    if [ -n "$expected" ]; then
        # Exit 12 is a safety violation. A parser error, a deadlock or a
        # different failing invariant must never count as a passing control.
        if [ "$status" = 12 ] && grep -Fq "Invariant $expected is violated." "$config.log"; then
            echo "Reproduced expected violation of $expected"
            return
        fi
        echo "Expected violation of $expected" >&2
    elif [ "$status" = 0 ] && grep -Fq 'Model checking completed. No error has been found.' "$config.log"; then
        grep '^[0-9].*distinct states found' "$config.log"
        return
    fi
    cat "$config.log" >&2
    exit 1
}

check DefinitionStore
check DefinitionStore DefinitionStoreWeak UniqueDefinitions
check DefinitionStore DefinitionStoreStale ReadOwnDefinitions
check CatalogIsolation
check CatalogIsolation CatalogIsolationDirtyRead NoDirtyReads
check CatalogIsolation CatalogIsolationRollback CommitSurvivesConflict
check CatalogLifecycle
check CatalogLifecycle CatalogLifecycleGap GapReadMatchesNative
check CatalogLifecycle CatalogLifecycleLate FirstBindMatchesSnapshot
check CatalogLifecycle CatalogLifecycleReorder LatestCommitWins
check TemporaryViews
check TemporaryViews TemporaryViewsReplay CatalogMatchesOverlay
check TemporaryViews TemporaryViewsExpired CatalogMatchesOverlay
check DefinitionResolution
check DefinitionResolution DefinitionResolutionCached CorrectResolution
check DefinitionResolution DefinitionResolutionLowered CorrectResolution
check ModifierComposition
check ModifierComposition ModifierCompositionNullSafe SameOutcome
