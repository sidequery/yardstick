//! Staticlib wrapper that exports yardstick's C ABI symbols for the DuckDB extension.
//! Keeping `staticlib` out of the `yardstick` root crate lets `cargo test` and `mbx`
//! build and cache pure `rlib` artifacts without linking `libyardstick*.a` on every test run.

pub use yardstick::*;

#[repr(transparent)]
struct ExportRef(*const ());
unsafe impl Sync for ExportRef {}

// Reference every C ABI entry point so rustc retains all `#[no_mangle]` exports
// from the `yardstick` rlib when assembling `libyardstick_ffi.a`.
#[used]
static KEEP_FFI_EXPORTS: &[ExportRef] = &[
    ExportRef(yardstick::ffi::yardstick_rewrite_percentile_within_group as *const ()),
    ExportRef(yardstick::ffi::yardstick_has_as_measure as *const ()),
    ExportRef(yardstick::ffi::yardstick_has_aggregate as *const ()),
    ExportRef(yardstick::ffi::yardstick_drop_measure_view_from_sql as *const ()),
    ExportRef(yardstick::ffi::yardstick_extract_view_name as *const ()),
    ExportRef(yardstick::ffi::yardstick_extract_drop_view_name as *const ()),
    ExportRef(yardstick::ffi::yardstick_is_measure_column as *const ()),
    ExportRef(yardstick::ffi::yardstick_measure_query as *const ()),
    ExportRef(yardstick::ffi::yardstick_measure_formula as *const ()),
    ExportRef(yardstick::ffi::yardstick_projected_fact_id as *const ()),
    ExportRef(yardstick::ffi::yardstick_snapshot_measure_view as *const ()),
    ExportRef(yardstick::ffi::yardstick_push_measure_view_overlay as *const ()),
    ExportRef(yardstick::ffi::yardstick_pop_measure_view_overlay as *const ()),
    ExportRef(yardstick::ffi::yardstick_push_measure_view_namespace as *const ()),
    ExportRef(yardstick::ffi::yardstick_pop_measure_view_namespace as *const ()),
    ExportRef(yardstick::ffi::yardstick_import_measure_view as *const ()),
    ExportRef(yardstick::ffi::yardstick_rename_measure_view as *const ()),
    ExportRef(yardstick::ffi::yardstick_set_measure_view_overlay as *const ()),
    ExportRef(yardstick::ffi::yardstick_bypass_measure_view_overlay as *const ()),
    ExportRef(yardstick::ffi::yardstick_empty_measure_view_snapshot as *const ()),
    ExportRef(yardstick::ffi::yardstick_restore_measure_view_snapshot as *const ()),
    ExportRef(yardstick::ffi::yardstick_free_measure_view_snapshot as *const ()),
    ExportRef(yardstick::ffi::yardstick_has_curly_brace as *const ()),
    ExportRef(yardstick::ffi::yardstick_expand_curly_braces as *const ()),
    ExportRef(yardstick::ffi::yardstick_process_create_view as *const ()),
    ExportRef(yardstick::ffi::yardstick_expand_aggregate as *const ()),
    ExportRef(yardstick::ffi::yardstick_expand_inherited_projection as *const ()),
    ExportRef(yardstick::ffi::yardstick_has_at_syntax as *const ()),
    ExportRef(yardstick::ffi::yardstick_get_measure_aggregation as *const ()),
    ExportRef(yardstick::ffi::yardstick_free as *const ()),
    ExportRef(yardstick::ffi::yardstick_free_measure_agg_result as *const ()),
    ExportRef(yardstick::ffi::yardstick_free_create_view_result as *const ()),
    ExportRef(yardstick::ffi::yardstick_free_aggregate_result as *const ()),
    ExportRef(yardstick::parser_ffi::yardstick_init_parser_ffi as *const ()),
];
