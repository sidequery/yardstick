//! C FFI bindings for yardstick-rs
//!
//! Exposes the Measures in SQL functionality to C/C++ consumers like the DuckDB extension.
//!
//! Safety: These functions are `extern "C"` and expect valid C strings.
//! Callers must ensure pointers are valid. Documented in header.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::ptr;

use crate::sql::{
    drop_measure_view, drop_measure_view_from_sql, expand_aggregate_with_at, expand_curly_braces,
    extract_drop_view_name, extract_view_name, get_measure_aggregation, get_measure_view,
    has_aggregate_function, has_as_measure, has_at_syntax, has_curly_brace_measure,
    has_implicit_measure_refs, has_measure_at_refs, process_create_view, restore_measure_view,
    MeasureView,
};
use crate::sql::measures::{
    bypass_measure_view_overlay, pop_measure_view_overlay, push_measure_view_overlay,
    set_measure_view_overlay,
};

/// Result from processing CREATE VIEW with AS MEASURE
#[repr(C)]
pub struct YardstickCreateViewResult {
    /// Whether this had AS MEASURE columns
    pub is_measure_view: bool,
    /// View name (null if not a view)
    pub view_name: *mut c_char,
    /// Clean SQL with AS MEASURE removed (to execute)
    pub clean_sql: *mut c_char,
    /// Error message (null if success)
    pub error: *mut c_char,
}

/// Result from expanding AGGREGATE() calls
#[repr(C)]
pub struct YardstickAggregateResult {
    /// Whether any AGGREGATE() calls were expanded
    pub had_aggregate: bool,
    /// Expanded SQL
    pub expanded_sql: *mut c_char,
    /// Error message (null if success)
    pub error: *mut c_char,
    /// Warning message(s), separated by newlines (null if none)
    pub warnings: *mut c_char,
}

/// Normalize percentile expressions before registering a measure view.
/// The caller frees the returned string with yardstick_free.
#[no_mangle]
pub extern "C" fn yardstick_rewrite_percentile_within_group(sql: *const c_char) -> *mut c_char {
    if sql.is_null() {
        return ptr::null_mut();
    }
    let sql_str = unsafe {
        match CStr::from_ptr(sql).to_str() {
            Ok(s) => s,
            Err(_) => return ptr::null_mut(),
        }
    };
    to_c_string(&crate::sql::measures::rewrite_percentile_within_group(sql_str))
}

/// Check if SQL contains "AS MEASURE" pattern
#[no_mangle]
pub extern "C" fn yardstick_has_as_measure(sql: *const c_char) -> bool {
    if sql.is_null() {
        return false;
    }

    let sql_str = unsafe {
        match CStr::from_ptr(sql).to_str() {
            Ok(s) => s,
            Err(_) => return false,
        }
    };

    has_as_measure(sql_str)
}

/// Check if SQL contains AGGREGATE() or implicit measure references
#[no_mangle]
pub extern "C" fn yardstick_has_aggregate(sql: *const c_char) -> bool {
    if sql.is_null() {
        return false;
    }

    let sql_str = unsafe {
        match CStr::from_ptr(sql).to_str() {
            Ok(s) => s,
            Err(_) => return false,
        }
    };

    has_aggregate_function(sql_str)
        || has_implicit_measure_refs(sql_str)
        || has_measure_at_refs(sql_str)
}

/// Drop a measure view from the catalog if the SQL is a DROP VIEW statement
#[no_mangle]
pub extern "C" fn yardstick_drop_measure_view_from_sql(sql: *const c_char) -> bool {
    if sql.is_null() {
        return false;
    }

    let sql_str = unsafe {
        match CStr::from_ptr(sql).to_str() {
            Ok(s) => s,
            Err(_) => return false,
        }
    };

    drop_measure_view_from_sql(sql_str)
}

/// Extract the view name from a CREATE VIEW statement.
#[no_mangle]
pub extern "C" fn yardstick_extract_view_name(sql: *const c_char) -> *mut c_char {
    if sql.is_null() {
        return ptr::null_mut();
    }

    let sql_str = unsafe {
        match CStr::from_ptr(sql).to_str() {
            Ok(s) => s,
            Err(_) => return ptr::null_mut(),
        }
    };

    extract_view_name(sql_str)
        .map(|name| to_c_string(&name))
        .unwrap_or(ptr::null_mut())
}

/// Extract the view name from a DROP VIEW statement.
#[no_mangle]
pub extern "C" fn yardstick_extract_drop_view_name(sql: *const c_char) -> *mut c_char {
    if sql.is_null() {
        return ptr::null_mut();
    }

    let sql_str = unsafe {
        match CStr::from_ptr(sql).to_str() {
            Ok(s) => s,
            Err(_) => return ptr::null_mut(),
        }
    };

    extract_drop_view_name(sql_str)
        .map(|name| to_c_string(&name))
        .unwrap_or(ptr::null_mut())
}

/// Identify measure placeholders while deriving a pivot's implicit dimensions.
#[no_mangle]
pub extern "C" fn yardstick_is_measure_column(
    view_name: *const c_char,
    column_name: *const c_char,
) -> bool {
    if view_name.is_null() || column_name.is_null() {
        return false;
    }
    let view_name = unsafe { CStr::from_ptr(view_name).to_str() };
    let column_name = unsafe { CStr::from_ptr(column_name).to_str() };
    let (Ok(view_name), Ok(column_name)) = (view_name, column_name) else {
        return false;
    };
    get_measure_view(view_name).is_some_and(|view| {
        view.measures.iter().any(|measure| measure.column_name.eq_ignore_ascii_case(column_name))
    })
}

/// The native lineage planner needs the defining projection as well as its row source.
#[no_mangle]
pub extern "C" fn yardstick_measure_query(key: *const c_char) -> *mut c_char {
    let Ok(key) = (unsafe { CStr::from_ptr(key) }).to_str() else { return ptr::null_mut(); };
    get_measure_view(key).map_or(ptr::null_mut(), |view| to_c_string(&view.base_query))
}

#[no_mangle]
pub unsafe extern "C" fn yardstick_current_intersection(left: *const c_char, right: *const c_char) -> *mut c_char {
    let (Ok(left), Ok(right)) = (CStr::from_ptr(left).to_str(), CStr::from_ptr(right).to_str()) else {
        return ptr::null_mut();
    };
    to_c_string(&crate::sql::measures::intersect_choices(left, right))
}

#[no_mangle]
pub unsafe extern "C" fn yardstick_current_singleton(domain: *const c_char) -> *mut c_char {
    let Ok(domain) = CStr::from_ptr(domain).to_str() else { return ptr::null_mut(); };
    to_c_string(&crate::sql::measures::singleton_choice(domain))
}

#[no_mangle]
pub extern "C" fn yardstick_measure_formula(key: *const c_char, column: *const c_char) -> *mut c_char {
    let Ok(key) = (unsafe { CStr::from_ptr(key) }).to_str() else { return ptr::null_mut(); };
    let Ok(column) = (unsafe { CStr::from_ptr(column) }).to_str() else { return ptr::null_mut(); };
    get_measure_view(key)
        .and_then(|view| view.measures.into_iter().find(|m| m.column_name.eq_ignore_ascii_case(column)))
        .map_or(ptr::null_mut(), |measure| to_c_string(&measure.expression))
}

#[no_mangle]
pub extern "C" fn yardstick_projected_fact_id(key: *const c_char) -> *mut c_char {
    let Ok(key) = (unsafe { CStr::from_ptr(key) }).to_str() else { return ptr::null_mut(); };
    get_measure_view(key).and_then(|view| view.projected_fact_id)
        .map_or(ptr::null_mut(), |id| to_c_string(&id))
}

/// Rename the columns of a direct legacy view without changing its input rows.
/// Move every slot from the original metadata so swaps are simultaneous.
#[no_mangle]
pub unsafe extern "C" fn yardstick_alias_measure_view(
    source: *const c_char, key: *const c_char, names: *const *const c_char,
    aliases: *const *const c_char, count: usize,
) {
    let read = |s| CStr::from_ptr(s).to_string_lossy().into_owned();
    let Some(mut view) = get_measure_view(&read(source)) else { return; };
    let measures = std::mem::take(&mut view.measures);
    let dimensions = std::mem::take(&mut view.dimension_exprs);
    for i in 0..count {
        let name = read(*names.add(i));
        let alias = read(*aliases.add(i));
        if let Some(measure) = measures.iter().find(|m| m.column_name.eq_ignore_ascii_case(&name)) {
            let mut measure = measure.clone();
            measure.column_name = alias;
            view.measures.push(measure);
        } else {
            let expression = dimensions.get(&name.to_lowercase()).cloned()
                .unwrap_or_else(|| format!("\"{}\"", name.replace('"', "\"\"")));
            view.dimension_exprs.insert(alias.to_lowercase(), expression);
        }
    }
    crate::sql::measures::import_measure_view(&read(key), view);
}

/// Import only the measures exposed by this projection. Its rows have already
/// been restricted to original identities retained by all intervening queries.
#[no_mangle]
pub unsafe extern "C" fn yardstick_project_measure_view(
    source: *const c_char, key: *const c_char, rows: *const c_char, projection: *const c_char,
    names: *const *const c_char, expressions: *const *const c_char,
    formulas: *const *const c_char, count: usize, fact_id: *const c_char, volatile_projection: bool,
) {
    let read = |s| CStr::from_ptr(s).to_string_lossy().into_owned();
    let Some(mut view) = get_measure_view(&read(source)) else { return; };
    let original = std::mem::take(&mut view.measures);
    view.dimension_exprs.clear();
    view.group_by_cols.clear();
    for i in 0..count {
        let name = read(*names.add(i));
        let expr = read(*expressions.add(i));
        if let Some(measure) = original.iter().find(|m| m.column_name.eq_ignore_ascii_case(&expr)) {
            let mut measure = measure.clone();
            measure.column_name = name;
            if !(*formulas.add(i)).is_null() {
                measure.expression = read(*formulas.add(i));
            }
            view.measures.push(measure);
        } else {
            view.dimension_exprs.insert(name.to_lowercase(), expr);
        }
    }
    view.base_query = read(projection);
    view.metadata_query_sql = None;
    view.base_relation_sql = Some(read(rows));
    let id = read(fact_id);
    view.projected_fact_id = (!id.is_empty()).then_some(id);
    view.volatile_projection = volatile_projection;
    view.retained_fact_id = None;
    view.base_table = None;
    crate::sql::measures::import_measure_view(&read(key), view);
}

/// Snapshot a measure view catalog entry before a speculative rewrite mutates it.
#[no_mangle]
pub extern "C" fn yardstick_snapshot_measure_view(view_name: *const c_char) -> *mut c_void {
    if view_name.is_null() {
        return ptr::null_mut();
    }

    let view_name_str = unsafe {
        match CStr::from_ptr(view_name).to_str() {
            Ok(s) => s,
            Err(_) => return ptr::null_mut(),
        }
    };

    let snapshot: Option<MeasureView> = get_measure_view(view_name_str);
    Box::into_raw(Box::new(snapshot)) as *mut c_void
}

#[no_mangle]
pub extern "C" fn yardstick_push_measure_view_overlay() {
    push_measure_view_overlay();
}

#[no_mangle]
pub extern "C" fn yardstick_pop_measure_view_overlay() {
    pop_measure_view_overlay();
}

#[no_mangle]
pub extern "C" fn yardstick_push_measure_view_namespace() {
    crate::sql::measures::push_measure_view_namespace();
}

#[no_mangle]
pub extern "C" fn yardstick_pop_measure_view_namespace() {
    crate::sql::measures::pop_measure_view_namespace();
}

/// Copy the native view version's immutable metadata into this binding.
#[no_mangle]
pub extern "C" fn yardstick_import_measure_view(key: *const c_char, snapshot: *const c_void) {
    if key.is_null() || snapshot.is_null() {
        return;
    }
    let Ok(key) = (unsafe { CStr::from_ptr(key) }).to_str() else { return; };
    if let Some(view) = unsafe { &*snapshot.cast::<Option<MeasureView>>() } {
        crate::sql::measures::import_measure_view(key, view.clone());
    }
}

#[no_mangle]
pub extern "C" fn yardstick_rename_measure_view(old_name: *const c_char, new_name: *const c_char) {
    if old_name.is_null() || new_name.is_null() {
        return;
    }
    let (Ok(old_name), Ok(new_name)) = (
        unsafe { CStr::from_ptr(old_name) }.to_str(),
        unsafe { CStr::from_ptr(new_name) }.to_str(),
    ) else {
        return;
    };
    crate::sql::measures::rename_measure_view(old_name, new_name);
}

#[no_mangle]
pub extern "C" fn yardstick_set_measure_view_overlay(name: *const c_char, snapshot: *const c_void) {
    if name.is_null() {
        return;
    }
    let Ok(name) = (unsafe { CStr::from_ptr(name) }).to_str() else { return; };
    let view = if snapshot.is_null() {
        None
    } else {
        unsafe { &*(snapshot as *const Option<MeasureView>) }.clone()
    };
    set_measure_view_overlay(name, view);
}

#[no_mangle]
pub extern "C" fn yardstick_bypass_measure_view_overlay(name: *const c_char) {
    if name.is_null() {
        return;
    }
    if let Ok(name) = (unsafe { CStr::from_ptr(name) }).to_str() {
        bypass_measure_view_overlay(name);
    }
}

/// Create a snapshot representing an absent catalog entry.
#[no_mangle]
pub extern "C" fn yardstick_empty_measure_view_snapshot() -> *mut c_void {
    let snapshot: Option<MeasureView> = None;
    Box::into_raw(Box::new(snapshot)) as *mut c_void
}

/// Restore a previously snapped catalog entry, or drop the view if it did not exist.
#[no_mangle]
pub extern "C" fn yardstick_restore_measure_view_snapshot(
    view_name: *const c_char,
    snapshot: *mut c_void,
) {
    if view_name.is_null() || snapshot.is_null() {
        return;
    }

    let view_name_str = unsafe {
        match CStr::from_ptr(view_name).to_str() {
            Ok(s) => s,
            Err(_) => return,
        }
    };

    let snapshot = unsafe { Box::from_raw(snapshot as *mut Option<MeasureView>) };
    match *snapshot {
        Some(view) => restore_measure_view(view),
        None => {
            drop_measure_view(view_name_str);
        }
    }
}

/// Free a measure view snapshot without restoring it.
#[no_mangle]
pub extern "C" fn yardstick_free_measure_view_snapshot(snapshot: *mut c_void) {
    if snapshot.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(snapshot as *mut Option<MeasureView>));
    }
}

/// Check if SQL contains curly brace measure syntax: `{column}`
#[no_mangle]
pub extern "C" fn yardstick_has_curly_brace(sql: *const c_char) -> bool {
    if sql.is_null() {
        return false;
    }

    let sql_str = unsafe {
        match CStr::from_ptr(sql).to_str() {
            Ok(s) => s,
            Err(_) => return false,
        }
    };

    has_curly_brace_measure(sql_str)
}

/// Expand curly brace syntax `{column}` to `AGGREGATE(column)`
#[no_mangle]
pub extern "C" fn yardstick_expand_curly_braces(sql: *const c_char) -> *mut c_char {
    if sql.is_null() {
        return ptr::null_mut();
    }

    let sql_str = unsafe {
        match CStr::from_ptr(sql).to_str() {
            Ok(s) => s,
            Err(_) => return ptr::null_mut(),
        }
    };

    let expanded = expand_curly_braces(sql_str);
    to_c_string(&expanded)
}

/// Process CREATE VIEW statement, extracting AS MEASURE definitions
#[no_mangle]
pub extern "C" fn yardstick_process_create_view(sql: *const c_char) -> YardstickCreateViewResult {
    if sql.is_null() {
        return YardstickCreateViewResult {
            is_measure_view: false,
            view_name: ptr::null_mut(),
            clean_sql: ptr::null_mut(),
            error: to_c_string("Error: null sql pointer"),
        };
    }

    let sql_str = unsafe {
        match CStr::from_ptr(sql).to_str() {
            Ok(s) => s,
            Err(e) => {
                return YardstickCreateViewResult {
                    is_measure_view: false,
                    view_name: ptr::null_mut(),
                    clean_sql: ptr::null_mut(),
                    error: to_c_string(&format!("Error: invalid UTF-8: {e}")),
                };
            }
        }
    };

    let result = process_create_view(sql_str);

    YardstickCreateViewResult {
        is_measure_view: result.is_measure_view,
        view_name: result
            .view_name
            .map(|s| to_c_string(&s))
            .unwrap_or(ptr::null_mut()),
        clean_sql: to_c_string(&result.clean_sql),
        error: result
            .error
            .map(|s| to_c_string(&s))
            .unwrap_or(ptr::null_mut()),
    }
}

/// Expand AGGREGATE() function calls in a SELECT statement
#[no_mangle]
pub extern "C" fn yardstick_expand_aggregate(sql: *const c_char) -> YardstickAggregateResult {
    expand_sql(sql, expand_aggregate_with_at)
}

/// Expand a declaration's retained projection exactly like its physical SELECT.
#[no_mangle]
pub extern "C" fn yardstick_expand_inherited_projection(sql: *const c_char) -> YardstickAggregateResult {
    expand_sql(sql, crate::sql::measures::expand_inherited_projection)
}

fn expand_sql(sql: *const c_char, expand: fn(&str) -> crate::sql::AggregateExpandResult) -> YardstickAggregateResult {
    if sql.is_null() {
        return YardstickAggregateResult {
            had_aggregate: false,
            expanded_sql: ptr::null_mut(),
            error: to_c_string("Error: null sql pointer"),
            warnings: ptr::null_mut(),
        };
    }

    let sql_str = unsafe {
        match CStr::from_ptr(sql).to_str() {
            Ok(s) => s,
            Err(e) => {
                return YardstickAggregateResult {
                    had_aggregate: false,
                    expanded_sql: ptr::null_mut(),
                    error: to_c_string(&format!("Error: invalid UTF-8: {e}")),
                    warnings: ptr::null_mut(),
                };
            }
        }
    };

    let result = expand(sql_str);

    YardstickAggregateResult {
        had_aggregate: result.had_aggregate,
        expanded_sql: to_c_string(&result.expanded_sql),
        error: result
            .error
            .map(|s| to_c_string(&s))
            .unwrap_or(ptr::null_mut()),
        warnings: if result.warnings.is_empty() {
            ptr::null_mut()
        } else {
            to_c_string(&result.warnings.join("\n"))
        },
    }
}

/// Check if SQL contains AT syntax (AGGREGATE() AT ())
#[no_mangle]
pub extern "C" fn yardstick_has_at_syntax(sql: *const c_char) -> bool {
    if sql.is_null() {
        return false;
    }

    let sql_str = unsafe {
        match CStr::from_ptr(sql).to_str() {
            Ok(s) => s,
            Err(_) => return false,
        }
    };

    has_at_syntax(sql_str)
}

/// Result from looking up measure aggregation
#[repr(C)]
pub struct YardstickMeasureAggResult {
    /// Aggregation function name (lowercase: "sum", "count", etc.) or null if not found
    pub aggregation: *mut c_char,
    /// View name where the measure was found, or null if not found
    pub view_name: *mut c_char,
}

/// Look up the aggregation function for a measure column
#[no_mangle]
pub extern "C" fn yardstick_get_measure_aggregation(
    column_name: *const c_char,
) -> YardstickMeasureAggResult {
    if column_name.is_null() {
        return YardstickMeasureAggResult {
            aggregation: ptr::null_mut(),
            view_name: ptr::null_mut(),
        };
    }

    let name_str = unsafe {
        match CStr::from_ptr(column_name).to_str() {
            Ok(s) => s,
            Err(_) => {
                return YardstickMeasureAggResult {
                    aggregation: ptr::null_mut(),
                    view_name: ptr::null_mut(),
                };
            }
        }
    };

    match get_measure_aggregation(name_str) {
        Some((agg_fn, view_name)) => YardstickMeasureAggResult {
            aggregation: to_c_string(&agg_fn),
            view_name: to_c_string(&view_name),
        },
        None => YardstickMeasureAggResult {
            aggregation: ptr::null_mut(),
            view_name: ptr::null_mut(),
        },
    }
}

/// Free a string returned by yardstick functions
#[no_mangle]
pub extern "C" fn yardstick_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            drop(CString::from_raw(ptr));
        }
    }
}

/// Free a YardstickMeasureAggResult
#[no_mangle]
pub extern "C" fn yardstick_free_measure_agg_result(result: YardstickMeasureAggResult) {
    yardstick_free(result.aggregation);
    yardstick_free(result.view_name);
}

/// Free a YardstickCreateViewResult
#[no_mangle]
pub extern "C" fn yardstick_free_create_view_result(result: YardstickCreateViewResult) {
    yardstick_free(result.view_name);
    yardstick_free(result.clean_sql);
    yardstick_free(result.error);
}

/// Free a YardstickAggregateResult
#[no_mangle]
pub extern "C" fn yardstick_free_aggregate_result(result: YardstickAggregateResult) {
    yardstick_free(result.expanded_sql);
    yardstick_free(result.error);
    yardstick_free(result.warnings);
}

// Helper: convert Rust string to C string
fn to_c_string(s: &str) -> *mut c_char {
    match CString::new(s) {
        Ok(cs) => cs.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}
