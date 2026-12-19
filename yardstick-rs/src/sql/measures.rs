//! Julian Hyde's "Measures in SQL" support
//!
//! Implements:
//! - `AS MEASURE` in CREATE VIEW (arXiv:2406.00251)
//! - `AGGREGATE()` function expansion
//! - `AT (ALL dim)`, `AT (SET dim = expr)` context modifiers
//!
//! Reference: https://arxiv.org/abs/2406.00251

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use nom::{
    branch::alt,
    bytes::complete::{tag_no_case, take_while, take_while1},
    character::complete::{char, multispace0, multispace1},
    combinator::recognize,
    sequence::{delimited, pair, tuple},
    IResult,
};
use once_cell::sync::Lazy;

use crate::error::{Result, YardstickError};
use crate::parser_ffi::{self, SelectInfo};

// =============================================================================
// Data Structures
// =============================================================================

/// Stored measure definition from CREATE VIEW ... AS MEASURE
#[derive(Debug, Clone)]
pub struct ViewMeasure {
    pub column_name: String,
    pub expression: String,
    /// Whether this measure can be re-aggregated (false for COUNT DISTINCT)
    pub is_decomposable: bool,
}

/// Stored view with measures
#[derive(Debug, Clone)]
pub struct MeasureView {
    pub view_name: String,
    pub measures: Vec<ViewMeasure>,
    pub base_query: String,
    /// Output names after applying a CREATE VIEW column list. The executable
    /// query retains its original aliases for GROUP BY and HAVING.
    pub metadata_query_sql: Option<String>,
    /// Base table name for deferred evaluation of non-decomposable measures
    pub base_table: Option<String>,
    /// Base relation SQL used to recompute non-decomposable measures
    pub base_relation_sql: Option<String>,
    /// Original identity when a projection can repeat facts across grouping sets.
    pub projected_fact_id: Option<String>,
    /// Synthetic identity local to the scalar scan of a defining grouping set.
    /// Unlike projected_fact_id it does not exist in the source's FROM clause.
    pub retained_fact_id: Option<String>,
    /// Scalar recomputation would replay an input with side effects.
    pub volatile_projection: bool,
    /// Map of dimension aliases to their expressions (from view SELECT)
    pub dimension_exprs: HashMap<String, String>,
    /// GROUP BY columns from the view definition (if present)
    pub group_by_cols: Vec<String>,
}

/// Global storage for measure views (in-memory catalog)
static MEASURE_VIEWS: Lazy<Mutex<HashMap<String, MeasureView>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

#[derive(Clone)]
enum MeasureOverlayEntry {
    Temporary(Option<MeasureView>),
    Permanent,
}

thread_local! {
    // Configured definition stores hydrate only the current binding. Never
    // publish these entries to the legacy, process-global namespace.
    static MEASURE_VIEW_NAMESPACES: RefCell<Vec<HashMap<String, MeasureView>>> =
        const { RefCell::new(Vec::new()) };
    static MEASURE_VIEW_OVERLAYS: RefCell<Vec<HashMap<String, MeasureOverlayEntry>>> =
        const { RefCell::new(Vec::new()) };
}

pub fn push_measure_view_namespace() {
    MEASURE_VIEW_NAMESPACES.with(|namespaces| namespaces.borrow_mut().push(HashMap::new()));
}

pub fn pop_measure_view_namespace() {
    MEASURE_VIEW_NAMESPACES.with(|namespaces| { namespaces.borrow_mut().pop(); });
}

pub fn rename_measure_view(old_name: &str, new_name: &str) {
    if let Some(mut view) = get_measure_view(old_name) {
        write_measure_view(old_name, None);
        view.view_name = new_name.to_string();
        write_measure_view(new_name, Some(view));
    }
}

pub fn push_measure_view_overlay() {
    MEASURE_VIEW_OVERLAYS.with(|overlays| overlays.borrow_mut().push(HashMap::new()));
}

pub fn pop_measure_view_overlay() {
    MEASURE_VIEW_OVERLAYS.with(|overlays| { overlays.borrow_mut().pop(); });
}

pub fn set_measure_view_overlay(name: &str, view: Option<MeasureView>) {
    MEASURE_VIEW_OVERLAYS.with(|overlays| {
        if let Some(overlay) = overlays.borrow_mut().last_mut() {
            overlay.insert(name.to_ascii_lowercase(), MeasureOverlayEntry::Temporary(view));
        }
    });
}

pub fn bypass_measure_view_overlay(name: &str) {
    MEASURE_VIEW_OVERLAYS.with(|overlays| {
        if let Some(overlay) = overlays.borrow_mut().last_mut() {
            overlay.insert(name.to_ascii_lowercase(), MeasureOverlayEntry::Permanent);
        }
    });
}

// Return owned data: callers may invoke parser callbacks, including nested
// lookups, without holding either the global mutex or a thread-local borrow.
fn measure_views_snapshot() -> HashMap<String, MeasureView> {
    let permanent = MEASURE_VIEW_NAMESPACES.with(|namespaces| namespaces.borrow().last().cloned())
        .unwrap_or_else(|| MEASURE_VIEWS.lock().unwrap().clone());
    if MEASURE_VIEW_OVERLAYS.with(|overlays| overlays.borrow().iter().all(HashMap::is_empty)) {
        return permanent;
    }
    let mut views = permanent.clone();
    MEASURE_VIEW_OVERLAYS.with(|overlays| {
        for overlay in overlays.borrow().iter() {
            for (name, entry) in overlay {
                remove_measure_view_case_insensitive(&mut views, name);
                let view = match entry {
                    MeasureOverlayEntry::Temporary(view) => view.as_ref(),
                    MeasureOverlayEntry::Permanent => permanent.iter()
                        .find(|(key, _)| key.eq_ignore_ascii_case(name)).map(|(_, view)| view),
                };
                if let Some(view) = view {
                    views.insert(view.view_name.clone(), view.clone());
                }
            }
        }
    });
    views
}

fn write_measure_view(name: &str, view: Option<MeasureView>) {
    let scoped = MEASURE_VIEW_OVERLAYS.with(|overlays| {
        for overlay in overlays.borrow_mut().iter_mut().rev() {
            if let Some(entry) = overlay.get_mut(&name.to_ascii_lowercase()) {
                return match entry {
                    MeasureOverlayEntry::Temporary(current) => { *current = view.clone(); true }
                    MeasureOverlayEntry::Permanent => false,
                };
            }
        }
        false
    });
    if !scoped {
        let namespaced = MEASURE_VIEW_NAMESPACES.with(|namespaces| {
            let mut namespaces = namespaces.borrow_mut();
            let Some(views) = namespaces.last_mut() else { return false; };
            remove_measure_view_case_insensitive(views, name);
            if let Some(view) = view.clone() {
                views.insert(view.view_name.clone(), view);
            }
            true
        });
        if namespaced {
            return;
        }
        let mut views = MEASURE_VIEWS.lock().unwrap();
        remove_measure_view_case_insensitive(&mut views, name);
        if let Some(view) = view {
            views.insert(view.view_name.clone(), view);
        }
    }
}

pub(crate) fn import_measure_view(key: &str, mut view: MeasureView) {
    view.view_name = key.to_owned();
    MEASURE_VIEW_NAMESPACES.with(|stack| {
        if let Some(views) = stack.borrow_mut().last_mut() {
            views.insert(key.to_owned(), view);
        }
    });
}

const DEFAULT_CONTEXT_MARKER: &str = "/*YARDSTICK_DEFAULT*/";

/// Result from processing CREATE VIEW with AS MEASURE
#[derive(Debug)]
pub struct CreateViewResult {
    pub is_measure_view: bool,
    pub view_name: Option<String>,
    pub clean_sql: String,
    pub measures: Vec<ViewMeasure>,
    pub error: Option<String>,
}

/// Result from expanding AGGREGATE() calls
#[derive(Debug)]
pub struct AggregateExpandResult {
    pub had_aggregate: bool,
    pub expanded_sql: String,
    pub error: Option<String>,
    pub warnings: Vec<String>,
}

/// Context modifier for AGGREGATE() AT (...) syntax
#[derive(Debug, Clone, PartialEq)]
pub enum ContextModifier {
    /// AT (ALL) - grand total over entire table, no filters
    AllGlobal,
    /// AT (ALL dimension) - remove dimension from context
    All(String),
    /// AT (SET dimension = expr) - change dimension value
    Set(String, String),
    /// AT (SET dimension IN (expr, ...)) - replace the dimension with a set of values.
    SetIn(String, String),
    /// AT (WHERE condition) - filter to condition
    Where(String),
    /// AT (VISIBLE) - respect outer query's WHERE clause
    Visible,
}

/// Information about a table in a FROM clause (for JOIN support)
#[derive(Debug, Clone)]
pub struct TableInfo {
    /// Original table name
    pub name: String,
    /// Alias if present, otherwise same as name
    pub effective_name: String,
    /// Whether this table has an explicit alias
    pub has_alias: bool,
}

/// All tables in a query's FROM clause (for JOIN support)
#[derive(Debug, Clone, Default)]
pub struct FromClauseInfo {
    /// Includes joins whose right input does not contribute output columns.
    pub has_join: bool,
    pub has_sample: bool,
    pub join_columns: HashMap<String, String>,
    /// A key can partition VISIBLE without an equivalent expression on the owner.
    pub join_equalities: HashMap<(String, String), Option<String>>,
    /// All tables including JOINed ones, keyed by effective_name
    pub tables: HashMap<String, TableInfo>,
    /// The primary (first) table
    pub primary_table: Option<TableInfo>,
}

// =============================================================================
// Nom Parsers - Core Building Blocks
// =============================================================================

/// Parse SQL identifier: [a-zA-Z_][a-zA-Z0-9_]*
fn identifier(input: &str) -> IResult<&str, &str> {
    recognize(pair(
        take_while1(|c: char| c.is_alphabetic() || c == '_'),
        take_while(|c: char| c.is_alphanumeric() || c == '_'),
    ))(input)
}

/// Parse content with balanced parentheses, handling quoted strings
fn balanced_parens(input: &str) -> IResult<&str, &str> {
    let mut depth = 0;
    let mut i = 0;
    let bytes = input.as_bytes();

    while i < bytes.len() {
        let after_trivia = skip_ws_and_comments(input, i);
        if after_trivia != i {
            i = after_trivia;
            continue;
        }
        if let Some(delimiter) = dollar_quote_delimiter_at(input, i) {
            let body_start = i + delimiter.len();
            i = input[body_start..]
                .find(delimiter)
                .map_or(bytes.len(), |end| body_start + end + delimiter.len());
            continue;
        }
        match bytes[i] {
            b'(' => depth += 1,
            b')' => {
                if depth == 0 {
                    return Ok((&input[i..], &input[..i]));
                }
                depth -= 1;
            }
            b'\'' | b'"' | b'`' => {
                i = skip_source_quote(input, i);
                continue;
            }
            _ => {}
        }
        i += 1;
    }

    // If we exhausted input without finding closing paren at depth 0
    Ok(("", input))
}

/// Parse a function call: IDENTIFIER(content)
fn function_call(input: &str) -> IResult<&str, (&str, &str)> {
    let (input, name) = identifier(input)?;
    let (input, _) = multispace0(input)?;
    let (input, args) = delimited(char('('), balanced_parens, char(')'))(input)?;
    Ok((input, (name, args)))
}

// Compatibility frontend: preserve identifier quoting and nested expressions.
// Only consume an additional atom after an operator, since adjacent dimensions
// in an ALL clause have no punctuation separating them.
fn dimension_atom_end(input: &str, start: usize) -> Option<usize> {
    let bytes = input.as_bytes();
    match bytes.get(start)? {
        b'(' => find_matching_paren_sql(input, start).map(|end| end + 1),
        b'\'' => Some(skip_source_quote(input, start)),
        b'0'..=b'9' => {
            let mut end = start + 1;
            while matches!(bytes.get(end), Some(b'0'..=b'9' | b'.')) { end += 1; }
            Some(end)
        }
        _ => {
            let end = parse_qualified_name_span(input, start)?;
            let open = skip_ws_and_comments(input, end);
            if bytes.get(open) == Some(&b'(') {
                find_matching_paren_sql(input, open).map(|end| end + 1)
            } else {
                Some(end)
            }
        }
    }
}

fn expression_or_identifier(input: &str) -> IResult<&str, String> {
    let error = || nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Tag));
    let mut end = dimension_atom_end(input, 0).ok_or_else(error)?;
    loop {
        let next = skip_ws_and_comments(input, end);
        let Some(op) = ["||", "//", "::", "+", "-", "*", "/", "%", "^"].into_iter()
            .find(|op| input[next..].starts_with(op)) else { break };
        end = dimension_atom_end(input, skip_ws_and_comments(input, next + op.len())).ok_or_else(error)?;
    }
    Ok((&input[end..], input[..end].to_string()))
}

// =============================================================================
// Nom Parsers - AS MEASURE
// =============================================================================

/// Check if SQL contains "AS MEASURE" pattern (case-insensitive)
pub fn has_as_measure(sql: &str) -> bool {
    // Quick check using case-insensitive substring matching
    // The actual parsing uses nom, this is just a fast filter
    let sql_upper = sql.to_uppercase();
    sql_upper.contains(" AS MEASURE ")
}

/// Check if SQL contains AGGREGATE( function
pub fn has_aggregate_function(sql: &str) -> bool {
    match parser_ffi::find_aggregates_with_source(sql) {
        Ok((calls, true)) => return !calls.is_empty(),
        // Recognized native syntax errors must reach expansion, which reports
        // them before compatibility scanning can discard call decorations.
        Err(error) if error.native_parsed => return true,
        _ => {}
    }
    let chars: Vec<char> = sql.chars().collect();
    let len = chars.len();
    let mut i = 0;

    let is_ident_start = |c: char| c.is_alphabetic() || c == '_';
    let is_ident_char = |c: char| c.is_alphanumeric() || c == '_';

    let skip_whitespace = |mut idx: usize| -> usize {
        while idx < len && chars[idx].is_whitespace() {
            idx += 1;
        }
        idx
    };

    let parse_identifier = |start: usize| -> (String, usize) {
        let mut idx = start + 1;
        while idx < len && is_ident_char(chars[idx]) {
            idx += 1;
        }
        let token: String = chars[start..idx].iter().collect();
        (token, idx)
    };

    let parse_quoted_identifier = |start: usize| -> (String, usize) {
        let mut token = String::new();
        let mut idx = start;
        while idx < len {
            match chars[idx] {
                '"' => {
                    if idx + 1 < len && chars[idx + 1] == '"' {
                        token.push('"');
                        idx += 2;
                    } else {
                        idx += 1;
                        break;
                    }
                }
                c => {
                    token.push(c);
                    idx += 1;
                }
            }
        }
        (token, idx)
    };

    let parse_qualified_chain = |first: String, mut idx: usize| -> (String, usize) {
        let mut last = first;
        loop {
            idx = skip_whitespace(idx);
            if idx >= len || chars[idx] != '.' {
                break;
            }
            idx += 1;
            idx = skip_whitespace(idx);
            if idx >= len {
                break;
            }
            if chars[idx] == '"' {
                let (token, next) = parse_quoted_identifier(idx + 1);
                last = token;
                idx = next;
            } else if is_ident_start(chars[idx]) {
                let (token, next) = parse_identifier(idx);
                last = token;
                idx = next;
            } else {
                break;
            }
        }
        (last, idx)
    };

    let is_aggregate_token = |token: &str| token.eq_ignore_ascii_case("AGGREGATE");

    while i < len {
        match chars[i] {
            '\'' => {
                i += 1;
                while i < len {
                    if chars[i] == '\'' {
                        if i + 1 < len && chars[i + 1] == '\'' {
                            i += 2;
                            continue;
                        }
                        i += 1;
                        break;
                    }
                    i += 1;
                }
            }
            '-' if i + 1 < len && chars[i + 1] == '-' => {
                i += 2;
                while i < len && chars[i] != '\n' {
                    i += 1;
                }
            }
            '/' if i + 1 < len && chars[i + 1] == '*' => {
                i += 2;
                while i + 1 < len {
                    if chars[i] == '*' && chars[i + 1] == '/' {
                        i += 2;
                        break;
                    }
                    i += 1;
                }
            }
            '$' => {
                let tag_start = i;
                let mut tag_end = i + 1;
                while tag_end < len && is_ident_char(chars[tag_end]) {
                    tag_end += 1;
                }
                if tag_end < len && chars[tag_end] == '$' {
                    let tag: Vec<char> = chars[tag_start..=tag_end].to_vec();
                    i = tag_end + 1;
                    while i + tag.len() <= len {
                        if chars[i..i + tag.len()] == tag[..] {
                            i += tag.len();
                            break;
                        }
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            }
            '"' => {
                let (token, next) = parse_quoted_identifier(i + 1);
                let (last, after_chain) = parse_qualified_chain(token, next);
                let after_ws = skip_whitespace(after_chain);
                if after_ws < len && chars[after_ws] == '(' && is_aggregate_token(&last) {
                    return true;
                }
                i = after_chain;
            }
            c if is_ident_start(c) => {
                let (token, next) = parse_identifier(i);
                let (last, after_chain) = parse_qualified_chain(token, next);
                let after_ws = skip_whitespace(after_chain);
                if after_ws < len && chars[after_ws] == '(' && is_aggregate_token(&last) {
                    return true;
                }
                i = after_chain;
            }
            _ => {
                i += 1;
            }
        }
    }

    false
}

fn normalize_identifier_name(name: &str) -> String {
    decode_identifier_name(name.trim()).to_ascii_lowercase()
}

fn decode_identifier_name(name: &str) -> String {
    // Decode only a complete quoted token. Catalog names may already contain
    // literal quote characters, which must not be stripped indiscriminately.
    if let Some((end, true)) = parse_identifier_token(name, 0) {
        if end == name.len() {
            let delimiter = match name.as_bytes()[0] {
                b'[' => "]",
                b'`' => "`",
                _ => "\"",
            };
            return name[1..name.len() - 1].replace(&delimiter.repeat(2), delimiter);
        }
    }
    name.to_string()
}

fn parse_simple_measure_ref(expr: &str) -> Option<(Option<String>, String)> {
    let parts = qualified_identifier_parts(expr)?;
    match parts.as_slice() {
        [measure] => Some((None, normalize_identifier_name(measure))),
        // Schema and catalog components are validated against the native
        // binding. The relation's visible name is the final qualifier.
        [.., qualifier, measure] => Some((
            Some(normalize_identifier_name(qualifier)),
            normalize_identifier_name(measure),
        )),
        _ => None,
    }
}

fn measure_columns_for_query_tables(
    info: &SelectInfo,
) -> (
    HashMap<String, HashSet<String>>,
    HashSet<String>,
) {
    let views = measure_views_snapshot();
    let mut by_qualifier: HashMap<String, HashSet<String>> = HashMap::new();
    let mut any_measure: HashSet<String> = HashSet::new();

    for table in &info.tables {
        if table.is_subquery {
            continue;
        }
        let maybe_view = views.iter().find(|(name, _)| name.eq_ignore_ascii_case(&table.table_name));
        let Some((_, view)) = maybe_view else {
            continue;
        };

        let measures: HashSet<String> = view
            .measures
            .iter()
            .map(|m| m.column_name.to_ascii_lowercase())
            .collect();
        if measures.is_empty() {
            continue;
        }

        any_measure.extend(measures.iter().cloned());

        let visible_name = table.alias.as_ref().unwrap_or(&table.table_name);
        by_qualifier.entry(visible_name.to_ascii_lowercase()).or_default().extend(measures);
    }

    (by_qualifier, any_measure)
}

fn select_item_is_implicit_measure_ref(
    item: &parser_ffi::SelectItem,
    by_qualifier: &HashMap<String, HashSet<String>>,
    any_measure: &HashSet<String>,
) -> bool {
    let Some(column) = &item.reference_column else {
        return false;
    };
    let column = column.to_ascii_lowercase();
    if let Some(qualifier) = &item.reference_qualifier {
        return by_qualifier
            .get(&qualifier.to_ascii_lowercase())
            .is_some_and(|columns| columns.contains(&column));
    }
    any_measure.contains(&column)
}

pub fn has_implicit_measure_refs(sql: &str) -> bool {
    if let Some(scopes) = parser_ffi::find_query_scopes(sql) {
        return scopes.iter().any(|scope| {
            let _scope = parser_ffi::QueryScopeGuard::enter(&scope.visible_ctes);
            sql.get(scope.start..scope.end).is_some_and(has_implicit_query_refs)
        });
    }
    has_implicit_query_refs(sql)
}

fn has_implicit_query_refs(sql: &str) -> bool {
    // Parsing resolves native table references in the caller's snapshot.
    // A new binding can have an empty namespace until this lookup.
    let info = match parser_ffi::parse_select(sql) {
        Ok(info) => info,
        Err(_) => return has_implicit_measure_refs_fallback(sql, &known_measure_names()),
    };

    let (by_qualifier, any_measure) = measure_columns_for_query_tables(&info);
    if any_measure.is_empty() {
        return false;
    }

    info.items
        .iter()
        .any(|item| {
            !item.is_aggregate
                && !item.is_star
                && !item.is_measure_ref
                && select_item_is_implicit_measure_ref(item, &by_qualifier, &any_measure)
        })
}

fn collect_top_level_select_item_ranges(sql: &str) -> Option<Vec<(usize, usize)>> {
    let query = sql;
    let select_pos = find_top_level_keyword(query, "SELECT", 0)?;
    let from_pos = find_top_level_keyword(query, "FROM", select_pos)?;
    let select_start = select_pos + "SELECT".len();
    if select_start >= from_pos {
        return None;
    }

    let bytes = query.as_bytes();
    let mut ranges = Vec::new();
    let mut item_start = select_start;
    let mut depth = 0i32;
    let mut i = select_start;
    let mut in_single = false;
    let mut in_double = false;

    while i < from_pos {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                if i + 1 < from_pos && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'"' {
                if i + 1 < from_pos && bytes[i + 1] == b'"' {
                    i += 2;
                    continue;
                }
                in_double = false;
            }
            i += 1;
            continue;
        }

        match b {
            b'\'' => in_single = true,
            b'"' => in_double = true,
            b'(' => depth += 1,
            b')' => {
                if depth > 0 {
                    depth -= 1;
                }
            }
            b',' if depth == 0 => {
                ranges.push((item_start, i));
                item_start = i + 1;
            }
            _ => {}
        }

        i += 1;
    }

    if item_start < from_pos {
        ranges.push((item_start, from_pos));
    }

    Some(ranges)
}

fn find_top_level_as_pos(item: &str) -> Option<usize> {
    let upper = item.to_uppercase();
    let bytes = item.as_bytes();
    let upper_bytes = upper.as_bytes();
    let mut depth = 0i32;
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;

    while i + 4 <= bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    i += 2;
                    continue;
                }
                in_double = false;
            }
            i += 1;
            continue;
        }

        match b {
            b'\'' => in_single = true,
            b'"' => in_double = true,
            b'(' => depth += 1,
            b')' => {
                if depth > 0 {
                    depth -= 1;
                }
            }
            _ => {}
        }

        if depth == 0 && upper_bytes[i..].starts_with(b" AS ") {
            return Some(i);
        }
        i += 1;
    }

    None
}

fn split_item_expr_and_alias(item: &str) -> (&str, Option<&str>) {
    if let Some(pos) = find_top_level_as_pos(item) {
        let expr = item[..pos].trim();
        let alias = item[pos..].trim();
        (expr, Some(alias))
    } else {
        (item.trim(), None)
    }
}

fn is_simple_known_measure_ref(expr: &str, known_measures: &HashSet<String>) -> bool {
    if has_aggregate_function(expr) {
        return false;
    }
    if expr.to_uppercase().contains(" AT ") {
        return false;
    }
    let Some((_, measure_name)) = parse_simple_measure_ref(expr) else {
        return false;
    };
    known_measures.contains(&measure_name)
}

fn starts_with_top_level_select_or_with(sql: &str) -> bool {
    let trimmed = sql.trim_start();
    let upper = trimmed.to_uppercase();
    upper.starts_with("SELECT ") || upper.starts_with("SELECT\n") || upper.starts_with("WITH ")
}

fn has_implicit_measure_refs_fallback(sql: &str, known_measures: &HashSet<String>) -> bool {
    if !starts_with_top_level_select_or_with(sql) {
        return false;
    }
    let Some(ranges) = collect_top_level_select_item_ranges(sql) else {
        return false;
    };
    ranges.into_iter().any(|(start, end)| {
        let item = sql[start..end].trim();
        if item.is_empty() {
            return false;
        }
        let (expr, _) = split_item_expr_and_alias(item);
        is_simple_known_measure_ref(expr, known_measures)
    })
}

fn rewrite_implicit_measure_refs_fallback(sql: &str, known_measures: &HashSet<String>) -> String {
    if !starts_with_top_level_select_or_with(sql) {
        return sql.to_string();
    }
    let Some(ranges) = collect_top_level_select_item_ranges(sql) else {
        return sql.to_string();
    };

    let mut replacements: Vec<(usize, usize, String)> = Vec::new();
    for (start, end) in ranges {
        let raw_item = &sql[start..end];
        let item = raw_item.trim();
        if item.is_empty() {
            continue;
        }

        let (expr, alias_clause) = split_item_expr_and_alias(item);
        if !is_simple_known_measure_ref(expr, known_measures) {
            continue;
        }

        let mut rewritten = format!("AGGREGATE({}) {}", expr.trim(), DEFAULT_CONTEXT_MARKER);
        if let Some(alias) = alias_clause {
            rewritten.push(' ');
            rewritten.push_str(alias);
        }
        // Preserve token separation before the next clause keyword (e.g. FROM).
        rewritten.push(' ');
        replacements.push((start, end, rewritten));
    }

    if replacements.is_empty() {
        return sql.to_string();
    }

    let mut result = sql.to_string();
    replacements.sort_by(|a, b| b.0.cmp(&a.0));
    for (start, end, rewritten) in replacements {
        if start <= end && end <= result.len() {
            result.replace_range(start..end, &rewritten);
        }
    }
    result
}

enum MeasureProjection {
    Evaluate,
    Forward,
    Registered,
}

fn rewrite_implicit_measure_refs(sql: &str, mode: MeasureProjection) -> String {
    let known_measures = known_measure_names();
    if known_measures.is_empty() {
        return sql.to_string();
    }

    let info = match parser_ffi::parse_select(sql) {
        Ok(info) => info,
        Err(_) => return rewrite_implicit_measure_refs_fallback(sql, &known_measures),
    };

    let (by_qualifier, any_measure) = measure_columns_for_query_tables(&info);
    if any_measure.is_empty() {
        if info.native_parsed {
            return sql.to_string();
        }
        return rewrite_implicit_measure_refs_fallback(sql, &known_measures);
    }

    let mut replacements: Vec<parser_ffi::Replacement> = Vec::new();
    for item in &info.items {
        if item.is_aggregate || item.is_star || item.is_measure_ref {
            continue;
        }
        if !select_item_is_implicit_measure_ref(item, &by_qualifier, &any_measure) {
            continue;
        }

        if info.native_parsed {
            let start = item.start_pos as usize;
            let end = item.end_pos as usize;
            let Some(expression) = sql.get(start..end).filter(|_| start < end) else {
                continue;
            };
            let output_alias = if item.alias.is_none() {
                item.reference_column.as_ref()
                    .map(|column| format!(" AS \"{}\"", column.replace('"', "\"\"")))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            replacements.push(parser_ffi::Replacement {
                start_pos: item.start_pos,
                end_pos: item.end_pos,
                replacement: match mode {
                    MeasureProjection::Evaluate =>
                        format!("AGGREGATE({expression}) {DEFAULT_CONTEXT_MARKER}{output_alias}"),
                    // Ordinary projections still need a reference for the
                    // consumer to discover the forwarded measure's lineage.
                    MeasureProjection::Forward => format!("ANY_VALUE({expression}){output_alias}"),
                    // Declarations already registered the formula and row
                    // identities. Match the physical slot of a local measure
                    // without introducing an aggregate over a bare measure.
                    MeasureProjection::Registered => format!("NULL{output_alias}"),
                },
            });
            continue;
        }

        // Plain measure refs follow paper default semantics (not VISIBLE).
        // Keep an internal marker so expansion can apply default context rules.
        let mut rewritten = format!(
            "AGGREGATE({}) {}",
            item.expression_sql.trim(),
            DEFAULT_CONTEXT_MARKER
        );
        if let Some(alias) = item.alias.as_ref().or(item.reference_column.as_ref()) {
            rewritten.push_str(&format!(" AS \"{}\"", alias.replace('"', "\"\"")));
        }
        // Ensure separator before the next token (e.g. FROM) when replacing final SELECT item.
        rewritten.push(' ');

        replacements.push(parser_ffi::Replacement {
            start_pos: item.start_pos,
            end_pos: item.end_pos,
            replacement: rewritten,
        });
    }

    if replacements.is_empty() {
        return sql.to_string();
    }

    parser_ffi::apply_replacements(sql, &replacements).unwrap_or_else(|_| sql.to_string())
}

fn has_forwarded_global_group(sql: &str) -> bool {
    find_top_level_keyword(sql, "HAVING", 0).is_some() ||
        parser_ffi::parse_select(sql).is_ok_and(|info| info.has_aggregate)
}

fn known_measure_names() -> HashSet<String> {
    let views = measure_views_snapshot();
    views
        .values()
        .flat_map(|view| view.measures.iter().map(|m| m.column_name.to_ascii_lowercase()))
        .collect()
}

fn is_measure_ref_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'"' | b'`' | b'[' | b']')
}

fn is_keyword_boundary(bytes: &[u8], start: usize, end: usize) -> bool {
    let left_ok = start == 0 || !(bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_');
    let right_ok = end >= bytes.len() || !(bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
    left_ok && right_ok
}

fn find_previous_measure_ref_bounds(sql: &str, at_start: usize) -> Option<(usize, usize)> {
    let bytes = sql.as_bytes();
    let mut end = at_start;
    while end > 0 && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    if end == 0 || bytes[end - 1] == b')' {
        return None;
    }

    let mut start = end;
    while start > 0 && is_measure_ref_char(bytes[start - 1]) {
        start -= 1;
    }
    if start == end {
        return None;
    }

    if start > 0 {
        let prev = bytes[start - 1];
        if is_measure_ref_char(prev) || prev == b')' {
            return None;
        }
    }

    Some((start, end))
}

fn rewrite_measure_at_refs(sql: &str) -> std::result::Result<String, String> {
    rewrite_measure_expressions(sql, true)
}

// WHERE runs before grouping. Its implicit context is the current source row,
// identified by the dimensions exposed by the view, never by hidden columns.
fn row_measure_expression(
    info: &SelectInfo, reference: &parser_ffi::MeasureReference,
) -> std::result::Result<Option<String>, String> {
    let Some(source) = info.tables.iter().find(|table| {
        !table.is_subquery && reference.qualifier.as_ref().is_none_or(|q| {
            table.alias.as_ref().unwrap_or(&table.table_name).eq_ignore_ascii_case(q)
        }) && get_measure_view(&table.table_name).is_some_and(|view| {
            view.measures.iter().any(|m| m.column_name.eq_ignore_ascii_case(&reference.column))
        })
    }) else { return Ok(None) };
    let resolved = resolve_measure_source(&reference.column, &source.table_name);
    let alias = source.alias.as_deref().unwrap_or(&source.table_name);
    let Some(view) = get_measure_view(&source.table_name) else { return Ok(None) };
    if view.volatile_projection {
        return Err("Cannot replay a volatile measure projection".to_string());
    }
    let query = view.metadata_query_sql.or_else(|| extract_view_query(&view.base_query))
        .unwrap_or(view.base_query);
    let quote = |name: &str| format!("\"{}\"", name.replace('"', "\"\""));
    // An aggregate or window in the defining SELECT is already a value on
    // the exposed row. Its value participates in correlation like any key.
    let dimensions = parser_ffi::parse_select(&query)?.items.iter()
        .filter(|item| !item.is_star || item.reference_column.is_some())
        .map(projection_name)
        .filter(|column| !view.measures.iter().any(|m| m.column_name.eq_ignore_ascii_case(column)))
        .map(|name| quote(&name))
        .collect::<Vec<_>>();
    // A VISIBLE recomputation may repeat this predicate inside another
    // correlated subquery. Give the row a distinct binding so its own
    // recomputation alias cannot shadow the consuming query's alias.
    let Some(mut rows) = resolved.base_relation_sql.clone() else { return Ok(None) };
    let mut formula = resolved.expression.clone();
    let mut occurrence_order = OccurrenceOrder::default();
    let mut modifiers = Vec::new();
    let mut export_state = false;
    if let Some(sql) = &reference.replacement {
        let calls = parser_ffi::find_aggregates(&format!("SELECT {sql}"))?;
        let Some(call) = calls.into_iter().next() else { return Ok(None) };
        export_state = call.export_state;
        if call.has_decorations {
            let qualifiers = [alias.to_string()];
            formula = decorate_formula(&resolved, call.call_sql.as_deref().unwrap_or_default(),
                                       &qualifiers, Some(alias), &mut rows, &mut occurrence_order)?;
        }
        modifiers = context_modifiers(call.modifiers);
    }
    let evaluated = evaluate_measure_formula(
        &formula, &rows, Some("__yardstick_row"), VisibleContext::default(), &dimensions,
        &modifiers, &resolved, export_state, &occurrence_order,
    );
    let expression = strip_grouping_markers(&decorated_recomputation_alias(evaluated, &rows));
    if dimensions.is_empty() {
        return Ok(Some(expression));
    }
    let projection = dimensions.iter().map(|column| format!("{}.{column} AS {column}", quote(alias)))
        .collect::<Vec<_>>().join(", ");
    Ok(Some(format!("(SELECT {expression} FROM (SELECT {projection}) __yardstick_row)")))
}

fn rewrite_measure_expressions(sql: &str, expand_stars: bool) -> std::result::Result<String, String> {
    rewrite_measure_clause(sql, expand_stars, true)
}

fn rewrite_measure_clause(sql: &str, expand_stars: bool, expand_aliases: bool) -> std::result::Result<String, String> {
    if let Ok(info) = parser_ffi::parse_select(sql) {
        if let Some(error) = info.measure_binding_error {
            return Err(error);
        }
        if let Some(expanded) = info.join_alias_sql {
            return rewrite_measure_clause(&expanded, expand_stars, expand_aliases);
        }
        if info.native_parsed || !info.at_references.is_empty() {
            let (by_qualifier, any_measure) = measure_columns_for_query_tables(&info);
            if any_measure.is_empty() {
                return Ok(sql.to_string());
            }
            let is_measure = |reference: &parser_ffi::MeasureReference| {
                let column = reference.column.to_ascii_lowercase();
                if let Some(qualifier) = &reference.qualifier {
                    by_qualifier.get(&qualifier.to_ascii_lowercase())
                        .is_some_and(|columns| columns.contains(&column))
                } else {
                    any_measure.contains(&column)
                }
            };
            // Apply aliases first. Consuming a shared suffix in the same
            // pass would leave its newly substituted leaves unmodified.
            let mut replacements = Vec::new();
            if expand_aliases {
                for reference in info.at_references.iter().filter(|r| r.expand_alias && is_measure(r)) {
                    replacements.push(parser_ffi::Replacement {
                        start_pos: reference.start_pos,
                        end_pos: reference.end_pos,
                        replacement: reference.replacement.clone().unwrap_or_default(),
                    });
                }
                if !replacements.is_empty() {
                    replacements.sort_by_key(|r| (r.start_pos, r.end_pos));
                    replacements.dedup_by_key(|r| (r.start_pos, r.end_pos));
                    if let Ok(expanded) = parser_ffi::apply_replacements(sql, &replacements) {
                        return rewrite_measure_clause(&expanded, expand_stars, false);
                    }
                    replacements.clear();
                }
            }
            let mut captures: HashMap<(u32, u32), Vec<String>> = HashMap::new();
            let mut volatile_shifts: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
            let parameter = std::cell::LazyCell::new(|| fact_column_name(sql, "__yardstick_captures"));
            for reference in &info.at_references {
                if reference.star || reference.expand_alias || !is_measure(reference) {
                    continue;
                }
                let start = reference.start_pos as usize;
                let end = reference.end_pos as usize;
                let Some(operand) = sql.get(start..end) else {
                    continue;
                };
                let replacement = if reference.in_where {
                    let Some(expression) = row_measure_expression(&info, reference)? else { continue };
                    expression
                } else if let Some(edit) = &reference.replacement {
                    edit.clone()
                } else {
                    format!("AGGREGATE({operand}) {DEFAULT_CONTEXT_MARKER}")
                };
                if reference.volatile_end > reference.volatile_start {
                    volatile_shifts.entry((reference.volatile_start, reference.volatile_end))
                        .or_default().push(replacements.len());
                }
                // Bind all subqueries outside the lambda in a single scalar
                // row. This preserves empty groups and GROUPING() in rollups.
                let replacement = if reference.lambda_end > reference.lambda_start {
                    let values = captures.entry((reference.lambda_start, reference.lambda_end)).or_default();
                    values.push(replacement);
                    format!("{}[{}]", *parameter, values.len())
                } else {
                    replacement
                };
                replacements.push(parser_ffi::Replacement {
                    start_pos: reference.start_pos,
                    end_pos: reference.end_pos,
                    replacement,
                });
            }
            for (span, leaves) in volatile_shifts {
                if leaves.len() < 2 { continue; }
                // Repeated references under one AT share its result. Different
                // leaves can have different sources and dimension bindings.
                // Never copy a volatile assignment into independent scans.
                let shifted = replacements[leaves[0]].replacement.clone();
                if leaves.iter().any(|&i| replacements[i].replacement != shifted) {
                    return Err("Cannot distribute a volatile AT across distinct measure expressions".to_string());
                }
                let values = captures.entry(span).or_default();
                values.push(shifted);
                for i in leaves {
                    replacements[i].replacement = format!("{}[{}]", *parameter, values.len());
                }
            }
            for ((start, end), values) in captures {
                replacements.push(parser_ffi::Replacement {
                    start_pos: start,
                    end_pos: start,
                    replacement: format!("list_transform([row({})], lambda {}: ", values.join(", "), *parameter),
                });
                replacements.push(parser_ffi::Replacement {
                    start_pos: end,
                    end_pos: end,
                    replacement: ")[1]".to_string(),
                });
            }
            // An implicit group from HAVING or an ordering key needs the
            // same explicit star slots as a spelled-out GROUP BY.
            let expand_stars = expand_stars || info.has_group_by || info.group_by_all ||
                info.at_references.iter().any(|r| !r.star && !r.in_where && is_measure(r));
            let mut expanded_star = false;
            for slots in info.at_references.chunk_by(|a, b| a.start_pos == b.start_pos) {
                // A slot without rendered SQL is an input of a computed
                // projection. Grouped inputs also need explicit direct slots
                // to bind ordinals before forwarding the measure lineage.
                if !slots[0].star || !slots.iter().any(|slot| {
                    (expand_stars || slot.replacement.is_none()) && is_measure(slot)
                }) {
                    continue;
                }
                let projection = slots.iter().filter_map(|slot| slot.replacement.as_deref())
                    .collect::<Vec<_>>().join(", ");
                expanded_star = true;
                replacements.push(parser_ffi::Replacement {
                    start_pos: slots[0].start_pos,
                    end_pos: slots[0].end_pos,
                    replacement: format!("{projection} "),
                });
            }
            // Several operands can consume the same enclosing AT or AGGREGATE.
            replacements.sort_by_key(|replacement| (replacement.start_pos, replacement.end_pos));
            replacements.dedup_by_key(|replacement| (replacement.start_pos, replacement.end_pos));
            let rewritten = parser_ffi::apply_replacements(sql, &replacements).unwrap_or_else(|_| sql.to_string());
            return if expanded_star && rewritten != sql {
                // REPLACE can introduce expressions that contain measures.
                rewrite_measure_expressions(&rewritten, false)
            } else {
                Ok(rewritten)
            };
        }
    }

    let known_measures = known_measure_names();
    if known_measures.is_empty() {
        return Ok(sql.to_string());
    }

    let bytes = sql.as_bytes();
    let upper = sql.to_uppercase();
    let upper_bytes = upper.as_bytes();
    let mut replacements: Vec<parser_ffi::Replacement> = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        match bytes[i] {
            b'\'' => {
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\'' {
                        if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                            i += 2;
                            continue;
                        }
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            b'"' => {
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'"' {
                        if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                            i += 2;
                            continue;
                        }
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            b'-' if i + 1 < bytes.len() && bytes[i + 1] == b'-' => {
                i += 2;
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'*' => {
                i += 2;
                while i + 1 < bytes.len() {
                    if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        i += 2;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            b'$' => {
                let mut tag_end = i + 1;
                while tag_end < bytes.len() && bytes[tag_end] != b'$' {
                    let tag_char = bytes[tag_end];
                    if !tag_char.is_ascii_alphanumeric() && tag_char != b'_' {
                        break;
                    }
                    tag_end += 1;
                }
                if tag_end < bytes.len() && bytes[tag_end] == b'$' {
                    let tag = &sql[i..=tag_end];
                    i = tag_end + 1;
                    if let Some(relative_end) = sql[i..].find(tag) {
                        i += relative_end + tag.len();
                    }
                    continue;
                }
            }
            _ => {}
        }

        if i + 2 <= bytes.len()
            && upper_bytes[i..].starts_with(b"AT")
            && is_keyword_boundary(bytes, i, i + 2)
        {
            let mut j = i + 2;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'(' {
                if let Some((start, end)) = find_previous_measure_ref_bounds(sql, i) {
                    let token = sql[start..end].trim();
                    if let Some((_, measure_name)) = parse_simple_measure_ref(token) {
                        if known_measures.contains(&measure_name) {
                            replacements.push(parser_ffi::Replacement {
                                start_pos: start as u32,
                                end_pos: end as u32,
                                replacement: format!("AGGREGATE({token})"),
                            });
                        }
                    }
                }
            }
            i += 2;
            continue;
        }

        i += 1;
    }

    if replacements.is_empty() {
        return Ok(sql.to_string());
    }

    Ok(parser_ffi::apply_replacements(sql, &replacements).unwrap_or_else(|_| sql.to_string()))
}

pub fn has_measure_at_refs(sql: &str) -> bool {
    // A binding error also needs to reach the extension's bind path.
    let needs_binding = |query: &str| !rewrite_measure_at_refs(query).is_ok_and(|rewritten| rewritten == query);
    if let Some(scopes) = parser_ffi::find_query_scopes(sql) {
        return scopes.iter().any(|scope| {
            let _scope = parser_ffi::QueryScopeGuard::enter(&scope.visible_ctes);
            sql.get(scope.start..scope.end).is_some_and(needs_binding)
        });
    }
    needs_binding(sql)
}

fn strip_measure_qualifier(measure: &str) -> String {
    extract_last_qualified_identifier(measure).unwrap_or_else(|| measure.trim().to_string())
}

/// Check if SQL contains curly brace measure syntax: `{column}`
pub fn has_curly_brace_measure(sql: &str) -> bool {
    !curly_brace_measure_spans(sql).is_empty()
}

/// Convert curly brace syntax `{column}` to `AGGREGATE(column)`
pub fn expand_curly_braces(sql: &str) -> String {
    let mut result = String::with_capacity(sql.len());
    let mut cursor = 0;
    for (start, end) in curly_brace_measure_spans(sql) {
        result.push_str(&sql[cursor..start]);
        result.push_str("AGGREGATE(");
        result.push_str(&sql[start + 1..end - 1]);
        result.push(')');
        cursor = end;
    }
    result.push_str(&sql[cursor..]);
    result
}

// Both entry points must recognize exactly the same syntax. Only identifier
// references are shorthand: DuckDB struct/map literals and incomplete input
// retain their original bytes for the SQL parser to interpret.
fn curly_brace_measure_spans(sql: &str) -> Vec<(usize, usize)> {
    let bytes = sql.as_bytes();
    let mut spans = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        i = skip_ws_and_comments(sql, i);
        if i == bytes.len() {
            break;
        }
        if matches!(bytes[i], b'\'' | b'"' | b'`') {
            i = skip_source_quote(sql, i);
            continue;
        }
        if let Some(delimiter) = dollar_quote_delimiter_at(sql, i) {
            let body_start = i + delimiter.len();
            i = sql[body_start..]
                .find(delimiter)
                .map_or(bytes.len(), |end| body_start + end + delimiter.len());
            continue;
        }
        if bytes[i] == b'{' {
            if let Some(end) = curly_brace_reference_end(sql, i + 1) {
                spans.push((i, end));
                i = end;
                continue;
            }
        }
        // Byte scanning is safe here: only ASCII delimiters create slices.
        i += 1;
    }
    spans
}

fn curly_brace_reference_end(sql: &str, mut i: usize) -> Option<usize> {
    let bytes = sql.as_bytes();
    loop {
        i = skip_ws_and_comments(sql, i);
        let first = sql.get(i..)?.chars().next()?;
        if first == '"' {
            let (end, _) = parse_identifier_token(sql, i)?;
            i = end;
        } else {
            if first != '_' && !first.is_alphabetic() {
                return None;
            }
            i += first.len_utf8();
            while let Some(ch) = sql[i..].chars().next() {
                if !ch.is_alphanumeric() && ch != '_' && ch != '$' {
                    break;
                }
                i += ch.len_utf8();
            }
        }
        i = skip_ws_and_comments(sql, i);
        match bytes.get(i) {
            Some(b'.') => i += 1,
            Some(b'}') => return Some(i + 1),
            _ => return None,
        }
    }
}

fn skip_ws_and_comments(sql: &str, mut i: usize) -> usize {
    let bytes = sql.as_bytes();
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
        } else if bytes[i..].starts_with(b"--") {
            i += 2;
            while i < bytes.len() && !matches!(bytes[i], b'\n' | b'\r') {
                i += 1;
            }
        } else if bytes[i..].starts_with(b"/*") {
            i += 2;
            let mut depth = 1;
            while i < bytes.len() && depth > 0 {
                if bytes[i..].starts_with(b"/*") {
                    depth += 1;
                    i += 2;
                } else if bytes[i..].starts_with(b"*/") {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
        } else {
            break;
        }
    }
    i
}

fn skip_source_quote(sql: &str, mut i: usize) -> usize {
    let bytes = sql.as_bytes();
    let quote = bytes[i];
    if quote != b'\'' || !is_escape_string_quote_at(sql, i) {
        return skip_quoted_sql(bytes, i, quote);
    }
    i += 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i = (i + 2).min(bytes.len());
        } else if bytes[i] == quote {
            i += 1;
            if i == bytes.len() || bytes[i] != quote {
                break;
            }
            i += 1;
        } else {
            i += 1;
        }
    }
    i
}

// =============================================================================
// Nom Parsers - AT Syntax
// =============================================================================

/// Parse AT (ALL) with no dimension - grand total
fn at_all_global(input: &str) -> IResult<&str, ContextModifier> {
    let (input, _) = tag_no_case("ALL")(input)?;
    // Must be followed by ) or whitespace then ), or end of input, not an identifier
    let (input, _) = multispace0(input)?;
    // Succeed if at end of input OR at closing paren
    if input.is_empty() || input.starts_with(')') ||
        ["ALL", "SET", "WHERE", "VISIBLE"].iter()
            .any(|keyword| matches_keyword_at(&input.to_ascii_uppercase(), 0, keyword)) {
        Ok((input, ContextModifier::AllGlobal))
    } else {
        Err(nom::Err::Error(nom::error::Error::new(
            input,
            nom::error::ErrorKind::Char,
        )))
    }
}

/// Parse AT (ALL dimension) - remove dimension from context
/// Supports ad hoc dimensions: `ALL region` or `ALL MONTH(date)`
fn at_all(input: &str) -> IResult<&str, ContextModifier> {
    let (input, _) = tag_no_case("ALL")(input)?;
    let (input, _) = multispace1(input)?;
    let (input, dim) = expression_or_identifier(input)?;
    Ok((input, ContextModifier::All(dim)))
}

/// Parse AT (VISIBLE) - respect outer query's WHERE clause
fn at_visible(input: &str) -> IResult<&str, ContextModifier> {
    let (input, _) = tag_no_case("VISIBLE")(input)?;
    Ok((input, ContextModifier::Visible))
}

/// Parse CURRENT dimension reference in expressions
/// CURRENT is resolved later once GROUP BY/WHERE context is known.
fn parse_current_in_expr(expr: &str) -> String {
    expr.trim().to_string()
}

/// Parse AT (SET dimension = expr)
/// Supports ad hoc dimensions: `SET year = 2023` or `SET MONTH(date) = 3`
fn at_set(input: &str) -> IResult<&str, ContextModifier> {
    let (input, _) = tag_no_case("SET")(input)?;
    let (input, _) = multispace1(input)?;
    let (input, dim) = expression_or_identifier(input)?;
    let (input, _) = multispace0(input)?;
    if matches_keyword_at(&input.to_ascii_uppercase(), 0, "IN") {
        let values = input[2..].trim_start();
        let (remaining, list) = recognize(delimited(char('('), balanced_parens, char(')')))(values)?;
        if list[1..list.len() - 1].trim().is_empty() {
            return Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::NonEmpty)));
        }
        return Ok((remaining, ContextModifier::SetIn(dim, list.to_string())));
    }
    let (input, _) = char('=')(input)?;
    let (input, _) = multispace0(input)?;
    let end = modifier_expression_end(input);
    let expr = &input[..end];
    // Process CURRENT references in the expression
    let processed_expr = parse_current_in_expr(expr.trim());
    Ok((&input[end..], ContextModifier::Set(dim, processed_expr)))
}

fn modifier_expression_end(input: &str) -> usize {
    // The predicate may be followed by another modifier. Only split where
    // the prefix is a complete SQL expression, so a column named "visible"
    // or a keyword inside a string/subquery is not mistaken for a modifier.
    let mut end = input.len();
    for keyword in ["VISIBLE", "SET", "ALL", "WHERE"] {
        let mut start = 0;
        while let Some(position) = find_top_level_keyword(input, keyword, start) {
            if position < end && position > 0 &&
                parser_ffi::parse_expression(input[..position].trim()).is_ok() {
                end = position;
                break;
            }
            start = position + keyword.len();
        }
    }
    end
}

/// Parse AT (WHERE condition)
fn at_where(input: &str) -> IResult<&str, ContextModifier> {
    let (input, _) = tag_no_case("WHERE")(input)?;
    let (input, _) = multispace1(input)?;
    let end = modifier_expression_end(input);
    let stripped = strip_at_where_qualifiers(input[..end].trim());
    Ok((&input[end..], ContextModifier::Where(stripped)))
}

/// Parse any AT modifier content
fn at_modifier(input: &str) -> IResult<&str, ContextModifier> {
    let (input, _) = multispace0(input)?;
    // Order matters: at_all_global must come before at_all since both start with "ALL"
    alt((at_all_global, at_all, at_set, at_where, at_visible))(input)
}

/// Parse AT modifier from string (public API)
pub fn parse_at_modifier(content: &str) -> Result<ContextModifier> {
    at_modifier(content)
        .map(|(_, m)| m)
        .map_err(|e| YardstickError::Validation(format!("Failed to parse AT modifier: {e:?}")))
}

/// Check if SQL contains AT syntax using nom
pub fn has_at_syntax(sql: &str) -> bool {
    // Look for pattern: ) AT (
    let mut pattern = tuple((
        char::<_, nom::error::Error<&str>>(')'),
        multispace0,
        tag_no_case("AT"),
        multispace0,
        char('('),
    ));

    let mut remaining = sql;
    while !remaining.is_empty() {
        if pattern(remaining).is_ok() {
            return true;
        }
        if remaining.len() > 1 {
            remaining = &remaining[1..];
        } else {
            break;
        }
    }
    false
}

/// Parsed AGGREGATE with optional AT
#[derive(Debug)]
pub struct AggregateCall {
    pub measure_name: String,
    pub at_modifier: Option<ContextModifier>,
    pub start_pos: usize,
    pub end_pos: usize,
}

/// Parse multiple modifiers inside a single AT clause (e.g., AT (SET year = year - 1 VISIBLE))
fn at_modifiers_content(input: &str) -> IResult<&str, Vec<ContextModifier>> {
    fn starts_with_modifier_keyword(s: &str) -> bool {
        let trimmed = s.trim_start();
        let upper = trimmed.to_uppercase();
        upper.starts_with("ALL ")
            || upper == "ALL"
            || upper.starts_with("SET ")
            || upper.starts_with("WHERE ")
            || upper == "VISIBLE"
            || upper.starts_with("VISIBLE ")
    }

    let mut modifiers = Vec::new();
    let mut remaining = input.trim();

    // Keep parsing modifiers until we can't parse any more
    while !remaining.is_empty() {
        let result = at_modifier(remaining);
        match result {
            Ok((rest, modifier)) => {
                modifiers.push(modifier);
                remaining = rest.trim();

                if let Some(ContextModifier::All(_)) = modifiers.last() {
                    while !remaining.is_empty() && !starts_with_modifier_keyword(remaining) {
                        if let Ok((after_dim, dim)) = expression_or_identifier(remaining) {
                            modifiers.push(ContextModifier::All(dim));
                            remaining = after_dim.trim();
                        } else {
                            break;
                        }
                    }
                }
            }
            Err(_) => break,
        }
    }

    if modifiers.is_empty() {
        Err(nom::Err::Error(nom::error::Error::new(
            input,
            nom::error::ErrorKind::Tag,
        )))
    } else {
        Ok((remaining, modifiers))
    }
}

/// Parse AGGREGATE(measure) optionally followed by one or more AT (modifier) clauses
/// Returns Vec<ContextModifier> to support both chaining and multiple modifiers in single AT
fn aggregate_with_at(input: &str) -> IResult<&str, (&str, Vec<ContextModifier>)> {
    let (input, _) = tag_no_case("AGGREGATE")(input)?;
    let (input, _) = multispace0(input)?;
    let (input, measure) = delimited(char('('), balanced_parens, char(')'))(input)?;

    // Collect all AT modifiers (for chaining and multi-modifier AT clauses)
    let mut all_modifiers = Vec::new();
    let mut remaining = input;

    loop {
        // Try to parse AT (...)
        let at_start: IResult<&str, _> =
            tuple((multispace0, tag_no_case("AT"), multispace0, char('(')))(remaining);

        match at_start {
            Ok((after_open, _)) => {
                // Find the matching close paren
                if let Ok((after_content, content)) = balanced_parens(after_open) {
                    // Skip the closing paren
                    if let Ok((after_close, _)) =
                        char::<_, nom::error::Error<&str>>(')')(after_content)
                    {
                        // Parse modifiers from content
                        if let Ok((_, mods)) = at_modifiers_content(content) {
                            // A later AT clause is the outer context operator.
                            // Keep each clause's written order, but apply the
                            // outer clause before its operand's modifiers.
                            all_modifiers.splice(0..0, mods);
                        }
                        remaining = after_close;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            Err(_) => break,
        }
    }

    Ok((remaining, (measure.trim(), all_modifiers)))
}

/// Extract all AGGREGATE(...) [AT (...)]+ patterns from SQL with full modifier list
fn aggregate_call_starts_outside_literals(sql: &str) -> Vec<usize> {
    let bytes = sql.as_bytes();
    let len = bytes.len();
    let mut starts = Vec::new();
    let mut i = 0;

    let is_ident_start = |b: u8| b.is_ascii_alphabetic() || b == b'_';
    let is_ident_char = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let skip_whitespace = |mut idx: usize| -> usize {
        while idx < len && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        idx
    };

    while i < len {
        match bytes[i] {
            b'\'' => {
                i += 1;
                while i < len {
                    if bytes[i] == b'\'' {
                        if i + 1 < len && bytes[i + 1] == b'\'' {
                            i += 2;
                        } else {
                            i += 1;
                            break;
                        }
                    } else {
                        i += 1;
                    }
                }
            }
            b'"' => {
                i += 1;
                while i < len {
                    if bytes[i] == b'"' {
                        if i + 1 < len && bytes[i + 1] == b'"' {
                            i += 2;
                        } else {
                            i += 1;
                            break;
                        }
                    } else {
                        i += 1;
                    }
                }
            }
            b'-' if i + 1 < len && bytes[i + 1] == b'-' => {
                i += 2;
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if i + 1 < len && bytes[i + 1] == b'*' => {
                i += 2;
                while i + 1 < len {
                    if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        i += 2;
                        break;
                    }
                    i += 1;
                }
            }
            b'$' => {
                let tag_start = i;
                let mut tag_end = i + 1;
                while tag_end < len && is_ident_char(bytes[tag_end]) {
                    tag_end += 1;
                }
                if tag_end < len && bytes[tag_end] == b'$' {
                    let tag = &sql[tag_start..tag_end + 1];
                    if let Some(end_offset) = sql[tag_end + 1..].find(tag) {
                        i = tag_end + 1 + end_offset + tag.len();
                    } else {
                        i = tag_end + 1;
                    }
                } else {
                    i += 1;
                }
            }
            b if is_ident_start(b) => {
                let mut token_start = i;
                let mut token_end = i + 1;
                while token_end < len && is_ident_char(bytes[token_end]) {
                    token_end += 1;
                }

                let mut pos = token_end;
                loop {
                    pos = skip_whitespace(pos);
                    if pos >= len || bytes[pos] != b'.' {
                        break;
                    }
                    pos += 1;
                    pos = skip_whitespace(pos);
                    if pos < len && is_ident_start(bytes[pos]) {
                        token_start = pos;
                        token_end = pos + 1;
                        while token_end < len && is_ident_char(bytes[token_end]) {
                            token_end += 1;
                        }
                        pos = token_end;
                    } else if pos < len && bytes[pos] == b'"' {
                        pos += 1;
                        while pos < len {
                            if bytes[pos] == b'"' {
                                if pos + 1 < len && bytes[pos + 1] == b'"' {
                                    pos += 2;
                                } else {
                                    pos += 1;
                                    break;
                                }
                            } else {
                                pos += 1;
                            }
                        }
                    } else {
                        break;
                    }
                }

                let after_ws = skip_whitespace(pos);
                if after_ws < len
                    && bytes[after_ws] == b'('
                    && sql[token_start..token_end].eq_ignore_ascii_case("AGGREGATE")
                {
                    starts.push(token_start);
                }
                i = pos;
            }
            _ => i += 1,
        }
    }

    starts
}

pub fn extract_aggregate_with_at_full(
    sql: &str,
) -> Vec<(String, Vec<ContextModifier>, usize, usize)> {
    let mut results = Vec::new();

    for start in aggregate_call_starts_outside_literals(sql) {
        if let Ok((remaining, (measure, modifiers))) = aggregate_with_at(&sql[start..]) {
            if !modifiers.is_empty() {
                let end = sql.len() - remaining.len();
                results.push((measure.to_string(), modifiers, start, end));
            }
        }
    }

    results
}

/// Consume the native frontend's structured calls after all source rewrites.
/// Older DuckDB versions cannot parse AT syntax and retain the legacy parser.
fn parse_aggregate_modifiers(sql: &str) -> Vec<(String, Vec<ContextModifier>, usize, usize)> {
    parse_context_calls(sql, false)
}

fn context_modifiers(modifiers: Vec<parser_ffi::AtModifier>) -> Vec<ContextModifier> {
    modifiers
        .into_iter()
        .filter_map(|modifier| {
            use parser_ffi::AtType;
            match modifier.modifier_type {
                AtType::None => None,
                AtType::AllGlobal => Some(ContextModifier::AllGlobal),
                AtType::AllDim => {
                    Some(ContextModifier::All(modifier.dimension.unwrap_or_default()))
                }
                AtType::Set => Some(ContextModifier::Set(
                    modifier.dimension.unwrap_or_default(),
                    modifier.value.unwrap_or_default(),
                )),
                AtType::SetIn => Some(ContextModifier::SetIn(
                    modifier.dimension.unwrap_or_default(),
                    modifier.value.unwrap_or_default(),
                )),
                AtType::Where => {
                    Some(ContextModifier::Where(modifier.value.unwrap_or_default()))
                }
                AtType::Visible => Some(ContextModifier::Visible),
            }
        })
        .collect()
}

fn parse_context_calls(sql: &str, include_plain: bool) -> Vec<(String, Vec<ContextModifier>, usize, usize)> {
    let calls = match parser_ffi::find_aggregates(sql) {
        Ok(calls) => calls,
        Err(_) if include_plain => {
            return aggregate_call_starts_outside_literals(sql).into_iter().filter_map(|start| {
                let (rest, (expr, modifiers)) = aggregate_with_at(&sql[start..]).ok()?;
                Some((expr.to_string(), modifiers, start, sql.len() - rest.len()))
            }).collect();
        }
        Err(_) => return extract_aggregate_with_at_full(sql),
    };
    calls
        .into_iter()
        .filter_map(|call| {
            let modifiers = context_modifiers(call.modifiers);
            if modifiers.is_empty() && !include_plain {
                None
            } else {
                Some((
                    call.measure_name,
                    modifiers,
                    call.start_pos as usize,
                    call.end_pos as usize,
                ))
            }
        })
        .collect()
}

/// Extract all AGGREGATE(...) [AT (...)] patterns from SQL (legacy - returns first modifier)
pub fn extract_aggregate_with_at(sql: &str) -> Vec<(String, ContextModifier, usize, usize)> {
    extract_aggregate_with_at_full(sql)
        .into_iter()
        .map(|(measure, mut modifiers, start, end)| {
            // For backward compatibility, combine modifiers
            let modifier = if modifiers.len() == 1 {
                modifiers.remove(0)
            } else {
                // Check if all are ALL modifiers
                let all_are_all = modifiers
                    .iter()
                    .all(|m| matches!(m, ContextModifier::All(_) | ContextModifier::AllGlobal));
                if all_are_all {
                    ContextModifier::AllGlobal
                } else {
                    modifiers.remove(0)
                }
            };
            (measure, modifier, start, end)
        })
        .collect()
}

/// Extract all AGGREGATE() calls without AT
pub fn extract_all_aggregate_calls(sql: &str) -> Vec<(String, usize, usize)> {
    if let Ok((calls, true)) = parser_ffi::find_aggregates_with_source(sql) {
        return calls
            .into_iter()
            .filter(|call| call.modifiers.is_empty() && parse_simple_measure_ref(&call.measure_name).is_some())
            .map(|call| (call.measure_name, call.start_pos as usize, call.end_pos as usize))
            .collect();
    }
    let mut results = Vec::new();

    for start in aggregate_call_starts_outside_literals(sql) {
        if let Ok((remaining, (measure, modifiers))) = aggregate_with_at(&sql[start..]) {
            // Only include calls WITHOUT AT modifier, and only when the argument
            // is a simple identifier (measure name). This avoids intercepting
            // DuckDB's built-in aggregate([list], 'fn') list function.
            if modifiers.is_empty() && parse_simple_measure_ref(measure).is_some() {
                let end = sql.len() - remaining.len();
                results.push((measure.to_string(), start, end));
            }
        }
    }

    results
}

// =============================================================================
// Nom Parsers - CREATE VIEW
// =============================================================================

/// Extract view name from CREATE VIEW statement
pub fn extract_view_name(sql: &str) -> Option<String> {
    let upper = sql.to_ascii_uppercase();
    let mut idx = skip_ws_and_comments(sql, 0);
    if !matches_keyword_at(&upper, idx, "CREATE") {
        return None;
    }
    idx = skip_ws_and_comments(sql, idx + "CREATE".len());
    if matches_keyword_at(&upper, idx, "OR") {
        idx = skip_ws_and_comments(sql, idx + "OR".len());
        if !matches_keyword_at(&upper, idx, "REPLACE") {
            return None;
        }
        idx = skip_ws_and_comments(sql, idx + "REPLACE".len());
    }
    for keyword in ["TEMPORARY", "TEMP"] {
        if matches_keyword_at(&upper, idx, keyword) {
            idx = skip_ws_and_comments(sql, idx + keyword.len());
            break;
        }
    }
    if !matches_keyword_at(&upper, idx, "VIEW") {
        return None;
    }
    idx = skip_ws_and_comments(sql, idx + "VIEW".len());
    if matches_keyword_at(&upper, idx, "IF") {
        idx = skip_ws_and_comments(sql, idx + "IF".len());
        if !matches_keyword_at(&upper, idx, "NOT") {
            return None;
        }
        idx = skip_ws_and_comments(sql, idx + "NOT".len());
        if !matches_keyword_at(&upper, idx, "EXISTS") {
            return None;
        }
        idx = skip_ws_and_comments(sql, idx + "EXISTS".len());
    }
    let end = parse_qualified_name_span(sql, idx)?;
    extract_last_qualified_identifier(&sql[idx..end])
}

/// Extract view name from DROP VIEW statement
pub fn extract_drop_view_name(sql: &str) -> Option<String> {
    let upper = sql.to_uppercase();
    let mut idx = skip_ws_and_comments(sql, 0);
    if !matches_keyword_at(&upper, idx, "DROP") {
        return None;
    }
    idx += "DROP".len();
    idx = skip_ws_and_comments(sql, idx);

    if !matches_keyword_at(&upper, idx, "VIEW") {
        return None;
    }
    idx += "VIEW".len();
    idx = skip_ws_and_comments(sql, idx);

    if matches_keyword_at(&upper, idx, "IF") {
        idx += "IF".len();
        idx = skip_ws_and_comments(sql, idx);
        if !matches_keyword_at(&upper, idx, "EXISTS") {
            return None;
        }
        idx += "EXISTS".len();
        idx = skip_ws_and_comments(sql, idx);
    }

    let end = parse_qualified_name_span(sql, idx)?;
    let mut tail = skip_ws_and_comments(sql, end);
    if matches_keyword_at(&upper, tail, "CASCADE") {
        tail += "CASCADE".len();
    } else if matches_keyword_at(&upper, tail, "RESTRICT") {
        tail += "RESTRICT".len();
    }
    if !is_statement_tail(sql, tail) {
        return None;
    }
    extract_last_qualified_identifier(&sql[idx..end])
}

/// Extract table name from SQL FROM clause
pub fn extract_table_name_from_sql(sql: &str) -> Option<String> {
    extract_table_and_alias_from_sql(sql).map(|(name, _)| name)
}

/// Extract table name and optional alias from SQL FROM clause
/// Returns (table_name, Option<alias>)
pub fn extract_table_and_alias_from_sql(sql: &str) -> Option<(String, Option<String>)> {
    let from_pos = find_top_level_keyword(sql, "FROM", 0)?;
    let upper = sql.to_uppercase();
    let i = skip_ws_and_comments(sql, from_pos + 4);
    let bytes = sql.as_bytes();
    if i >= bytes.len() || bytes[i] == b'(' {
        return None;
    }

    let table_end = parse_qualified_name_span(sql, i)?;
    let raw_table = sql[i..table_end].trim();
    let table_name =
        extract_last_qualified_identifier(raw_table).unwrap_or_else(|| raw_table.to_string());

    let j = skip_ws_and_comments(sql, table_end);
    if j >= bytes.len() || sql[j..].starts_with(';') {
        return Some((table_name, None));
    }

    if matches_keyword_at(&upper, j, "WHERE")
        || matches_keyword_at(&upper, j, "GROUP")
        || matches_keyword_at(&upper, j, "ORDER")
        || matches_keyword_at(&upper, j, "LIMIT")
        || matches_keyword_at(&upper, j, "HAVING")
        || matches_keyword_at(&upper, j, "JOIN")
    {
        return Some((table_name, None));
    }

    if let Some((_, alias)) = parse_alias_span(sql, j) {
        Some((table_name, Some(alias)))
    } else {
        Some((table_name, None))
    }
}

fn insert_primary_table_alias(sql: &str, alias: &str) -> Option<String> {
    // Cases:
    // - no top-level FROM: leave unchanged
    // - FROM starts with subquery: leave unchanged
    // - existing alias (with or without AS, quoted or unquoted): leave unchanged
    // - no alias: insert the provided alias after the primary table name
    let from_pos = find_top_level_keyword(sql, "FROM", 0)?;
    let bytes = sql.as_bytes();
    let i = skip_ws_and_comments(sql, from_pos + 4);
    if i >= bytes.len() || bytes[i] == b'(' {
        return None;
    }

    let table_end = parse_qualified_name_span(sql, i)?;
    let j = skip_ws_and_comments(sql, table_end);
    if parse_alias_span(sql, j).is_some() {
        return None;
    }

    let mut result = String::with_capacity(sql.len() + alias.len() + 1);
    result.push_str(&sql[..table_end]);
    result.push(' ');
    result.push_str(alias);
    result.push_str(&sql[table_end..]);
    Some(result)
}

/// Extract the SELECT/WITH query from a CREATE VIEW statement
fn extract_view_query(sql: &str) -> Option<String> {
    let upper = sql.to_ascii_uppercase();
    let mut position = skip_ws_and_comments(sql, 0);
    if matches_keyword_at(&upper, position, "SELECT") || matches_keyword_at(&upper, position, "WITH") {
        return Some(sql[position..].trim_end().to_string());
    }
    let consume = |position: &mut usize, keyword: &str| {
        if !matches_keyword_at(&upper, *position, keyword) {
            return false;
        }
        *position = skip_ws_and_comments(sql, *position + keyword.len());
        true
    };
    if !consume(&mut position, "CREATE") {
        return None;
    }
    if consume(&mut position, "OR") && !consume(&mut position, "REPLACE") {
        return None;
    }
    if !consume(&mut position, "TEMPORARY") {
        consume(&mut position, "TEMP");
    }
    if !consume(&mut position, "VIEW") {
        return None;
    }
    if consume(&mut position, "IF")
        && (!consume(&mut position, "NOT") || !consume(&mut position, "EXISTS"))
    {
        return None;
    }
    position = parse_qualified_name_span(sql, position)?;
    // AS in a quoted name, explicit column list, or view options is not the
    // query delimiter. The native parser validates the header; retain the
    // original query spelling for shared dimension and relation extraction.
    let delimiter = find_top_level_keyword(sql, "AS", position)?;
    let query_start = skip_ws_and_comments(sql, delimiter + "AS".len());
    (query_start < sql.len()).then(|| sql[query_start..].trim_end().to_string())
}

fn is_boundary_char(ch: Option<char>) -> bool {
    ch.map_or(true, |c| !c.is_alphanumeric() && c != '_')
}

fn is_statement_tail(sql: &str, mut idx: usize) -> bool {
    let bytes = sql.as_bytes();
    idx = skip_ws_and_comments(sql, idx);
    while idx < bytes.len() && bytes[idx] == b';' {
        idx += 1;
        idx = skip_ws_and_comments(sql, idx);
    }
    idx == bytes.len()
}

fn qualified_identifier_parts(input: &str) -> Option<Vec<&str>> {
    let bytes = input.as_bytes();
    let mut parts = Vec::new();
    let mut i = skip_ws_and_comments(input, 0);
    loop {
        let (end, _) = parse_identifier_token(input, i)?;
        parts.push(&input[i..end]);
        i = skip_ws_and_comments(input, end);
        if i == bytes.len() {
            return Some(parts);
        }
        if bytes[i] != b'.' {
            return None;
        }
        i = skip_ws_and_comments(input, i + 1);
    }
}

// Keep the spelling (including quotes) when using a dimension in generated SQL.
// Expressions, unlike qualified references, must remain intact.
fn dimension_sql_name(input: &str) -> &str {
    qualified_identifier_parts(input)
        .and_then(|parts| parts.last().copied())
        .unwrap_or_else(|| input.trim())
}

fn extract_last_qualified_identifier(input: &str) -> Option<String> {
    let parts = qualified_identifier_parts(input)?;
    parts.last().map(|name| decode_identifier_name(name))
}

fn parse_identifier_token(sql: &str, start: usize) -> Option<(usize, bool)> {
    let bytes = sql.as_bytes();
    if start >= bytes.len() {
        return None;
    }
    let first = bytes[start];
    if first == b'"' || first == b'`' || first == b'[' {
        let end_char = match first {
            b'"' => b'"',
            b'`' => b'`',
            _ => b']',
        };
        let mut i = start + 1;
        while i < bytes.len() {
            if bytes[i] == end_char {
                if i + 1 < bytes.len() && bytes[i + 1] == end_char {
                    i += 2;
                    continue;
                }
                return Some((i + 1, true));
            }
            i += 1;
        }
        return None;
    }
    let first_char = sql.get(start..)?.chars().next()?;
    if !first_char.is_alphabetic() && first_char != '_' {
        return None;
    }
    let mut i = start + first_char.len_utf8();
    while let Some(ch) = sql[i..].chars().next() {
        if !ch.is_alphanumeric() && ch != '_' && ch != '$' {
            break;
        }
        i += ch.len_utf8();
    }
    Some((i, false))
}

fn parse_qualified_name_span(sql: &str, start: usize) -> Option<usize> {
    let bytes = sql.as_bytes();
    let mut i = start;
    let (mut end, _) = parse_identifier_token(sql, i)?;
    i = end;

    loop {
        let mut j = skip_ws_and_comments(sql, i);
        if j >= bytes.len() || bytes[j] != b'.' {
            break;
        }
        j += 1;
        j = skip_ws_and_comments(sql, j);
        let (next_end, _) = parse_identifier_token(sql, j)?;
        end = next_end;
        i = end;
    }

    Some(end)
}

fn parse_alias_span(sql: &str, start: usize) -> Option<(usize, String)> {
    let upper = sql.to_uppercase();
    let mut i = skip_ws_and_comments(sql, start);
    let bytes = sql.as_bytes();
    if i >= bytes.len() {
        return None;
    }

    if matches_keyword_at(&upper, i, "AS") {
        i += 2;
        i = skip_ws_and_comments(sql, i);
    }

    let (end, quoted) = parse_identifier_token(sql, i)?;
    let raw = sql[i..end].trim().to_string();
    if quoted {
        return Some((end, raw));
    }

    let alias_upper = raw.to_uppercase();
    if matches!(
        alias_upper.as_str(),
        "WHERE"
            | "GROUP"
            | "ORDER"
            | "LIMIT"
            | "OFFSET"
            | "FETCH"
            | "HAVING"
            | "JOIN"
            | "ON"
            | "USING"
            | "INNER"
            | "LEFT"
            | "RIGHT"
            | "FULL"
            | "CROSS"
            | "SEMI"
            | "ANTI"
            | "ASOF"
            | "NATURAL"
            | "POSITIONAL"
            | "UNION"
            | "EXCEPT"
            | "INTERSECT"
            | "WINDOW"
            | "QUALIFY"
    ) {
        return None;
    }

    Some((end, raw))
}

fn find_top_level_keyword(sql: &str, keyword: &str, start: usize) -> Option<usize> {
    let upper = sql.to_ascii_uppercase();
    let upper_bytes = upper.as_bytes();
    let keyword_upper = keyword.to_uppercase();
    let keyword_parts: Vec<&str> = keyword_upper.split_whitespace().collect();
    if keyword_parts.is_empty() {
        return None;
    }
    let keyword_bytes = keyword_upper.as_bytes();
    let is_multi_word = keyword_parts.len() > 1;

    let bytes = sql.as_bytes();
    let mut depth: i32 = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut in_backtick = false;
    let mut in_dollar_quote: Option<String> = None;
    let mut in_line_comment = false;
    let mut in_block_comment = false;

    let mut i = start;
    while i < bytes.len() {
        let c = bytes[i] as char;

        if let Some(ref delimiter) = in_dollar_quote {
            if sql[i..].starts_with(delimiter) {
                i += delimiter.len();
                in_dollar_quote = None;
            } else {
                i += sql[i..].chars().next().map(|ch| ch.len_utf8()).unwrap_or(1);
            }
            continue;
        }

        if in_line_comment {
            if c == '\n' || c == '\r' {
                in_line_comment = false;
            }
            i += 1;
            continue;
        }

        if in_block_comment {
            if c == '*' && i + 1 < bytes.len() && bytes[i + 1] as char == '/' {
                in_block_comment = false;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }

        if in_single {
            if c == '\'' {
                if i + 1 < bytes.len() && bytes[i + 1] as char == '\'' {
                    i += 1;
                } else {
                    in_single = false;
                }
            }
            i += 1;
            continue;
        }

        if in_double {
            if c == '"' {
                in_double = false;
            }
            i += 1;
            continue;
        }

        if in_backtick {
            if c == '`' {
                in_backtick = false;
            }
            i += 1;
            continue;
        }

        if let Some(delimiter) = dollar_quote_delimiter_at(sql, i) {
            if sql[i + delimiter.len()..].contains(delimiter) {
                in_dollar_quote = Some(delimiter.to_string());
                i += delimiter.len();
                continue;
            }
        }

        if c == '-' && i + 1 < bytes.len() && bytes[i + 1] as char == '-' {
            in_line_comment = true;
            i += 2;
            continue;
        }

        if c == '/' && i + 1 < bytes.len() && bytes[i + 1] as char == '*' {
            in_block_comment = true;
            i += 2;
            continue;
        }

        match c {
            '\'' => {
                in_single = true;
                i += 1;
                continue;
            }
            '"' => {
                in_double = true;
                i += 1;
                continue;
            }
            '`' => {
                in_backtick = true;
                i += 1;
                continue;
            }
            // DuckDB list literals and subscripts can nest inside calls.
            // Skipping to the first ']' would lose the opening parentheses
            // and hide the outer FROM when we insert a correlation alias.
            '(' | '[' => {
                depth += 1;
                i += 1;
                continue;
            }
            ')' | ']' => {
                depth -= 1;
                i += 1;
                continue;
            }
            _ => {}
        }

        if depth == 0 {
            if is_multi_word {
                let mut idx = i;
                let mut matched = true;
                for (part_idx, part) in keyword_parts.iter().enumerate() {
                    let part_bytes = part.as_bytes();
                    if idx + part_bytes.len() > upper_bytes.len()
                        || upper_bytes[idx..idx + part_bytes.len()] != *part_bytes
                    {
                        matched = false;
                        break;
                    }
                    idx += part_bytes.len();
                    if part_idx < keyword_parts.len() - 1 {
                        let next = skip_ws_and_comments(sql, idx);
                        if next == idx {
                            matched = false;
                            break;
                        }
                        idx = next;
                    }
                }

                if matched {
                    let prev = if i == 0 {
                        None
                    } else {
                        Some(upper_bytes[i - 1] as char)
                    };
                    let next = if idx >= upper_bytes.len() {
                        None
                    } else {
                        Some(upper_bytes[idx] as char)
                    };
                    if is_boundary_char(prev) && is_boundary_char(next) {
                        return Some(i);
                    }
                }
            } else if i + keyword_bytes.len() <= upper_bytes.len()
                && upper_bytes[i..i + keyword_bytes.len()] == *keyword_bytes
            {
                let prev = if i == 0 {
                    None
                } else {
                    Some(upper_bytes[i - 1] as char)
                };
                let next = if i + keyword_bytes.len() >= upper_bytes.len() {
                    None
                } else {
                    Some(upper_bytes[i + keyword_bytes.len()] as char)
                };
                if keyword == "," || (is_boundary_char(prev) && is_boundary_char(next)) {
                    return Some(i);
                }
            }
        }

        i += 1;
    }

    None
}

fn find_first_top_level_keyword(sql: &str, start: usize, keywords: &[&str]) -> Option<usize> {
    keywords
        .iter()
        .filter_map(|kw| find_top_level_keyword(sql, kw, start))
        .min()
}

fn find_group_by_insert_pos(sql: &str) -> usize {
    let end = sql.trim_end().strip_suffix(';').map_or(sql.len(), str::len);
    find_first_top_level_keyword(
        sql,
        0,
        &[
            "ORDER BY", "LIMIT", "OFFSET", "FETCH", "HAVING", "QUALIFY",
            "WINDOW", "UNION", "INTERSECT", "EXCEPT",
        ],
    )
    .unwrap_or(end)
}

fn has_top_level_group_by(sql: &str) -> bool {
    find_top_level_keyword(sql, "GROUP BY", 0).is_some()
}

fn has_group_by_anywhere(sql: &str) -> bool {
    // Keyword matching must preserve byte offsets into the original SQL.
    let upper = sql.to_ascii_uppercase();
    let mut idx = 0;
    while idx < upper.len() {
        if matches_keyword_at(&upper, idx, "GROUP") {
            let mut next = idx + "GROUP".len();
            next = skip_whitespace(sql, next);
            if matches_keyword_at(&upper, next, "BY") {
                return true;
            }
        }
        idx += 1;
    }
    false
}

fn skip_whitespace(sql: &str, mut idx: usize) -> usize {
    while idx < sql.len() && sql.as_bytes()[idx].is_ascii_whitespace() {
        idx += 1;
    }
    idx
}

fn matches_keyword_at(upper: &str, idx: usize, keyword: &str) -> bool {
    if idx + keyword.len() > upper.len() {
        return false;
    }
    // Callers can scan byte-by-byte through UTF-8 text. Only a match at
    // character boundaries permits the surrounding string slices below.
    if upper.get(idx..idx + keyword.len()) != Some(keyword) {
        return false;
    }

    let prev = if idx == 0 {
        None
    } else {
        upper[..idx].chars().rev().next()
    };
    let next = if idx + keyword.len() >= upper.len() {
        None
    } else {
        upper[idx + keyword.len()..].chars().next()
    };

    is_boundary_char(prev) && is_boundary_char(next)
}

fn advance_after_group_by(query: &str, group_pos: usize) -> Option<usize> {
    let upper = query.to_ascii_uppercase();
    let mut idx = group_pos;
    if !matches_keyword_at(&upper, idx, "GROUP") {
        return None;
    }
    idx += "GROUP".len();
    idx = skip_ws_and_comments(query, idx);
    if !matches_keyword_at(&upper, idx, "BY") {
        return None;
    }
    idx += "BY".len();
    Some(skip_ws_and_comments(query, idx))
}

struct CteExpansion {
    sql: String,
    had_aggregate: bool,
    warnings: Vec<String>,
}

fn expand_cte_queries(sql: &str) -> CteExpansion {
    let with_pos = match find_top_level_keyword(sql, "WITH", 0) {
        Some(pos) => pos,
        None => {
            return CteExpansion {
                sql: sql.to_string(),
                had_aggregate: false,
                warnings: Vec::new(),
            };
        }
    };

    let upper = sql.to_uppercase();
    let mut idx = with_pos + "WITH".len();
    let mut replacements: Vec<(usize, usize, String)> = Vec::new();
    let mut had_aggregate = false;
    let mut warnings = Vec::new();

    idx = skip_whitespace(sql, idx);
    if matches_keyword_at(&upper, idx, "RECURSIVE") {
        idx += "RECURSIVE".len();
    }

    loop {
        idx = skip_whitespace(sql, idx);
        if matches_keyword_at(&upper, idx, "SELECT") {
            // DuckDB permits a trailing comma after the final CTE.
            break;
        }
        if idx >= sql.len() {
            return CteExpansion {
                sql: sql.to_string(),
                had_aggregate: false,
                warnings: Vec::new(),
            };
        }

        let rest = &sql[idx..];
        let (after_ident, _) = match identifier(rest) {
            Ok(value) => value,
            Err(_) => {
                return CteExpansion {
                    sql: sql.to_string(),
                    had_aggregate: false,
                    warnings: Vec::new(),
                };
            }
        };
        idx += rest.len() - after_ident.len();

        idx = skip_whitespace(sql, idx);
        if idx < sql.len() && sql.as_bytes()[idx] == b'(' {
            let sub = &sql[idx + 1..];
            let (rest_after_cols, _) = match balanced_parens(sub) {
                Ok(value) => value,
                Err(_) => {
                    return CteExpansion {
                        sql: sql.to_string(),
                        had_aggregate: false,
                        warnings: Vec::new(),
                    };
                }
            };
            let cols_len = sub.len() - rest_after_cols.len();
            idx = idx + 1 + cols_len + 1;
            idx = skip_whitespace(sql, idx);
        }

        if !matches_keyword_at(&upper, idx, "AS") {
            return CteExpansion {
                sql: sql.to_string(),
                had_aggregate: false,
                warnings: Vec::new(),
            };
        }
        idx += "AS".len();
        idx = skip_whitespace(sql, idx);

        if idx >= sql.len() || sql.as_bytes()[idx] != b'(' {
            return CteExpansion {
                sql: sql.to_string(),
                had_aggregate: false,
                warnings: Vec::new(),
            };
        }

        let sub = &sql[idx + 1..];
        let (rest_after_query, _) = match balanced_parens(sub) {
            Ok(value) => value,
            Err(_) => {
                return CteExpansion {
                    sql: sql.to_string(),
                    had_aggregate: false,
                    warnings: Vec::new(),
                };
            }
        };
        let query_len = sub.len() - rest_after_query.len();
        let query_start = idx + 1;
        let query_end = query_start + query_len;
        let query_sql = &sql[query_start..query_end];
        let expanded = expand_aggregate_with_at(query_sql);
        if expanded.had_aggregate {
            had_aggregate = true;
        }
        for warning in expanded.warnings {
            if !warnings.contains(&warning) {
                warnings.push(warning);
            }
        }
        if expanded.expanded_sql != query_sql {
            replacements.push((query_start, query_end, expanded.expanded_sql));
        }

        idx = query_end + 1;
        idx = skip_whitespace(sql, idx);
        if idx < sql.len() && sql.as_bytes()[idx] == b',' {
            idx += 1;
            continue;
        }
        break;
    }

    if replacements.is_empty() {
        return CteExpansion {
            sql: sql.to_string(),
            had_aggregate,
            warnings,
        };
    }

    let mut result = sql.to_string();
    replacements.sort_by(|a, b| b.0.cmp(&a.0));
    for (start, end, replacement) in replacements {
        result.replace_range(start..end, &replacement);
    }

    CteExpansion {
        sql: result,
        had_aggregate,
        warnings,
    }
}

fn top_level_parenthesized_query_body_range(sql: &str) -> Option<(usize, usize)> {
    let upper = sql.to_uppercase();
    let mut idx = 0;
    while let Some(as_pos) = find_top_level_keyword(sql, "AS", idx) {
        let open_pos = skip_ws_and_comments(sql, as_pos + "AS".len());
        if open_pos < sql.len() && sql.as_bytes()[open_pos] == b'(' {
            let body_start = skip_ws_and_comments(sql, open_pos + 1);
            if matches_keyword_at(&upper, body_start, "SELECT")
                || matches_keyword_at(&upper, body_start, "WITH")
            {
                if let Ok((_, body)) = balanced_parens(&sql[open_pos + 1..]) {
                    let start = open_pos + 1;
                    return Some((start, start + body.len()));
                }
            }
        }
        idx = as_pos + "AS".len();
    }
    None
}

fn top_level_parenthesized_query_body(sql: &str) -> Option<&str> {
    top_level_parenthesized_query_body_range(sql).map(|(start, end)| &sql[start..end])
}

fn find_top_level_open_paren(sql: &str, start: usize) -> Option<usize> {
    let bytes = sql.as_bytes();
    let mut depth: i32 = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut in_backtick = false;
    let mut in_bracket = false;
    let mut in_line_comment = false;
    let mut in_block_comment = false;

    let mut i = start;
    while i < bytes.len() {
        let c = bytes[i] as char;

        if in_line_comment {
            if c == '\n' || c == '\r' {
                in_line_comment = false;
            }
            i += 1;
            continue;
        }

        if in_block_comment {
            if c == '*' && i + 1 < bytes.len() && bytes[i + 1] as char == '/' {
                in_block_comment = false;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }

        if in_single {
            if c == '\'' {
                if i + 1 < bytes.len() && bytes[i + 1] as char == '\'' {
                    i += 1;
                } else {
                    in_single = false;
                }
            }
            i += 1;
            continue;
        }

        if in_double {
            if c == '"' {
                in_double = false;
            }
            i += 1;
            continue;
        }

        if in_backtick {
            if c == '`' {
                in_backtick = false;
            }
            i += 1;
            continue;
        }

        if in_bracket {
            if c == ']' {
                in_bracket = false;
            }
            i += 1;
            continue;
        }

        if c == '-' && i + 1 < bytes.len() && bytes[i + 1] as char == '-' {
            in_line_comment = true;
            i += 2;
            continue;
        }

        if c == '/' && i + 1 < bytes.len() && bytes[i + 1] as char == '*' {
            in_block_comment = true;
            i += 2;
            continue;
        }

        match c {
            '\'' => in_single = true,
            '"' => in_double = true,
            '`' => in_backtick = true,
            '[' => in_bracket = true,
            '(' => {
                if depth == 0 {
                    return Some(i);
                }
                depth += 1;
            }
            ')' => {
                depth -= 1;
            }
            _ => {}
        }
        i += 1;
    }

    None
}

fn find_matching_paren_sql(sql: &str, open_pos: usize) -> Option<usize> {
    let bytes = sql.as_bytes();
    if open_pos >= bytes.len() || bytes[open_pos] != b'(' {
        return None;
    }

    let mut depth: i32 = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut in_backtick = false;
    let mut in_bracket = false;
    let mut in_dollar_quote: Option<String> = None;
    let mut in_line_comment = false;
    let mut in_block_comment = false;

    let mut i = open_pos;
    while i < bytes.len() {
        let c = bytes[i] as char;

        if let Some(ref delimiter) = in_dollar_quote {
            if sql[i..].starts_with(delimiter) {
                i += delimiter.len();
                in_dollar_quote = None;
            } else {
                i += sql[i..].chars().next().map(|ch| ch.len_utf8()).unwrap_or(1);
            }
            continue;
        }

        if in_line_comment {
            if c == '\n' || c == '\r' {
                in_line_comment = false;
            }
            i += 1;
            continue;
        }

        if in_block_comment {
            if c == '*' && i + 1 < bytes.len() && bytes[i + 1] as char == '/' {
                in_block_comment = false;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }

        if in_single {
            if c == '\'' {
                if i + 1 < bytes.len() && bytes[i + 1] as char == '\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
            i += 1;
            continue;
        }

        if in_double {
            if c == '"' {
                if i + 1 < bytes.len() && bytes[i + 1] as char == '"' {
                    i += 2;
                    continue;
                }
                in_double = false;
            }
            i += 1;
            continue;
        }

        if in_backtick {
            if c == '`' {
                in_backtick = false;
            }
            i += 1;
            continue;
        }

        if in_bracket {
            if c == ']' {
                in_bracket = false;
            }
            i += 1;
            continue;
        }

        if let Some(delimiter) = dollar_quote_delimiter_at(sql, i) {
            if sql[i + delimiter.len()..].contains(delimiter) {
                in_dollar_quote = Some(delimiter.to_string());
                i += delimiter.len();
                continue;
            }
        }

        if c == '-' && i + 1 < bytes.len() && bytes[i + 1] as char == '-' {
            in_line_comment = true;
            i += 2;
            continue;
        }

        if c == '/' && i + 1 < bytes.len() && bytes[i + 1] as char == '*' {
            in_block_comment = true;
            i += 2;
            continue;
        }

        match c {
            '\'' => in_single = true,
            '"' => in_double = true,
            '`' => in_backtick = true,
            '[' => in_bracket = true,
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }

    None
}

fn top_level_parenthesized_insert_query_body_range(sql: &str) -> Option<(usize, usize)> {
    let upper = sql.to_uppercase();
    let insert_pos = find_top_level_keyword(sql, "INSERT", 0)?;
    if insert_pos != skip_ws_and_comments(sql, 0) {
        return None;
    }

    let mut idx = insert_pos + "INSERT".len();
    // A scalar subquery in an unparenthesized SELECT is an expression,
    // even when it is the first parenthesis after the target columns.
    let source = find_first_top_level_keyword(sql, idx, &["SELECT", "WITH", "VALUES"]);
    while let Some(open_pos) = find_top_level_open_paren(sql, idx) {
        if source.is_some_and(|start| start < open_pos) {
            return None;
        }
        let close_pos = find_matching_paren_sql(sql, open_pos)?;
        let body_start = skip_ws_and_comments(sql, open_pos + 1);
        if matches_keyword_at(&upper, body_start, "SELECT")
            || matches_keyword_at(&upper, body_start, "WITH")
        {
            return Some((open_pos + 1, close_pos));
        }
        idx = close_pos + 1;
    }

    None
}

fn top_level_create_as_query_body_range(sql: &str) -> Option<(usize, usize)> {
    let upper = sql.to_uppercase();
    let create_pos = find_top_level_keyword(sql, "CREATE", 0)?;
    if create_pos != skip_ws_and_comments(sql, 0) {
        return None;
    }

    let as_pos = find_top_level_keyword(sql, "AS", create_pos + "CREATE".len())?;
    let body_start = skip_ws_and_comments(sql, as_pos + "AS".len());
    if body_start >= sql.len() {
        return None;
    }

    if sql.as_bytes()[body_start] == b'(' {
        let close_pos = find_matching_paren_sql(sql, body_start)?;
        let inner_start = skip_ws_and_comments(sql, body_start + 1);
        if matches_keyword_at(&upper, inner_start, "SELECT")
            || matches_keyword_at(&upper, inner_start, "WITH")
        {
            return Some((body_start + 1, close_pos));
        }
        return None;
    }

    if matches_keyword_at(&upper, body_start, "SELECT")
        || matches_keyword_at(&upper, body_start, "WITH")
    {
        return Some((body_start, sql.len()));
    }

    None
}

fn top_level_with_main_query_start(sql: &str) -> Option<usize> {
    let with_pos = find_top_level_keyword(sql, "WITH", 0)?;
    if with_pos != skip_ws_and_comments(sql, 0) {
        return None;
    }

    let upper = sql.to_uppercase();
    let mut idx = with_pos + "WITH".len();
    idx = skip_ws_and_comments(sql, idx);
    if matches_keyword_at(&upper, idx, "RECURSIVE") {
        idx += "RECURSIVE".len();
    }

    loop {
        idx = skip_ws_and_comments(sql, idx);
        if idx >= sql.len() {
            return None;
        }
        if matches_keyword_at(&upper, idx, "SELECT") {
            return Some(idx);
        }

        let rest = &sql[idx..];
        let (after_ident, _) = identifier(rest).ok()?;
        idx += rest.len() - after_ident.len();

        idx = skip_ws_and_comments(sql, idx);
        if idx < sql.len() && sql.as_bytes()[idx] == b'(' {
            let sub = &sql[idx + 1..];
            let (rest_after_cols, _) = balanced_parens(sub).ok()?;
            let cols_len = sub.len() - rest_after_cols.len();
            idx = idx + 1 + cols_len + 1;
            idx = skip_ws_and_comments(sql, idx);
        }

        if !matches_keyword_at(&upper, idx, "AS") {
            return None;
        }
        idx += "AS".len();
        idx = skip_ws_and_comments(sql, idx);

        if idx >= sql.len() || sql.as_bytes()[idx] != b'(' {
            return None;
        }

        let sub = &sql[idx + 1..];
        let (rest_after_query, _) = balanced_parens(sub).ok()?;
        let query_len = sub.len() - rest_after_query.len();
        idx = idx + 1 + query_len + 1;
        idx = skip_ws_and_comments(sql, idx);

        if idx < sql.len() && sql.as_bytes()[idx] == b',' {
            idx += 1;
            continue;
        }

        return Some(idx);
    }
}

fn aggregate_context_parts(sql: &str) -> (&str, &str) {
    let body_sql = if top_level_with_main_query_start(sql).is_some() {
        sql
    } else {
        top_level_create_as_query_body_range(sql)
            .map(|(start, end)| &sql[start..end])
            .or_else(|| {
                top_level_parenthesized_insert_query_body_range(sql)
                    .map(|(start, end)| &sql[start..end])
            })
            .or_else(|| top_level_parenthesized_query_body(sql))
            .unwrap_or(sql)
    };
    if let Some(main_query_start) = top_level_with_main_query_start(body_sql) {
        body_sql.split_at(main_query_start)
    } else {
        ("", body_sql)
    }
}

fn aggregate_context_sql(sql: &str) -> &str {
    aggregate_context_parts(sql).1
}

fn fact_column_name(query: &str, stem: &str) -> String {
    let lower = query.to_ascii_lowercase();
    let mut name = stem.to_string();
    while lower.contains(&name) {
        name.push('_');
    }
    name
}

#[derive(Default)]
struct FactProjection {
    set_operation: bool,
    items: Vec<parser_ffi::SelectItem>,
    grouped: bool,
    volatile: bool,
    replay_query_sql: Option<String>,
    expanded_group_sql: Option<String>,
    id: Option<String>,
    column: Option<String>,
}

fn fact_projection(query: &str, native: bool) -> std::result::Result<FactProjection, String> {
    if find_first_top_level_keyword(query, 0, &["UNION", "INTERSECT", "EXCEPT"]).is_some() {
        return Ok(FactProjection { set_operation: true, ..Default::default() });
    }
    let group = find_top_level_keyword(query, "GROUP BY", 0);
    let overlapping = group.is_some_and(|pos| {
        find_first_top_level_keyword(query, pos, &["ROLLUP", "CUBE", "GROUPING"]).is_some()
    });
    let info = match parser_ffi::parse_select_info(query, native) {
        Ok(info) => info,
        Err(error) if native => return Err(error),
        Err(_) => Default::default(),
    };
    let window = info.items.iter().any(|item| item.contains_window);
    let payload_name = |stem| {
        let mut name = fact_column_name(query, stem);
        // Ordered occurrence keys append _key_N to the identity column.
        // Reserve the entire generated namespace against the bound input.
        while info.replay_reserved_names.iter().any(|field| field.starts_with(&name)) {
            name.push('_');
        }
        name
    };
    Ok(FactProjection {
        set_operation: false,
        items: info.items,
        volatile: info.volatile_projection,
        replay_query_sql: info.replay_query_sql,
        expanded_group_sql: info.expanded_group_sql,
        grouped: info.has_group_by || group.is_some() || info.has_aggregate
            || find_top_level_keyword(query, "HAVING", 0).is_some(),
        id: (overlapping || info.expands_rows).then(|| payload_name("__yardstick_fact_id")),
        column: (info.has_aggregate || window || overlapping || info.expands_rows || info.needs_projection)
            .then(|| payload_name("__yardstick_projection")),
    })
}

// An unprojected sort expression belongs to the original SELECT scope.
// Evaluate it there, then carry its first value across DISTINCT without
// adding the sort key to the visible grouping columns.
fn distinct_group_modifiers(
    modifiers: &str, plan: &FactProjection, prefix: &str, hidden: &mut Vec<(String, String)>,
) -> String {
    let Some(by) = find_top_level_keyword(modifiers, "BY", 0) else {
        return modifiers.to_string();
    };
    let mut start = by + "BY".len();
    let end = find_first_top_level_keyword(modifiers, start, &["LIMIT", "OFFSET", "FETCH"])
        .unwrap_or(modifiers.len());
    let mut keys = Vec::new();
    while start < end {
        let comma = find_top_level_keyword(&modifiers[..end], ",", start).unwrap_or(end);
        let key = modifiers[start..comma].trim();
        let suffix = find_first_top_level_keyword(key, 0, &["ASC", "DESC", "NULLS"])
            .unwrap_or(key.len());
        let expression = key[..suffix].trim();
        let output = parse_simple_measure_ref(expression).is_some_and(|(table, name)| {
            table.is_none() && plan.items.iter().any(|item| projection_name(item).eq_ignore_ascii_case(&name))
        });
        if output || expression.eq_ignore_ascii_case("ALL") || expression.parse::<usize>().is_ok() {
            keys.push(key.to_string());
        } else {
            let name = format!("{prefix}{}", hidden.len());
            keys.push(format!("first({name}) {}", &key[suffix..]));
            hidden.push((name, expression.to_string()));
        }
        start = comma + 1;
    }
    format!("ORDER BY {} {}", keys.join(", "), &modifiers[end..])
}

fn retained_fact_sql(query: &str, distinct: Option<usize>, from_pos: usize, plan: &FactProjection) -> String {
    let payload = fact_column_name(query, "__yardstick_facts");
    let mut retained = query.to_string();
    let row = "struct_pack(*COLUMNS(*))";
    let facts = if plan.id.is_some() && !plan.grouped {
        // The window runs before projection UNNEST. Every expanded copy
        // carries the same input identity, including across LIMIT or DISTINCT.
        format!("list_value(struct_pack(id := row_number() OVER (), fact := {row}))")
    } else if plan.id.is_some() {
        // DuckDB evaluates the aggregate argument once per input before
        // distributing it to grouping sets. Tag occurrences, not values:
        // two identical input rows are still two different contributions.
        format!("list(struct_pack(id := system.main.uuid(), fact := {row}))")
    } else if plan.grouped {
        format!("list({row})")
    } else {
        format!("list_value({row})")
    };
    if let Some(start) = distinct {
        let end = find_first_top_level_keyword(query, from_pos,
            &["ORDER BY", "LIMIT", "OFFSET", "FETCH"]).unwrap_or(query.len());
        let mut hidden = vec![(payload.clone(), facts)];
        let modifiers = distinct_group_modifiers(
            &retained.split_off(end), plan, &fact_column_name(query, "__yardstick_sort_"), &mut hidden,
        );
        let excluded = hidden.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>().join(", ");
        for (name, expression) in hidden {
            retained.insert_str(from_pos, &format!(", {expression} AS {name} "));
        }
        retained.replace_range(start..start + "DISTINCT".len(), "");
        retained = format!("SELECT * EXCLUDE ({excluded}), flatten(list({payload})) AS {payload} \
                            FROM ({retained}) GROUP BY ALL {modifiers}");
    } else {
        retained.insert_str(from_pos, &format!(", {facts} AS {payload} "));
    }
    // Expand the list and the original struct separately so nested fields
    // retain their names and types. Keep projected values for join membership.
    if let Some(column) = &plan.column {
        let rows = format!("SELECT unnest({payload}) AS {payload}, \
            struct_pack(*COLUMNS(* EXCLUDE ({payload}))) AS {column} FROM ({retained})");
        if let Some(id) = &plan.id {
            return format!("SELECT unnest({payload}.fact), {payload}.id AS {id}, {column} FROM ({rows})");
        }
        return format!("SELECT unnest({payload}), {column} FROM ({rows})");
    }
    format!("SELECT unnest({payload}) FROM (SELECT unnest({payload}) AS {payload} FROM ({retained}))")
}

fn extract_base_relation_sql(view_query: &str, plan: &FactProjection) -> Option<String> {
    if let (Some(expanded), Some(id), Some(column)) = (&plan.expanded_group_sql, &plan.id, &plan.column) {
        return Some(format!("SELECT unnest(r.fact), r.fact_id AS {id}, r.projection AS {column} FROM ({expanded}) r"));
    }
    let view_query = plan.replay_query_sql.as_deref().unwrap_or(view_query);
    let query = view_query.trim().trim_end_matches(';').trim();
    if query.is_empty() {
        return None;
    }

    if plan.set_operation {
        return Some(format!("SELECT * FROM ({query})"));
    }

    let select_pos = find_top_level_keyword(query, "SELECT", 0)?;
    let from_pos = find_top_level_keyword(query, "FROM", select_pos)?;
    // DISTINCT ON selects one fact per key. Plain DISTINCT merges all
    // contributors, even when comments separate the projection keywords.
    let start = skip_ws_and_comments(query, select_pos + "SELECT".len());
    let upper = query.to_ascii_uppercase();
    let distinct = matches_keyword_at(&upper, start, "DISTINCT");
    let distinct_on = distinct &&
        matches_keyword_at(&upper, skip_ws_and_comments(query, start + "DISTINCT".len()), "ON");
    // These clauses remove rows after projection or grouping. Carry the
    // original facts through them so even AT (ALL) sees only surviving
    // rows. Keep the projection intact for aliases and ORDER BY ordinals.
    if plan.column.is_some()
        || distinct_on
        || find_first_top_level_keyword(query, from_pos,
            &["HAVING", "QUALIFY", "LIMIT", "OFFSET", "FETCH"]).is_some()
    {
        return Some(retained_fact_sql(query, (distinct && !distinct_on).then_some(start), from_pos, plan));
    }
    let from_start = from_pos + 4;
    let from_end = find_first_top_level_keyword(
        query,
        from_start,
        &[
            "WHERE",
            "GROUP BY",
            "HAVING",
            "QUALIFY",
            "ORDER BY",
            "LIMIT",
            "WINDOW",
            "UNION",
            "INTERSECT",
            "EXCEPT",
        ],
    )
    .unwrap_or(query.len());

    let from_clause = query[from_start..from_end].trim();
    if from_clause.is_empty() {
        return None;
    }

    let where_clause = find_top_level_keyword(query, "WHERE", from_pos).map(|pos| {
        let where_start = pos + 5;
        let where_end = find_first_top_level_keyword(
            query,
            where_start,
            &[
                "GROUP BY",
                "HAVING",
                "QUALIFY",
                "ORDER BY",
                "LIMIT",
                "WINDOW",
                "UNION",
                "INTERSECT",
                "EXCEPT",
            ],
        )
        .unwrap_or(query.len());
        query[where_start..where_end].trim().to_string()
    });

    let cte_prefix = query[..select_pos].trim();
    let mut base_sql = String::new();
    if !cte_prefix.is_empty() {
        base_sql.push_str(cte_prefix);
        base_sql.push(' ');
    }
    base_sql.push_str("SELECT * FROM ");
    base_sql.push_str(from_clause);
    if let Some(w) = where_clause {
        if !w.is_empty() {
            base_sql.push_str(" WHERE ");
            base_sql.push_str(&w);
        }
    }

    Some(base_sql)
}

fn normalize_group_by_col(col: &str) -> String {
    if let Some((_, column)) = parse_simple_measure_ref(col) {
        return column;
    }
    let trimmed = col.trim();
    let unquoted = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(trimmed);
    if unquoted.contains('(') {
        let mut result = String::new();
        let mut last_space = false;
        for ch in unquoted.chars() {
            if ch.is_whitespace() {
                if !last_space {
                    result.push(' ');
                    last_space = true;
                }
            } else {
                result.push(ch.to_ascii_lowercase());
                last_space = false;
            }
        }
        result.trim().to_string()
    } else {
        let base = unquoted.split('.').next_back().unwrap_or(unquoted);
        base.to_lowercase()
    }
}

fn extract_view_group_by_cols(view_query: &str) -> Vec<String> {
    let query = view_query.trim().trim_end_matches(';').trim();
    let group_pos = match find_top_level_keyword(query, "GROUP BY", 0) {
        Some(pos) => pos,
        None => {
            if let Ok(info) = parser_ffi::parse_select(query) {
                return info
                    .items
                    .iter()
                    .filter(|item| !item.is_aggregate && !item.is_star && !item.is_measure_ref)
                    .map(|item| {
                        item.alias
                            .clone()
                            .unwrap_or_else(|| item.expression_sql.clone())
                    })
                    .collect();
            }
            return Vec::new();
        }
    };

    let start = advance_after_group_by(query, group_pos)
        .unwrap_or_else(|| group_pos + "GROUP BY".len());
    let end = find_first_top_level_keyword(
        query,
        start,
        &[
            "HAVING",
            "QUALIFY",
            "ORDER BY",
            "LIMIT",
            "WINDOW",
            "UNION",
            "INTERSECT",
            "EXCEPT",
        ],
    )
    .unwrap_or(query.len());

    let group_content = query[start..end].trim();
    if group_content.is_empty() {
        return Vec::new();
    }

    let group_upper = group_content.to_uppercase();
    if group_upper == "ALL" || group_upper.starts_with("ALL ") {
        return extract_dimension_columns_from_select(query);
    }

    let mut columns = Vec::new();
    let mut depth = 0;
    let mut current = String::new();
    for c in group_content.chars() {
        match c {
            '(' => {
                depth += 1;
                current.push(c);
            }
            ')' => {
                depth -= 1;
                current.push(c);
            }
            ',' if depth == 0 => {
                let col = current.trim();
                if !col.is_empty() && !col.chars().all(|ch| ch.is_ascii_digit()) {
                    columns.push(col.to_string());
                }
                current.clear();
            }
            _ => current.push(c),
        }
    }
    let col = current.trim();
    if !col.is_empty() && !col.chars().all(|ch| ch.is_ascii_digit()) {
        columns.push(col.to_string());
    }

    columns
}

fn find_from_clause_end(sql: &str) -> Option<usize> {
    // Preserve leading whitespace so returned indices match the original SQL.
    let query = sql.trim_end();
    let query = query.strip_suffix(';').unwrap_or(query);
    let from_pos = find_top_level_keyword(query, "FROM", 0)?;
    let start = from_pos + 4;
    Some(
        find_first_top_level_keyword(
            query,
            start,
            &[
                "WHERE",
                "GROUP BY",
                "HAVING",
                "QUALIFY",
                "ORDER BY",
                "LIMIT",
                "WINDOW",
                "UNION",
                "INTERSECT",
                "EXCEPT",
            ],
        )
        .unwrap_or(query.len()),
    )
}

fn group_by_matches_view(outer_cols: &[String], view_cols: &[String]) -> bool {
    if view_cols.is_empty() || outer_cols.is_empty() {
        return false;
    }

    let outer_set: std::collections::HashSet<String> =
        outer_cols.iter().map(|c| normalize_group_by_col(c)).collect();
    let view_set: std::collections::HashSet<String> =
        view_cols.iter().map(|c| normalize_group_by_col(c)).collect();

    !outer_set.is_empty() && outer_set == view_set
}

fn filter_group_by_cols_for_measure(
    outer_cols: &[String],
    view_cols: &[String],
    dimension_exprs: &HashMap<String, String>,
) -> Vec<String> {
    if view_cols.is_empty() {
        return outer_cols.to_vec();
    }

    let view_set: HashSet<String> = view_cols
        .iter()
        .map(|col| normalize_group_by_col(col))
        .collect();

    let mut alias_expr_norms: Vec<(String, String)> = Vec::new();
    alias_expr_norms.reserve(dimension_exprs.len());
    for (alias, expr) in dimension_exprs.iter() {
        alias_expr_norms.push((
            normalize_group_by_col(alias),
            normalize_group_by_col(expr),
        ));
    }

    outer_cols
        .iter()
        .filter(|col| {
            let normalized_outer = normalize_group_by_col(col);
            if view_set.contains(&normalized_outer) {
                return true;
            }

            if let Some(expr) = dimension_exprs.get(&normalized_outer) {
                let normalized_expr = normalize_group_by_col(expr);
                if view_set.contains(&normalized_expr) {
                    return true;
                }
            }

            if alias_expr_norms.iter().any(|(alias_norm, expr_norm)| {
                expr_norm == &normalized_outer && view_set.contains(alias_norm)
            }) {
                return true;
            }

            // An expression over this view's dimensions (a slice, cast, or
            // function call) partitions the measure like the columns it reads.
            if let Some(parts) = qualified_identifier_parts(col) {
                return parts[..parts.len() - 1].iter().any(|part| {
                    let key = normalize_identifier_name(part);
                    view_set.contains(&key) && dimension_exprs.contains_key(&key)
                });
            }
            is_expression_dim(col) && view_set.iter().any(|view_col| expr_mentions_identifier(col, view_col))
        })
        .cloned()
        .collect()
}

fn source_dimension_names(source_view: &str) -> HashSet<String> {
    let views = measure_views_snapshot();
    let Some((_, view)) = views
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(source_view))
    else {
        return HashSet::new();
    };

    let view_query = extract_view_query(&view.base_query).unwrap_or_else(|| view.base_query.clone());
    // At bind time a view's projection star has concrete output columns.
    // Knowing those names prevents a GROUP BY key from a joined table
    // (e.g. product in Listing 9) from becoming a customer dimension.
    let mut dims: HashSet<String> = query_dimension_columns(&view_query)
        .into_iter()
        .filter(|column| !is_literal_constant(column))
        .map(|col| normalize_identifier_name(dimension_sql_name(&col)))
        .collect();
    dims.extend(view.dimension_exprs.keys().cloned());
    for measure in &view.measures {
        dims.remove(&normalize_dimension_key(&measure.column_name));
    }
    dims
}

/// Whole-row correlation for a view defined as `SELECT *, measures`: its row
/// is the base row followed by one column per measure, in order. The view's own
/// measure values are appended to the base row, so only the base columns decide.
fn star_view_row_correlation(view_name: &str, source_alias: &str, inner_alias: &str) -> Option<String> {
    let view = get_measure_view(view_name)?;
    let query = extract_view_query(&view.base_query).unwrap_or_else(|| view.base_query.clone());
    let select_end = find_top_level_keyword(&query, "SELECT", 0)? + "SELECT".len();
    let from = find_top_level_keyword(&query, "FROM", select_end)?;
    let mut items = Vec::new();
    let mut depth = 0i32;
    let mut item_start = select_end;
    for (offset, c) in query[select_end..from].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' if depth == 0 => {
                items.push(query[item_start..select_end + offset].trim());
                item_start = select_end + offset + 1;
            }
            _ => {}
        }
    }
    items.push(query[item_start..from].trim());
    // Any other projection (a second star, EXCLUDE, an extra column) changes
    // the row's shape, and the comparison would no longer line up.
    if items.first() != Some(&"*") || items.len() != view.measures.len() + 1 {
        return None;
    }
    let measure_columns = view.measures.iter()
        .map(|measure| {
            let column = format!("\"{}\"", measure.column_name.replace('"', "\"\""));
            format!("{column} := {source_alias}.{column}")
        })
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!("{source_alias} IS NOT DISTINCT FROM struct_insert({inner_alias}, {measure_columns})"))
}

struct JoinedFilter {
    predicate: String,
    inner_alias: String,
}

impl FromClauseInfo {
    fn equivalent_dimension(&self, key: &str, source: &str) -> Option<&String> {
        self.join_equalities.get(&(source.to_ascii_lowercase(), key.to_string()))?.as_ref()
    }
}

// DuckDB renders the parsed aggregate call with a top-level FILTER clause.
// A joined or projected measure filters occurrences before deduplicating facts.
fn take_call_filter(sql: &mut String) -> Option<String> {
    let start = find_top_level_keyword(sql, "FILTER", 0)?;
    let open = skip_ws_and_comments(sql, start + "FILTER".len());
    let close = find_matching_paren_sql(sql, open)?;
    let clause = sql[open + 1..close].trim();
    let filter = clause.strip_prefix("WHERE ").unwrap_or(clause).to_string();
    sql.replace_range(start..=close, "");
    Some(filter)
}

fn query_from_body(sql: &str) -> Option<&str> {
    let from_start = find_top_level_keyword(sql, "FROM", 0)? + "FROM".len();
    let from_end = find_first_top_level_keyword(sql, from_start,
        &["WHERE", "GROUP BY", "HAVING", "QUALIFY", "WINDOW", "ORDER BY", "LIMIT", "OFFSET", "FETCH"])
        .unwrap_or(sql.trim_end_matches(';').len());
    Some(sql[from_start..from_end].trim())
}

fn visible_join_filter(
    joined_sql: Option<&str>,
    outer_where: Option<&str>,
    call_sql: &mut String,
    source_alias_name: &str,
    resolved: &ResolvedMeasure,
    from: &FromClauseInfo,
    group_keys: &[String],
    grouping: &mut Vec<String>,
) -> Option<JoinedFilter> {
    let sql = joined_sql?;
    let predicate = outer_where.unwrap_or("TRUE");
    let from_body = query_from_body(sql)?;
    let source_alias = format!("\"{}\"", source_alias_name.replace('"', "\"\""));
    let view = get_measure_view(&resolved.source_view)?;
    let query = view.metadata_query_sql.or_else(|| extract_view_query(&view.base_query))?;
    // The join exposes projection names, not the underlying expressions.
    // In particular, an aliased column might not exist under its original
    // name, and the binder can supply individual dimensions of a star.
    let projection = parser_ffi::parse_select(&query).ok()?;
    let mut inputs = String::new();
    let mut inner_alias = "_inner".to_string();
    while from.tables.keys().any(|name| name.eq_ignore_ascii_case(&inner_alias)) {
        inner_alias.push('_');
    }
    let mut star = "NULL".to_string();
    if projection.items.iter().any(|i| i.is_star && i.reference_column.is_none()) {
        // Keep the generated correlation separate from the caller's predicate.
        // It refers to the enclosing scan and cannot bind inside a replay probe.
        star = star_view_row_correlation(&resolved.source_view, &source_alias, &inner_alias)?;
    } else {
        for item in projection.items {
            let dimension = projection_name(&item);
            if !view.measures.iter().any(|m| m.column_name.eq_ignore_ascii_case(&dimension)) {
                inputs.push_str(&format!(", {source_alias}.\"{}\"", dimension.replace('"', "\"\"")));
            }
        }
    }

    // Pass foreign keys to the join where their dependencies are in scope.
    // The joined predicate, not a shared column or registry name, determines
    // whether a key partitions the visible rows for this source.
    let foreign = |column: &str| from.tables.values().any(|table| {
        !table.effective_name.eq_ignore_ascii_case(source_alias_name)
            && strip_table_qualifier(column, &table.effective_name) != column
    });
    // A surviving foreign restriction is applied by membership below.
    // Retain a shifted equivalent until SET has read its CURRENT value.
    grouping.retain(|column| !foreign(column) ||
        (!group_keys.contains(column) && from.equivalent_dimension(column, source_alias_name).is_some()));
    let mut keys = String::new();
    for key in group_keys.iter().filter(|key| foreign(key)) {
        keys.push_str(", ");
        if from.join_equalities.contains_key(&(source_alias_name.to_ascii_lowercase(), key.to_string())) {
            keys.push_str(&format!("__yardstick_join_group_key({key})"));
        } else {
            keys.push_str(key);
        }
    }
    // Bind FILTER in the joined scope, separately from the WHERE predicate
    // whose dimensions AT (VISIBLE SET ...) is allowed to replace.
    let filter = take_call_filter(call_sql).unwrap_or_else(|| "TRUE".to_string());
    let predicate = format!("__yardstick_visible_join('{}', '{inner_alias}', EXISTS (SELECT ({filter}){inputs} FROM {} WHERE ({predicate})), {star}{keys})",
        source_alias_name.replace('\'', "''"), from_body);
    Some(JoinedFilter { predicate, inner_alias })
}

fn can_use_view_measure_directly(resolved: &ResolvedMeasure, outer_group_by: &[String]) -> bool {
    group_by_matches_view(outer_group_by, &resolved.view_group_by_cols)
}

/// Extract WHERE clause from SQL query
pub fn extract_where_clause(sql: &str) -> Option<String> {
    let query = sql.trim().trim_end_matches(';').trim();
    let where_pos = find_top_level_keyword(query, "WHERE", 0)?;
    let start = where_pos + 5;
    let end = find_first_top_level_keyword(
        query,
        start,
        &[
            "GROUP BY",
            "HAVING",
            "QUALIFY",
            "ORDER BY",
            "LIMIT",
            "OFFSET",
            "FETCH",
            "WINDOW",
            "UNION",
            "INTERSECT",
            "EXCEPT",
        ],
    )
    .unwrap_or(query.len());

    let where_content = query[start..end].trim().to_string();
    if where_content.is_empty() {
        None
    } else {
        Some(where_content)
    }
}

// =============================================================================
// Nom Parsers - Expression Helpers
// =============================================================================

/// Parse aggregation function name - accepts any identifier followed by (
/// This allows all DuckDB aggregate functions to work as measures
fn agg_function_name(input: &str) -> IResult<&str, &str> {
    // Match any identifier (alphanumeric + underscore) that's followed by (
    let (remaining, name) = nom::bytes::complete::take_while1(|c: char| c.is_alphanumeric() || c == '_')(input)?;
    // Verify it's followed by a paren (but don't consume it)
    let _ = nom::character::complete::char('(')(remaining)?;
    Ok((remaining, name))
}

/// Extract aggregation function from expression like "SUM(amount)"
pub fn extract_agg_function(expr: &str) -> String {
    agg_function_name(expr.trim())
        .map(|(_, name)| name.to_uppercase())
        .unwrap_or_else(|_| "SUM".to_string())
}

/// Extract aggregation function name from full expression
/// "SUM(amount)" -> "sum"
/// "COUNT(DISTINCT x)" -> "count"
pub fn extract_aggregation_function(expr: &str) -> Option<String> {
    let (_, (name, _)) = function_call(expr.trim()).ok()?;
    Some(name.to_lowercase())
}

/// Check if expression contains DISTINCT modifier
/// "COUNT(DISTINCT region)" -> true
fn has_distinct_modifier(expr: &str) -> bool {
    let expr_upper = expr.to_uppercase();
    // Look for DISTINCT after opening paren
    if let Some(paren_pos) = expr_upper.find('(') {
        let after_paren = &expr_upper[paren_pos + 1..];
        after_paren.trim_start().starts_with("DISTINCT")
    } else {
        false
    }
}

/// Returns true if expression appears to use a SQL window clause.
fn is_window_expression(expr: &str) -> bool {
    let bytes = expr.as_bytes();
    let mut i = 0;

    let is_word_boundary = |b: Option<u8>| b.map_or(true, |c| !c.is_ascii_alphanumeric() && c != b'_');

    while i < bytes.len() {
        if bytes[i] == b'\'' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\'' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }

        if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'"' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }

        if bytes[i] == b'`' {
            i += 1;
            while i < bytes.len() && bytes[i] != b'`' {
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
            }
            continue;
        }

        if bytes[i] == b'[' {
            i += 1;
            while i < bytes.len() && bytes[i] != b']' {
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
            }
            continue;
        }

        if bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1] == b'-' {
            i += 2;
            while i < bytes.len() {
                let ch = bytes[i];
                i += 1;
                if ch == b'\n' || ch == b'\r' {
                    break;
                }
            }
            continue;
        }

        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    break;
                }
                i += 1;
            }
            if i + 1 >= bytes.len() {
                i = bytes.len();
            }
            continue;
        }

        // Window clauses follow a function invocation: "<fn_call>) OVER (...)|OVER window_name"
        if bytes[i] == b')' {
            let mut j = skip_ws_and_comments(expr, i + 1);
            let has_over = j + 4 <= bytes.len()
                && bytes[j..j + 4]
                    .iter()
                    .zip(b"OVER")
                    .all(|(b, kw)| b.to_ascii_uppercase() == *kw)
                && is_word_boundary(if j == 0 { None } else { Some(bytes[j - 1]) })
                && is_word_boundary(if j + 4 >= bytes.len() {
                    None
                } else {
                    Some(bytes[j + 4])
                });

            if has_over {
                j += 4;
                j = skip_ws_and_comments(expr, j);
                if j < bytes.len() && (bytes[j] == b'(' || parse_identifier_token(expr, j).is_some()) {
                    return true;
                }
            }
        }

        i += 1;
    }

    false
}

/// Non-decomposable aggregate functions that require recompute from base rows
const NON_DECOMPOSABLE_AGGREGATES: &[&str] = &[
    "MEDIAN",
    "PERCENTILE_CONT",
    "PERCENTILE_DISC",
    "MODE",
    "QUANTILE",
    "QUANTILE_CONT",
    "QUANTILE_DISC",
];

/// Returns true if expression uses a non-decomposable aggregate
/// (including COUNT DISTINCT and ordered-set aggregates)
fn is_non_decomposable(expr: &str) -> bool {
    if has_distinct_modifier(expr) {
        return true;
    }

    let expr_upper = expr.to_uppercase();
    NON_DECOMPOSABLE_AGGREGATES
        .iter()
        .any(|agg| expr_upper.contains(&format!("{agg}(")))
}

/// Find any aggregation function inside an expression
/// "CASE WHEN SUM(x) > 100 THEN 1 ELSE 0 END" -> Some("sum")
fn find_aggregation_in_expression(expr: &str) -> Option<String> {
    // Look for any function call pattern: identifier followed by (
    // This allows all DuckDB aggregate functions to work
    let expr_upper = expr.to_uppercase();

    // Common aggregates to check first (for performance)
    let common_aggs = [
        "SUM", "COUNT", "AVG", "MIN", "MAX", "MEDIAN", "STDDEV", "STDDEV_POP",
        "STDDEV_SAMP", "VARIANCE", "VAR_POP", "VAR_SAMP", "STRING_AGG",
        "ARRAY_AGG", "LIST", "FIRST", "LAST", "MODE", "QUANTILE",
    ];

    for agg in common_aggs {
        if expr_upper.contains(&format!("{agg}(")) {
            return Some(agg.to_lowercase());
        }
    }

    // Fallback: look for any identifier followed by ( that could be an aggregate
    // This catches custom aggregates
    let chars: Vec<char> = expr.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        // Look for start of identifier
        if chars[i].is_alphabetic() || chars[i] == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            // Check if followed by (
            if i < chars.len() && chars[i] == '(' {
                let name: String = chars[start..i].iter().collect();
                // Skip known non-aggregates
                let name_upper = name.to_uppercase();
                if !["CASE", "WHEN", "THEN", "ELSE", "END", "AND", "OR", "NOT", "IN", "IS", "NULL", "TRUE", "FALSE", "LIKE", "BETWEEN", "CAST", "COALESCE", "NULLIF", "IF", "IIF"].contains(&name_upper.as_str()) {
                    return Some(name.to_lowercase());
                }
            }
        }
        i += 1;
    }

    None
}

/// Check if an expression contains COUNT(DISTINCT ...) which is non-decomposable
/// "COUNT(DISTINCT user_id)" -> true
/// "COUNT(user_id)" -> false
/// "SUM(amount)" -> false
pub fn is_count_distinct(expr: &str) -> bool {
    let expr_upper = expr.to_uppercase();
    // Match COUNT followed by optional whitespace, (, optional whitespace, DISTINCT
    // This handles: COUNT(DISTINCT x), COUNT( DISTINCT x), COUNT (DISTINCT x)
    let patterns = ["COUNT(DISTINCT", "COUNT( DISTINCT", "COUNT (DISTINCT"];
    patterns.iter().any(|p| expr_upper.contains(p))
}

fn legacy_modifier_end(expr: &str, mut end: usize) -> Result<usize> {
    loop {
        let start = skip_ws_and_comments(expr, end);
        if !expr.get(start..start + 2).is_some_and(|word| word.eq_ignore_ascii_case("at")) {
            return Ok(end);
        }
        let open = skip_ws_and_comments(expr, start + 2);
        if expr.as_bytes().get(open) != Some(&b'(') {
            return Ok(end);
        }
        let close = find_matching_paren_sql(expr, open)
            .ok_or_else(|| YardstickError::SqlParse("Unclosed declaration modifier".into()))?;
        if !matches!(at_modifiers_content(&expr[open + 1..close]), Ok(("", _))) {
            return Err(YardstickError::SqlParse("Invalid declaration modifier".into()));
        }
        end = close + 1;
    }
}

// FILTER, WITHIN GROUP and OVER belong to the aggregate, including when
// an outer AT later wraps the whole call. Their names are in the input scope.
fn legacy_aggregate_end(expr: &str, mut end: usize) -> Result<usize> {
    loop {
        let start = skip_ws_and_comments(expr, end);
        let over = warning_keyword_at(expr, start, "OVER");
        let open = if over {
            skip_ws_and_comments(expr, start + "OVER".len())
        } else if warning_keyword_at(expr, start, "FILTER") {
            skip_ws_and_comments(expr, start + "FILTER".len())
        } else if warning_keyword_at(expr, start, "WITHIN") {
            let group = skip_ws_and_comments(expr, start + "WITHIN".len());
            if !warning_keyword_at(expr, group, "GROUP") { return Ok(end); }
            skip_ws_and_comments(expr, group + "GROUP".len())
        } else {
            return Ok(end);
        };
        if expr.as_bytes().get(open) != Some(&b'(') {
            if over {
                if let Some((window_end, _)) = parse_identifier_token(expr, open) {
                    return Ok(window_end);
                }
            }
            return Ok(end);
        }
        end = find_matching_paren_sql(expr, open)
            .ok_or_else(|| YardstickError::SqlParse("Unclosed aggregate decoration".into()))? + 1;
    }
}

/// The compatibility parser has no declaration AST. Resolve identifiers
/// once during registration, protecting aggregate inputs and SQL syntax.
fn expand_legacy_declaration(
    index: usize,
    declarations: &[MeasureDeclaration],
    active: &mut Vec<usize>,
    suffix: &str,
    shifted: &mut bool,
    wrap_aggregates: bool,
) -> Result<String> {
    if active.contains(&index) {
        return Err(YardstickError::SqlParse("Cyclic AS MEASURE declaration reference".into()));
    }
    active.push(index);
    let expr = declarations[index].expression.as_str();
    let mut sql = String::new();
    let mut copied = 0;
    let mut i = 0;
    while i < expr.len() {
        i = skip_ws_and_comments(expr, i);
        let Some(&byte) = expr.as_bytes().get(i) else { break };
        if let Some(end) = skip_parenthesized_warning_subquery(expr, i) {
            i = end;
            continue;
        }
        if expr[i..].starts_with("::") {
            i = skip_warning_cast_target(expr, i + 2);
            continue;
        }
        if byte == b'\'' {
            i = skip_source_quote(expr, i);
            continue;
        }
        if let Some(delimiter) = dollar_quote_delimiter_at(expr, i) {
            i += delimiter.len();
            i = expr[i..].find(delimiter).map_or(expr.len(), |n| i + n + delimiter.len());
            continue;
        }
        let Some(end) = parse_qualified_name_span(expr, i) else {
            i += expr[i..].chars().next().unwrap().len_utf8();
            continue;
        };
        let token = &expr[i..end];
        let next = skip_ws_and_comments(expr, end);
        if token.eq_ignore_ascii_case("AS") || token.eq_ignore_ascii_case("COLLATE") {
            i = skip_warning_cast_target(expr, next);
            continue;
        }
        if is_warning_typed_literal_start(token, expr.as_bytes(), next) {
            i = skip_warning_typed_literal(expr, token, next);
            continue;
        }
        if is_warning_identifier_keyword(token) {
            i = end;
            continue;
        }
        let mut operand_end = end;
        let mut aggregate = false;
        let mut name = decode_identifier_name(token);
        if expr.as_bytes().get(next) == Some(&b'(') {
            let Some(close) = find_matching_paren_sql(expr, next) else { break };
            operand_end = legacy_aggregate_end(expr, close + 1)?;
            if token.eq_ignore_ascii_case("aggregate") {
                if operand_end != close + 1 {
                    return Err(YardstickError::SqlParse(
                        "Decorated AGGREGATE references in declarations require the native frontend".into(),
                    ));
                }
                name = decode_identifier_name(expr[next + 1..close].trim());
            } else if operand_end != close + 1 || looks_like_sql_aggregate_expr(&format!("{token}()")) {
                aggregate = true;
            } else {
                i = next + 1;
                continue;
            }
        }
        let sibling = declarations.iter().position(|d| d.name.eq_ignore_ascii_case(&name));
        if !aggregate && sibling.is_none() {
            i = operand_end;
            continue;
        }
        let after = legacy_modifier_end(expr, operand_end)?;
        *shifted |= after != operand_end;
        let context = format!("{}{suffix}", &expr[operand_end..after]);
        sql.push_str(&expr[copied..i]);
        if aggregate {
            if wrap_aggregates {
                sql.push_str(&format!("AGGREGATE({}){context}", &expr[i..operand_end]));
            } else {
                sql.push_str(&expr[i..operand_end]);
            }
        } else if let Some(sibling) = sibling {
            sql.push('(');
            sql.push_str(&expand_legacy_declaration(
                sibling, declarations, active, &context, shifted, wrap_aggregates,
            )?);
            sql.push(')');
        }
        copied = after;
        i = after;
    }
    active.pop();
    sql.push_str(&expr[copied..]);
    Ok(sql)
}

/// Qualify dimension reference in expression for correlated subquery
/// "year - 1" with table "sales" and dim "year" -> "sales.year - 1"
pub fn qualify_outer_reference(expr: &str, table_name: &str, dim: &str) -> String {
    if let Some(qualified) = parser_ffi::qualify_outer_dimension(expr, table_name, dim) {
        return qualified;
    }
    // Parse expression into tokens and replace matching identifiers
    let mut result = String::new();
    let mut chars = expr.chars().peekable();
    let dimension_key = normalize_dimension_key(dim).replace("\"\"", "\"");
    let mut previous_was_dot = false;
    let mut previous_was_as = false;

    while let Some(c) = chars.next() {
        if c.is_alphabetic() || c == '_' || c == '"' {
            let ident = consume_where_identifier(c, &mut chars);
            let next = chars.clone().find(|ch| !ch.is_whitespace());
            let already_qualified = previous_was_dot || next == Some('.');
            let is_function = next == Some('(');
            let is_type = previous_was_as || result.trim_end().ends_with("::");
            let key = normalize_dimension_key(&ident).replace("\"\"", "\"");

            // Check if this identifier matches the dimension
            if key == dimension_key && !already_qualified && !is_function && !is_type {
                result.push_str(table_name);
                result.push('.');
            }
            result.push_str(&ident);
            previous_was_dot = false;
            previous_was_as = c != '"' && ident.eq_ignore_ascii_case("AS");
        } else if c == '\'' {
            result.push(c);
            while let Some(next) = chars.next() {
                result.push(next);
                if next == '\'' {
                    if chars.peek() == Some(&'\'') {
                        result.push(chars.next().unwrap());
                    } else {
                        break;
                    }
                }
            }
            previous_was_dot = false;
        } else {
            result.push(c);
            if !c.is_whitespace() {
                previous_was_dot = c == '.';
            }
        }
    }

    result
}

fn expr_mentions_identifier(expr: &str, ident: &str) -> bool {
    let mut chars = expr.chars().peekable();

    while let Some(c) = chars.next() {
        if c == '\'' {
            // Skip SQL single-quoted string literal content, including escaped ''.
            while let Some(next) = chars.next() {
                if next == '\'' {
                    if chars.peek() == Some(&'\'') {
                        chars.next();
                    } else {
                        break;
                    }
                }
            }
            continue;
        }

        if c.is_alphabetic() || c == '_' {
            let mut token = String::from(c);
            while let Some(&next) = chars.peek() {
                if next.is_alphanumeric() || next == '_' {
                    token.push(chars.next().unwrap());
                } else {
                    break;
                }
            }

            if token.eq_ignore_ascii_case(ident) {
                return true;
            }
        }
    }

    false
}

fn dimension_in_group_by(
    dim: &str,
    group_by_cols: &[String],
    default_qualifier: Option<&str>,
) -> bool {
    let Some((explicit_qualifier, name)) = parse_simple_measure_ref(dim) else {
        return group_by_cols.iter().any(|col| same_dimension_reference(col, dim));
    };
    let expected_qualifier = explicit_qualifier
        .or_else(|| default_qualifier.map(normalize_identifier_name));
    group_by_cols.iter().any(|col| {
        let Some((qualifier, column)) = parse_simple_measure_ref(col) else {
            return false;
        };
        column == name && match (&expected_qualifier, qualifier) {
            (Some(expected), Some(found)) => *expected == found,
            _ => true,
        }
    })
}

fn expr_mentions_identifier_outside_current(expr: &str, ident: &str) -> bool {
    let references = current_references(expr).unwrap_or_default();
    let ordinary = replace_current_references(expr, &references, |_| "NULL".to_string());
    if ident.starts_with('"') || ordinary.contains('"') {
        let name = normalize_identifier_name(ident);
        return extract_where_filter_identifiers(&ordinary).iter().any(|column| column.name == name);
    }
    expr_mentions_identifier(&ordinary, ident)
}

fn where_has_simple_equality_constraint(
    where_clause: &str,
    dim_name: &str,
    default_qualifier: Option<&str>,
) -> bool {
    // Conservative: if OR is present we don't claim single-valued context.
    if where_clause.to_uppercase().contains(" OR ") {
        return false;
    }

    let expected_qualifier = default_qualifier.map(normalize_identifier_name);
    let bytes = where_clause.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'=' {
            if (i > 0 && matches!(bytes[i - 1], b'<' | b'>' | b'!' | b'='))
                || (i + 1 < bytes.len() && bytes[i + 1] == b'=')
            {
                i += 1;
                continue;
            }

            let mut end = i;
            while end > 0 && bytes[end - 1].is_ascii_whitespace() {
                end -= 1;
            }
            let mut start = end;
            while start > 0 && is_measure_ref_char(bytes[start - 1]) {
                start -= 1;
            }

            if start < end {
                let left = where_clause[start..end].trim();
                if let Some((qualifier, name)) = parse_simple_measure_ref(left) {
                    if name.eq_ignore_ascii_case(dim_name) {
                        let qualifier_ok = match (&expected_qualifier, qualifier) {
                            (Some(expected), Some(found)) => found.eq_ignore_ascii_case(expected),
                            _ => true,
                        };
                        if qualifier_ok {
                            return true;
                        }
                    }
                }
            }
        }
        i += 1;
    }

    false
}

fn direct_current_value(
    dim: &str,
    group_by_cols: &[String],
    outer_where: Option<&str>,
    default_qualifier: Option<&str>,
) -> String {
    let column = qualify_current_dimension(dim, default_qualifier);
    if dimension_in_group_by(dim, group_by_cols, default_qualifier) {
        return column;
    }

    if let Some(predicate) = outer_where {
        if let Some(choices) = parser_ffi::current_choices(predicate, dim, default_qualifier, &column, &mut Vec::new()) {
            return singleton_choice(&choices);
        }
        // Standalone Rust callers have no DuckDB AST callbacks.
        if parser_ffi::parse_expression(predicate).is_err()
            && where_has_simple_equality_constraint(predicate, &strip_measure_qualifier(dim), default_qualifier)
        {
            return column;
        }
    }
    if parser_ffi::parse_expression(dim).is_ok() {
        return format!("cast_to_type(NULL, {column})");
    }
    "NULL".to_string()
}

fn resolve_current_in_expr(
    expr: &str,
    group_by_cols: &[String],
    outer_where: Option<&str>,
    default_qualifier: Option<&str>,
) -> String {
    let Ok(references) = current_references(expr) else { return expr.to_string() };
    replace_current_references(expr, &references, |dim| {
        direct_current_value(dim, group_by_cols, outer_where, default_qualifier)
    })
}

/// CURRENT references in an AT expression. The native grammar finds them when
/// it is available; without it, scan for `CURRENT dim` and `CURRENT(dim)`.
fn current_references(expression: &str) -> std::result::Result<Vec<parser_ffi::CurrentReference>, String> {
    parser_ffi::find_current_references(expression)
        .unwrap_or_else(|| Ok(scan_current_references(expression)))
}

fn scan_current_references(expression: &str) -> Vec<parser_ffi::CurrentReference> {
    let bytes = expression.as_bytes();
    let mut references = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        i = skip_ws_and_comments(expression, i);
        if i == bytes.len() { break; }
        let byte = bytes[i];
        if byte == b'\'' || byte == b'"' || byte == b'`' {
            i = skip_source_quote(expression, i);
            continue;
        }
        if let Some(delimiter) = dollar_quote_delimiter_at(expression, i) {
            let body_start = i + delimiter.len();
            i = expression[body_start..].find(delimiter)
                .map_or(bytes.len(), |end| body_start + end + delimiter.len());
            continue;
        }
        if !(byte.is_ascii_alphabetic() || byte == b'_') {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let is_member = start > 0 && bytes[start - 1] == b'.';
        if is_member || !expression[start..i].eq_ignore_ascii_case("CURRENT") {
            continue;
        }
        let dimension_start = skip_ws_and_comments(expression, i);
        let Some(end) = dimension_atom_end(expression, dimension_start) else { continue };
        let mut dimension = &expression[dimension_start..end];
        if dimension.starts_with('(') {
            dimension = dimension[1..dimension.len() - 1].trim();
        } else if dimension.eq_ignore_ascii_case("ROW") {
            // CURRENT ROW is a window frame bound.
            continue;
        }
        references.push(parser_ffi::CurrentReference {
            dimension: dimension.to_string(),
            start_pos: start,
            end_pos: end,
        });
        i = end;
    }
    references
}

fn replace_current_references(
    expr: &str,
    references: &[parser_ffi::CurrentReference],
    mut replacement: impl FnMut(&str) -> String,
) -> String {
    let mut result = String::with_capacity(expr.len());
    let mut cursor = 0;
    for reference in references {
        if reference.start_pos < cursor || reference.end_pos > expr.len()
            || !expr.is_char_boundary(reference.start_pos) || !expr.is_char_boundary(reference.end_pos)
        {
            return expr.to_string();
        }
        result.push_str(&expr[cursor..reference.start_pos]);
        result.push_str(&replacement(&reference.dimension));
        cursor = reference.end_pos;
    }
    result.push_str(&expr[cursor..]);
    result
}

fn qualify_current_dimension(dimension: &str, qualifier: Option<&str>) -> String {
    match (parse_simple_measure_ref(dimension), qualifier) {
        (Some((None, _)), Some(qualifier)) => {
            let qualifier_sql = match parse_identifier_token(qualifier, 0) {
                Some((end, _)) if end == qualifier.len() => qualifier.to_string(),
                _ => format!("\"{}\"", qualifier.replace('"', "\"\"")),
            };
            format!("{qualifier_sql}.{dimension}")
        }
        _ => dimension.to_string(),
    }
}

fn resolve_current_in_at_where(
    condition: &str,
    group_by_cols: &[String],
    outer_where: Option<&str>,
    outer_alias: Option<&str>,
    qualify: impl FnOnce(&str) -> String,
) -> String {
    let Ok(references) = current_references(condition) else {
        return qualify(condition);
    };
    if references.is_empty() {
        return qualify(condition);
    }
    // Apply the ordinary inner-row qualification separately from CURRENT's
    // outer-row references. Generated zero-argument functions survive the
    // qualifier unchanged and cannot collide with caller-owned SQL.
    let mut prefix = "__yardstick_current_reference_".to_string();
    while condition.contains(&prefix) {
        prefix.push('_');
    }
    let mut replacements = Vec::new();
    let protected = replace_current_references(condition, &references, |dim| {
        let marker = format!("{prefix}{}()", replacements.len());
        let replacement = direct_current_value(dim, group_by_cols, outer_where, outer_alias);
        replacements.push((marker.clone(), replacement));
        marker
    });
    let mut result = qualify(&protected);
    for (marker, replacement) in replacements {
        result = result.replace(&marker, &replacement);
    }
    result
}

/// Qualify column references in a WHERE clause for use inside _inner subquery
/// "region = 'US'" -> "_inner.region = 'US'"
/// "year > 2020 AND region = 'US'" -> "_inner.year > 2020 AND _inner.region = 'US'"
fn qualify_where_for_inner(where_clause: &str) -> String {
    if let Ok(result) = parser_ffi::qualify_expression(where_clause, "_inner") {
        return result;
    }
    qualify_where_for_inner_fallback(where_clause)
}

fn qualify_where_for_inner_fallback(where_clause: &str) -> String {
    qualify_where_for_inner_with_dimensions(where_clause, &HashMap::new())
}

fn qualify_where_for_outer(where_clause: &str, outer_alias: &str) -> String {
    if let Ok(result) = parser_ffi::qualify_expression(where_clause, outer_alias) {
        return result;
    }
    qualify_where_for_outer_fallback(where_clause, outer_alias)
}

fn qualify_where_for_outer_fallback(where_clause: &str, outer_alias: &str) -> String {
    let mut result = String::new();
    let mut chars = where_clause.chars().peekable();
    let mut previous_was_dot = false;
    let mut previous_was_as = false;
    let mut interval_state: u8 = 0;

    while let Some(c) = chars.next() {
        if c.is_alphabetic() || c == '_' {
            let mut ident = String::from(c);
            while let Some(&next) = chars.peek() {
                if next.is_alphanumeric() || next == '_' {
                    ident.push(chars.next().unwrap());
                } else {
                    break;
                }
            }

            let already_qualified = previous_was_dot || chars.peek() == Some(&'.');
            let is_function = chars.peek() == Some(&'(');

            let keywords = [
                "AND", "OR", "NOT", "IN", "IS", "AS", "NULL", "TRUE", "FALSE", "LIKE", "BETWEEN",
                "EXISTS", "CASE", "WHEN", "THEN", "ELSE", "END",
            ];
            let is_keyword = keywords.iter().any(|kw| kw.eq_ignore_ascii_case(&ident));
            let is_type_context = previous_was_as;
            let is_typed_literal = is_typed_literal_keyword(&ident, &chars);
            let is_date_part = interval_state == 2 && is_interval_date_part_keyword(&ident);

            if !already_qualified && !is_keyword && !is_function && !is_typed_literal && !is_type_context && !is_date_part {
                result.push_str(outer_alias);
                result.push('.');
            }
            result.push_str(&ident);
            previous_was_dot = false;
            previous_was_as = ident.eq_ignore_ascii_case("AS");
            if ident.eq_ignore_ascii_case("INTERVAL") && is_typed_literal {
                interval_state = 1;
            } else {
                interval_state = 0;
            }
        } else if c == '\'' {
            result.push(c);
            previous_was_dot = false;
            while let Some(next) = chars.next() {
                result.push(next);
                if next == '\'' {
                    if chars.peek() == Some(&'\'') {
                        result.push(chars.next().unwrap());
                    } else {
                        break;
                    }
                }
            }
            if interval_state == 1 {
                interval_state = 2;
            }
        } else if c == '(' {
            if let Some(subquery) = try_consume_subquery_parens(&mut chars) {
                result.push_str(&subquery);
            } else {
                result.push(c);
            }
            previous_was_dot = false;
        } else {
            result.push(c);
            previous_was_dot = c == '.';
            if interval_state == 2 && !c.is_whitespace() {
                interval_state = 0;
            }
        }
    }

    result
}

// Consume identifiers as characters so quoted names retain UTF-8 and doubled
// quotes. The caller has already consumed the opening character.
fn consume_where_identifier(
    first: char,
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
) -> String {
    let mut ident = String::from(first);
    if first == '"' {
        while let Some(next) = chars.next() {
            ident.push(next);
            if next == '"' {
                if chars.peek() == Some(&'"') {
                    ident.push(chars.next().unwrap());
                } else {
                    break;
                }
            }
        }
    } else {
        while let Some(&next) = chars.peek() {
            if next.is_alphanumeric() || next == '_' || next == '$' {
                ident.push(chars.next().unwrap());
            } else {
                break;
            }
        }
    }
    ident
}

// Carry native rewrite failures through string-returning lowering helpers.
thread_local! {
    static FILTER_REWRITE_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
    static MARK_GROUPING_CORRELATIONS: Cell<bool> = const { Cell::new(false) };
}

struct GroupingCorrelationGuard(bool);

impl GroupingCorrelationGuard {
    fn enter(native_scope: bool) -> Self {
        Self(MARK_GROUPING_CORRELATIONS.with(|enabled| enabled.replace(native_scope)))
    }
}

impl Drop for GroupingCorrelationGuard {
    fn drop(&mut self) {
        MARK_GROUPING_CORRELATIONS.with(|enabled| enabled.set(self.0));
    }
}

struct FilterRewriteGuard(Option<String>);

impl FilterRewriteGuard {
    fn enter() -> Self {
        Self(FILTER_REWRITE_ERROR.with(|error| error.take()))
    }
}

impl Drop for FilterRewriteGuard {
    fn drop(&mut self) {
        FILTER_REWRITE_ERROR.with(|error| error.replace(self.0.take()));
    }
}

fn native_visible_filter(
    condition: &str,
    local_alias: Option<&str>,
    dimension_exprs: &HashMap<String, String>,
) -> Option<String> {
    native_visible_filter_excluding(condition, local_alias, dimension_exprs, &[])
}

fn native_visible_filter_excluding(
    condition: &str,
    local_alias: Option<&str>,
    dimension_exprs: &HashMap<String, String>,
    excluded_dimensions: &[String],
) -> Option<String> {
    parser_ffi::rewrite_visible_filter(condition, local_alias, dimension_exprs, excluded_dimensions, None).map(|result| {
        result.unwrap_or_else(|error| {
            // Lowering helpers return SQL strings. Carry native failures to the
            // query boundary, which rejects the rewrite before SQL is executed.
            FILTER_REWRITE_ERROR.with(|current| {
                current.borrow_mut().get_or_insert(error);
            });
            condition.to_string()
        })
    })
}

/// Rebind projected dimensions while retaining nested and ancestor correlations.
fn qualify_visible_filter(
    condition: &str,
    local_alias: Option<&str>,
    dimension_exprs: &HashMap<String, String>,
) -> String {
    native_visible_filter(condition, local_alias, dimension_exprs).unwrap_or_else(|| {
        qualify_where_for_inner_with_dimensions(
            &strip_at_where_qualifiers(condition),
            dimension_exprs,
        )
    })
}

fn strip_at_where_qualifiers(condition: &str) -> String {
    let mut result = String::new();
    let mut chars = condition.chars().peekable();

    while let Some(c) = chars.next() {
        if c.is_alphabetic() || c == '_' || c == '"' {
            let mut last_ident = consume_where_identifier(c, &mut chars);
            let mut qualified_ident = last_ident.clone();
            loop {
                let mut lookahead = chars.clone();
                let mut separator = String::new();
                while lookahead.peek().is_some_and(|ch| ch.is_whitespace()) {
                    separator.push(lookahead.next().unwrap());
                }
                if lookahead.next() != Some('.') {
                    break;
                }
                separator.push('.');
                while lookahead.peek().is_some_and(|ch| ch.is_whitespace()) {
                    separator.push(lookahead.next().unwrap());
                }
                let Some(first) = lookahead.next() else { break };
                if !first.is_alphabetic() && first != '_' && first != '"' {
                    break;
                }
                last_ident = consume_where_identifier(first, &mut lookahead);
                qualified_ident.push_str(&separator);
                qualified_ident.push_str(&last_ident);
                chars = lookahead;
            }

            // A qualified function name is not a column reference.
            let mut lookahead = chars.clone();
            let next = lookahead.find(|ch| !ch.is_whitespace());
            if next == Some('(') || result.trim_end().ends_with("::") {
                result.push_str(&qualified_ident);
            } else {
                result.push_str(&last_ident);
            }
        } else if c == '\'' {
            result.push(c);
            while let Some(next) = chars.next() {
                result.push(next);
                if next == '\'' {
                    if chars.peek() == Some(&'\'') {
                        result.push(chars.next().unwrap());
                    } else {
                        break;
                    }
                }
            }
        } else {
            result.push(c);
        }
    }

    result
}

pub(crate) fn rewrite_percentile_within_group(sql: &str) -> String {
    let upper = sql.to_ascii_uppercase();
    let upper_bytes = upper.as_bytes();
    let bytes = sql.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    let mut copied_until = 0;

    while i < bytes.len() {
        let after_trivia = skip_ws_and_comments(sql, i);
        if after_trivia != i {
            i = after_trivia;
            continue;
        }
        if matches!(bytes[i], b'\'' | b'"' | b'`') {
            i = skip_source_quote(sql, i);
            continue;
        }
        if let Some(delimiter) = dollar_quote_delimiter_at(sql, i) {
            let body_start = i + delimiter.len();
            i = sql[body_start..]
                .find(delimiter)
                .map_or(bytes.len(), |end| body_start + end + delimiter.len());
            continue;
        }
        if i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
            i += 1;
            continue;
        }
        let (func_name, quantile_name) = if upper_bytes[i..].starts_with(b"PERCENTILE_CONT") {
            ("PERCENTILE_CONT", "QUANTILE_CONT")
        } else if upper_bytes[i..].starts_with(b"PERCENTILE_DISC") {
            ("PERCENTILE_DISC", "QUANTILE_DISC")
        } else {
            i += 1;
            continue;
        };

        let name_len = func_name.len();
        let mut j = i + name_len;
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        if j >= bytes.len() || bytes[j] != b'(' {
            i += 1;
            continue;
        }

        let args_start = j + 1;
        let (after_args, args) = match balanced_parens(&sql[args_start..]) {
            Ok(res) => res,
            Err(_) => {
                i += 1;
                continue;
            }
        };
        let args_len = args.len();
        let args_end = args_start + args_len;
        if args_end >= sql.len() || !after_args.starts_with(')') {
            i += 1;
            continue;
        }

        let mut k = args_end + 1;
        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
            k += 1;
        }
        if k >= bytes.len() || !upper_bytes[k..].starts_with(b"WITHIN") {
            i += 1;
            continue;
        }
        k += "WITHIN".len();
        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
            k += 1;
        }
        if k >= bytes.len() || !upper_bytes[k..].starts_with(b"GROUP") {
            i += 1;
            continue;
        }
        k += "GROUP".len();
        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
            k += 1;
        }
        if k >= bytes.len() || bytes[k] != b'(' {
            i += 1;
            continue;
        }

        let inner_start = k + 1;
        let (after_inner, inner) = match balanced_parens(&sql[inner_start..]) {
            Ok(res) => res,
            Err(_) => {
                i += 1;
                continue;
            }
        };
        let inner_len = inner.len();
        let inner_end = inner_start + inner_len;
        if inner_end >= sql.len() || !after_inner.starts_with(')') {
            i += 1;
            continue;
        }

        let inner_trim = inner.trim();
        let inner_upper = inner_trim.to_uppercase();
        if !inner_upper.starts_with("ORDER BY") {
            i += 1;
            continue;
        }
        let order_expr = inner_trim["ORDER BY".len()..].trim();
        if order_expr.is_empty() {
            i += 1;
            continue;
        }

        out.push_str(&sql[copied_until..i]);
        out.push_str(&format!(
            "{quantile_name}({order_expr}, {})",
            args.trim()
        ));
        i = inner_end + 1;
        copied_until = i;
    }

    out.push_str(&sql[copied_until..]);
    out
}

fn qualify_where_for_inner_with_dimensions(
    where_clause: &str,
    dimension_exprs: &HashMap<String, String>,
) -> String {
    let mut result = String::new();
    let mut chars = where_clause.chars().peekable();
    let mut previous_was_dot = false;
    let mut previous_was_as = false;
    let mut interval_state: u8 = 0;

    while let Some(c) = chars.next() {
        if c.is_alphabetic() || c == '_' || c == '"' {
            let quoted = c == '"';
            let ident = consume_where_identifier(c, &mut chars);
            // A named parameter is a value even if its name is also a dimension.
            if result.ends_with('$') {
                result.push_str(&ident);
                continue;
            }
            let next = chars.clone().find(|ch| !ch.is_whitespace());
            let already_qualified = previous_was_dot || next == Some('.');
            let is_function = next == Some('(');

            let keywords = [
                "AND", "OR", "NOT", "IN", "IS", "AS", "NULL", "TRUE", "FALSE", "LIKE", "BETWEEN",
                "EXISTS", "CASE", "WHEN", "THEN", "ELSE", "END", "DISTINCT", "FROM",
            ];
            let is_keyword = !quoted && keywords.iter().any(|kw| kw.eq_ignore_ascii_case(&ident));
            let is_type_context = previous_was_as || result.trim_end().ends_with("::");
            let is_typed_literal = !quoted && is_typed_literal_keyword(&ident, &chars);
            let is_date_part = !quoted && interval_state == 2 && is_interval_date_part_keyword(&ident);

            if !already_qualified && !is_keyword && !is_function && !is_typed_literal && !is_type_context && !is_date_part {
                let key = normalize_dimension_key(&ident);
                let key = if quoted { key.replace("\"\"", "\"") } else { key };
                if let Some(expr) = dimension_exprs.get(&key) {
                    let inner_expr = qualify_where_for_inner(expr);
                    result.push('(');
                    result.push_str(&inner_expr);
                    result.push(')');
                    interval_state = 0;
                    continue;
                }
                result.push_str("_inner.");
            }
            result.push_str(&ident);
            previous_was_dot = false;
            previous_was_as = !quoted && ident.eq_ignore_ascii_case("AS");
            if ident.eq_ignore_ascii_case("INTERVAL") && is_typed_literal {
                interval_state = 1;
            } else {
                interval_state = 0;
            }
        } else if c == '\'' {
            result.push(c);
            previous_was_dot = false;
            while let Some(next) = chars.next() {
                result.push(next);
                if next == '\'' {
                    if chars.peek() == Some(&'\'') {
                        result.push(chars.next().unwrap());
                    } else {
                        break;
                    }
                }
            }
            if interval_state == 1 {
                interval_state = 2;
            }
        } else if c == '(' {
            if let Some(subquery) = try_consume_subquery_parens(&mut chars) {
                result.push_str(&subquery);
            } else {
                result.push(c);
            }
            previous_was_dot = false;
        } else {
            result.push(c);
            if !c.is_whitespace() {
                previous_was_dot = c == '.';
            }
            if interval_state == 2 && !c.is_whitespace() {
                interval_state = 0;
            }
        }
    }

    result
}

/// After encountering '(', check if it starts a subquery (SELECT/WITH).
/// If so, consume everything up to and including the matching ')' from the
/// original iterator and return the full subquery text including outer parens.
/// If not a subquery, return None and leave the iterator unchanged.
fn try_consume_subquery_parens(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
) -> Option<String> {
    // Clone the iterator to peek ahead without consuming
    let mut lookahead = chars.clone();

    // Skip whitespace
    while let Some(&c) = lookahead.peek() {
        if c.is_whitespace() {
            lookahead.next();
        } else {
            break;
        }
    }

    // Collect first token (include digits so e.g. "select1" is not confused with "SELECT")
    let mut first_token = String::new();
    while let Some(&c) = lookahead.peek() {
        if c.is_alphanumeric() || c == '_' {
            first_token.push(c);
            lookahead.next();
        } else {
            break;
        }
    }

    // Only treat as subquery if it starts with SELECT or WITH
    if !first_token.eq_ignore_ascii_case("SELECT") && !first_token.eq_ignore_ascii_case("WITH") {
        return None;
    }

    // It's a subquery: consume everything from the original iterator until the
    // matching closing paren. We already consumed the opening '(' before this
    // function was called, so we start at depth 1.
    let mut content = String::from("(");
    let mut depth = 1;

    while let Some(c) = chars.next() {
        content.push(c);
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(content);
                }
            }
            '\'' => {
                // Handle single-quoted string literals
                while let Some(next) = chars.next() {
                    content.push(next);
                    if next == '\'' {
                        if chars.peek() == Some(&'\'') {
                            content.push(chars.next().unwrap());
                        } else {
                            break;
                        }
                    }
                }
            }
            '"' => {
                // Handle double-quoted identifiers (may contain parens)
                while let Some(next) = chars.next() {
                    content.push(next);
                    if next == '"' {
                        if chars.peek() == Some(&'"') {
                            content.push(chars.next().unwrap());
                        } else {
                            break;
                        }
                    }
                }
            }
            '-' if chars.peek() == Some(&'-') => {
                // Line comment: skip until end of line
                content.push(chars.next().unwrap()); // consume second '-'
                while let Some(next) = chars.next() {
                    content.push(next);
                    if next == '\n' {
                        break;
                    }
                }
            }
            '/' if chars.peek() == Some(&'*') => {
                // Block comment: skip until closing */
                content.push(chars.next().unwrap()); // consume '*'
                let mut prev = ' ';
                while let Some(next) = chars.next() {
                    content.push(next);
                    if prev == '*' && next == '/' {
                        break;
                    }
                    prev = next;
                }
            }
            _ => {}
        }
    }

    Some(content)
}

fn is_typed_literal_keyword(
    ident: &str,
    chars: &std::iter::Peekable<std::str::Chars<'_>>,
) -> bool {
    let is_keyword = ident.eq_ignore_ascii_case("DATE")
        || ident.eq_ignore_ascii_case("TIME")
        || ident.eq_ignore_ascii_case("TIMESTAMP")
        || ident.eq_ignore_ascii_case("TIMESTAMPTZ")
        || ident.eq_ignore_ascii_case("INTERVAL");
    if !is_keyword {
        return false;
    }

    let mut lookahead = chars.clone();
    while let Some(&next) = lookahead.peek() {
        if next.is_whitespace() {
            lookahead.next();
            continue;
        }
        break;
    }

    matches!(lookahead.peek(), Some(&'\''))
}

/// Check if an identifier is an interval date-part keyword (e.g. DAYS, MONTHS, YEARS).
/// These follow the SQL-standard INTERVAL '<value>' <datepart> syntax and should not
/// be qualified as column references when they appear after an interval literal.
fn is_interval_date_part_keyword(ident: &str) -> bool {
    let parts = [
        "DAY", "DAYS", "HOUR", "HOURS", "MINUTE", "MINUTES",
        "SECOND", "SECONDS", "MONTH", "MONTHS", "YEAR", "YEARS",
        "WEEK", "WEEKS", "MICROSECOND", "MICROSECONDS",
        "MILLISECOND", "MILLISECONDS",
    ];
    parts.iter().any(|p| p.eq_ignore_ascii_case(ident))
}

fn push_comment_char_sanitized(out: &mut String, ch: char) {
    if ch.is_ascii() {
        out.push(ch);
    } else {
        for _ in 0..ch.len_utf8() {
            out.push(' ');
        }
    }
}

fn dollar_quote_delimiter_at(sql: &str, start: usize) -> Option<&str> {
    let bytes = sql.as_bytes();
    if start >= bytes.len() || bytes[start] != b'$' {
        return None;
    }

    let mut end = start + 1;
    while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
        end += 1;
    }

    if end < bytes.len() && bytes[end] == b'$' {
        Some(&sql[start..=end])
    } else {
        None
    }
}

fn is_escape_string_quote_at(sql: &str, quote_pos: usize) -> bool {
    let bytes = sql.as_bytes();
    if quote_pos == 0 || quote_pos >= bytes.len() || bytes[quote_pos] != b'\'' {
        return false;
    }
    let prefix_pos = quote_pos - 1;
    if !matches!(bytes[prefix_pos], b'e' | b'E') {
        return false;
    }
    prefix_pos == 0
        || !(bytes[prefix_pos - 1].is_ascii_alphanumeric() || bytes[prefix_pos - 1] == b'_')
}

fn sanitize_non_ascii_in_sql_comments(sql: &str) -> String {
    let bytes = sql.as_bytes();
    let mut out = String::with_capacity(sql.len());
    let mut i = 0;
    let mut in_single = false;
    let mut single_allows_backslash = false;
    let mut in_double = false;
    let mut in_backtick = false;
    let mut in_dollar_quote: Option<String> = None;
    let mut in_line_comment = false;
    let mut block_comment_depth = 0usize;

    while i < bytes.len() {
        if let Some(ref delimiter) = in_dollar_quote {
            if sql[i..].starts_with(delimiter) {
                out.push_str(delimiter);
                i += delimiter.len();
                in_dollar_quote = None;
                continue;
            }

            let ch = sql[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }

        if in_line_comment {
            let ch = sql[i..].chars().next().unwrap();
            push_comment_char_sanitized(&mut out, ch);
            i += ch.len_utf8();
            if ch == '\n' || ch == '\r' {
                in_line_comment = false;
            }
            continue;
        }

        if block_comment_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                out.push_str("/*");
                i += 2;
                block_comment_depth += 1;
                continue;
            }

            if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                out.push_str("*/");
                i += 2;
                block_comment_depth -= 1;
                continue;
            }

            let ch = sql[i..].chars().next().unwrap();
            push_comment_char_sanitized(&mut out, ch);
            i += ch.len_utf8();
            continue;
        }

        let ch = sql[i..].chars().next().unwrap();

        if in_single {
            out.push(ch);
            i += ch.len_utf8();
            if single_allows_backslash && ch == '\\' {
                if let Some(next) = sql[i..].chars().next() {
                    out.push(next);
                    i += next.len_utf8();
                }
                continue;
            }
            if ch == '\'' {
                if i < bytes.len() && bytes[i] == b'\'' {
                    out.push('\'');
                    i += 1;
                } else {
                    in_single = false;
                    single_allows_backslash = false;
                }
            }
            continue;
        }

        if in_double {
            out.push(ch);
            i += ch.len_utf8();
            if ch == '"' {
                if i < bytes.len() && bytes[i] == b'"' {
                    out.push('"');
                    i += 1;
                } else {
                    in_double = false;
                }
            }
            continue;
        }

        if in_backtick {
            out.push(ch);
            i += ch.len_utf8();
            if ch == '`' {
                in_backtick = false;
            }
            continue;
        }

        if let Some(delimiter) = dollar_quote_delimiter_at(sql, i) {
            if sql[i + delimiter.len()..].contains(delimiter) {
                out.push_str(delimiter);
                i += delimiter.len();
                in_dollar_quote = Some(delimiter.to_string());
                continue;
            }
        }

        if i + 1 < bytes.len() && bytes[i] == b'-' && bytes[i + 1] == b'-' {
            out.push_str("--");
            i += 2;
            in_line_comment = true;
            continue;
        }

        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            out.push_str("/*");
            i += 2;
            block_comment_depth = 1;
            continue;
        }

        out.push(ch);
        i += ch.len_utf8();

        match ch {
            '\'' => {
                in_single = true;
                single_allows_backslash = is_escape_string_quote_at(sql, i - ch.len_utf8());
            }
            '"' => in_double = true,
            '`' => in_backtick = true,
            _ => {}
        }
    }

    out
}

// =============================================================================
// Core Functions - Process CREATE VIEW
// =============================================================================

/// Process CREATE VIEW statement, extracting AS MEASURE definitions
pub fn process_create_view(sql: &str) -> CreateViewResult {
    let native = parser_ffi::parse_create_view(sql)
        .ok()
        .filter(|info| info.native_parsed);
    if let Some(error) = native.as_ref().and_then(|info| info.error.clone()) {
        return CreateViewResult {
            is_measure_view: false,
            view_name: None,
            clean_sql: sql.to_string(),
            measures: vec![],
            error: Some(error),
        };
    }
    let has_measure = native
        .as_ref()
        .map_or_else(|| has_as_measure(sql), |info| info.is_measure_view);
    if !has_measure {
        return CreateViewResult {
            is_measure_view: false,
            view_name: None,
            clean_sql: sql.to_string(),
            measures: vec![],
            error: None,
        };
    }

    let inherited = native.as_ref().and_then(|info| info.inherited_query_sql.clone());
    let direct = native.is_some() && inherited.is_none();
    let inherited_fact_id = native.as_ref().and_then(|info| info.inherited_fact_id.clone());
    let metadata_query_sql = inherited.clone().or_else(|| native.as_ref().and_then(|info| info.metadata_query_sql.clone()));
    let result = match native {
        Some(info) => extract_native_measures(sql, info),
        None => extract_measures_from_sql(sql),
    };

    match result {
        Ok((clean_sql, measures, view_name, base_table)) => {
            if !measures.is_empty() {
                if let Some(ref vn) = view_name {
                    // HAVING and QUALIFY refer to the original projection's
                    // aliases, even when a view header renames the outputs.
                    let executable = inherited.clone().or_else(|| extract_view_query(&clean_sql))
                        .unwrap_or_else(|| clean_sql.clone());
                    let plan = match fact_projection(&executable, direct) {
                        Ok(plan) => plan,
                        Err(error) => return CreateViewResult {
                            is_measure_view: false, view_name: None, clean_sql: sql.to_string(),
                            measures: vec![], error: Some(error),
                        },
                    };
                    let base_relation_sql = extract_base_relation_sql(&executable, &plan);
                    let view_query = metadata_query_sql.as_deref().unwrap_or(&executable);
                    let metadata = metadata_query_sql.as_deref()
                        .filter(|query| *query != executable)
                        .and_then(|query| parser_ffi::parse_select(query).ok());
                    let items = metadata.as_ref().map_or(&plan.items, |info| &info.items);
                    let dimension_exprs = dimension_expressions(items, plan.column.as_deref(), &measures);
                    let mut group_by_cols = extract_view_group_by_cols(&view_query);
                    // A retained row exposes its own public grouping keys,
                    // including renamed inputs, ordinary aggregates and windows.
                    // The struct extraction expressions are physical bindings.
                    if plan.column.is_some() {
                        group_by_cols.extend(dimension_exprs.keys().cloned());
                    }
                    let measure_col_names: HashSet<String> = measures
                        .iter()
                        .map(|m| normalize_group_by_col(&m.column_name))
                        .collect();
                    group_by_cols.retain(|col| !measure_col_names.contains(&normalize_group_by_col(col)));
                    let measure_view = MeasureView {
                        view_name: vn.clone(),
                        measures: measures.clone(),
                        base_query: inherited.unwrap_or_else(|| clean_sql.clone()),
                        metadata_query_sql,
                        base_table,
                        base_relation_sql,
                        projected_fact_id: inherited_fact_id,
                        retained_fact_id: plan.id,
                        volatile_projection: plan.volatile,
                        dimension_exprs,
                        group_by_cols,
                    };

                    restore_measure_view(measure_view);
                }
            }

            CreateViewResult {
                is_measure_view: !measures.is_empty(),
                view_name,
                clean_sql,
                measures,
                error: None,
            }
        }
        Err(e) => CreateViewResult {
            is_measure_view: false,
            view_name: None,
            clean_sql: sql.to_string(),
            measures: vec![],
            error: Some(e.to_string()),
        },
    }
}

struct MeasureDeclaration {
    name: String,
    alias_sql: String,
    expression: String,
    expr_start: usize,
    name_end: usize,
}

fn extract_native_measures(
    sql: &str,
    info: parser_ffi::CreateViewInfo,
) -> Result<(String, Vec<ViewMeasure>, Option<String>, Option<String>)> {
    let mut declarations = Vec::with_capacity(info.measures.len());
    let mut projected = Vec::new();
    let mut previous_end = 0;
    for measure in info.measures {
        let start = measure.expr_start as usize;
        let end = measure.name_end as usize;
        // An inherited column is already present in the executable SELECT.
        // Only the explicit declarations need source replacements.
        if measure.is_derived && start == 0 && end == 0 && info.inherited_query_sql.is_some() {
            projected.push(ViewMeasure {
                column_name: measure.column_name,
                is_decomposable: !is_non_decomposable(&measure.expression)
                    && !is_window_expression(&measure.expression),
                expression: measure.expression,
            });
            continue;
        }
        if start < previous_end || start >= end || sql.get(start..end).is_none() {
            return Err(YardstickError::SqlParse(
                "Invalid native measure declaration span".to_string(),
            ));
        }
        previous_end = end;
        declarations.push(MeasureDeclaration {
            name: measure.column_name,
            alias_sql: measure.alias_sql,
            expression: measure.expression,
            expr_start: start,
            name_end: end,
        });
    }
    let inherited = info.inherited_query_sql.is_some();
    let (mut clean, mut measures, name, base) =
        lower_measure_declarations(sql, declarations, info.view_name, inherited)?;
    if let Some(query) = extract_view_query(&clean) {
        // A local aggregate can also consume an input whose measures only
        // occur in computed dimensions or a predicate. Resolve the actual
        // source in this binding, including renamed relations and CTEs.
        if inherited || parser_ffi::parse_select(&query)
            .is_ok_and(|info| !measure_columns_for_query_tables(&info).1.is_empty()) {
            let start = clean.trim_end().len() - query.len();
            let expanded = expand_inherited_projection(&query);
            if let Some(error) = expanded.error {
                return Err(YardstickError::SqlParse(error));
            }
            clean.replace_range(start..start + query.len(), &expanded.expanded_sql);
        }
    }
    measures.extend(projected);
    Ok((clean, measures, name, base))
}

// Both representations of an inherited declaration must resolve computed
// dimensions, filters and sort keys before replacing forwarded measure slots.
pub(crate) fn expand_inherited_projection(sql: &str) -> AggregateExpandResult {
    let resolved = match rewrite_measure_expressions(sql, false) {
        Ok(query) => query,
        Err(error) => return AggregateExpandResult {
            had_aggregate: true, expanded_sql: sql.to_string(), error: Some(error), warnings: Vec::new(),
        },
    };
    let physical = rewrite_implicit_measure_refs(&resolved, MeasureProjection::Registered);
    expand_aggregate_query(&physical, true, false)
}

/// Extract measures from SQL using nom-based parsing
/// Returns (clean_sql, measures, view_name, base_table)
fn extract_measures_from_sql(
    sql: &str,
) -> Result<(String, Vec<ViewMeasure>, Option<String>, Option<String>)> {
    let sanitized_sql = sanitize_non_ascii_in_sql_comments(sql);
    let sql = sanitized_sql.as_str();
    let view_name = extract_view_name(sql);

    // Scan projection boundaries forward. Commas, AS MEASURE text inside a
    // literal and WITHIN GROUP (ORDER BY ...) all belong to the expression.
    let mut measure_infos = Vec::new();
    let mut expr_start = find_top_level_keyword(sql, "SELECT", 0)
        .map_or(0, |select| skip_ws_and_comments(sql, select + "SELECT".len()));
    for keyword in ["DISTINCT", "ALL"] {
        if warning_keyword_at(sql, expr_start, keyword) {
            expr_start = skip_ws_and_comments(sql, expr_start + keyword.len());
            break;
        }
    }
    let mut search_pos = expr_start;
    while let Some(pattern_start) = find_top_level_keyword(sql, "AS MEASURE", search_pos) {
        while let Some(comma) = find_top_level_keyword(&sql[..pattern_start], ",", search_pos) {
            expr_start = skip_ws_and_comments(sql, comma + 1);
            search_pos = expr_start;
        }
        let measure_start = skip_ws_and_comments(sql, pattern_start + "AS".len());
        let after_measure = skip_ws_and_comments(sql, measure_start + "MEASURE".len());

        if let Some((name_end, _)) = parse_identifier_token(sql, after_measure) {
            let name = &sql[after_measure..name_end];
            let expression = sql[expr_start..pattern_start].trim().to_string();

            measure_infos.push(MeasureDeclaration {
                name: decode_identifier_name(name),
                alias_sql: name.to_string(),
                expression,
                expr_start,
                name_end,
            });

            search_pos = name_end;
        } else {
            search_pos = pattern_start + 1;
        }
    }

    let formulas = (0..measure_infos.len())
        .map(|i| {
            let mut shifted = false;
            let mut active = Vec::new();
            let plain = expand_legacy_declaration(i, &measure_infos, &mut active, "", &mut shifted, false)?;
            if shifted {
                expand_legacy_declaration(i, &measure_infos, &mut active, "", &mut shifted, true)
            } else {
                Ok(plain)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    for (measure, expression) in measure_infos.iter_mut().zip(formulas) {
        measure.expression = expression;
    }
    lower_measure_declarations(sql, measure_infos, view_name, false)
}

fn lower_measure_declarations(
    sql: &str,
    measure_infos: Vec<MeasureDeclaration>,
    view_name: Option<String>,
    inherited: bool,
) -> Result<(String, Vec<ViewMeasure>, Option<String>, Option<String>)> {
    let base_table = extract_table_name_from_sql(sql);
    // An aggregate in an ungrouped view would change its row grain. Keep
    // COUNT(DISTINCT), MEDIAN, etc. virtual just like SUM. Windows preserve
    // rows, and explicitly grouped views can still materialize aggregates.
    // Inherited formulas bind against the retained payload, whose private
    // columns are deliberately absent from the executable view.
    let grouped = !inherited && has_top_level_group_by(sql);
    let mut replacements: Vec<(usize, usize, String)> = Vec::new();

    for info in &measure_infos {
        replacements.push((
            info.expr_start,
            info.name_end,
            if is_window_expression(&info.expression) ||
                (grouped && is_non_decomposable(&info.expression) && !info.expression.contains("AGGREGATE(")) {
                format!("{} AS {}", info.expression.trim(), info.alias_sql)
            } else {
                format!("NULL AS {}", info.alias_sql)
            },
        ));
    }

    // Build measures list
    let measures: Vec<ViewMeasure> = measure_infos
        .into_iter()
        .map(|m| ViewMeasure {
            column_name: m.name,
            is_decomposable: !is_non_decomposable(&m.expression) && !is_window_expression(&m.expression),
            expression: m.expression,
        })
        .collect();

    // The compatibility scanner can report overlapping items when a comma
    // is missing. Validate against the original SQL before changing offsets.
    replacements.sort_unstable_by_key(|(start, _, _)| *start);
    let mut previous_end = 0;
    for (start, end, _) in &replacements {
        if *start < previous_end || start >= end || sql.get(*start..*end).is_none() {
            return Err(YardstickError::SqlParse(
                "Invalid AS MEASURE declarations. Check the SELECT list for missing commas."
                    .to_string(),
            ));
        }
        previous_end = *end;
    }

    let mut clean_sql = sql.to_string();
    for (start, end, replacement) in replacements.into_iter().rev() {
        clean_sql.replace_range(start..end, &replacement);
    }

    clean_sql = rewrite_percentile_within_group(&clean_sql);

    Ok((clean_sql, measures, view_name, base_table))
}

// =============================================================================
// Core Functions - AGGREGATE Expansion
// =============================================================================

/// Expand AGGREGATE() function calls in a SELECT statement
/// Uses position-based replacement with the C++ FFI parser
pub fn expand_aggregate(sql: &str) -> AggregateExpandResult {
    let cte_expansion = expand_cte_queries(sql);
    let sql = cte_expansion.sql;
    let mut had_aggregate = cte_expansion.had_aggregate;

    if !has_aggregate_function(&sql) {
        return AggregateExpandResult {
            had_aggregate,
            expanded_sql: sql,
            error: None,
            warnings: Vec::new(),
        };
    }
    had_aggregate = true;

    // Parse the SQL to get table info and GROUP BY columns
    let select_info = match parser_ffi::parse_select(&sql) {
        Ok(info) => info,
        Err(e) => {
            return AggregateExpandResult {
                had_aggregate,
                expanded_sql: sql,
                error: Some(format!("SQL parse error: {e}")),
                warnings: Vec::new(),
            };
        }
    };

    // Get the primary table name
    let table_name = select_info.primary_table.clone().unwrap_or_default();

    // Get measure view if this table has one
    let views = measure_views_snapshot();
    let measure_view = views.get(&table_name);

    // Extract all AGGREGATE() calls (without AT modifiers)
    let mut aggregate_calls = extract_all_aggregate_calls(&sql);

    if aggregate_calls.is_empty() {
        return AggregateExpandResult {
            had_aggregate: false,
            expanded_sql: sql.to_string(),
            error: None,
            warnings: Vec::new(),
        };
    }

    // Sort by position descending for safe replacement
    aggregate_calls.sort_by(|a, b| b.1.cmp(&a.1));

    // Non-decomposable measures require the recompute path
    if let Some(mv) = measure_view {
        let uses_non_decomposable = aggregate_calls.iter().any(|(measure_name, _, _)| {
            mv.measures
                .iter()
                .find(|m| m.column_name.eq_ignore_ascii_case(measure_name))
                .map(|m| is_non_decomposable(&m.expression))
                .unwrap_or(false)
        });
        if uses_non_decomposable {
            return expand_aggregate_with_at(&sql);
        }
    }

    // Build replacements
    let mut result_sql = sql;

    for (measure_name, start, end) in aggregate_calls {
        // Look up measure definition
        let expanded = if let Some(mv) = measure_view {
            if let Some(m) = mv
                .measures
                .iter()
                .find(|m| m.column_name.eq_ignore_ascii_case(&measure_name))
            {
                // Get aggregation function from measure expression
                if let Some(agg_fn) = extract_aggregation_function(&m.expression) {
                    format!("{agg_fn}({measure_name})")
                } else if let Some(agg_fn) = find_aggregation_in_expression(&m.expression) {
                    format!("{agg_fn}({measure_name})")
                } else {
                    format!("SUM({measure_name})")
                }
            } else {
                format!("SUM({measure_name})")
            }
        } else {
            format!("SUM({measure_name})")
        };

        result_sql = format!("{}{}{}", &result_sql[..start], expanded, &result_sql[end..]);
    }

    // Check if we need to add GROUP BY
    if !has_group_by_anywhere(&result_sql) {
        // Extract dimension columns (non-aggregate items)
        let dim_cols = extract_dimension_columns_from_select_info(&select_info);
        if !dim_cols.is_empty() {
            // Find insertion point
            let insert_pos = find_group_by_insert_pos(&result_sql);

            result_sql = format!(
                "{} GROUP BY {}{}",
                result_sql[..insert_pos].trim_end(),
                dim_cols.join(", "),
                if insert_pos < result_sql.len() {
                    format!(" {}", result_sql[insert_pos..].trim_start())
                } else {
                    String::new()
                }
            );
        }
    }

    AggregateExpandResult {
        had_aggregate,
        expanded_sql: result_sql,
        error: None,
        warnings: Vec::new(),
    }
}

/// Extract dimension (non-aggregate) columns from SelectInfo
fn extract_dimension_columns_from_select_info(info: &SelectInfo) -> Vec<String> {
    info.items
        .iter()
        .filter(|item| !item.is_aggregate && !item.is_star && !item.is_measure_ref && !item.contains_window)
        .filter(|item| !item.parameter_scalar && !is_literal_constant(&item.expression_sql))
        .map(|item| {
            // Use alias if present, otherwise expression
            item.alias
                .clone()
                .unwrap_or_else(|| item.expression_sql.clone())
        })
        .collect()
}

fn is_star_select_expression(expr: &str) -> bool {
    let trimmed = expr.trim();
    trimmed == "*" || trimmed.ends_with(".*") || trimmed.starts_with("* ") || trimmed.contains(".* ")
}

/// Whether the SELECT list has a projection star whose columns the parser did
/// not list. Listing them needs the FROM schema, which only bind time has.
fn projection_has_unlisted_star(sql: &str) -> bool {
    if let Ok(info) = parser_ffi::parse_select(sql) {
        return info.items.iter().any(|item| item.is_star && item.reference_column.is_none());
    }
    let query = sql.trim().trim_end_matches(';').trim();
    let Some(select) = find_top_level_keyword(query, "SELECT", 0) else {
        return false;
    };
    let start = select + "SELECT".len();
    let end = find_top_level_keyword(query, "FROM", start).unwrap_or(query.len());
    let mut depth = 0i32;
    let mut item_start = start;
    let mut items = Vec::new();
    for (offset, c) in query[start..end].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' if depth == 0 => {
                items.push(&query[item_start..start + offset]);
                item_start = start + offset + 1;
            }
            _ => {}
        }
    }
    items.push(&query[item_start..end]);
    items.iter().any(|item| is_star_select_expression(split_item_expr_and_alias(item).0))
}

// Native AST rendering may quote an identifier that its AT source leaves
// unquoted. Compare decoded names when removing a dimension from correlation;
// expression dimensions use DuckDB's AST equality, including case-insensitive
// identifiers and case-sensitive string literals.
fn same_dimension_reference(left: &str, right: &str) -> bool {
    match (
        extract_last_qualified_identifier(left),
        extract_last_qualified_identifier(right),
    ) {
        (Some(left), Some(right)) => left.eq_ignore_ascii_case(&right),
        _ => parser_ffi::expressions_equal(left, right)
            .unwrap_or_else(|| left.trim().eq_ignore_ascii_case(right.trim())),
    }
}

fn normalize_dimension_key(ident: &str) -> String {
    let trimmed = ident.trim();
    let unquoted = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(trimmed);
    unquoted.to_lowercase()
}

fn projection_name(item: &parser_ffi::SelectItem) -> String {
    item.alias.as_ref().or(item.reference_column.as_ref())
        .unwrap_or(&item.expression_sql).clone()
}

fn extract_dimension_exprs_from_query(sql: &str) -> HashMap<String, String> {
    parser_ffi::parse_select(sql)
        .map(|info| dimension_expressions(&info.items, None, &[]))
        .unwrap_or_default()
}

fn dimension_expressions(
    items: &[parser_ffi::SelectItem],
    projected_column: Option<&str>,
    measures: &[ViewMeasure],
) -> HashMap<String, String> {
    let mut exprs = HashMap::new();
    for (position, item) in items.iter().enumerate() {
        let name = projection_name(item);
        if let Some(column) = projected_column {
            // Subtotals, aggregates and windows have values specific to the
            // projected row. Use ordinals so a view header can rename them.
            if !measures.iter().any(|m| name.eq_ignore_ascii_case(&m.column_name)) {
                exprs.insert(normalize_dimension_key(&name),
                    format!("struct_extract_at({column}, {})", position + 1));
            }
        } else if !item.is_aggregate && !item.is_star && !item.is_measure_ref {
            // DuckDB names an unaliased computed column by its rendered
            // expression. A reference to that name must recover the formula.
            // A pass-through column can also be the root of a struct path.
            if item.alias.is_some() || item.reference_column.is_none() || !measures.is_empty() {
                exprs.insert(normalize_dimension_key(&name), item.expression_sql.clone());
            }
        }
    }
    exprs
}

// =============================================================================
// FROM clause extraction (for JOIN support)
// =============================================================================

/// Extract all tables from a SELECT's FROM clause using the FFI parser
/// Returns a FromClauseInfo with tables from the parsed SQL
#[allow(dead_code)] // Used in tests (marked as ignore, require C++ library)
fn extract_from_clause_info_ffi(sql: &str) -> FromClauseInfo {
    let mut info = FromClauseInfo::default();

    if let Ok(Ok(select_info)) = std::panic::catch_unwind(|| parser_ffi::parse_select(sql)) {
        info.has_join = select_info.has_join;
        info.has_sample = select_info.has_sample;
        info.join_columns = select_info.join_columns;
        info.join_equalities = select_info.join_equalities;
        for (i, table_ref) in select_info.tables.iter().enumerate() {
            let effective_name = table_ref
                .alias
                .clone()
                .unwrap_or_else(|| table_ref.table_name.clone());
            let has_alias = table_ref.alias.is_some();

            let table_info = TableInfo {
                name: table_ref.table_name.clone(),
                effective_name: effective_name.clone(),
                has_alias,
            };

            if i == 0 && info.primary_table.is_none() {
                info.primary_table = Some(table_info.clone());
            }
            info.tables.insert(effective_name, table_info);
        }
    }

    info
}

fn extract_from_clause_info(sql: &str) -> FromClauseInfo {
    #[cfg(test)]
    let mut info = FromClauseInfo::default();
    #[cfg(not(test))]
    let mut info = extract_from_clause_info_ffi(sql);

    // A legacy AT expression can make the projection unparseable. Keep
    // DuckDB's relation aliases and join structure by parsing the FROM alone.
    #[cfg(not(test))]
    if info.primary_table.is_none() {
        if let Some(body) = query_from_body(sql) {
            info = extract_from_clause_info_ffi(&format!("SELECT 1 FROM {body}"));
        }
    }

    // Starting a text scan after the opening parenthesis of a derived
    // table makes its inner FROM look like another outer relation. Once
    // DuckDB identified this scope's tables, their aliases are authoritative.
    if info.primary_table.is_none() {
        supplement_from_clause_info_from_sql(&mut info, sql);
    }
    info
}

fn supplement_from_clause_info_from_sql(info: &mut FromClauseInfo, sql: &str) {
    let mut search_pos = 0;
    while let Some((keyword_pos, keyword)) = next_from_or_join_keyword(sql, search_pos) {
        let table_start = skip_ws_and_comments(sql, keyword_pos + keyword.len());
        if table_start >= sql.len() || sql.as_bytes()[table_start] == b'(' {
            search_pos = table_start.saturating_add(1);
            continue;
        }

        let Some(table_end) = parse_qualified_name_span(sql, table_start) else {
            search_pos = table_start.saturating_add(1);
            continue;
        };
        let raw_table = sql[table_start..table_end].trim();
        let table_name =
            extract_last_qualified_identifier(raw_table).unwrap_or_else(|| raw_table.to_string());

        let alias_start = skip_ws_and_comments(sql, table_end);
        let (effective_name, has_alias, next_pos) =
            if let Some((alias_end, alias)) = parse_alias_span(sql, alias_start) {
                // Match the parser's decoded alias. Retaining both spellings
                // makes a single quoted source look like a two-relation join.
                (decode_identifier_name(&alias), true, alias_end)
            } else {
                (table_name.clone(), false, table_end)
            };

        let table_info = TableInfo {
            name: table_name,
            effective_name: effective_name.clone(),
            has_alias,
        };
        if keyword.eq_ignore_ascii_case("FROM") && info.primary_table.is_none() {
            info.primary_table = Some(table_info.clone());
        }
        info.tables.entry(effective_name).or_insert(table_info);
        search_pos = next_pos;
    }
}

fn next_from_or_join_keyword(sql: &str, search_pos: usize) -> Option<(usize, &'static str)> {
    let from_pos = find_top_level_keyword(sql, "FROM", search_pos);
    let join_pos = find_top_level_keyword(sql, "JOIN", search_pos);
    match (from_pos, join_pos) {
        (Some(from), Some(join)) if from <= join => Some((from, "FROM")),
        (Some(_), Some(join)) => Some((join, "JOIN")),
        (Some(from), None) => Some((from, "FROM")),
        (None, Some(join)) => Some((join, "JOIN")),
        (None, None) => None,
    }
}

/// Information about a resolved measure
#[derive(Debug, Clone)]
pub struct ResolvedMeasure {
    /// The aggregation function (SUM, COUNT, etc.)
    pub agg_fn: String,
    /// The source view name
    pub source_view: String,
    /// Whether this measure can be re-aggregated
    pub is_decomposable: bool,
    /// Base table for non-decomposable measures (for correlated subquery)
    pub base_table: Option<String>,
    /// Base relation SQL for non-decomposable recomputation
    pub base_relation_sql: Option<String>,
    pub projected_fact_id: Option<String>,
    pub volatile_projection: bool,
    /// Dimension alias -> expression mapping from the source view
    pub dimension_exprs: HashMap<String, String>,
    /// GROUP BY columns from the source view definition
    pub view_group_by_cols: Vec<String>,
    /// The original measure expression (e.g., "COUNT(DISTINCT user_id)")
    pub expression: String,
    /// Why a grouped AGGREGATE() cannot recompute this measure through the
    /// relation it was read from.
    pub unreadable: Option<String>,
}

/// Look up which view contains a measure and return resolved measure info
/// Prioritizes default_table (the query's FROM table), then searches other views for JOINs
fn resolve_measure_source(measure_name: &str, default_table: &str) -> ResolvedMeasure {
    let views = measure_views_snapshot();

    // Helper to build ResolvedMeasure from a found measure
    let build_resolved = |m: &ViewMeasure, v: &MeasureView, source_view: &str| -> ResolvedMeasure {
        let agg_fn = extract_agg_function(&m.expression);

        ResolvedMeasure {
            agg_fn,
            source_view: source_view.to_string(),
            is_decomposable: m.is_decomposable,
            base_table: v.base_table.clone(),
            base_relation_sql: v.base_relation_sql.clone(),
            projected_fact_id: v.projected_fact_id.clone().or_else(|| v.retained_fact_id.clone()),
            volatile_projection: v.volatile_projection,
            dimension_exprs: v.dimension_exprs.clone(),
            view_group_by_cols: v.group_by_cols.clone(),
            expression: m.expression.clone(),
            unreadable: None,
        }
    };

    // First, check if the measure exists in the default table (query's primary table)
    if let Some(v) = views.get(default_table) {
        if let Some(m) = v
            .measures
            .iter()
            .find(|m| m.column_name.eq_ignore_ascii_case(measure_name))
        {
            return build_resolved(m, v, default_table);
        }
    }

    // If not found in default table, search other views (for JOIN support)
    for (view_name, v) in views.iter() {
        if let Some(m) = v
            .measures
            .iter()
            .find(|m| m.column_name.eq_ignore_ascii_case(measure_name))
        {
            return build_resolved(m, v, view_name);
        }
    }

    ordinary_aggregate_source(default_table)
}

// AGGREGATE on an ordinary column retains the compatibility SUM behavior.
fn ordinary_aggregate_source(default_table: &str) -> ResolvedMeasure {
    ResolvedMeasure {
        agg_fn: "SUM".to_string(),
        source_view: default_table.to_string(),
        is_decomposable: true,
        base_table: None,
        base_relation_sql: None,
        projected_fact_id: None,
        volatile_projection: false,
        dimension_exprs: HashMap::new(),
        view_group_by_cols: Vec::new(),
        expression: String::new(),
        unreadable: None,
    }
}

/// A relation's definition is not known while rewriting, so an unreadable
/// measure is reported when the query runs. A relation that does not exist
/// then still fails with DuckDB's own binder error.
fn unreadable_measure_sql(reason: &str) -> String {
    format!("error('{}')", reason.replace('\'', "''"))
}

/// How a measure reference will be lowered, which decides what the relation it
/// is read from must provide.
#[derive(Clone, Copy)]
enum MeasureLowering<'a> {
    /// Text-based lowering without native query scopes; relations are not traced.
    Legacy,
    /// Recomputes from the defining view, so the relation must lead back to
    /// that view without removing rows. Holds the relations in the SELECT's own
    /// FROM clause, in order; tables nested in derived tables are not among them.
    Grouped(&'a [parser_ffi::TableRef]),
    /// Carries row lineage through the relation it reads.
    Window,
}

fn resolve_query_measure(
    reference: &str,
    default_table: &str,
    from_info: &FromClauseInfo,
    lowering: MeasureLowering<'_>,
) -> ResolvedMeasure {
    let resolved = resolve_query_measure_source(reference, default_table, from_info, lowering);
    // A window replaces its source, whereas scalar recomputation scans a
    // second copy. Only the latter can repeat a volatile projection.
    if resolved.volatile_projection && !matches!(lowering, MeasureLowering::Window) {
        FILTER_REWRITE_ERROR.with(|slot| {
            *slot.borrow_mut() = Some("Cannot replay a volatile measure projection".to_string());
        });
    }
    resolved
}

fn resolve_query_measure_source(
    reference: &str,
    default_table: &str,
    from_info: &FromClauseInfo,
    lowering: MeasureLowering<'_>,
) -> ResolvedMeasure {
    let column = strip_measure_qualifier(reference);
    let qualifier = parse_simple_measure_ref(reference).and_then(|(qualifier, _)| qualifier);
    let table = qualifier.as_ref().and_then(|qualifier| {
        from_info.tables.values().find(|table| table.effective_name.eq_ignore_ascii_case(qualifier))
    });
    let relation = table.map(|table| table.name.as_str())
        .or(qualifier.as_deref()).unwrap_or(default_table);
    if matches!(lowering, MeasureLowering::Grouped(_)) && qualifier.is_some() && table.is_none()
        && from_info.tables.values().any(|source| source.name.eq_ignore_ascii_case(relation))
    {
        // A relation alias hides its original name. Leave the reference
        // intact so DuckDB can diagnose it in the calling SELECT.
        return ordinary_aggregate_source(relation);
    }
    // Explicit registered origins also carry inherited PIVOT provenance. Do
    // not reinterpret those columns through the consuming CTE's projection.
    if let Some(view) = get_measure_view(relation) {
        if view.measures.iter().any(|m| m.column_name.eq_ignore_ascii_case(&column)) {
            return resolve_measure_source(&column, &view.view_name);
        }
        // Do not let a dimension renamed to an old measure name pick up
        // the defining view's original formula from the binding namespace.
        if qualifier.is_some() || from_info.tables.len() == 1 {
            return ordinary_aggregate_source(relation);
        }
    }
    // Follow a CTE back to the view that defines the measure it passes through.
    let through_cte = |cte: &str, report_missing: bool| -> Option<ResolvedMeasure> {
        match parser_ffi::resolve_measure_reference(cte, &column) {
            Some(Ok(origin)) => {
                if let (MeasureLowering::Grouped(_), Some(error)) = (lowering, origin.row_loss) {
                    FILTER_REWRITE_ERROR.with(|slot| *slot.borrow_mut() = Some(error));
                }
                let (view, measure) = match parse_simple_measure_ref(&origin.reference) {
                    Some((Some(view), measure)) => (view, measure),
                    _ => return None,
                };
                get_measure_view(&view).map(|view| resolve_measure_source(&measure, &view.view_name))
            }
            Some(Err(error)) => {
                if report_missing {
                    FILTER_REWRITE_ERROR.with(|slot| *slot.borrow_mut() = Some(error));
                }
                None
            }
            None => None,
        }
    };
    if let Some(resolved) = through_cte(relation, true) {
        return resolved;
    }
    let MeasureLowering::Grouped(from_relations) = lowering else {
        return resolve_measure_source(&column, relation);
    };
    // An unqualified measure may belong to another relation in the join. Search
    // only what this SELECT reads, so a same-named measure elsewhere in the
    // session cannot be picked up.
    if qualifier.is_none() {
        for joined in from_relations {
            let resolved = if joined.is_subquery {
                through_cte(&joined.table_name, false)
            } else {
                get_measure_view(&joined.table_name)
                    .filter(|view| view.measures.iter().any(|measure| measure.column_name.eq_ignore_ascii_case(&column)))
                    .map(|view| resolve_measure_source(&column, &view.view_name))
            };
            if let Some(resolved) = resolved {
                return resolved;
            }
        }
    }
    let mut resolved = resolve_measure_source(&column, relation);
    // The name matched a view this query does not read: the measure arrived
    // through a plain view or derived table whose filters and projection are
    // unknown here, so recomputing from the defining view could silently
    // return rows that relation removed.
    if !resolved.source_view.eq_ignore_ascii_case(relation) {
        let through = if relation == "(subquery)" { "a derived table" } else { relation };
        // The name match may come from an unrelated view, so do not name it.
        resolved.unreadable = Some(format!(
            "Measure {column} is read through {through}, which does not define it. \
             Query the view that defines the measure directly or through a CTE"
        ));
    }
    resolved
}

/// Find the alias used for a view in the FROM clause
/// Returns the effective_name (alias) if the view is in the FROM clause
fn find_alias_for_view<'a>(from_info: &'a FromClauseInfo, view_name: &str) -> Option<&'a str> {
    from_info
        .tables
        .values()
        .find(|t| t.name.eq_ignore_ascii_case(view_name))
        .map(|t| t.effective_name.as_str())
}

// Use the same side of a self join for membership, CURRENT and grouping.
// A lookup by view name alone could return either alias in hash-map order.
fn measure_source_alias<'a>(
    from: &'a FromClauseInfo,
    source: &str,
    reference: &str,
    primary_alias: Option<&'a str>,
) -> Option<&'a str> {
    if let Some((Some(alias), _)) = parse_simple_measure_ref(reference) {
        if let Some(table) = from.tables.values().find(|table| {
            table.name.eq_ignore_ascii_case(source) && table.effective_name.eq_ignore_ascii_case(&alias)
        }) {
            return Some(&table.effective_name);
        }
    }
    if primary_alias.is_some() && from.primary_table.as_ref()
        .is_some_and(|table| table.name.eq_ignore_ascii_case(source)) {
        return primary_alias;
    }
    find_alias_for_view(from, source).or(primary_alias)
}

// =============================================================================
// Core Functions - Non-Decomposable Measure Expansion
// =============================================================================

fn base_relation_for_subquery(base_relation_sql: &str) -> String {
    let trimmed = base_relation_sql.trim().trim_end_matches(';').trim();
    if parse_qualified_name_span(trimmed, 0) == Some(trimmed.len()) {
        trimmed.to_string()
    } else {
        format!("({trimmed})")
    }
}

/// Check if a dimension string is an expression (not a simple column reference).
/// Expressions contain function calls, operators, or CASE expressions.
fn is_expression_dim(dim: &str) -> bool {
    let trimmed = dim.trim();
    // The parser decides when it is available: anything other than a column
    // reference is an expression, whatever its spelling (`year::VARCHAR`,
    // `year+1`). The textual checks below cover builds without parser FFI.
    let parsed = std::panic::catch_unwind(|| parser_ffi::parse_expression(trimmed))
        .ok()
        .and_then(|result| result.ok());
    if let Some(info) = parsed {
        return !info.is_identifier;
    }
    let upper = trimmed.to_uppercase();
    trimmed.contains('(')
        || trimmed.contains('[')
        || trimmed.contains("::")
        || trimmed.contains("||")
        || trimmed.contains(" + ")
        || trimmed.contains(" - ")
        || trimmed.contains(" * ")
        || trimmed.contains(" / ")
        || upper.starts_with("CASE ")
        || upper.contains(" CASE ")
}

/// Strip a specific table qualifier from column references in an expression so
/// it can be re-qualified with `_inner` or an outer alias.
/// Only removes `table_name.column` prefixes where the target is a plain column;
/// schema-qualified function calls (`s.bucket(ts)`) and struct field
/// dereferences are preserved even when the qualifier matches `table_name`.
fn strip_table_qualifier(expr: &str, table_name: &str) -> String {
    let mut result = String::new();
    let mut chars = expr.chars().peekable();

    while let Some(c) = chars.next() {
        if c == '\'' {
            // Single-quoted string literal: copy verbatim
            result.push(c);
            while let Some(next) = chars.next() {
                result.push(next);
                if next == '\'' {
                    if chars.peek() == Some(&'\'') {
                        result.push(chars.next().unwrap());
                    } else {
                        break;
                    }
                }
            }
        } else if c == '"' || c.is_alphabetic() || c == '_' {
            // Collect identifier (possibly double-quoted)
            let is_quoted = c == '"';
            let mut ident_raw = String::from(c); // full text including quotes
            let ident_name; // unquoted name for comparison
            if is_quoted {
                while let Some(next) = chars.next() {
                    ident_raw.push(next);
                    if next == '"' {
                        if chars.peek() == Some(&'"') {
                            ident_raw.push(chars.next().unwrap());
                            continue;
                        }
                        break;
                    }
                }
                ident_name = decode_identifier_name(&ident_raw);
            } else {
                while let Some(&next) = chars.peek() {
                    if next.is_alphanumeric() || next == '_' {
                        ident_raw.push(chars.next().unwrap());
                    } else {
                        break;
                    }
                }
                ident_name = ident_raw.clone();
            }
            if chars.peek() == Some(&'.') && ident_name.eq_ignore_ascii_case(table_name) {
                // Peek past the dot to see what follows. If the next token
                // is a function call (identifier immediately followed by '('),
                // this is a schema-qualified function, not a table.column
                // reference, so preserve the qualifier.
                chars.next(); // consume the dot
                // Collect the next identifier (if any) to check for '('
                let mut next_ident = String::new();
                if chars.peek() == Some(&'"') {
                    next_ident.push(chars.next().unwrap());
                    while let Some(next) = chars.next() {
                        next_ident.push(next);
                        if next == '"' { break; }
                    }
                } else {
                    while let Some(&next) = chars.peek() {
                        if next.is_alphanumeric() || next == '_' {
                            next_ident.push(chars.next().unwrap());
                        } else {
                            break;
                        }
                    }
                }
                // Skip whitespace before checking for '(' so that
                // `s.bucket (ts)` is recognized as a function call.
                let mut ws_after = String::new();
                while let Some(&next) = chars.peek() {
                    if next == ' ' || next == '\t' || next == '\n' || next == '\r' {
                        ws_after.push(chars.next().unwrap());
                    } else {
                        break;
                    }
                }
                let is_function_call = chars.peek() == Some(&'(');
                if is_function_call {
                    // Schema-qualified function: restore qualifier.dot.name(ws)
                    result.push_str(&ident_raw);
                    result.push('.');
                    result.push_str(&next_ident);
                    result.push_str(&ws_after);
                } else {
                    // Table-qualified column: drop qualifier, keep column
                    result.push_str(&next_ident);
                    result.push_str(&ws_after);
                }
            } else {
                result.push_str(&ident_raw);
            }
        } else {
            result.push(c);
        }
    }

    result
}

// A dotted path can name a field of a projected struct. In that case
// treating the last identifier as a column loses the defining expression.
fn projected_struct_path(
    dim: &str,
    dimension_exprs: &HashMap<String, String>,
    outer_alias: Option<&str>,
) -> bool {
    let Some(parts) = qualified_identifier_parts(dim) else { return false };
    let root = outer_alias.and_then(|alias| parts.iter().take(parts.len() - 1)
        .position(|part| normalize_identifier_name(part) == normalize_identifier_name(alias)))
        .map_or(0, |index| index + 1);
    root + 1 < parts.len() && dimension_exprs.contains_key(&normalize_identifier_name(parts[root]))
}

fn correlation_exprs_for_dim(
    dim: &str,
    dimension_exprs: &HashMap<String, String>,
    outer_alias: Option<&str>,
) -> (String, String) {
    let dim_trim = dim.trim();
    // Resolve nested column references on both sides in the same scope.
    // Qualifying the outer struct root keeps a same-named fact column from
    // capturing it inside the recomputation subquery.
    let field = projected_struct_path(dim_trim, dimension_exprs, outer_alias);
    if field || is_expression_dim(dim_trim) {
        let mut outer = dim_trim.to_string();
        let inner = parser_ffi::rewrite_visible_filter(
            dim_trim, outer_alias, dimension_exprs, &[], Some(&mut outer),
        ).and_then(|result| result.ok()).unwrap_or_else(|| {
            let unqualified = strip_table_qualifier(dim_trim, outer_alias.unwrap_or(""));
            if let Some(alias) = outer_alias {
                outer = qualify_where_for_outer(&unqualified, alias);
            }
            qualify_where_for_inner_with_dimensions(&unqualified, dimension_exprs)
        });
        // The caller's grouping key crosses the subquery boundary as one
        // value. For constants ANY_VALUE would aggregate inside WHERE.
        if !field && outer_alias.is_some()
            && !parser_ffi::parse_expression(dim_trim).is_ok_and(|info| info.is_scalar) {
            outer = format!("ANY_VALUE({outer})");
        }
        return (inner, outer);
    }
    let dim_name = dimension_sql_name(dim_trim);
    let dim_is_qualified = dim_name != dim_trim;
    let dim_key = normalize_identifier_name(dim_name);
    if let Some(expr) = dimension_exprs.get(&dim_key) {
        // The defining SELECT may have its own qualifier, including one
        // reused by a different relation in the consuming join.
        let inner_expr = if expr.contains('.') && find_top_level_keyword(expr, "SELECT", 0).is_none() {
            // Scalar subqueries own their qualifiers and cannot be rebound
            // by the visible-filter visitor. Keep their original scope.
            parser_ffi::rewrite_visible_filter(dim_name, None, dimension_exprs, &[], None)
                .and_then(|result| result.ok()).unwrap_or_else(|| qualify_where_for_inner(expr))
        } else {
            qualify_where_for_inner(expr)
        };
        let outer_expr = if dim_is_qualified {
            dim_trim.to_string()
        } else {
            outer_alias
                .map(|alias| qualify_where_for_outer(dim_name, alias))
                .unwrap_or_else(|| dim_name.to_string())
        };
        return (inner_expr, outer_expr);
    }

    let inner_expr = format!("_inner.{dim_name}");
    let outer_expr = if dim_is_qualified {
        dim_trim.to_string()
    } else {
        outer_alias
            .map(|alias| qualify_where_for_outer(dim_name, alias))
            .unwrap_or_else(|| dim_name.to_string())
    };
    (inner_expr, outer_expr)
}

fn rebind_inner_expression(expression: String, alias: &str) -> String {
    if alias == "_inner" {
        expression
    } else {
        qualify_where_for_outer(&strip_table_qualifier(&expression, "_inner"), alias)
    }
}

fn grouping_correlation(
    dim: &str,
    dimension_exprs: &HashMap<String, String>,
    outer_alias: Option<&str>,
    inner_alias: &str,
    from: Option<&FromClauseInfo>,
) -> (String, String) {
    let equivalent = from.and_then(|input| input.equivalent_dimension(dim, outer_alias?));
    let (inner_expr, mut outer_expr) =
        correlation_exprs_for_dim(equivalent.map_or(dim, String::as_str), dimension_exprs, outer_alias);
    if equivalent.is_some() {
        // The caller groups by the original key. Only its counterpart on
        // the fact scan may use the source's equivalent expression.
        outer_expr = if is_expression_dim(dim) { format!("ANY_VALUE({dim})") } else { dim.to_string() };
    }
    let inner_expr = rebind_inner_expression(inner_expr, inner_alias);
    let mut condition = format!("{inner_expr} IS NOT DISTINCT FROM {outer_expr}");
    if MARK_GROUPING_CORRELATIONS.with(Cell::get) {
        condition = format!("__yardstick_grouping_correlation({condition})");
    }
    (condition, outer_expr)
}

struct NonDecompJoinPlan {
    join_sql: String,
    replacement: String,
}

// An ordered call must select a representative of each repeated fact and
// aggregate those representatives under exactly the same ordering. Project
// each key once, preserving the caller's direction and NULL placement.
#[derive(Default)]
struct OccurrenceOrder {
    fields: Vec<String>,
    keys: Vec<String>,
}

impl OccurrenceOrder {
    fn bind(&mut self, id: &str, call: &mut String, dimensions: &HashMap<String, String>,
            qualifiers: &[String]) -> std::result::Result<(), String> {
        let Some(open) = find_top_level_open_paren(call, 0) else { return Ok(()) };
        let end = find_matching_paren_sql(call, open).ok_or("Invalid measure call")?;
        let Some(at) = find_top_level_keyword(&call[open + 1..end], "ORDER BY", 0) else { return Ok(()) };
        // Use the native decorator to bind only the caller's ordering,
        // without declaration-specific tie breakers from individual leaves.
        let bound = parser_ffi::decorate_measure("first(1)", call, dimensions, qualifiers)?;
        let left = find_top_level_open_paren(&bound, 0).ok_or("Missing ordered aggregate")?;
        let right = find_matching_paren_sql(&bound, left).ok_or("Invalid ordered aggregate")?;
        let args = &bound[left + 1..right];
        let mut start = find_top_level_keyword(args, "ORDER BY", 0).ok_or("Missing aggregate order")?
            + "ORDER BY".len();
        while start < args.len() {
            let comma = find_top_level_keyword(args, ",", start).unwrap_or(args.len());
            let key = args[start..comma].trim();
            let suffix = find_first_top_level_keyword(key, 0, &["ASC", "DESC", "NULLS"]).unwrap_or(key.len());
            let name = format!("{id}_key_{}", self.keys.len());
            self.fields.push(format!("{} AS {name}", key[..suffix].trim()));
            self.keys.push(format!("{name} {}", &key[suffix..]));
            start = comma + 1;
        }
        let order = self.keys.iter().map(|key| format!("_inner.{key}")).collect::<Vec<_>>().join(", ");
        call.replace_range(open + 1 + at..end, &format!("ORDER BY {order}"));
        Ok(())
    }
}

/// An AT inside a formula applies after the caller's context. Evaluate
/// aggregate leaves separately before applying the surrounding scalar SQL.
fn evaluate_measure_formula(
    expression: &str,
    base_relation_sql: &str,
    outer_alias: Option<&str>,
    visible: VisibleContext<'_>,
    group_by_cols: &[String],
    inherited: &[ContextModifier],
    resolved: &ResolvedMeasure,
    export_state: bool,
    occurrence_order: &OccurrenceOrder,
) -> String {
    // A caller's SET belongs to the whole derived measure. Factor its
    // single-row projections out of the separately shifted formula leaves.
    let shared = SharedAssignments {
        modifier_count: inherited.len(),
        rows: RefCell::default(),
    };
    let visible = VisibleContext {
        shared_assignments: (!inherited.is_empty() && expression.contains("AGGREGATE("))
            .then_some(&shared),
        ..visible
    };
    let select = |formula: &str, context: &[ContextModifier]| {
        let dimension_exprs = &resolved.dimension_exprs;
        if context.is_empty() {
            expand_non_decomposable_default_context(
                formula, base_relation_sql, outer_alias, group_by_cols, dimension_exprs, visible.from,
            )
        } else {
            expand_non_decomposable_to_sql(
                formula, base_relation_sql, outer_alias, visible,
                group_by_cols, context, dimension_exprs,
            )
        }
    };
    let evaluate = |formula: &str, context: &[ContextModifier]| {
        // ROLLUP can expose a fact in both a detail row and a subtotal.
        // Restrict the contributing groups before selecting each fact once.
        if let Some(id) = &resolved.projected_fact_id {
            let rows = if occurrence_order.keys.is_empty() {
                select(&format!("DISTINCT ON ({id}) *"), context)
            } else {
                let candidates = select("*", context);
                let fields = occurrence_order.fields.join(", ");
                let keys = occurrence_order.keys.join(", ");
                format!("(SELECT DISTINCT ON ({id}) * FROM (SELECT *, {fields} FROM {candidates} _inner) ORDER BY {keys})")
            };
            format!("(SELECT {formula} FROM {rows} _inner)")
        } else {
            select(formula, context)
        }
    };
    if expression.contains("AGGREGATE(") {
        let mut sql = format!("SELECT {expression}");
        let calls = parse_context_calls(&sql, true);
        if !calls.is_empty() {
            // Keep scalar arithmetic in the serialized formula and give
            // each independently shifted state its own slot.
            // A formula's nested SELECT can shadow the consumer alias. Bind
            // its captured leaves outside that SELECT and expose only the
            // computed values under a name absent from the formula.
            let nested = !export_state && parser_ffi::find_query_scopes(&sql).is_some_and(|scopes| {
                scopes.iter().any(|scope| scope.start > 0 && calls.iter().any(|(_, _, start, end)| {
                    scope.start <= *start && *end <= scope.end
                }))
            });
            let mut captures = "__yardstick_leaves".to_string();
            if nested {
                let lower = sql.to_ascii_lowercase();
                while lower.contains(&captures) { captures.push('_'); }
            }
            let mut states = Vec::new();
            for (index, (formula, modifiers, start, end)) in calls.into_iter().enumerate().rev() {
                let mut context = inherited.to_vec();
                context.extend(modifiers);
                let leaf = decorated_recomputation_alias(evaluate(&formula, &context), base_relation_sql);
                if export_state || nested {
                    let field = format!("s{index}");
                    states.push(format!("{leaf} AS {field}"));
                    let reference = if nested { format!("{captures}.{field}") } else { field };
                    sql.replace_range(start..end, &reference);
                } else {
                    sql.replace_range(start..end, &leaf);
                }
            }
            let scalar = &sql["SELECT ".len()..];
            let bindings = shared.rows.borrow().values().cloned().collect::<Vec<_>>();
            let from = if bindings.is_empty() { String::new() }
                else { format!(" FROM {}", bindings.join(" CROSS JOIN ")) };
            if export_state || nested {
                states.reverse();
                let projection = states.join(", ");
                if nested {
                    return format!("(SELECT {scalar} FROM (SELECT {projection}{from}) AS {captures})");
                }
                if states.len() == 1 && scalar.trim_matches(['(', ')', ' ']) == "s0" {
                    return format!("(SELECT {projection}{from})");
                }
                let fields = (0..states.len()).map(|i| format!("s{i} := s{i}"))
                    .collect::<Vec<_>>().join(", ");
                let formula = scalar.replace('\'', "''");
                return format!("(SELECT yardstick_state('{formula}', struct_pack({fields})) FROM (SELECT {projection}{from}) exported)");
            }
            if !from.is_empty() { return format!("(SELECT {scalar}{from})"); }
            return format!("({scalar})");
        }
    }
    evaluate(expression, inherited)
}

fn expand_non_decomposable_default_context(
    expression: &str,
    base_relation_sql: &str,
    outer_alias: Option<&str>,
    group_by_cols: &[String],
    dimension_exprs: &HashMap<String, String>,
    from: Option<&FromClauseInfo>,
) -> String {
    let base_relation = base_relation_for_subquery(base_relation_sql);

    if group_by_cols.is_empty() {
        return format!("(SELECT {expression} FROM {base_relation})");
    }

    let where_clauses: Vec<_> = group_by_cols
        .iter()
        .map(|col| grouping_correlation(col, dimension_exprs, outer_alias, "_inner", from).0)
        .collect();

    format!(
        "(SELECT {} FROM {} _inner WHERE {})",
        expression,
        base_relation,
        where_clauses.join(" AND ")
    )
}

fn scalar_subquery_to_rows_sql(scalar_sql: &str, value_alias: &str) -> Option<String> {
    let trimmed = scalar_sql.trim();
    let inner = trimmed.strip_prefix('(')?.strip_suffix(')')?.trim();
    if !inner.to_uppercase().starts_with("SELECT") {
        return None;
    }

    let select_start = "SELECT".len();
    let from_pos = find_top_level_keyword(inner, "FROM", select_start)?;
    let select_expr = inner[select_start..from_pos].trim();
    let from_clause = inner[from_pos..].trim();
    Some(format!("SELECT {select_expr} AS {value_alias} {from_clause}"))
}

fn wrap_window_rows_as_single_value(row_sql: &str, measure_name: &str) -> String {
    let escaped_measure = measure_name.replace('\'', "''");
    format!(
        "(SELECT CASE \
            WHEN EXISTS (\
                SELECT 1 \
                FROM ({row_sql}) __window_vals \
                CROSS JOIN (SELECT __window_value AS __first FROM ({row_sql}) LIMIT 1) __window_first \
                WHERE __window_vals.__window_value IS DISTINCT FROM __window_first.__first\
            ) \
            THEN error('Window measure {escaped_measure} returned multiple values for the evaluation context') \
            ELSE (SELECT __window_value FROM ({row_sql}) LIMIT 1) \
         END)"
    )
}

fn build_non_decomposable_join_plan(
    expression: &str,
    base_relation_sql: &str,
    outer_alias: Option<&str>,
    outer_where: Option<&str>,
    group_by_cols: &[String],
    modifiers: &[ContextModifier],
    dimension_exprs: &HashMap<String, String>,
    join_alias: &str,
) -> Option<NonDecompJoinPlan> {
    let base_relation = base_relation_for_subquery(base_relation_sql);
    let mut removed_dims: Vec<String> = Vec::new();
    let mut effective_where: Option<String> = None;
    let mut set_overrides: HashMap<String, String> = HashMap::new();
    let mut has_all_global = false;

    let has_set = modifiers
        .iter()
        .any(|m| matches!(m, ContextModifier::Set(_, _)));

    if modifiers.is_empty() {
        if let Some(w) = outer_where {
            effective_where = Some(native_visible_filter(w, outer_alias, dimension_exprs)
                .unwrap_or_else(|| qualify_where_for_inner_with_dimensions(w, dimension_exprs)));
        }
    } else {
        let all_are_all = modifiers
            .iter()
            .all(|m| matches!(m, ContextModifier::All(_) | ContextModifier::AllGlobal));
        if all_are_all {
            if modifiers
                .iter()
                .any(|m| matches!(m, ContextModifier::AllGlobal))
            {
                return None;
            }
            for modifier in modifiers {
                if let ContextModifier::All(dim) = modifier {
                    removed_dims.push(dim.clone());
                }
            }
        } else {
            for modifier in modifiers.iter().rev() {
                match modifier {
                    ContextModifier::AllGlobal => {
                        has_all_global = true;
                        effective_where = None;
                        set_overrides.clear();
                        removed_dims.clear();
                    }
                    ContextModifier::All(dim) => {
                        removed_dims.push(dim.clone());
                    }
                    ContextModifier::Visible => {
                        if !has_set && !has_all_global {
                            if let Some(w) = outer_where {
                                effective_where = Some(qualify_visible_filter(w, outer_alias, dimension_exprs));
                            }
                        }
                    }
                    ContextModifier::Where(cond) => {
                        if !has_all_global {
                            effective_where = Some(resolve_current_in_at_where(
                                cond, group_by_cols, outer_where, outer_alias,
                                |sql| qualify_where_for_inner_with_dimensions(
                                    &strip_at_where_qualifiers(sql), dimension_exprs),
                            ));
                        }
                    }
                    // A list cannot be represented by one equality join key.
                    ContextModifier::SetIn(_, _) => return None,
                    ContextModifier::Set(dim, expr) => {
                        let dim_name = dimension_sql_name(dim);
                        let dim_key = normalize_dimension_key(dim_name);
                        if !has_all_global && !removed_dims.iter().any(|removed| same_dimension_reference(dim, removed)) {
                            let resolved_expr =
                                resolve_current_in_expr(expr, group_by_cols, outer_where, outer_alias);
                            let outer_expr = if let Some(alias) = outer_alias {
                                if dim.contains('(') {
                                    qualify_where_for_outer(&resolved_expr, alias)
                                } else {
                                    qualify_outer_reference(&resolved_expr, alias, dim_name)
                                }
                            } else {
                                resolved_expr
                            };
                            set_overrides.insert(dim_key, outer_expr);
                        }
                    }
                }
            }
        }
    }

    if has_all_global && set_overrides.is_empty() {
        return None;
    }

    let remaining_cols: Vec<&String> = group_by_cols
        .iter()
        .filter(|col| {
            !removed_dims.iter().any(|dim| same_dimension_reference(col, dim))
        })
        .collect();

    if remaining_cols.is_empty() {
        return None;
    }

    let mut select_parts = Vec::new();
    let mut group_parts = Vec::new();
    let mut join_conditions = Vec::new();

    for (idx, col) in remaining_cols.iter().enumerate() {
        let alias = format!("dim_{idx}");
        let (inner_expr, default_outer_expr) =
            correlation_exprs_for_dim(col, dimension_exprs, outer_alias);
        let dim_name = dimension_sql_name(col);
        let dim_key = normalize_dimension_key(dim_name);
        let outer_expr = set_overrides
            .get(&dim_key)
            .cloned()
            .unwrap_or(default_outer_expr);

        select_parts.push(format!("{inner_expr} AS {alias}"));
        group_parts.push(alias.clone());
        join_conditions.push(format!("{join_alias}.{alias} IS NOT DISTINCT FROM {outer_expr}"));
    }

    let mut agg_query = format!(
        "SELECT {}, {} AS value FROM {} _inner",
        select_parts.join(", "),
        expression,
        base_relation
    );
    if let Some(w) = effective_where {
        agg_query.push_str(" WHERE ");
        agg_query.push_str(&w);
    }
    if !group_parts.is_empty() {
        agg_query.push_str(" GROUP BY ");
        agg_query.push_str(&group_parts.join(", "));
    }

    Some(NonDecompJoinPlan {
        join_sql: format!(" LEFT JOIN ({agg_query}) {join_alias} ON {}", join_conditions.join(" AND ")),
        replacement: format!("{join_alias}.value"),
    })
}

// Rows are collected across derived formula leaves by assignment ordinal.
// They must be emitted in that order because later SETs can read earlier ones.
struct SharedAssignments {
    modifier_count: usize,
    rows: RefCell<std::collections::BTreeMap<usize, String>>,
}

/// CURRENT needs the caller's predicate, even when membership is tested
/// by replaying a join. The EXISTS expression is only for the final scan.
#[derive(Clone, Copy, Default)]
struct VisibleContext<'a> {
    where_clause: Option<&'a str>,
    joined_filter: Option<&'a JoinedFilter>,
    from: Option<&'a FromClauseInfo>,
    shared_assignments: Option<&'a SharedAssignments>,
    caller_keys: Option<&'a [String]>,
}

enum CurrentValue {
    Scalar(String),
    Choices { values: Vec<String>, null_safe: bool },
}

/// Grouping and SET terms retain the dimension's possible values. Other
/// predicates keep track of the dimensions excluded by later modifiers.
struct ContextPredicate {
    dimension: Option<String>,
    current_value: Option<CurrentValue>,
    rebind_visible: bool,
    sql: String,
    excluded_dimensions: Vec<String>,
}

fn context_dimension(dimension: &str, outer_alias: Option<&str>) -> String {
    match outer_alias {
        Some(alias) if dimension.contains('.') => strip_table_qualifier(dimension, alias),
        _ => dimension.to_string(),
    }
}

fn local_context_dimension(dimension: &str, outer_alias: Option<&str>, from: Option<&FromClauseInfo>) -> String {
    // A join key can be spelled with either relation's qualifier. Keep its
    // expression in the caller's scope for correlation, but compare and
    // replace dimensions in the measure's own scope.
    let local = from.and_then(|from| from.equivalent_dimension(dimension, outer_alias?))
        .map_or(dimension, String::as_str);
    context_dimension(local, outer_alias)
}

// context_dimension already removed the source alias. Any remaining path
// belongs to the value itself, so detail.q and extra.q are independent keys.
fn same_context_dimension(left: &str, right: &str) -> bool {
    if let (Some(a), Some(b)) = (qualified_identifier_parts(left), qualified_identifier_parts(right)) {
        return a.len() == b.len() && a.iter().zip(b).all(|(x, y)| {
            decode_identifier_name(x).eq_ignore_ascii_case(&decode_identifier_name(y))
        });
    }
    parser_ffi::expressions_equal(left, right)
        .unwrap_or_else(|| left.trim().eq_ignore_ascii_case(right.trim()))
}

fn current_context_value(
    dimension: &str,
    predicates: &[ContextPredicate],
    initial_where: Option<&str>,
    invalidated_dimensions: &[String],
    outer_alias: Option<&str>,
    inner: &str,
    type_reference: &str,
) -> String {
    let mut domains = Vec::new();
    let mut filters = Vec::new();
    let mut binding = None;
    let mut include_outer = !invalidated_dimensions.iter()
        .any(|excluded| same_context_dimension(excluded, dimension));
    for predicate in predicates {
        if let Some(existing) = &predicate.dimension {
            if same_context_dimension(existing, dimension) {
                binding = predicate.current_value.as_ref();
            }
        } else if !predicate.excluded_dimensions.iter()
            .any(|excluded| same_context_dimension(excluded, dimension)) {
            // Explicit WHERE was already rebound to the fact scan. VISIBLE
            // retains the caller's names, including projected dimensions.
            let target = if predicate.rebind_visible { dimension } else { inner };
            include_outer &= !predicate.rebind_visible;
            if let Some(choices) = parser_ffi::current_choices(&predicate.sql, target, outer_alias, type_reference, &mut filters) {
                domains.push(choices);
            }
        }
    }
    if include_outer && binding.is_none() {
        if let Some(choices) = initial_where.and_then(|sql|
            parser_ffi::current_choices(sql, dimension, outer_alias, type_reference, &mut filters)) {
            domains.push(choices);
        }
    }
    // A later VISIBLE constraint can reduce a multi-valued SET IN to a
    // singleton. Do not discard its choices before intersecting contexts.
    let mut filter_operands = None;
    match binding {
        Some(CurrentValue::Scalar(value)) if domains.is_empty() && filters.is_empty() => return format!("({value})"),
        Some(CurrentValue::Scalar(value)) => domains.push(format!("[struct_pack(v := {value})]")),
        Some(CurrentValue::Choices { values, null_safe }) => {
            let operands = values.join(", ");
            let choices = parser_ffi::current_domain(&operands, type_reference, *null_safe)
                .unwrap_or_else(|| format!("[{}]", values.iter().map(|value|
                    format!("struct_pack(v := {value})")).collect::<Vec<_>>().join(", ")));
            if !domains.is_empty() {
                // DuckDB 1.5 cannot capture a lateral SET row in a lambda
                // that also depends on the outer aggregate. Pass its fields
                // as lambda inputs, preserving their individual SQL types.
                filter_operands = Some(operands);
                filters.push(if *null_safe {
                    "__ys_current_item.v IS NOT DISTINCT FROM __ys_inputs[2][1]".to_string()
                } else {
                    let fields = (1..=values.len()).map(|i| format!("__ys_inputs[2][{i}]"))
                        .collect::<Vec<_>>().join(", ");
                    format!("__ys_current_item.v IN ({fields})")
                });
            }
            domains.push(choices);
        }
        None => {}
    }
    let Some(mut domain) = domains.into_iter()
        .reduce(|left, right| intersect_choices(&left, &right)) else {
        return format!("cast_to_type(NULL, {type_reference})");
    };
    if let Some(operands) = filter_operands {
        domain = format!("list_transform([row({domain}, row({operands}))], lambda __ys_inputs:
            list_filter(__ys_inputs[1], lambda __ys_current_item: {}))[1]", filters.join(" AND "));
    } else if !filters.is_empty() {
        domain = format!("list_filter({domain}, lambda __ys_current_item: {})", filters.join(" AND "));
    }
    singleton_choice(&domain)
}

// DuckDB's hashing list functions ignore collations on struct fields.
// Compare the typed fields themselves, binding each input just once. A
// NULL list means no finite proof, whereas an empty list is a contradiction.
pub(crate) fn intersect_choices(left: &str, right: &str) -> String {
    format!("list_transform([row({left}, {right})], lambda domains:
        CASE WHEN domains[1] IS NULL THEN domains[2] WHEN domains[2] IS NULL THEN domains[1]
        ELSE list_filter(domains[1], lambda a: a IS NOT NULL AND
            len(list_filter(domains[2], lambda b: b IS NOT NULL AND a.v IS NOT DISTINCT FROM b.v)) > 0)
        END)[1]")
}

pub(crate) fn singleton_choice(choices: &str) -> String {
    format!("list_transform([list_filter({choices}, lambda x: x IS NOT NULL)], lambda xs:
        CASE WHEN len(list_filter(xs, lambda x: x.v IS DISTINCT FROM xs[1].v)) = 0 THEN xs[1].v END)[1]")
}

// Keep CURRENT opaque while rewriting a later predicate. Its type witness
// and the inputs of earlier choices are not active dimensions of that predicate.
// Named parameters survive AST qualification as scalars. No generated
// parameter reaches DuckDB's binder.
struct CurrentCapture {
    marker: String,
    value: String,
    inner_type: String,
    outer_type: String,
}

fn restore_current(mut sql: String, captures: &[CurrentCapture], outer_scope: bool) -> String {
    for capture in captures.iter().rev() {
        if sql.contains(&capture.marker) {
            // SET values are evaluated outside the candidate scan. A type-only
            // reference to a candidate would turn the assignment into a lateral
            // subquery and repeat volatile expressions for every fact.
            let witness = if outer_scope { &capture.outer_type } else { &capture.inner_type };
            let value = capture.value.replace(&format!("{}type", capture.marker), witness);
            sql = sql.replace(&capture.marker, &value);
        }
    }
    sql
}

// A SET expression is evaluated once, even when the filter is replaced
// after several CURRENT references have observed its value.
fn bind_set_values(
    value: String,
    membership: bool,
    captures: &[CurrentCapture],
    assignments: &mut Vec<(String, String)>,
) -> Vec<String> {
    let parsed = parser_ffi::parse_expression(&value);
    if !membership && (is_literal_constant(&value) || parsed.as_ref().map_or(true, |info| info.is_identifier)) {
        return vec![value];
    }
    let (row, count) = if membership {
        let count = parsed.map(|info| info.argument_count).unwrap_or_else(|_| {
            // Standalone Rust callers have no DuckDB parser.
            let list = value.strip_prefix("row(").and_then(|s| s.strip_suffix(')')).unwrap_or(&value);
            let mut offset = 0;
            let mut count = 1;
            while let Some(pos) = find_top_level_keyword(list, ",", offset) {
                count += 1;
                offset = pos + 1;
            }
            count
        });
        (value, count)
    } else {
        (format!("row({value})"), 1)
    };
    let alias = format!("__yardstick_choices_{}", assignments.len());
    let values = (1..=count).map(|i| format!("{alias}.__ys_values[{i}]")).collect();
    assignments.push((alias, restore_current(row, captures, true)));
    values
}

fn resolve_context_current(
    expression: &str,
    predicates: &[ContextPredicate],
    initial_where: Option<&str>,
    invalidated_dimensions: &[String],
    from: Option<&FromClauseInfo>,
    outer_alias: Option<&str>,
    inner_alias: &str,
    dimension_exprs: &HashMap<String, String>,
    prefix: &str,
    captures: &mut Vec<CurrentCapture>,
    qualify: impl FnOnce(&str) -> String,
) -> String {
    let Ok(references) = current_references(expression) else {
        return qualify(expression);
    };
    let protected = replace_current_references(expression, &references, |dimension| {
        let marker = format!("{prefix}{}_", captures.len());
        let dimension = local_context_dimension(dimension, outer_alias, from);
        let (inner, outer) = correlation_exprs_for_dim(&dimension, dimension_exprs, outer_alias);
        let inner_type = rebind_inner_expression(inner, inner_alias);
        let outer_type = if is_expression_dim(&dimension) { outer } else { format!("ANY_VALUE({outer})") };
        let value = current_context_value(&dimension, predicates, initial_where, invalidated_dimensions,
                                          outer_alias, &inner_type, &format!("{marker}type"));
        captures.push(CurrentCapture { marker: marker.clone(), value, inner_type, outer_type });
        marker
    });
    qualify(&protected)
}

fn remove_context_dimension(predicates: &mut Vec<ContextPredicate>, dimension: &str) {
    predicates.retain(|predicate| !predicate.dimension.as_deref()
        .is_some_and(|existing| same_context_dimension(existing, dimension)));
    for predicate in predicates.iter_mut().filter(|predicate| predicate.dimension.is_none()) {
        if !predicate.excluded_dimensions.iter().any(|existing| same_context_dimension(existing, dimension)) {
            predicate.excluded_dimensions.push(dimension.to_string());
        }
    }
}

/// Recompute a measure such as COUNT(DISTINCT user_id) from base rows under
/// ordered context transformations. For dimensions year/region, the initial
/// context correlates both _inner dimensions with their outer grouping values.
fn expand_non_decomposable_to_sql(
    expression: &str,
    base_relation_sql: &str,
    outer_alias: Option<&str>,
    visible: VisibleContext<'_>,
    group_by_cols: &[String],
    modifiers: &[ContextModifier],
    dimension_exprs: &HashMap<String, String>,
) -> String {
    let base_relation = base_relation_for_subquery(base_relation_sql);
    let inner_alias = visible.joined_filter.map_or("_inner", |join| join.inner_alias.as_str());
    let mut predicates = group_by_cols.iter().map(|dimension| {
        let (sql, current) = grouping_correlation(dimension, dimension_exprs, outer_alias, inner_alias, visible.from);
        let current = if MARK_GROUPING_CORRELATIONS.with(Cell::get) && is_expression_dim(dimension) {
            format!("__yardstick_grouping_value({current})")
        } else { current };
        ContextPredicate {
            dimension: Some(local_context_dimension(dimension, outer_alias, visible.from)),
            current_value: Some(CurrentValue::Scalar(current)),
            rebind_visible: false,
            sql,
            excluded_dimensions: Vec::new(),
        }
    }).collect::<Vec<_>>();
    // Assignments belong to the original group, even when SET removes
    // every grouping predicate from the candidate scan. Keep all the
    // original keys as correlations on each single-row assignment.
    let mut group_keys = predicates.iter().filter_map(|predicate| match &predicate.current_value {
        Some(CurrentValue::Scalar(key)) => Some(key.clone()),
        _ => None,
    }).collect::<Vec<_>>();
    // An unrelated join key can distinguish caller groups without being
    // a fact dimension. It affects evaluation count, never membership.
    if let Some(keys) = visible.caller_keys {
        for key in keys.iter().filter(|key| !group_by_cols.contains(key)) {
            group_keys.push(if is_expression_dim(key) { format!("ANY_VALUE({key})") } else { key.clone() });
        }
    }
    let assignment_group = if group_keys.is_empty() { String::new() }
        else { format!(", row({}) AS __ys_assignment_group", group_keys.join(", ")) };
    let mut initial_where = visible.where_clause;
    let mut assignments = Vec::new();
    let mut shared_count = 0;
    let mut captures = Vec::new();
    let mut invalidated_dimensions = Vec::new();
    // Vectors are in context-application order: written order within an AT
    // clause, with chained clauses ordered from the outside inward (paper §3.5).
    let default_modifiers = [ContextModifier::Visible];
    let modifiers = if modifiers.is_empty() { &default_modifiers[..] } else { modifiers };
    // Captures can survive into subsequent modifiers, including predicates
    // with literals that look like our generated parameter names.
    let mut prefix = "$__yardstick_context_current_".to_string();
    while visible.where_clause.is_some_and(|sql| sql.contains(&prefix))
        || modifiers.iter().any(|modifier| match modifier {
            ContextModifier::Where(sql) => sql.contains(&prefix),
            ContextModifier::Set(dim, sql) | ContextModifier::SetIn(dim, sql) =>
                dim.contains(&prefix) || sql.contains(&prefix),
            _ => false,
        }) {
        prefix.push('_');
    }
    for (modifier_index, modifier) in modifiers.iter().enumerate() {
        match modifier {
            ContextModifier::AllGlobal => {
                predicates.clear();
                initial_where = None;
            }
            ContextModifier::All(dimension) => {
                let dimension = local_context_dimension(dimension, outer_alias, visible.from);
                remove_context_dimension(&mut predicates, &dimension);
                invalidated_dimensions.push(dimension);
            }
            ContextModifier::Visible => {
                if visible.where_clause.is_some() || visible.joined_filter.is_some() {
                    predicates.push(ContextPredicate {
                        dimension: None,
                        current_value: None,
                        rebind_visible: true,
                        sql: visible.where_clause.unwrap_or("TRUE").to_string(),
                        excluded_dimensions: Vec::new(),
                    });
                }
            }
            ContextModifier::Where(condition) => {
                let condition = resolve_context_current(condition, &predicates, initial_where,
                    &invalidated_dimensions, visible.from, outer_alias, inner_alias, dimension_exprs, &prefix, &mut captures,
                    |sql| rebind_inner_expression(
                        qualify_visible_filter(sql, outer_alias, dimension_exprs), inner_alias));
                predicates.clear();
                initial_where = None;
                predicates.push(ContextPredicate {
                    dimension: None,
                    current_value: None,
                    rebind_visible: false,
                    sql: condition,
                    excluded_dimensions: Vec::new(),
                });
            }
            ContextModifier::Set(dimension, expression) | ContextModifier::SetIn(dimension, expression) => {
                let outer_ref = outer_alias.unwrap_or("_outer");
                let dimension = &local_context_dimension(dimension, outer_alias, visible.from);
                let dimension_name = if projected_struct_path(dimension, dimension_exprs, None) {
                    dimension.as_str()
                } else {
                    dimension_sql_name(dimension)
                };
                let inner_dimension = rebind_inner_expression(
                    correlation_exprs_for_dim(dimension, dimension_exprs, outer_alias).0, inner_alias);
                let membership = matches!(modifier, ContextModifier::SetIn(_, _));
                let input = if membership {
                    let list = expression.strip_prefix('(').and_then(|s| s.strip_suffix(')'))
                        .unwrap_or(expression);
                    // ROW retains the separate operand types. A list literal
                    // would coerce them before DuckDB could bind the IN.
                    format!("row({list})")
                } else {
                    expression.clone()
                };
                let value = resolve_context_current(&input, &predicates, initial_where,
                    &invalidated_dimensions, visible.from, Some(outer_ref), inner_alias, dimension_exprs, &prefix, &mut captures, |sql| {
                        let mut qualified = if is_expression_dim(dimension) { qualify_where_for_outer(sql, outer_ref) }
                            else { qualify_outer_reference(sql, outer_ref, dimension_name) };
                        for group in group_by_cols {
                            let key = context_dimension(group, outer_alias);
                            if !is_expression_dim(&key) && !same_context_dimension(&key, dimension) {
                                let path = if projected_struct_path(&key, dimension_exprs, None) {
                                    key.as_str()
                                } else {
                                    dimension_sql_name(&key)
                                };
                                qualified = qualify_outer_reference(&qualified, outer_ref, path);
                            }
                        }
                        qualified
                    });
                let values = bind_set_values(value, membership, &captures, &mut assignments);
                if visible.shared_assignments.is_some_and(|shared| modifier_index < shared.modifier_count) {
                    shared_count = assignments.len();
                }
                let sql = if membership {
                    format!("{inner_dimension} IN ({})", values.join(", "))
                } else {
                    format!("{inner_dimension} IS NOT DISTINCT FROM {}", values[0])
                };
                let current_value = CurrentValue::Choices { values, null_safe: !membership };
                remove_context_dimension(&mut predicates, dimension);
                invalidated_dimensions.push(dimension.clone());
                predicates.push(ContextPredicate {
                    dimension: Some(dimension.clone()),
                    current_value: Some(current_value),
                    rebind_visible: false,
                    sql,
                    excluded_dimensions: Vec::new(),
                });
            }
        }
    }
    let conditions = predicates.into_iter().map(|predicate| {
        if predicate.dimension.is_some() {
            predicate.sql
        } else {
            // Preserve the original predicate until all transformations have
            // run. A later SET/ALL can remove its dimension terms without
            // discarding independent WHERE or JOIN restrictions.
            // Explicit AT WHERE was qualified before CURRENT's outer values
            // were restored. Rebinding its source alias again would capture
            // CURRENT references as inner-row columns.
            let local_alias = if predicate.rebind_visible { outer_alias } else { None };
            let sql = if predicate.rebind_visible {
                visible.joined_filter.map_or(predicate.sql.as_str(), |join| join.predicate.as_str())
            } else {
                &predicate.sql
            };
            let condition = native_visible_filter_excluding(
                sql, local_alias, dimension_exprs, &predicate.excluded_dimensions,
            ).unwrap_or_else(|| {
                if predicate.rebind_visible {
                    qualify_visible_filter(sql, outer_alias, dimension_exprs)
                } else {
                    sql.to_string()
                }
            });
            format!("({condition})")
        }
    }).collect::<Vec<_>>();
    if conditions.is_empty() {
        format!("(SELECT {expression} FROM {base_relation})")
    } else {
        let filter = restore_current(conditions.join(" AND "), &captures, false);
        let mut inputs = String::new();
        for (index, (alias, values)) in assignments.into_iter().enumerate().rev() {
            let reference = format!("{alias}.");
            let shared = visible.shared_assignments.filter(|_| index < shared_count);
            if filter.contains(&reference) || inputs.contains(&reference)
                || shared.is_some_and(|bindings| bindings.rows.borrow().values().any(|sql| sql.contains(&reference))) {
                // A later choice may depend on an earlier one. Resolve that
                // lateral chain before multiplying it by the candidate rows.
                let row = format!("(SELECT {values} AS __ys_values{assignment_group}) {alias}");
                if let Some(bindings) = shared {
                    bindings.rows.borrow_mut().insert(index, row);
                } else {
                    inputs = format!("{row} CROSS JOIN {inputs}");
                }
            }
        }
        let expression = if inner_alias == "_inner" { expression.to_string() }
            else { strip_table_qualifier(expression, "_inner") };
        format!("(SELECT {expression} FROM {inputs}{base_relation} {inner_alias} WHERE {filter})")
    }
}

// =============================================================================
// Core Functions - AT Expansion
// =============================================================================

/// Expand AT modifier to SQL subquery
/// When outer_alias is provided, it's used for correlated references in SET/ALL modifiers
/// When outer_where is provided, it's used for VISIBLE expansion
/// When group_by_cols is provided, it's used for ALL(dim) to correlate on other dimensions
pub fn expand_at_to_sql(
    measure_col: &str,
    agg_fn: &str,
    modifier: &ContextModifier,
    table_name: &str,
    outer_alias: Option<&str>,
    outer_where: Option<&str>,
    group_by_cols: &[String],
) -> String {
    let measure_expr = format!("{agg_fn}({measure_col})");

    match modifier {
        ContextModifier::AllGlobal => {
            // Grand total - no WHERE clause, aggregate over entire table
            format!("(SELECT {measure_expr} FROM {table_name})")
        }
        ContextModifier::All(dim) => {
            // Remove dimension from context - correlate on other GROUP BY dimensions
            let outer_ref = outer_alias.unwrap_or(table_name);
            // Filter group_by_cols to exclude the removed dimension (case-insensitive)
            let correlating_dims: Vec<_> = group_by_cols
                .iter()
                .filter(|col| !same_dimension_reference(col, dim))
                .collect();

            if correlating_dims.is_empty() {
                // No other dimensions - same as AllGlobal
                format!("(SELECT {measure_expr} FROM {table_name})")
            } else {
                // Correlate on remaining dimensions
                let where_clauses: Vec<_> = correlating_dims
                    .iter()
                    .map(|col| {
                        let col_is_expr = col.contains('(');
                        if col_is_expr {
                            // For expression dimensions, qualify column refs inside
                            let inner_expr = qualify_where_for_inner(col);
                            format!("{inner_expr} IS NOT DISTINCT FROM {col}")
                        } else {
                            // Extract just the column name for _inner reference
                            let col_name = dimension_sql_name(col);
                            format!("_inner.{col_name} IS NOT DISTINCT FROM {outer_ref}.{col_name}")
                        }
                    })
                    .collect();
                format!(
                    "(SELECT {} FROM {} _inner WHERE {})",
                    measure_expr,
                    table_name,
                    where_clauses.join(" AND ")
                )
            }
        }
        ContextModifier::SetIn(_, _) => expand_non_decomposable_to_sql(
            &measure_expr, table_name, Some(outer_alias.unwrap_or(table_name)),
            VisibleContext { where_clause: outer_where, ..Default::default() },
            group_by_cols, std::slice::from_ref(modifier), &HashMap::new(),
        ),
        ContextModifier::Set(dim, expr) => {
            // Use outer_alias for the correlated reference, falling back to table_name
            let outer_ref = outer_alias.unwrap_or(table_name);
            let dim_name = dimension_sql_name(dim);
            let resolved_expr =
                resolve_current_in_expr(expr, group_by_cols, outer_where, Some(outer_ref));
            let qualified_expr = if dim.contains('(') {
                qualify_where_for_outer(&resolved_expr, outer_ref)
            } else {
                qualify_outer_reference(&resolved_expr, outer_ref, dim_name)
            };
            // For ad hoc dimensions (expressions like MONTH(date)), qualify column refs with _inner
            // For simple columns, just prefix with _inner.
            let inner_dim = if dim.contains('(') {
                // Expression: qualify column refs inside it
                qualify_where_for_inner(dim)
            } else {
                format!("_inner.{dim_name}")
            };

            // SET condition for the specified dimension
            let set_condition = format!("{inner_dim} IS NOT DISTINCT FROM {qualified_expr}");

            // Build correlation conditions for OTHER GROUP BY columns (not the SET dim)
            // Per paper: SET only removes terms for the specified dimension, correlates on others
            let correlation_conditions: Vec<String> = group_by_cols
                .iter()
                .filter(|col| !same_dimension_reference(col, dim))
                .map(|col| {
                    let col_is_expr = col.contains('(');
                    if col_is_expr {
                        let inner_expr = qualify_where_for_inner(col);
                        format!("{inner_expr} IS NOT DISTINCT FROM {col}")
                    } else {
                        let col_name = dimension_sql_name(col);
                        format!("_inner.{col_name} IS NOT DISTINCT FROM {outer_ref}.{col_name}")
                    }
                })
                .collect();

            // Combine: SET condition + correlation on other dims
            // NOTE: Do NOT include outer_where - SET bypasses outer WHERE per paper
            let mut all_conditions = vec![set_condition];
            all_conditions.extend(correlation_conditions);

            format!(
                "(SELECT {} FROM {} _inner WHERE {})",
                measure_expr,
                table_name,
                all_conditions.join(" AND ")
            )
        }
        ContextModifier::Where(condition) => {
            let stripped = resolve_current_in_at_where(
                condition, group_by_cols, outer_where, outer_alias,
                strip_at_where_qualifiers,
            );
            format!(
                "(SELECT {measure_expr} FROM {table_name} WHERE {stripped})"
            )
        }
        ContextModifier::Visible => {
            // VISIBLE means include outer query's WHERE clause AND respect GROUP BY context
            let outer_ref = outer_alias.unwrap_or(table_name);
            if group_by_cols.is_empty() {
                // No GROUP BY - just apply WHERE
                match outer_where {
                    Some(w) => format!("(SELECT {measure_expr} FROM {table_name} WHERE {w})"),
                    None => measure_expr,
                }
            } else {
                // Correlate on GROUP BY columns and apply WHERE
                let where_clauses: Vec<_> = group_by_cols
                    .iter()
                    .map(|col| {
                        // Extract just the column name for _inner reference
                        let col_name = dimension_sql_name(col);
                        format!("_inner.{col_name} IS NOT DISTINCT FROM {outer_ref}.{col_name}")
                    })
                    .collect();
                let full_where = match outer_where {
                    Some(w) => format!("{} AND {}", where_clauses.join(" AND "), w),
                    None => where_clauses.join(" AND "),
                };
                format!(
                    "(SELECT {measure_expr} FROM {table_name} _inner WHERE {full_where})"
                )
            }
        }
    }
}

/// Expand modifiers in normalized context-application order.
pub fn expand_modifiers_to_sql(
    measure_col: &str,
    agg_fn: &str,
    modifiers: &[ContextModifier],
    table_name: &str,
    outer_alias: Option<&str>,
    outer_where: Option<&str>,
    group_by_cols: &[String],
) -> String {
    if modifiers.len() <= 1 {
        return expand_at_to_sql(
            measure_col, agg_fn, modifiers.first().unwrap_or(&ContextModifier::Visible),
            table_name, outer_alias, outer_where, group_by_cols,
        );
    }
    expand_non_decomposable_to_sql(
        &format!("{agg_fn}({measure_col})"), table_name,
        Some(outer_alias.unwrap_or(table_name)),
        VisibleContext { where_clause: outer_where, ..Default::default() }, group_by_cols,
        modifiers, &HashMap::new(),
    )
}

/// Expand AT modifiers for derived measures (pre-expanded expression like "SUM(revenue) - SUM(cost)")
fn expand_modifiers_to_sql_derived(
    derived_expr: &str,
    modifiers: &[ContextModifier],
    table_name: &str,
    outer_alias: Option<&str>,
    outer_where: Option<&str>,
    group_by_cols: &[String],
) -> String {
    // For derived measures, we use the pre-expanded expression directly
    // The logic is similar to expand_modifiers_to_sql but uses derived_expr instead of AGG(measure)

    if modifiers.is_empty() {
        // No modifiers = just use the expression
        return format!("(SELECT {derived_expr} FROM {table_name})");
    }

    // Check for AllGlobal (grand total)
    if modifiers
        .iter()
        .any(|m| matches!(m, ContextModifier::AllGlobal))
    {
        return format!("(SELECT {derived_expr} FROM {table_name})");
    }

    // Check if all modifiers are ALL (dimension)
    let all_are_all = modifiers
        .iter()
        .all(|m| matches!(m, ContextModifier::All(_)));
    if all_are_all {
        // Accumulate dimensions to remove
        let removed_dims: Vec<&str> = modifiers
            .iter()
            .filter_map(|m| match m {
                ContextModifier::All(dim) => Some(dim.as_str()),
                _ => None,
            })
            .collect();

        // Filter group_by_cols to get remaining dimensions
        let remaining_cols: Vec<&String> = group_by_cols
            .iter()
            .filter(|col| {
                !removed_dims.iter().any(|dim| same_dimension_reference(col, dim))
            })
            .collect();

        if remaining_cols.is_empty() {
            // All dimensions removed = grand total
            return format!("(SELECT {derived_expr} FROM {table_name})");
        }

        // Generate correlation on remaining dimensions
        let outer_ref = outer_alias.unwrap_or(table_name);
        let where_clauses: Vec<_> = remaining_cols
            .iter()
            .map(|col| {
                let col_is_expr = col.contains('(');
                if col_is_expr {
                    // For expression dimensions, qualify column refs inside
                    let inner_expr = qualify_where_for_inner(col);
                    format!("{inner_expr} IS NOT DISTINCT FROM {col}")
                } else {
                    let col_name = dimension_sql_name(col);
                    format!("_inner.{col_name} IS NOT DISTINCT FROM {outer_ref}.{col_name}")
                }
            })
            .collect();
        return format!(
            "(SELECT {} FROM {} _inner WHERE {})",
            derived_expr,
            table_name,
            where_clauses.join(" AND ")
        );
    }

    // For other modifiers (SET, WHERE, VISIBLE), build conditions
    // Check if SET is present - per paper, SET bypasses outer WHERE
    let has_set = modifiers
        .iter()
        .any(|m| matches!(m, ContextModifier::Set(_, _)));

    let mut effective_where: Option<String> = None;
    let mut has_all_global = false;
    let mut removed_dims: Vec<String> = Vec::new();

    for modifier in modifiers.iter().rev() {
        match modifier {
            ContextModifier::AllGlobal => {
                has_all_global = true;
                effective_where = None;
            }
            ContextModifier::All(dim) => {
                removed_dims.push(dim.clone());
            }
            ContextModifier::Visible => {
                // Per paper: SET bypasses outer WHERE, so VISIBLE has no effect when SET is present
                if !has_set && !has_all_global {
                    if let Some(w) = outer_where {
                        effective_where = Some(qualify_visible_filter(w, outer_alias, &HashMap::new()));
                    }
                }
            }
            ContextModifier::Where(cond) => {
                if !has_all_global {
                    effective_where = Some(resolve_current_in_at_where(
                        cond, group_by_cols, outer_where, outer_alias,
                        |sql| qualify_where_for_inner(&strip_at_where_qualifiers(sql)),
                    ));
                }
            }
            ContextModifier::Set(_, _) | ContextModifier::SetIn(_, _) => {
                // SET doesn't apply directly to derived measures in the same way
                // The derived expression already includes the aggregations
            }
        }
    }

    if has_all_global {
        return format!("(SELECT {derived_expr} FROM {table_name})");
    }

    // Filter remaining dimensions
    let remaining_cols: Vec<&String> = group_by_cols
        .iter()
        .filter(|col| {
            !removed_dims.iter().any(|dim| same_dimension_reference(col, dim))
        })
        .collect();

    // Build conditions
    let outer_ref = outer_alias.unwrap_or(table_name);
    let mut all_conditions: Vec<String> = remaining_cols
        .iter()
        .map(|col| {
            let col_is_expr = col.contains('(');
            if col_is_expr {
                // For expression dimensions, qualify column refs inside
                let inner_expr = qualify_where_for_inner(col);
                format!("{inner_expr} IS NOT DISTINCT FROM {col}")
            } else {
                let col_name = dimension_sql_name(col);
                format!("_inner.{col_name} IS NOT DISTINCT FROM {outer_ref}.{col_name}")
            }
        })
        .collect();

    if let Some(w) = effective_where {
        all_conditions.push(w);
    }

    if all_conditions.is_empty() {
        format!("(SELECT {derived_expr} FROM {table_name})")
    } else {
        format!(
            "(SELECT {} FROM {} _inner WHERE {})",
            derived_expr,
            table_name,
            all_conditions.join(" AND ")
        )
    }
}

// Treat the assignment as a scalar subquery so the native capture visitor
// resolves free inputs against the actual FROM, including lambda shadowing.
fn set_subquery_dimensions(expression: &str, context_sql: &str) -> Option<Vec<String>> {
    let start = find_top_level_keyword(context_sql, "FROM", 0)?;
    let end = find_from_clause_end(context_sql)?;
    let probe = format!("SELECT (SELECT {expression}) {}", &context_sql[start..end]);
    let info = parser_ffi::parse_select(&probe).ok()?;
    if !info.native_parsed || info.items.len() != 1 {
        return None;
    }
    let item = info.items.into_iter().next()?;
    item.contains_subquery.then_some(item.subquery_dimensions)
}

fn validate_set_expression_requirements(
    at_patterns: &[(String, Vec<ContextModifier>, usize, usize)],
    group_by_cols: &[String],
    default_qualifier: Option<&str>,
    context_sql: &str,
) -> Option<String> {
    for (_, modifiers, _, _) in at_patterns {
        for modifier in modifiers {
            if let ContextModifier::Set(dim, expr) | ContextModifier::SetIn(dim, expr) = modifier {
                if is_expression_dim(dim) {
                    continue;
                }
                let dim_name = dimension_sql_name(dim);
                // Remove CURRENT before extracting captures. A nested SELECT
                // otherwise erases the distinction between CURRENT y and a
                // free y when it reports the caller's column dependencies.
                let references = current_references(expr).unwrap_or_default();
                let ordinary = replace_current_references(expr, &references, |_| "NULL".to_string());
                let mentions_dimension = set_subquery_dimensions(&ordinary, context_sql)
                    .map(|dependencies| {
                        // A scalar subquery owns its input columns. Only its
                        // outer dependencies require the consumer's grouping.
                        dependencies.iter().any(|dependency| {
                            expr_mentions_identifier_outside_current(dependency, dim_name)
                        })
                    })
                    .unwrap_or_else(|| expr_mentions_identifier_outside_current(expr, dim_name));
                if mentions_dimension
                    && !dimension_in_group_by(dim, group_by_cols, default_qualifier)
                {
                    return Some(format!(
                        "AT (SET {dim} = {expr}) references {dim_name}, but the query does not group by {dim_name}. Add {dim_name} to SELECT/GROUP BY or use a constant SET value."
                    ));
                }
            }
        }
    }

    None
}

fn is_warning_identifier_keyword(ident: &str) -> bool {
    [
        "AND",
        "OR",
        "NOT",
        "IN",
        "IS",
        "NULL",
        "TRUE",
        "FALSE",
        "LIKE",
        "BETWEEN",
        "EXISTS",
        "DISTINCT",
        "FROM",
        "CASE",
        "WHEN",
        "THEN",
        "ELSE",
        "END",
        "CAST",
        "AS",
        "CURRENT_DATE",
        "CURRENT_TIME",
        "CURRENT_TIMESTAMP",
    ]
    .iter()
    .any(|kw| kw.eq_ignore_ascii_case(ident))
}

fn is_warning_date_part_keyword(ident: &str) -> bool {
    [
        "MICROSECOND",
        "MICROSECONDS",
        "MILLISECOND",
        "MILLISECONDS",
        "SECOND",
        "SECONDS",
        "MINUTE",
        "MINUTES",
        "HOUR",
        "HOURS",
        "DAY",
        "DAYS",
        "DOW",
        "DOY",
        "WEEK",
        "WEEKS",
        "MONTH",
        "MONTHS",
        "QUARTER",
        "YEAR",
        "YEARS",
        "EPOCH",
    ]
    .iter()
    .any(|kw| kw.eq_ignore_ascii_case(ident))
}

fn is_warning_typed_literal_keyword(ident: &str) -> bool {
    ["DATE", "TIME", "TIMESTAMP", "TIMESTAMPTZ", "INTERVAL"]
        .iter()
        .any(|kw| kw.eq_ignore_ascii_case(ident))
}

fn is_warning_typed_literal_start(ident: &str, bytes: &[u8], after_ws: usize) -> bool {
    is_warning_typed_literal_keyword(ident)
        && after_ws < bytes.len()
        && bytes[after_ws] == b'\''
}

fn is_warning_interval_unit_keyword(ident: &str) -> bool {
    is_warning_date_part_keyword(ident)
}

fn skip_quoted_sql(bytes: &[u8], mut i: usize, quote: u8) -> usize {
    i += 1;
    while i < bytes.len() {
        if bytes[i] == quote {
            if i + 1 < bytes.len() && bytes[i + 1] == quote {
                i += 2;
                continue;
            }
            return i + 1;
        }
        i += 1;
    }
    i
}

fn read_unquoted_identifier(where_clause: &str, mut i: usize) -> (String, usize) {
    let bytes = where_clause.as_bytes();
    let start = i;
    i += 1;
    while i < bytes.len()
        && ((bytes[i] as char).is_alphanumeric() || bytes[i] == b'_')
    {
        i += 1;
    }
    (where_clause[start..i].to_string(), i)
}

fn read_quoted_identifier(where_clause: &str, start: usize) -> (String, usize) {
    let end = skip_quoted_sql(where_clause.as_bytes(), start, b'"');
    (decode_identifier_name(&where_clause[start..end]), end)
}

fn read_warning_dotted_identifier(
    where_clause: &str,
    first_token: String,
    mut i: usize,
) -> Option<(String, String, usize)> {
    let bytes = where_clause.as_bytes();
    let mut parts = vec![first_token];
    loop {
        let dot_pos = skip_sql_whitespace(bytes, i);
        if dot_pos >= bytes.len() || bytes[dot_pos] != b'.' {
            break;
        }
        let next_start = skip_sql_whitespace(bytes, dot_pos + 1);
        if next_start >= bytes.len() {
            break;
        }
        let (part, next_end) = if bytes[next_start] == b'"' {
            read_quoted_identifier(where_clause, next_start)
        } else if (bytes[next_start] as char).is_alphabetic() || bytes[next_start] == b'_' {
            read_unquoted_identifier(where_clause, next_start)
        } else {
            break;
        };
        parts.push(part);
        i = next_end;
    }

    if parts.len() < 2 {
        return None;
    }
    let name = parts.pop().unwrap();
    Some((parts.join("."), name, i))
}

fn skip_sql_whitespace(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn skip_warning_typed_literal(where_clause: &str, ident: &str, after_ws: usize) -> usize {
    let bytes = where_clause.as_bytes();
    let mut i = skip_quoted_sql(bytes, after_ws, b'\'');
    if !ident.eq_ignore_ascii_case("INTERVAL") {
        return i;
    }

    let unit_start = skip_sql_whitespace(bytes, i);
    if unit_start < bytes.len()
        && (((bytes[unit_start] as char).is_alphabetic()) || bytes[unit_start] == b'_')
    {
        let (unit, unit_end) = read_unquoted_identifier(where_clause, unit_start);
        if is_warning_interval_unit_keyword(&unit) {
            i = unit_end;
        }
    }
    i
}

fn skip_extract_date_part_prefix(where_clause: &str, open_paren: usize) -> usize {
    let bytes = where_clause.as_bytes();
    let mut i = skip_sql_whitespace_and_warning_comments(bytes, open_paren + 1);
    if i < bytes.len() && (((bytes[i] as char).is_alphabetic()) || bytes[i] == b'_') {
        let (date_part, date_part_end) = read_unquoted_identifier(where_clause, i);
        if is_warning_date_part_keyword(&date_part) {
            i = date_part_end;
        }
    }
    i = skip_sql_whitespace_and_warning_comments(bytes, i);
    if warning_keyword_at(where_clause, i, "FROM") {
        i += "FROM".len();
    }
    i
}

fn skip_warning_cast_target(where_clause: &str, mut i: usize) -> usize {
    let bytes = where_clause.as_bytes();
    i = skip_sql_whitespace_and_warning_comments(bytes, i);
    parse_qualified_name_span(where_clause, i)
        .map_or(i, |end| skip_warning_cast_type_suffix(where_clause, end))
}

fn skip_warning_cast_type_suffix(where_clause: &str, mut i: usize) -> usize {
    let bytes = where_clause.as_bytes();
    i = skip_sql_whitespace_and_warning_comments(bytes, i);
    if i < bytes.len() && bytes[i] == b'(' {
        i = skip_balanced_warning_parens(where_clause, i + 1);
    }
    skip_sql_whitespace_and_warning_comments(bytes, i)
}

fn skip_warning_identifier_comment(bytes: &[u8], i: usize) -> Option<usize> {
    if i + 1 >= bytes.len() {
        return None;
    }

    if bytes[i] == b'-' && bytes[i + 1] == b'-' {
        let mut next = i + 2;
        while next < bytes.len() && bytes[next] != b'\n' && bytes[next] != b'\r' {
            next += 1;
        }
        return Some(next);
    }

    if bytes[i] == b'/' && bytes[i + 1] == b'*' {
        let mut next = i + 2;
        while next + 1 < bytes.len() {
            if bytes[next] == b'*' && bytes[next + 1] == b'/' {
                return Some(next + 2);
            }
            next += 1;
        }
        return Some(bytes.len());
    }

    None
}

fn skip_sql_whitespace_and_warning_comments(bytes: &[u8], mut i: usize) -> usize {
    loop {
        i = skip_sql_whitespace(bytes, i);
        if let Some(next) = skip_warning_identifier_comment(bytes, i) {
            i = next;
            continue;
        }
        return i;
    }
}

fn warning_keyword_at(sql: &str, idx: usize, keyword: &str) -> bool {
    let bytes = sql.as_bytes();
    let keyword_bytes = keyword.as_bytes();
    if idx + keyword_bytes.len() > bytes.len() {
        return false;
    }
    if idx > 0 && (bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_') {
        return false;
    }
    if idx + keyword_bytes.len() < bytes.len()
        && (bytes[idx + keyword_bytes.len()].is_ascii_alphanumeric()
            || bytes[idx + keyword_bytes.len()] == b'_')
    {
        return false;
    }
    bytes[idx..idx + keyword_bytes.len()]
        .iter()
        .zip(keyword_bytes)
        .all(|(left, right)| left.eq_ignore_ascii_case(right))
}

fn skip_balanced_warning_parens(sql: &str, mut i: usize) -> usize {
    let bytes = sql.as_bytes();
    let mut depth = 0usize;
    while i < bytes.len() {
        if let Some(next) = skip_warning_identifier_comment(bytes, i) {
            i = next;
            continue;
        }
        match bytes[i] {
            b'\'' => {
                i = skip_quoted_sql(bytes, i, b'\'');
            }
            b'"' => {
                i = skip_quoted_sql(bytes, i, b'"');
            }
            b'(' => {
                depth += 1;
                i += 1;
            }
            b')' => {
                if depth == 0 {
                    return i + 1;
                }
                depth -= 1;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    i
}

fn skip_parenthesized_warning_subquery(where_clause: &str, i: usize) -> Option<usize> {
    let bytes = where_clause.as_bytes();
    if i >= bytes.len() || bytes[i] != b'(' {
        return None;
    }
    let query_start = skip_sql_whitespace_and_warning_comments(bytes, i + 1);
    if warning_keyword_at(where_clause, query_start, "SELECT")
        || warning_keyword_at(where_clause, query_start, "WITH")
    {
        return Some(skip_balanced_warning_parens(where_clause, i + 1));
    }
    None
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
struct WarningFilterIdentifier {
    qualifier: Option<String>,
    name: String,
}

impl WarningFilterIdentifier {
    fn new(qualifier: Option<&str>, name: &str) -> Self {
        Self {
            qualifier: qualifier.map(normalize_identifier_name),
            name: normalize_identifier_name(name),
        }
    }
}

fn extract_where_filter_identifiers(where_clause: &str) -> Vec<WarningFilterIdentifier> {
    let mut identifiers = Vec::new();
    let bytes = where_clause.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if let Some(delimiter) = dollar_quote_delimiter_at(where_clause, i) {
            if let Some(end_offset) = where_clause[i + delimiter.len()..].find(delimiter) {
                i += delimiter.len() + end_offset + delimiter.len();
                continue;
            }
        }
        if let Some(next) = skip_warning_identifier_comment(bytes, i) {
            i = next;
            continue;
        }
        if let Some(next) = skip_parenthesized_warning_subquery(where_clause, i) {
            i = next;
            continue;
        }

        match bytes[i] {
            b'\'' => {
                i = skip_quoted_sql(bytes, i, b'\'');
            }
            b':' if i + 1 < bytes.len() && bytes[i + 1] == b':' => {
                i = skip_warning_cast_target(where_clause, i + 2);
            }
            b'"' => {
                let (token, after_token) = read_quoted_identifier(where_clause, i);
                if let Some((qualifier, qualified_token, next_end)) =
                    read_warning_dotted_identifier(where_clause, token.clone(), after_token)
                {
                    let next_after_ws = skip_sql_whitespace(bytes, next_end);
                    if !is_warning_identifier_keyword(&qualified_token)
                        && !(next_after_ws < bytes.len() && bytes[next_after_ws] == b'(')
                    {
                        identifiers.push(WarningFilterIdentifier::new(
                            Some(&qualifier),
                            &qualified_token,
                        ));
                    }
                    i = next_end;
                    continue;
                }
                identifiers.push(WarningFilterIdentifier::new(None, &token));
                i = after_token;
            }
            c if (c as char).is_alphabetic() || c == b'_' => {
                let (token, after_token) = read_unquoted_identifier(where_clause, i);
                let after_ws = skip_sql_whitespace(bytes, after_token);

                if let Some((qualifier, qualified_token, next_end)) =
                    read_warning_dotted_identifier(where_clause, token.clone(), after_token)
                {
                    let next_after_ws = skip_sql_whitespace(bytes, next_end);
                    if !is_warning_identifier_keyword(&qualified_token)
                        && !is_warning_typed_literal_start(&qualified_token, bytes, next_after_ws)
                        && !(next_after_ws < bytes.len() && bytes[next_after_ws] == b'(')
                    {
                        identifiers.push(WarningFilterIdentifier::new(
                            Some(&qualifier),
                            &qualified_token,
                        ));
                    }
                    i = next_end;
                    continue;
                }

                if is_warning_typed_literal_start(&token, bytes, after_ws) {
                    i = skip_warning_typed_literal(where_clause, &token, after_ws);
                    continue;
                }
                if token.eq_ignore_ascii_case("EXTRACT")
                    && after_ws < bytes.len()
                    && bytes[after_ws] == b'('
                {
                    i = skip_extract_date_part_prefix(where_clause, after_ws);
                    continue;
                }
                if token.eq_ignore_ascii_case("AS") {
                    i = skip_warning_cast_target(where_clause, after_ws);
                    continue;
                }
                if !is_warning_identifier_keyword(&token)
                    && !(after_ws < bytes.len() && bytes[after_ws] == b'(')
                {
                    identifiers.push(WarningFilterIdentifier::new(None, &token));
                }
                i = after_token;
            }
            _ => {
                i += 1;
            }
        }
    }

    identifiers.sort_by(|left, right| {
        left.qualifier
            .cmp(&right.qualifier)
            .then(left.name.cmp(&right.name))
    });
    identifiers.dedup();
    identifiers
}

fn warning_filter_matches_source(
    identifier: &WarningFilterIdentifier,
    source_dims: &HashSet<String>,
    source_qualifiers: &HashSet<String>,
) -> bool {
    if !source_dims.is_empty() && !source_dims.contains(&identifier.name) {
        return false;
    }
    match identifier.qualifier.as_deref() {
        Some(qualifier) => {
            source_qualifiers.is_empty()
                || source_qualifiers.iter().any(|source| {
                    qualifier == source
                        || qualifier
                            .strip_suffix(source)
                            .is_some_and(|prefix| prefix.ends_with('.'))
                        || source
                            .strip_suffix(qualifier)
                            .is_some_and(|prefix| prefix.ends_with('.'))
                })
        }
        None => true,
    }
}

fn dimension_key_in_group_by(ident: &str, group_by_cols: &[String]) -> bool {
    group_by_cols.iter().any(|col| {
        if let Some((_, dim_name)) = parse_simple_measure_ref(col) {
            return dim_name == ident;
        }
        let simple_name = dimension_sql_name(col);
        normalize_dimension_key(simple_name) == ident
    })
}

fn effective_at_where_filter_identifiers(
    modifiers: &[ContextModifier],
    source_dims: &HashSet<String>,
    source_qualifiers: &HashSet<String>,
) -> Vec<String> {
    if modifiers
        .iter()
        .any(|modifier| matches!(modifier, ContextModifier::AllGlobal))
    {
        return Vec::new();
    }

    modifiers
        .iter()
        .find_map(|modifier| {
            if let ContextModifier::Where(condition) = modifier {
                Some(
                    extract_where_filter_identifiers(condition)
                        .into_iter()
                        .filter(|identifier| {
                            warning_filter_matches_source(
                                identifier,
                                source_dims,
                                source_qualifiers,
                            )
                        })
                        .map(|identifier| identifier.name)
                        .collect(),
                )
            } else {
                None
            }
        })
        .unwrap_or_default()
}

fn normalized_warning_expression(sql: &str) -> String {
    sql.chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

fn normalized_warning_expression_search_text(sql: &str) -> String {
    let bytes = sql.as_bytes();
    let mut result = String::new();
    let mut i = 0;
    while i < bytes.len() {
        if let Some(delimiter) = dollar_quote_delimiter_at(sql, i) {
            if let Some(end_offset) = sql[i + delimiter.len()..].find(delimiter) {
                i += delimiter.len() + end_offset + delimiter.len();
                continue;
            }
        }
        if let Some(next) = skip_warning_identifier_comment(bytes, i) {
            i = next;
            continue;
        }
        if bytes[i] == b'\'' {
            i = skip_quoted_sql(bytes, i, b'\'');
            continue;
        }
        let c = bytes[i] as char;
        if !c.is_whitespace() {
            result.extend(c.to_lowercase());
        }
        i += 1;
    }
    result
}

fn warning_expression_in_clause(expr: &str, clause: &str) -> bool {
    let needle = normalized_warning_expression(expr);
    if needle.is_empty() {
        return false;
    }

    let haystack = normalized_warning_expression_search_text(clause);
    let mut search_from = 0;
    while let Some(relative_idx) = haystack[search_from..].find(&needle) {
        let idx = search_from + relative_idx;
        let before = haystack[..idx].chars().next_back();
        let after = haystack[idx + needle.len()..].chars().next();
        if !before.is_some_and(|c| c.is_alphanumeric() || c == '_')
            && !after.is_some_and(|c| c.is_alphanumeric() || c == '_')
        {
            return true;
        }
        search_from = idx + needle.len();
    }

    false
}

fn append_unique_warnings(result: &mut AggregateExpandResult, warnings: Vec<String>) {
    for warning in warnings {
        if !result.warnings.contains(&warning) {
            result.warnings.push(warning);
        }
    }
}

#[cfg(test)]
fn warning_for_at_all_ungrouped_where(
    measure_name: &str,
    modifiers: &[ContextModifier],
    outer_where: Option<&str>,
    group_by_cols: &[String],
    source_dims: &HashSet<String>,
) -> Option<String> {
    warning_for_at_all_ungrouped_where_with_qualifiers(
        measure_name,
        modifiers,
        outer_where,
        group_by_cols,
        source_dims,
        &HashSet::new(),
    )
}

fn warning_for_at_all_ungrouped_where_with_qualifiers(
    measure_name: &str,
    modifiers: &[ContextModifier],
    outer_where: Option<&str>,
    group_by_cols: &[String],
    source_dims: &HashSet<String>,
    source_qualifiers: &HashSet<String>,
) -> Option<String> {
    let has_all_global = modifiers
        .iter()
        .any(|m| matches!(m, ContextModifier::AllGlobal));
    let has_all = has_all_global || modifiers.iter().any(|m| matches!(m, ContextModifier::All(_)));
    // SET without VISIBLE evaluates in the grouping context, which drops the
    // same ungrouped filters that ALL does.
    if !has_all && !modifiers.iter().any(|m| matches!(m, ContextModifier::Set(_, _) | ContextModifier::SetIn(_, _))) {
        return None;
    }
    let mut visible_is_effective = false;
    for modifier in modifiers {
        match modifier {
            ContextModifier::Visible => visible_is_effective = true,
            ContextModifier::AllGlobal | ContextModifier::All(_) | ContextModifier::Where(_) => {
                visible_is_effective = false;
            }
            // An explicit SET encodes the intended denominator; preserve the
            // existing warning contract for deliberately replaced dimensions.
            ContextModifier::Set(_, _) | ContextModifier::SetIn(_, _) => {}
        }
    }
    if visible_is_effective {
        return None;
    }

    let where_clause = outer_where?;
    let removed_filter_dims: HashSet<String> = modifiers
        .iter()
        .filter_map(|modifier| {
            if let ContextModifier::All(dim) = modifier {
                Some(normalize_identifier_name(dimension_sql_name(dim)))
            } else {
                None
            }
        })
        .collect();
    let encoded_filter_dims: HashSet<String> = modifiers
        .iter()
        .enumerate()
        .filter_map(|(idx, modifier)| {
            if let ContextModifier::Set(dim, _) | ContextModifier::SetIn(dim, _) = modifier {
                let dim_key = normalize_identifier_name(dimension_sql_name(dim));
                let removed_by_all =
                    modifiers.iter().enumerate().any(|(all_idx, other)| {
                        if all_idx == idx {
                            return false;
                        }
                        match other {
                            ContextModifier::AllGlobal => true,
                        ContextModifier::All(all_dim) if all_idx > idx => {
                            normalize_identifier_name(dimension_sql_name(all_dim)) == dim_key
                        }
                            _ => false,
                        }
                    });
                if removed_by_all {
                    None
                } else {
                    let mut encoded_dims = vec![dim_key];
                    if warning_expression_in_clause(dim, where_clause) {
                        encoded_dims.extend(
                            extract_where_filter_identifiers(dim)
                                .into_iter()
                                .filter(|identifier| {
                                    warning_filter_matches_source(
                                        identifier,
                                        source_dims,
                                        source_qualifiers,
                                    )
                                })
                                .map(|identifier| identifier.name),
                        );
                    }
                    Some(encoded_dims)
                }
            } else {
                None
            }
        })
        .flatten()
        .collect();
    let encoded_filter_dims: HashSet<String> = encoded_filter_dims
        .into_iter()
        .chain(effective_at_where_filter_identifiers(
            modifiers,
            source_dims,
            source_qualifiers,
        ))
        .collect();
    let mut ungrouped_filters: Vec<String> = extract_where_filter_identifiers(where_clause)
        .into_iter()
        .filter(|identifier| {
            warning_filter_matches_source(identifier, source_dims, source_qualifiers)
        })
        .map(|identifier| identifier.name)
        .filter(|ident| {
            !dimension_key_in_group_by(ident, group_by_cols)
                || has_all_global
                || removed_filter_dims.contains(ident)
        })
        .filter(|ident| !encoded_filter_dims.contains(ident))
        .collect();

    ungrouped_filters.sort();
    ungrouped_filters.dedup();

    if ungrouped_filters.is_empty() {
        return None;
    }

    if !has_all {
        return Some(format!(
            "AT (SET ...) on AGGREGATE({measure_name}) does not preserve outer WHERE filter(s) on ungrouped dimension(s): {}. Use AT (VISIBLE SET ...) to keep them, or add the filter dimension(s) to SELECT/GROUP BY.",
            ungrouped_filters.join(", ")
        ));
    }

    Some(format!(
        "AT (ALL ...) on AGGREGATE({measure_name}) does not preserve outer WHERE filter(s) on ungrouped dimension(s): {}. Add the filter dimension(s) to SELECT/GROUP BY or use an explicit AT modifier that encodes the intended denominator.",
        ungrouped_filters.join(", ")
    ))
}

/// Expand AGGREGATE() with AT modifiers in SQL
pub fn expand_aggregate_with_at(sql: &str) -> AggregateExpandResult {
    if let Some(scopes) = parser_ffi::find_query_scopes(sql) {
        return expand_native_query_scopes(sql, &scopes);
    }
    expand_aggregate_query(sql, false, true)
}

fn expand_native_query_scopes(sql: &str, scopes: &[parser_ffi::QueryScope]) -> AggregateExpandResult {
    // Native scopes are ordered by source start, with enclosing ranges first.
    // Establish containment once, then lower children before their parent. CTE
    // bodies and set-operation operands are siblings, not one aggregate scope.
    let mut children = vec![Vec::new(); scopes.len()];
    let mut parents = vec![None; scopes.len()];
    let mut roots = Vec::new();
    let mut ancestors: Vec<usize> = Vec::new();
    for (index, scope) in scopes.iter().enumerate() {
        if scope.start >= scope.end || sql.get(scope.start..scope.end).is_none() {
            return AggregateExpandResult {
                had_aggregate: true, expanded_sql: sql.to_string(),
                error: Some("Invalid native query source range".to_string()), warnings: Vec::new(),
            };
        }
        while ancestors.last().is_some_and(|parent| scopes[*parent].end <= scope.start) {
            ancestors.pop();
        }
        if let Some(&parent) = ancestors.last() {
            if scope.end > scopes[parent].end {
                return AggregateExpandResult {
                    had_aggregate: true, expanded_sql: sql.to_string(),
                    error: Some("Overlapping native query scopes".to_string()), warnings: Vec::new(),
                };
            }
            children[parent].push(index);
            parents[index] = Some(parent);
        } else {
            roots.push(index);
        }
        ancestors.push(index);
    }
    let mut lowered: Vec<String> = vec![String::new(); scopes.len()];
    let mut had_aggregate = false;
    let mut warnings = Vec::new();
    // Lower children before parents, but keep sibling declarations in source
    // order: a consumer's binding probes need its earlier CTEs already lowered.
    let mut pending: Vec<_> = roots.iter().rev().map(|&index| (index, false)).collect();
    let mut order = Vec::with_capacity(scopes.len());
    while let Some((index, visited)) = pending.pop() {
        if visited {
            order.push(index);
        } else {
            pending.push((index, true));
            pending.extend(children[index].iter().rev().map(|&child| (child, false)));
        }
    }
    for index in order {
        let scope = &scopes[index];
        let mut query = sql[scope.start..scope.end].to_string();
        for &child in children[index].iter().rev() {
            query.replace_range(scopes[child].start - scope.start..scopes[child].end - scope.start, &lowered[child]);
        }
        // Native lowering visits the child alone. Keep the lexical parent
        // chain for visibility probes that need to bind correlated inputs.
        let mut outer_queries = Vec::new();
        let mut ancestor = parents[index];
        while let Some(parent) = ancestor {
            outer_queries.push(sql[scopes[parent].start..scopes[parent].end].to_string());
            ancestor = parents[parent];
        }
        let _scope = parser_ffi::QueryScopeGuard::with_parents(&scope.visible_ctes, outer_queries);
        let mut binding_ctes = Vec::new();
        for definition in &scope.cte_definitions {
            let start = definition.start_pos as usize;
            let end = definition.end_pos as usize;
            let Some(declaration) = sql.get(start..end) else {
                return AggregateExpandResult {
                    had_aggregate: true, expanded_sql: sql.to_string(),
                    error: Some("Invalid native CTE source range".to_string()), warnings,
                };
            };
            let mut declaration = declaration.to_string();
            // Replace only the outermost completed scopes in this declaration;
            // each replacement already contains its lowered descendants.
            let mut replacements = Vec::new();
            let mut previous_end = start;
            for (cte_index, cte_scope) in scopes.iter().enumerate() {
                if cte_scope.start >= previous_end && cte_scope.end <= end &&
                    !lowered[cte_index].is_empty() {
                    replacements.push(cte_index);
                    previous_end = cte_scope.end;
                }
            }
            for cte_index in replacements.into_iter().rev() {
                declaration.replace_range(scopes[cte_index].start - start..scopes[cte_index].end - start,
                                          &lowered[cte_index]);
            }
            let recursive = if definition.recursive { "RECURSIVE " } else { "" };
            binding_ctes.push(format!("WITH {recursive}{declaration} SELECT 1"));
        }
        let _binding_scope = parser_ffi::BindingCteScopeGuard::enter(&binding_ctes);
        // Preserve captured AGGREGATE and AT calls until the owning SELECT
        // can lift them. A correlated FROM can itself require that parent's
        // binder, so defer when the local layout cannot bind independently.
        let mut deferred = Vec::new();
        if !scope.relation_input && !roots.contains(&index) {
            let Ok(info) = parser_ffi::parse_select(&query) else {
                lowered[index] = query;
                continue;
            };
            let mut captures = info.at_references.iter()
                .filter(|r| r.outer_capture && !r.expand_alias &&
                    r.replacement.as_ref().is_some_and(|text| !text.is_empty()))
                .map(|r| (r.start_pos, r.end_pos))
                .collect::<Vec<_>>();
            if info.measure_binding_error.is_none() && !captures.is_empty() {
                if measure_columns_for_query_tables(&info).1.is_empty() {
                    lowered[index] = query;
                    continue;
                }
                // A child can also have its own measures. Protect just the
                // captured calls while its local grouping and filters bind.
                let name = fact_column_name(&query, "__yardstick_outer_capture");
                // Each operand of a compound call reports the same span.
                // These native spans also cover shorthand AT, which is not
                // yet an explicit aggregate that find_aggregates can parse.
                captures.sort_unstable();
                captures.dedup();
                for (start, end) in captures.into_iter().rev() {
                    if info.at_references.iter().any(|r| start <= r.start_pos && r.end_pos <= end &&
                        !r.outer_capture && !r.expand_alias && r.replacement.as_ref().is_some_and(|text| !text.is_empty())) {
                        return AggregateExpandResult {
                            had_aggregate: true, expanded_sql: sql.to_string(), warnings,
                            error: Some("Use separate AGGREGATE calls for local and outer measures".into()),
                        };
                    }
                    let span = start as usize..end as usize;
                    let marker = format!("{name}_{}()", deferred.len());
                    deferred.push((marker.clone(), query[span.clone()].to_string()));
                    query.replace_range(span, &marker);
                }
            }
        }
        // A nested projection star carries measure lineage to its consumer.
        // Expanding it here would collapse rows before the consumer groups.
        let expanded = expand_aggregate_query(&query, true, !scope.relation_input);
        had_aggregate |= expanded.had_aggregate;
        for warning in expanded.warnings {
            if !warnings.contains(&warning) {
                warnings.push(warning);
            }
        }
        if expanded.error.is_some() {
            return AggregateExpandResult {
                had_aggregate, expanded_sql: sql.to_string(), error: expanded.error, warnings,
            };
        }
        lowered[index] = expanded.expanded_sql;
        for (marker, call) in deferred {
            lowered[index] = lowered[index].replace(&marker, &call);
        }
    }
    let mut expanded_sql = sql.to_string();
    for &root in roots.iter().rev() {
        expanded_sql.replace_range(scopes[root].start..scopes[root].end, &lowered[root]);
    }
    AggregateExpandResult { had_aggregate, expanded_sql, error: None, warnings }
}

fn decorated_recomputation_alias(mut sql: String, base_relation_sql: &str) -> String {
    let suffix = format!(" FROM {})", base_relation_for_subquery(base_relation_sql));
    if sql.ends_with(&suffix) {
        sql.truncate(sql.len() - 1);
        sql.push_str(" _inner)");
    }
    sql
}

// A SET can refer to another column in the outer row. CURRENT, however,
// resolves from the context even without an outer row.
fn has_row_dependent_set(modifiers: &[ContextModifier], context_sql: &str) -> bool {
    modifiers.iter().any(|modifier| {
        let (ContextModifier::Set(_, expression) | ContextModifier::SetIn(_, expression)) = modifier else {
            return false;
        };
        let references = current_references(expression).unwrap_or_default();
        let expression = replace_current_references(expression, &references, |_| "NULL".to_string());
        if parser_ffi::parse_expression(&expression)
            .map_or_else(|_| is_literal_constant(&expression), |info| info.is_scalar)
        {
            return false;
        }
        // DuckDB marks every subquery non-scalar, even uncorrelated ones.
        if let Some(dependencies) = set_subquery_dimensions(&expression, context_sql) {
            return !dependencies.is_empty();
        }
        // Without native scope metadata, prove only a source-free SELECT
        // whose entire projection parses as a scalar expression.
        let Some(body) = expression.trim().strip_prefix('(').and_then(|s| s.strip_suffix(')')) else {
            return true;
        };
        let body = body.trim();
        if !warning_keyword_at(body, 0, "SELECT") { return true; }
        let projection = body["SELECT".len()..].trim();
        !parser_ffi::parse_expression(projection)
            .map_or_else(|_| is_literal_constant(projection), |info| info.is_scalar)
    })
}

// FILTER/ORDER BY/OVER belong to every aggregate in a formula. Pass
// only the base aggregate to DuckDB's decorator and retain each AT suffix
// until we know the consuming grouping or window frame.
fn map_formula_leaves(
    expression: &str,
    mut map: impl FnMut(&str, Option<&parser_ffi::AggregateCall>) -> std::result::Result<String, String>,
) -> std::result::Result<String, String> {
    if expression.contains("AGGREGATE(") {
        let mut sql = format!("SELECT {expression}");
        let calls = parser_ffi::find_aggregates(&sql)?;
        // A nested SELECT can capture a generated leaf even without AT.
        if !calls.is_empty() {
            for leaf in calls.iter().rev() {
                let replacement = map(&leaf.measure_name, Some(leaf))?;
                sql.replace_range(leaf.start_pos as usize..leaf.end_pos as usize, &replacement);
            }
            return Ok(sql["SELECT ".len()..].to_string());
        }
    }
    map(expression, None)
}

fn decorate_formula(
    resolved: &ResolvedMeasure, call_sql: &str, qualifiers: &[String],
    outer_alias: Option<&str>, base_relation_sql: &mut String, occurrence_order: &mut OccurrenceOrder,
) -> std::result::Result<String, String> {
    let expression = &resolved.expression;
    let dimensions = &resolved.dimension_exprs;
    let mut call_sql = call_sql.to_string();
    if let Some(id) = &resolved.projected_fact_id {
        // A call FILTER selects group occurrences. Applying it to the
        // arbitrary representative chosen by DISTINCT ON could lose a fact
        // that matches through a different group, e.g. the grand total.
        if let Some(condition) = take_call_filter(&mut call_sql) {
            let predicate = qualify_visible_filter(&condition, outer_alias, dimensions);
            let source = base_relation_for_subquery(base_relation_sql);
            *base_relation_sql = format!("SELECT * FROM {source} _inner WHERE {predicate}");
        }
        occurrence_order.bind(id, &mut call_sql, dimensions, qualifiers)?;
    }
    map_formula_leaves(expression, |formula, leaf| {
        let decorated = parser_ffi::decorate_measure(formula, &call_sql, dimensions, qualifiers)?;
        let Some(leaf) = leaf else { return Ok(decorated) };
        // The full span may include parentheses enclosing the call before
        // AT. Replace only the argument identified by the native parser.
        let prefix = "SELECT ".len();
        let start = leaf.start_pos as usize;
        let end = leaf.end_pos as usize;
        let arg = leaf.argument_start as usize;
        let after = arg + leaf.measure_name.len();
        if start < prefix || arg < start || after > end || end > expression.len() + prefix {
            return Err("Invalid argument span in measure formula".to_string());
        }
        Ok(format!("{}{}{}", &expression[start-prefix..arg-prefix], decorated, &expression[after-prefix..end-prefix]))
    })
}

fn expand_window_measure_query(
    sql: &str,
    native_calls: &[parser_ffi::AggregateCall],
) -> AggregateExpandResult {
    let expanded = (|| -> std::result::Result<AggregateExpandResult, String> {
        // Window lowering already has a native SELECT. Its root table refs
        // are authoritative; compatibility scanning would add FROM clauses
        // belonging to derived inputs and select the wrong source alias.
        let from = extract_from_clause_info_ffi(sql);
        let primary = from
            .primary_table
            .as_ref()
            .ok_or("Windowed AGGREGATE requires a measure relation")?;
        let mut sources: Vec<parser_ffi::WindowSource> = Vec::new();
        let mut windows = Vec::new();
        let mut replacements = Vec::new();
        for call in native_calls.iter().filter(|call| call.is_window) {
            let (qualifier, _) = parse_simple_measure_ref(&call.measure_name)
                .ok_or("Windowed AGGREGATE requires a measure reference")?;
            let relation = qualifier
                .as_ref()
                .and_then(|qualifier| {
                    from.tables.values().find(|table| {
                        normalize_identifier_name(&table.effective_name) == *qualifier
                    })
                })
                .unwrap_or(primary);
            let mut resolved = resolve_query_measure(&call.measure_name, &relation.name, &from, MeasureLowering::Window);
            let view = get_measure_view(&resolved.source_view)
                .ok_or_else(|| format!("Unknown window measure {}", call.measure_name))?;
            // Scalars see a flattened join (id, id_1). Windows still read
            // the defining FROM (a.id, b.id). Keep header aliases by position.
            if let Some(metadata) = &view.metadata_query_sql {
                if let Ok(layout) = parser_ffi::parse_select(metadata) {
                    if layout.has_join {
                        let query = extract_view_query(&view.base_query).unwrap_or_else(|| view.base_query.clone());
                        let original = parser_ffi::parse_select(&query)?;
                        for (slot, item) in layout.items.iter().zip(original.items) {
                            let name = normalize_dimension_key(&projection_name(slot));
                            if let Some(value) = resolved.dimension_exprs.get_mut(&name) {
                                *value = item.expression_sql;
                            }
                        }
                    }
                }
            }
            let source_alias = if relation.name.eq_ignore_ascii_case(&resolved.source_view)
                || from.tables.len() == 1
            {
                relation.effective_name.clone()
            } else {
                find_alias_for_view(&from, &resolved.source_view)
                    .unwrap_or(&resolved.source_view)
                    .to_string()
            };
            let source_key = source_alias.clone();
            if !sources.iter().any(|source| source.key == source_key) {
                let select_sql =
                    extract_view_query(&view.base_query).unwrap_or(view.base_query.clone());
                // A virtual NULL projection is a measure slot, never a
                // dimension for correlating shifted frame membership.
                let mut dimensions = resolved.dimension_exprs.clone();
                dimensions.retain(|name, _| !view.measures.iter().any(|m| m.column_name.eq_ignore_ascii_case(name)));
                sources.push(parser_ffi::WindowSource {
                    key: source_key.clone(),
                    relation_name: resolved.source_view.clone(),
                    alias: source_alias.clone(),
                    grouped: has_top_level_group_by(&select_sql),
                    clean_select_sql: view.base_query.clone(),
                    dimensions,
                });
            }
            let call_sql = call.call_sql.as_deref().ok_or("Missing native window expression")?;
            let qualifiers = [source_alias, resolved.source_view.clone()];
            let marked = map_formula_leaves(&resolved.expression, |formula, leaf| {
                let mut marker_index = windows.len();
                let marker = loop {
                    let candidate = format!("__yardstick_window_call_{marker_index}");
                    if !sql.contains(&candidate)
                        && !windows
                            .iter()
                            .any(|call: &parser_ffi::WindowCall| call.marker_name == candidate)
                    {
                        break candidate;
                    }
                    marker_index += 1;
                };
                let mut modifiers = call.modifiers.clone();
                if let Some(leaf) = leaf { modifiers.extend_from_slice(&leaf.modifiers); }
                windows.push(parser_ffi::WindowCall {
                    marker_name: marker.clone(),
                    source_key: source_key.clone(),
                    expression_sql: parser_ffi::decorate_measure(
                        formula, call_sql, &resolved.dimension_exprs, &qualifiers,
                    )?,
                    modifiers,
                });
                parser_ffi::window_marker(call_sql, &marker)
            })?;
            replacements.push((call.start_pos as usize, call.end_pos as usize, marked));
        }
        replacements.sort_by(|left, right| right.0.cmp(&left.0));
        let mut marked_sql = sql.to_string();
        for (start, end, replacement) in replacements {
            marked_sql.replace_range(start..end, &replacement);
        }
        // Ordinary measures bind against the original source and grouping before
        // window staging introduces generated projections and lineage columns.
        let ordinary = expand_aggregate_query(&marked_sql, true, false);
        if let Some(error) = ordinary.error {
            return Err(error);
        }
        let expanded_sql =
            parser_ffi::rewrite_measure_windows(&ordinary.expanded_sql, &sources, &windows)?;
        Ok(AggregateExpandResult {
            had_aggregate: true,
            expanded_sql,
            error: None,
            warnings: ordinary.warnings,
        })
    })();
    expanded.unwrap_or_else(|error| AggregateExpandResult {
        had_aggregate: true,
        expanded_sql: sql.to_string(),
        error: Some(error),
        warnings: Vec::new(),
    })
}

/// ROLLUP, CUBE, and GROUPING SETS evaluate a measure in several grouping
/// contexts. Only the AST rewrite can separate them, so such queries carry
/// grouping markers even without native query scopes. A false positive only
/// adds markers that the rewrite removes again.
fn group_by_has_grouping_sets(sql: &str) -> bool {
    let Some(position) = find_top_level_keyword(sql, "GROUP BY", 0) else {
        return false;
    };
    let Some(start) = advance_after_group_by(sql, position) else {
        return false;
    };
    let end = find_first_top_level_keyword(
        sql,
        start,
        &["HAVING", "QUALIFY", "WINDOW", "ORDER BY", "LIMIT", "UNION", "INTERSECT", "EXCEPT"],
    )
    .unwrap_or(sql.len());
    let clause = sql[start..end].to_ascii_uppercase();
    ["ROLLUP", "CUBE", "GROUPING SETS"].iter().any(|keyword| clause.contains(keyword))
}

/// Unwrap grouping markers that the AST rewrite did not consume, leaving the
/// plain grouped context.
fn strip_grouping_markers(sql: &str) -> String {
    let mut result = sql.to_string();
    for marker in ["__yardstick_grouping_context", "__yardstick_grouping_correlation", "__yardstick_grouping_value"] {
        while let Some(position) = result.find(marker) {
            let open = position + marker.len();
            let Some(close) = find_matching_paren_sql(&result, open) else {
                break;
            };
            let inner = result[open + 1..close].to_string();
            result.replace_range(position..=close, &format!("({inner})"));
        }
    }
    result
}

fn expand_aggregate_query(sql: &str, native_scope: bool, terminal: bool) -> AggregateExpandResult {
    let _filter_scope = FilterRewriteGuard::enter();
    let _grouping_scope = GroupingCorrelationGuard::enter(native_scope || group_by_has_grouping_sets(sql));
    let mut expanded = expand_aggregate_query_impl(sql, native_scope, terminal);
    if let Some(error) = FILTER_REWRITE_ERROR.with(|error| error.take()) {
        expanded.error = Some(error);
        expanded.expanded_sql = sql.to_string();
    }
    expanded
}

/// A lone table reference with an optional relation alias. Extra clauses,
/// joins, sampling, and column alias lists require the original row source.
fn lone_table_reference(sql: &str, start: usize) -> Option<(usize, usize)> {
    let start = skip_ws_and_comments(sql, start);
    let end = parse_qualified_name_span(sql, start)?;
    let alias_start = skip_ws_and_comments(sql, end);
    let source_end = if alias_start < sql.len() {
        parse_alias_span(sql, alias_start)?.0
    } else {
        end
    };
    (skip_ws_and_comments(sql, source_end) == sql.len()).then_some((start, source_end))
}

/// A scalar measure-only query recomputes the values independently. Limit
/// the unused outer scan while retaining the view for catalog and schema
/// binding, including the optimizer's grouped-view fast path.
fn scalar_measure_row_source(sql: &str, view_name: &str) -> Option<(std::ops::Range<usize>, String)> {
    let query = sql.trim_end().trim_end_matches(';').trim_end();
    let select_start = skip_ws_and_comments(query, 0);
    if !matches_keyword_at(&query.to_ascii_uppercase(), select_start, "SELECT") {
        return None;
    }
    let from = find_top_level_keyword(query, "FROM", select_start)?;
    let (source_start, source_end) = lone_table_reference(query, from + "FROM".len())?;
    let view = get_measure_view(view_name)?;
    if !view.measures.iter().any(|measure| is_non_decomposable(&measure.expression)) {
        return None;
    }
    let select = parser_ffi::parse_select(query).ok()?;
    let [source] = select.tables.as_slice() else {
        return None;
    };
    if source.is_subquery || !source.table_name.eq_ignore_ascii_case(view_name) {
        return None;
    }

    let source_name = source.alias.as_deref().unwrap_or(&source.table_name);
    let plain_projections = select.items.iter().all(|item| {
        let expression = item.expression_sql.trim();
        let Some((function, args)) = expression.split_once('(') else {
            return false;
        };
        if !function.trim().trim_matches('"').eq_ignore_ascii_case("aggregate") {
            return false;
        }
        let Some(name) = args.trim_end().strip_suffix(')') else {
            return false;
        };
        let Some((qualifier, column)) = parse_simple_measure_ref(name) else {
            return false;
        };
        item.is_measure_ref
            && !item.contains_window
            && qualifier.is_none_or(|name| name.eq_ignore_ascii_case(source_name))
            && view.measures.iter().any(|measure| {
                measure.is_decomposable && measure.column_name.eq_ignore_ascii_case(&column)
            })
    });
    if select.items.is_empty() || !plain_projections {
        return None;
    }

    let view_source = &query[source_start..source_end];
    let replacement = format!("(SELECT 1 AS __yardstick_nonempty FROM {view_source} LIMIT 1)");
    Some((source_start..source_end, replacement))
}

fn expand_aggregate_query_impl(sql: &str, native_scope: bool, terminal: bool) -> AggregateExpandResult {
    let cte_expansion = if native_scope {
        CteExpansion { sql: sql.to_string(), had_aggregate: false, warnings: Vec::new() }
    } else if let Some((body_start, body_end)) =
        top_level_parenthesized_query_body_range(sql)
    {
        let body_sql = &sql[body_start..body_end];
        let body_expansion = expand_cte_queries(body_sql);
        if body_expansion.had_aggregate
            || body_expansion.sql != body_sql
            || !body_expansion.warnings.is_empty()
        {
            let mut expanded_sql = sql.to_string();
            if body_expansion.sql != body_sql {
                expanded_sql.replace_range(body_start..body_end, &body_expansion.sql);
            }
            CteExpansion {
                sql: expanded_sql,
                had_aggregate: body_expansion.had_aggregate,
                warnings: body_expansion.warnings,
            }
        } else {
            expand_cte_queries(sql)
        }
    } else {
        expand_cte_queries(sql)
    };
    let mut sql = cte_expansion.sql;
    let mut had_aggregate = cte_expansion.had_aggregate;
    let mut warnings = cte_expansion.warnings;

    if !native_scope {
        // A derived SELECT owns its grouping, including the empty grouping
        // set. Never append GROUP BY () to a SELECT * consumer instead.
        if let Some(from) = find_top_level_keyword(&sql, "FROM", 0) {
            let open = skip_ws_and_comments(&sql, from + "FROM".len());
            if sql.as_bytes().get(open) == Some(&b'(') {
                if let Some(close) = find_matching_paren_sql(&sql, open) {
                    let start = skip_ws_and_comments(&sql, open + 1);
                    let body = &sql[start..close];
                    if starts_with_top_level_select_or_with(body) && has_aggregate_function(body) {
                        let inner = expand_aggregate_query(body, false, false);
                        if inner.error.is_some() { return inner; }
                        if inner.had_aggregate {
                            sql.replace_range(start..close, &inner.expanded_sql);
                            had_aggregate = true;
                            warnings.extend(inner.warnings);
                        }
                    }
                }
            }
        }
        // Some SQL forms still use the compatibility parser on the current
        // engine. Set operands must retain separate grouping contexts there too.
        if let Some(position) = find_first_top_level_keyword(
            &sql, 0, &["UNION", "INTERSECT", "EXCEPT"],
        ) {
            let operator_length = ["UNION", "INTERSECT", "EXCEPT"].iter()
                .find(|operator| sql[position..].get(..operator.len())
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case(operator)))
                .map(|operator| operator.len()).unwrap();
            let mut right_start = skip_ws_and_comments(&sql, position + operator_length);
            for modifier in ["ALL", "DISTINCT"] {
                if matches_keyword_at(&sql.to_ascii_uppercase(), right_start, modifier) {
                    right_start = skip_ws_and_comments(&sql, right_start + modifier.len());
                    break;
                }
            }
            let left = expand_aggregate_query(&sql[..position], false, terminal);
            let right = expand_aggregate_query(&sql[right_start..], false, terminal);
            had_aggregate |= left.had_aggregate || right.had_aggregate;
            for warning in left.warnings.into_iter().chain(right.warnings) {
                if !warnings.contains(&warning) { warnings.push(warning); }
            }
            return AggregateExpandResult {
                had_aggregate,
                expanded_sql: format!("{} {}{}", left.expanded_sql.trim_end(),
                    &sql[position..right_start], right.expanded_sql),
                error: left.error.or(right.error), warnings,
            };
        }
    }

    let rewritten = match rewrite_measure_expressions(&sql, terminal) {
        Ok(rewritten) => rewritten,
        Err(error) => return AggregateExpandResult {
            had_aggregate: true, expanded_sql: sql, error: Some(error), warnings,
        },
    };
    if rewritten != sql {
        sql = rewritten;
        had_aggregate = true;
    }

    // HAVING and ORDER BY can evaluate a measure while the direct SELECT
    // item still carries its lineage to the enclosing relation.
    let pass_through = !terminal;
    // A measure introduced by a sort key or HAVING also creates an implicit
    // group. Keep its forwarded projection out of the grouping dimensions.
    if has_implicit_query_refs(&sql) && (!pass_through || has_top_level_group_by(&sql) ||
        matches!(parser_ffi::find_aggregates_with_source(&sql), Ok((calls, true))
            if calls.iter().any(|call| !call.is_window)) ||
        (native_scope && has_forwarded_global_group(&sql))) {
        let mode = if pass_through { MeasureProjection::Forward } else { MeasureProjection::Evaluate };
        sql = rewrite_implicit_measure_refs(&sql, mode);
        had_aggregate = true;
    }

    // GROUP BY ALL cannot bind correlated subqueries in HAVING. Resolve its
    // dimensions while the original measure expressions are still present.
    let group_position = if has_aggregate_function(&sql) {
        find_top_level_keyword(&sql, "GROUP BY", 0)
    } else { None };
    if let Some(group_position) = group_position {
        if let Some(content_start) = advance_after_group_by(&sql, group_position) {
            let all_start = skip_ws_and_comments(&sql, content_start);
            // GROUP BY ALL stays when a projection star's columns are unknown:
            // an explicit list would leave them out of the grouping.
            if matches_keyword_at(&sql.to_ascii_uppercase(), all_start, "ALL")
                && !projection_has_unlisted_star(&sql)
            {
                let dimensions = query_dimension_columns(&sql);
                let explicit_grouping = if dimensions.is_empty() {
                    "()".to_string()
                } else {
                    dimensions.join(", ")
                };
                sql.replace_range(all_start..all_start + "ALL".len(), &explicit_grouping);
            }
        }
    }

    // Check if we need the full expansion path (AT modifiers or non-decomposable measures)
    if native_scope {
        if let Ok((calls, true)) = parser_ffi::find_aggregates_with_source(&sql) {
            if calls.iter().any(|call| call.is_window) {
                return expand_window_measure_query(&sql, &calls);
            }
        }
    }
    let has_aggregate = has_aggregate_function(&sql);

    // If no AGGREGATE function at all, nothing to do
    if !has_aggregate {
        return AggregateExpandResult {
            had_aggregate,
            expanded_sql: sql,
            error: None,
            warnings,
        };
    }
    had_aggregate = true;

    let native_calls = match parser_ffi::find_aggregates_with_source(&sql) {
        Ok((calls, _)) => calls,
        Err(error) if error.native_parsed => return AggregateExpandResult {
            had_aggregate: true, expanded_sql: sql, error: Some(error.message), warnings,
        },
        Err(_) => Vec::new(),
    };
    let at_patterns = parse_aggregate_modifiers(&sql);
    // Keep full expansion path even without AT to handle non-decomposable measures safely

    // Prefer parser-FFI FROM extraction (supports JOIN aliases when SQL parses there),
    // then fall back to string extraction for AGGREGATE/AT syntax that parser-FFI cannot parse.
    let (with_clause, context_sql) = if native_scope { ("", sql.as_str()) } else { aggregate_context_parts(&sql) };
    let _legacy_ctes = (!with_clause.is_empty()).then(|| {
        parser_ffi::BindingCteScopeGuard::enter(&[format!("{with_clause} SELECT 1")])
    });
    let mut from_info = extract_from_clause_info(context_sql);
    let (primary_table_name, existing_alias) = if let Some(pt) = from_info.primary_table.clone() {
        let alias = if pt.has_alias {
            Some(pt.effective_name.clone())
        } else {
            None
        };
        (pt.name, alias)
    } else {
        let (table_name, alias) =
            extract_table_and_alias_from_sql(context_sql).unwrap_or_else(|| ("t".to_string(), None));
        let primary_table = TableInfo {
            name: table_name.clone(),
            effective_name: alias.clone().unwrap_or_else(|| table_name.clone()),
            has_alias: alias.is_some(),
        };
        from_info
            .tables
            .insert(primary_table.effective_name.clone(), primary_table.clone());
        from_info.primary_table = Some(primary_table);
        (table_name, alias)
    };

    // A measure matched by name must come from a relation in this SELECT's own
    // FROM clause. Text-based FROM extraction also sees tables nested inside
    // derived tables, so ask the parser; without it, relations are not traced.
    let from_relations = if native_scope {
        parser_ffi::parse_select(context_sql).ok().map(|info| info.tables)
    } else {
        None
    };
    let lowering = from_relations.as_deref()
        .map_or(MeasureLowering::Legacy, MeasureLowering::Grouped);

    // Extract outer WHERE clause for VISIBLE semantics
    let outer_where = extract_where_clause(context_sql);
    let outer_where_ref = outer_where.as_deref();

    // Extract GROUP BY columns for AT (ALL dim) correlation
    let group_by_cols = query_group_by_columns(context_sql);
    // DuckDB resolves a GROUP BY name to an input column first and to a SELECT
    // alias otherwise. Native scopes bind that against the schema; without
    // them the measure view's own columns stand in for it, when they are known.
    let group_by_cols = if native_scope {
        group_by_cols
    } else {
        let select_aliases = extract_dimension_exprs_from_query(context_sql);
        let input_columns = source_dimension_names(&primary_table_name);
        group_by_cols
            .into_iter()
            .map(|column| {
                let name = normalize_dimension_key(&column);
                match select_aliases.get(&name) {
                    Some(expression) if !input_columns.is_empty() && !input_columns.contains(&name) => {
                        expression.clone()
                    }
                    _ => column,
                }
            })
            .collect()
    };

    let default_set_qualifier = if let Some(alias) = existing_alias.as_deref() {
        Some(alias)
    } else if primary_table_name.is_empty() {
        None
    } else {
        Some(primary_table_name.as_str())
    };
    if let Some(error) = validate_set_expression_requirements(
        &at_patterns,
        &group_by_cols,
        default_set_qualifier,
        context_sql,
    ) {
        return AggregateExpandResult {
            had_aggregate: true,
            expanded_sql: sql.to_string(),
            error: Some(error),
            warnings: Vec::new(),
        };
    }

    // Extract dimension columns from original SQL for implicit GROUP BY
    // (must be done before expansion since expanded SQL has SUM() etc)
    let original_dim_cols = query_dimension_columns(context_sql);
    let mut effective_group_by_cols = if group_by_cols.is_empty() {
        original_dim_cols.clone()
    } else {
        group_by_cols.clone()
    };
    // A USING key names the binder's selected input, or COALESCE on FULL.
    // Retain that expression when moving it into the correlated subquery.
    for key in &mut effective_group_by_cols {
        if let Some(bound) = from_info.join_columns.get(key)
            .or_else(|| from_info.join_columns.get(&normalize_dimension_key(key))) {
            *key = bound.clone();
        }
    }

    let has_expression_dimensions = original_dim_cols.iter().any(|col| col.contains('('));
    // Check if query needs an explicit outer alias for correlation handling.
    let needs_outer_alias = has_expression_dimensions
        || at_patterns.iter().any(|(_, modifiers, _, _)| {
        modifiers.iter().any(|m| {
            matches!(m, ContextModifier::Set(_, _) | ContextModifier::SetIn(_, _))
                || matches!(m, ContextModifier::All(_))
                || matches!(m, ContextModifier::Visible)
                || matches!(m, ContextModifier::Where(condition)
                    if matches!(current_references(condition), Ok(refs) if !refs.is_empty()))
        })
    });

    // Both parsers report multiple tables for comma and parenthesized joins.
    // An explicit JOIN can also involve a table function absent from that list.
    let joined = from_info.has_join || from_info.tables.len() > 1
        || find_top_level_keyword(context_sql, "JOIN", 0).is_some();
    let join_context_sql = context_sql.to_string();
    let joined_sql = joined.then_some(join_context_sql.as_str());
    let sampled_input_error = || AggregateExpandResult {
        had_aggregate: true,
        expanded_sql: join_context_sql.clone(),
        error: Some("VISIBLE cannot replay a sampled input".to_string()),
        warnings: Vec::new(),
    };
    let mut result_sql = sql;

    // Handle alias for the primary table if needed for correlation
    let mut insert_outer_alias = false;
    let primary_alias: Option<String> = if needs_outer_alias {
        if let Some(ref pt) = from_info.primary_table {
            if pt.has_alias || native_scope || joined {
                // A replayed join uses the original FROM aliases. Adding an
                // alias would invalidate its correlations and qualified filters.
                Some(pt.effective_name.clone())
            } else if insert_primary_table_alias(&result_sql, "_outer").is_some() {
                insert_outer_alias = true;
                Some("_outer".to_string())
            } else {
                None
            }
        } else {
            None
        }
    } else if native_scope && from_info.tables.len() == 1 {
        // A CTE can expose a measure from another view. Correlate against the
        // visible relation, rather than that view's out-of-scope catalog name.
        from_info.primary_table.as_ref().map(|table| table.effective_name.clone())
    } else {
        None
    };

    // Both bare and explicit calls start with the same grouping context.
    // Join membership is a separate restriction applied by VISIBLE below.
    let grouping_for = |resolved: &ResolvedMeasure, owner: &str, source_dims: &HashSet<String>| {
        let mut grouping = filter_group_by_cols_for_measure(
            &effective_group_by_cols, &resolved.view_group_by_cols, &resolved.dimension_exprs,
        );
        grouping.retain(|col| {
            if let Some((Some(qualifier), _)) = parse_simple_measure_ref(col) {
                return qualifier.eq_ignore_ascii_case(owner)
                    || projected_struct_path(col, &resolved.dimension_exprs, Some(owner));
            }
            let dim_key = normalize_dimension_key(col);
            source_dims.is_empty() || source_dims.contains(&dim_key)
                || resolved.dimension_exprs.contains_key(&dim_key)
                || source_dims.iter().any(|dim_name| expr_mentions_identifier(col, dim_name))
        });
        // A renamed peer key need not match any source dimension by name.
        for key in &effective_group_by_cols {
            if from_info.equivalent_dimension(key, owner).is_some() && !grouping.contains(key) {
                grouping.push(key.clone());
            }
        }
        if grouping.is_empty() && !joined && resolved.source_view.eq_ignore_ascii_case(&primary_table_name) {
            return original_dim_cols.clone();
        }
        grouping
    };
    let mut patterns = at_patterns;
    patterns.sort_by(|a, b| b.2.cmp(&a.2));
    for (measure_name, modifiers, start, end) in patterns {
        let decorated_call = native_calls.iter()
            .find(|call| call.start_pos as usize == start && call.has_decorations && !call.is_window);
        let measure_lookup_name = strip_measure_qualifier(&measure_name);
        // Look up which view contains this measure (for JOIN support)
        let resolved = resolve_query_measure(&measure_name, &primary_table_name, &from_info, lowering);
        if let Some(reason) = &resolved.unreadable {
            result_sql = format!("{}{}{}", &result_sql[..start], unreadable_measure_sql(reason), &result_sql[end..]);
            continue;
        }
        let outer_alias_ref = measure_source_alias(
            &from_info, &resolved.source_view, &measure_name, primary_alias.as_deref(),
        );
        let owner = outer_alias_ref.unwrap_or(&resolved.source_view);
        let allowed_qualifiers = HashSet::from([normalize_identifier_name(owner)]);
        let source_dims = source_dimension_names(&resolved.source_view);
        let mut eval_group_by_cols = grouping_for(&resolved, owner, &source_dims);

        let with_visible = modifiers.iter().rev()
            .take_while(|m| !matches!(m, ContextModifier::AllGlobal | ContextModifier::Where(_)))
            .any(|m| matches!(m, ContextModifier::Visible));
        if from_info.has_sample && with_visible {
            return sampled_input_error();
        }
        let mut call_sql = decorated_call.and_then(|call| call.call_sql.clone()).unwrap_or_default();
        let joined_visibility = if with_visible {
            // ALL and WHERE discard the original grouping context. Restoring
            // VISIBLE after them restores membership, never those group keys.
            let mut remaining = effective_group_by_cols.clone();
            for modifier in &modifiers {
                match modifier {
                    ContextModifier::AllGlobal | ContextModifier::Where(_) => remaining.clear(),
                    ContextModifier::All(dim) | ContextModifier::Set(dim, _) | ContextModifier::SetIn(dim, _) => {
                        remaining.retain(|key| {
                            let local = from_info.equivalent_dimension(key, owner).unwrap_or(key);
                            let target = from_info.equivalent_dimension(dim, owner).unwrap_or(dim);
                            !same_dimension_reference(local, target)
                        });
                    }
                    ContextModifier::Visible => {}
                }
            }
            visible_join_filter(joined_sql, outer_where_ref, &mut call_sql, owner,
                                &resolved, &from_info, &remaining, &mut eval_group_by_cols)
        } else { None };
        let visible = VisibleContext {
            where_clause: outer_where_ref, joined_filter: joined_visibility.as_ref(), from: joined.then_some(&from_info),
            shared_assignments: None,
            caller_keys: joined.then_some(&effective_group_by_cols),
        };
        if let Some(warning) = warning_for_at_all_ungrouped_where_with_qualifiers(
            &measure_lookup_name,
            &modifiers,
            outer_where_ref,
            &eval_group_by_cols,
            &source_dims,
            &allowed_qualifiers,
        ) {
            if !warnings.contains(&warning) {
                warnings.push(warning);
            }
        }

        // Non-decomposable measures are recomputed from base rows (including AT modifiers)

        let outer_ref_for_eval = outer_alias_ref.or(Some(resolved.source_view.as_str()));
        let mut base_relation_sql = resolved
            .base_relation_sql
            .clone()
            .or_else(|| {
                resolved
                    .base_table
                    .clone()
                    .map(|table| format!("SELECT * FROM {table}"))
            })
            .unwrap_or_else(|| format!("SELECT * FROM {}", resolved.source_view));

        let mut occurrence_order = OccurrenceOrder::default();
        let expression_for_eval = if decorated_call.is_some() {
            let qualifiers = allowed_qualifiers.iter().cloned().collect::<Vec<_>>();
            match decorate_formula(
                &resolved, &call_sql, &qualifiers,
                outer_ref_for_eval, &mut base_relation_sql, &mut occurrence_order,
            ) {
                Ok(expression) => expression,
                Err(error) => return AggregateExpandResult {
                    had_aggregate: true, expanded_sql: result_sql, error: Some(error), warnings,
                },
            }
        } else { resolved.expression.clone() };
        let is_window_measure =
            is_window_expression(&expression_for_eval) || is_window_expression(&resolved.expression);

        let expanded = if is_window_measure {
            let scalar_eval_sql = expand_non_decomposable_to_sql(
                &expression_for_eval,
                &base_relation_sql,
                outer_ref_for_eval,
                visible,
                &eval_group_by_cols,
                &modifiers,
                &resolved.dimension_exprs,
            );
            let row_eval_sql = match scalar_subquery_to_rows_sql(&scalar_eval_sql, "__window_value")
            {
                Some(sql) => sql,
                None => {
                    return AggregateExpandResult {
                        had_aggregate: true,
                        expanded_sql: result_sql,
                        error: Some(format!(
                            "Failed to rewrite window measure {measure_lookup_name} with AT modifiers"
                        )),
                        warnings: Vec::new(),
                    };
                }
            };
            let eval_sql = wrap_window_rows_as_single_value(&row_eval_sql, &measure_lookup_name);
            if decorated_call.is_some() {
                decorated_recomputation_alias(eval_sql, &base_relation_sql)
            } else { eval_sql }
        } else if !expression_for_eval.is_empty() {
            let eval_sql = evaluate_measure_formula(
                &expression_for_eval,
                &base_relation_sql,
                outer_ref_for_eval,
                visible,
                &eval_group_by_cols,
                &modifiers,
                &resolved,
                decorated_call.is_some_and(|call| call.export_state),
                &occurrence_order,
            );
            if decorated_call.is_some() {
                decorated_recomputation_alias(eval_sql, &base_relation_sql)
            } else { eval_sql }
        } else {
            expand_modifiers_to_sql(
                &measure_lookup_name,
                &resolved.agg_fn,
                &modifiers,
                &resolved.source_view,
                outer_alias_ref,
                outer_where_ref,
                &eval_group_by_cols,
            )
        };
        let expanded = if effective_group_by_cols.is_empty() && has_row_dependent_set(&modifiers, &join_context_sql) {
            // Collapse different per-row contexts deterministically. DuckDB
            // 2.0 cannot bind MAX directly over a LIST-valued subquery.
            format!("LIST_MAX(LIST({expanded}))")
        } else { expanded };
        let expanded = if MARK_GROUPING_CORRELATIONS.with(Cell::get) {
            format!("__yardstick_grouping_context({expanded})")
        } else { expanded };
        result_sql = format!("{}{}{}", &result_sql[..start], expanded, &result_sql[end..]);
    }

    // Also expand plain AGGREGATE() calls (without AT modifiers) using text replacement
    let plain_native_calls = parser_ffi::find_aggregates(&result_sql).unwrap_or_default();
    let mut plain_calls = extract_all_aggregate_calls(&result_sql);
    plain_calls.sort_by(|a, b| b.1.cmp(&a.1)); // Sort by position descending

    if !plain_calls.is_empty() {
        if let Some((range, source)) = scalar_measure_row_source(&result_sql, &primary_table_name) {
            result_sql.replace_range(range, &source);
        }
    }

    for (measure_name, start, end) in plain_calls {
        let decorated_call = plain_native_calls.iter()
            .find(|call| call.start_pos as usize == start && call.has_decorations && !call.is_window);
        let mut replacement_end = end;
        let mut use_default_context = false;
        let suffix = &result_sql[end..];
        let leading_ws = suffix.len() - suffix.trim_start().len();
        if suffix[leading_ws..].starts_with(DEFAULT_CONTEXT_MARKER) {
            use_default_context = true;
            replacement_end = end + leading_ws + DEFAULT_CONTEXT_MARKER.len();
        }
        if from_info.has_sample && !use_default_context {
            return sampled_input_error();
        }

        let resolved = resolve_query_measure(&measure_name, &primary_table_name, &from_info, lowering);
        if let Some(reason) = &resolved.unreadable {
            result_sql = format!(
                "{}{}{}",
                &result_sql[..start],
                unreadable_measure_sql(reason),
                &result_sql[replacement_end..]
            );
            continue;
        }
        let outer_alias = measure_source_alias(
            &from_info, &resolved.source_view, &measure_name, primary_alias.as_deref(),
        );
        let owner = outer_alias.unwrap_or(&resolved.source_view);
        let allowed_qualifiers = HashSet::from([normalize_identifier_name(owner)]);
        let source_dims = source_dimension_names(&resolved.source_view);
        let mut eval_group_by_cols = grouping_for(&resolved, owner, &source_dims);
        let mut call_sql = decorated_call.and_then(|call| call.call_sql.clone()).unwrap_or_default();
        let joined_visibility = if use_default_context { None } else {
            visible_join_filter(joined_sql, outer_where_ref, &mut call_sql, owner,
                                &resolved, &from_info, &effective_group_by_cols, &mut eval_group_by_cols)
        };
        let visible = VisibleContext {
            where_clause: outer_where_ref, joined_filter: joined_visibility.as_ref(), from: joined.then_some(&from_info),
            shared_assignments: None,
            caller_keys: joined.then_some(&effective_group_by_cols),
        };

        let outer_ref_for_eval = outer_alias.or(Some(resolved.source_view.as_str()));
        let mut base_relation_sql = resolved
            .base_relation_sql
            .clone()
            .or_else(|| {
                resolved
                    .base_table
                    .clone()
                    .map(|table| format!("SELECT * FROM {table}"))
            })
            .unwrap_or_else(|| format!("SELECT * FROM {}", resolved.source_view));
        let mut occurrence_order = OccurrenceOrder::default();
        let expression_for_eval = if decorated_call.is_some() {
            let qualifiers = allowed_qualifiers.iter().cloned().collect::<Vec<_>>();
            match decorate_formula(
                &resolved, &call_sql, &qualifiers,
                outer_ref_for_eval, &mut base_relation_sql, &mut occurrence_order,
            ) {
                Ok(expression) => expression,
                Err(error) => return AggregateExpandResult {
                    had_aggregate: true, expanded_sql: result_sql, error: Some(error), warnings,
                },
            }
        } else { resolved.expression.clone() };
        let is_window_measure =
            is_window_expression(&expression_for_eval) || is_window_expression(&resolved.expression);

        let expanded = if is_window_measure {
            let _ = use_default_context;
            let _ = base_relation_sql;
            let _ = outer_ref_for_eval;
            let _ = outer_where_ref;
            let _ = eval_group_by_cols;
            format!("{}({measure_name})", resolved.agg_fn)
        } else if !expression_for_eval.is_empty() {
            let eval_sql = evaluate_measure_formula(
                &expression_for_eval,
                &base_relation_sql,
                outer_ref_for_eval,
                visible,
                &eval_group_by_cols,
                if use_default_context { &[] } else { &[ContextModifier::Visible] },
                &resolved,
                decorated_call.is_some_and(|call| call.export_state),
                &occurrence_order,
            );
            if decorated_call.is_some() {
                decorated_recomputation_alias(eval_sql, &base_relation_sql)
            } else { eval_sql }
        } else {
            format!("{}({measure_name})", resolved.agg_fn)
        };
        let expanded = if MARK_GROUPING_CORRELATIONS.with(Cell::get) {
            format!("__yardstick_grouping_context({expanded})")
        } else { expanded };
        result_sql = format!(
            "{}{}{}",
            &result_sql[..start],
            expanded,
            &result_sql[replacement_end..]
        );
    }

    if insert_outer_alias {
        if let Some(updated_sql) = insert_primary_table_alias(&result_sql, "_outer") {
            result_sql = updated_sql;
        }
    }

    // Check if there are still any remaining AGGREGATE calls (shouldn't be, but just in case)
    if has_aggregate_function(&result_sql) {
        let mut expanded = expand_aggregate(&result_sql);
        append_unique_warnings(&mut expanded, warnings);
        return expanded;
    }

    // Evaluate a scalar measure once in the global group, even when no
    // outer row survives. Wrapping it in a row aggregate would lose COUNT's
    // zero, grand totals, and exported states on empty inputs.
    let has_group_by = if native_scope {
        // A binding probe can fail on a missing input or on an intermediate
        // grouping marker. Never append a second GROUP BY in that case.
        parser_ffi::parse_select(&join_context_sql)
            .map(|info| info.has_group_by)
            .unwrap_or_else(|_| has_top_level_group_by(&join_context_sql))
    } else {
        has_top_level_group_by(aggregate_context_sql(&result_sql))
    };
    if !has_group_by {
        // A trailing line comment must not swallow the generated grouping.
        let insert_pos = find_group_by_insert_pos(&result_sql);

        result_sql = format!(
            "{}\nGROUP BY {}{}",
            result_sql[..insert_pos].trim_end(),
            if original_dim_cols.is_empty() { "()".to_string() } else { original_dim_cols.join(", ") },
            if insert_pos < result_sql.len() {
                format!(" {}", result_sql[insert_pos..].trim_start())
            } else {
                String::new()
            }
        );
    }

    let inline_aliases = |sql: &str| {
        std::panic::catch_unwind(|| parser_ffi::inline_order_by_subquery_aliases(sql))
            .ok()
            .flatten()
    };
    if let Some(rewritten_sql) = inline_aliases(&result_sql) {
        result_sql = rewritten_sql;
    } else if !native_scope {
        // The AST pass takes one SELECT. Without native scopes the statement
        // may wrap its query (CREATE TABLE AS, INSERT), so pass the query body.
        let body = top_level_create_as_query_body_range(&result_sql)
            .or_else(|| top_level_parenthesized_insert_query_body_range(&result_sql));
        if let Some((start, end)) = body {
            if let Some(rewritten_body) = inline_aliases(&result_sql[start..end]) {
                result_sql.replace_range(start..end, &rewritten_body);
            }
        }
    }
    // Without native scopes the rewrite sees the whole statement and skips
    // forms it cannot parse as one SELECT; those keep the plain grouped context.
    if !native_scope && result_sql.contains("__yardstick_grouping_") {
        result_sql = strip_grouping_markers(&result_sql);
    }

    AggregateExpandResult {
        had_aggregate,
        expanded_sql: result_sql,
        error: None,
        warnings,
    }
}

// =============================================================================
// Catalog Functions
// =============================================================================

pub fn store_measure_view(
    view_name: &str,
    measures: Vec<ViewMeasure>,
    base_query: &str,
    base_table: Option<String>,
) {
    let view_query = extract_view_query(base_query).unwrap_or_else(|| base_query.to_string());
    let plan = fact_projection(&view_query, false).unwrap_or_default();
    let base_relation_sql = extract_base_relation_sql(&view_query, &plan);
    let dimension_exprs = dimension_expressions(&plan.items, plan.column.as_deref(), &measures);
    let group_by_cols = extract_view_group_by_cols(&view_query);
    let measure_view = MeasureView {
        view_name: view_name.to_string(),
        measures,
        base_query: base_query.to_string(),
        metadata_query_sql: None,
        base_table,
        base_relation_sql,
        projected_fact_id: None,
        retained_fact_id: plan.id,
        volatile_projection: false,
        dimension_exprs,
        group_by_cols,
    };

    restore_measure_view(measure_view);
}

pub fn get_measure_view(view_name: &str) -> Option<MeasureView> {
    let views = measure_views_snapshot();
    views
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(view_name))
        .map(|(_, view)| view.clone())
}

pub fn restore_measure_view(view: MeasureView) {
    write_measure_view(&view.view_name.clone(), Some(view));
}

pub fn clear_measure_views() {
    let mut views = MEASURE_VIEWS.lock().unwrap();
    views.clear();
}

pub fn drop_measure_view(view_name: &str) -> bool {
    let existed = get_measure_view(view_name).is_some();
    write_measure_view(view_name, None);
    existed
}

pub fn drop_measure_view_from_sql(sql: &str) -> bool {
    let name = match extract_drop_view_name(sql) {
        Some(name) => name,
        None => return false,
    };
    drop_measure_view(&name)
}

pub fn get_measure_aggregation(column_name: &str) -> Option<(String, String)> {
    let views = measure_views_snapshot();

    for (view_name, view) in views.iter() {
        for measure in &view.measures {
            if measure.column_name.eq_ignore_ascii_case(column_name) {
                if let Some(agg_fn) = extract_aggregation_function(&measure.expression) {
                    return Some((agg_fn, view_name.clone()));
                }
            }
        }
    }
    None
}

#[cfg(test)]
fn extract_group_by_columns(sql: &str) -> Vec<String> {
    group_by_columns(sql, false)
}

fn query_group_by_columns(sql: &str) -> Vec<String> {
    group_by_columns(sql, true)
}

fn group_by_columns(sql: &str, star_columns: bool) -> Vec<String> {
    if let Ok(info) = parser_ffi::parse_select(sql) {
        if info.has_group_by {
            if info.group_by_all {
                return select_dimension_columns(sql, star_columns);
            }
            if info.group_by_cols.is_empty() {
                return Vec::new();
            }
            let parser_group_by_cols: Vec<String> = info
                .group_by_cols
                .into_iter()
                .map(|c| c.trim().to_string())
                .filter(|c| !c.is_empty() && !c.chars().all(|ch| ch.is_ascii_digit()))
                .collect();

            if !parser_group_by_cols.is_empty() {
                return parser_group_by_cols;
            }
        }
    }

    let mut columns = Vec::new();

    let query = sql.trim().trim_end_matches(';').trim();
    if let Some(group_by_pos) = find_top_level_keyword(query, "GROUP BY", 0) {
        let start = advance_after_group_by(query, group_by_pos)
            .unwrap_or_else(|| group_by_pos + "GROUP BY".len());
        let end = find_first_top_level_keyword(
            query,
            start,
            &["ORDER BY", "LIMIT", "HAVING", "QUALIFY", "WINDOW", "UNION", "INTERSECT", "EXCEPT"],
        )
        .unwrap_or(query.len());

        let group_by_content = query[start..end].trim();

        // The complete statement may contain legacy AT syntax that DuckDB
        // cannot parse. Parse just this clause so comment trivia never becomes
        // part of a dimension inserted into a generated correlation predicate.
        let group_by_query = format!("SELECT 1 GROUP BY {group_by_content}\n");
        if let Ok(info) = parser_ffi::parse_select(&group_by_query) {
            if info.group_by_all {
                return select_dimension_columns(sql, star_columns);
            }
            let parsed_columns: Vec<String> = info.group_by_cols.into_iter()
                .map(|column| column.trim().to_string())
                .filter(|column| !column.is_empty() && !column.chars().all(|ch| ch.is_ascii_digit()))
                .collect();
            if !parsed_columns.is_empty() {
                return parsed_columns;
            }
        }

        for part in group_by_content.split(',') {
            let col = part.trim();
            if !col.is_empty() && !col.chars().all(|c| c.is_ascii_digit()) {
                columns.push(col.to_string());
            }
        }
    }

    // If no GROUP BY, infer dimension columns from SELECT (non-AGGREGATE columns)
    if columns.is_empty() {
        columns = select_dimension_columns(sql, star_columns);
    }

    columns
}

/// Check if a SQL expression is a literal constant (integer, float, string, NULL, TRUE, FALSE,
/// or typed literals like DATE '...', TIMESTAMP '...', INTERVAL '...').
/// These should not be included in GROUP BY since they are not dimension columns.
fn is_literal_constant(expr: &str) -> bool {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return false;
    }

    let upper = trimmed.to_uppercase();

    // NULL, TRUE, FALSE
    if upper == "NULL" || upper == "TRUE" || upper == "FALSE" {
        return true;
    }

    // String literal: starts and ends with single quote
    if trimmed.starts_with('\'') && trimmed.ends_with('\'') && trimmed.len() >= 2 {
        return true;
    }

    // Typed literals: DATE '...', TIMESTAMP '...', INTERVAL '...', TIME '...'
    for prefix in &["DATE ", "TIMESTAMP ", "INTERVAL ", "TIME "] {
        if upper.starts_with(prefix) {
            let rest = trimmed[prefix.len()..].trim();
            if rest.starts_with('\'') && rest.ends_with('\'') {
                return true;
            }
        }
    }

    // Numeric: integer or float (possibly negative)
    let numeric_part = if trimmed.starts_with('-') || trimmed.starts_with('+') {
        &trimmed[1..]
    } else {
        trimmed
    };

    if !numeric_part.is_empty() {
        let mut saw_dot = false;
        let is_numeric = numeric_part.chars().all(|c| {
            if c == '.' && !saw_dot {
                saw_dot = true;
                true
            } else {
                c.is_ascii_digit()
            }
        });
        // Must have at least one digit (not just "." or "-")
        if is_numeric && numeric_part.chars().any(|c| c.is_ascii_digit()) {
            return true;
        }
    }

    false
}

fn remove_measure_view_case_insensitive(
    views: &mut HashMap<String, MeasureView>,
    view_name: &str,
) -> bool {
    let key = views
        .keys()
        .find(|name| name.eq_ignore_ascii_case(view_name))
        .cloned();
    if let Some(key) = key {
        views.remove(&key);
        return true;
    }
    false
}

/// Extract non-AGGREGATE columns from SELECT clause to use as implicit GROUP BY columns
fn looks_like_sql_aggregate_expr(expr: &str) -> bool {
    // Prefer parser-backed detection when parser FFI is available.
    let parsed = std::panic::catch_unwind(|| parser_ffi::parse_expression(expr))
        .ok()
        .and_then(|result| result.ok());
    if let Some(info) = parsed {
        if info.is_aggregate {
            return true;
        }
    }

    // Fallback heuristic for environments where parser FFI is unavailable.
    let upper = expr.to_uppercase();
    [
        "COUNT(",
        "COUNT_STAR(",
        "SUM(",
        "AVG(",
        "MIN(",
        "MAX(",
        "ANY_VALUE(",
        "STRING_AGG(",
        "ARRAY_AGG(",
        "LIST(",
        "FIRST(",
        "LAST(",
        "MEDIAN(",
        "MODE(",
        "STDDEV(",
        "STDDEV_POP(",
        "STDDEV_SAMP(",
        "VAR_POP(",
        "VAR_SAMP(",
        "VARIANCE(",
        "QUANTILE(",
        "QUANTILE_CONT(",
        "QUANTILE_DISC(",
        "PERCENTILE_CONT(",
        "PERCENTILE_DISC(",
        "BOOL_AND(",
        "BOOL_OR(",
        "BIT_AND(",
        "BIT_OR(",
        "BIT_XOR(",
    ]
    .iter()
    .any(|pattern| upper.contains(pattern))
}

fn extract_dimension_columns_from_select(sql: &str) -> Vec<String> {
    select_dimension_columns(sql, false)
}

/// Dimensions of the querying SELECT, including the columns of a projection
/// star when the parser could list them. A view definition keeps its star
/// opaque, so it goes through `extract_dimension_columns_from_select`.
fn query_dimension_columns(sql: &str) -> Vec<String> {
    select_dimension_columns(sql, true)
}

fn select_dimension_columns(sql: &str, star_columns: bool) -> Vec<String> {
    if let Ok(info) = parser_ffi::parse_select(sql) {
        if info.native_parsed {
            return info.items.into_iter()
                .filter(|item| !item.contains_window && ((!item.is_aggregate && !item.is_measure_ref)
                    || (star_columns && item.is_measure_ref)))
                .filter(|item| !item.is_star || (star_columns && item.reference_column.is_some()))
                .filter(|item| !item.parameter_scalar && !is_literal_constant(&item.expression_sql))
                .flat_map(|item| {
                    if item.is_measure_ref {
                        // After measure lowering, unwrapped column leaves in
                        // a mixed expression (e.g. rate * revenue) are keys.
                        return info.at_references.iter()
                            .filter(|r| !r.star && !r.outer_capture && r.replacement.is_none() &&
                                r.start_pos >= item.start_pos && r.end_pos <= item.end_pos)
                            .filter_map(|r| sql.get(r.start_pos as usize..r.end_pos as usize))
                            .map(str::to_string)
                            .chain(item.subquery_dimensions)
                            .collect();
                    }
                    if item.contains_subquery {
                        // DuckDB cannot GROUP BY a subquery expression. Group
                        // its outer dependencies; independent subqueries add none.
                        return item.subquery_dimensions;
                    }
                    // Preserve the caller's expression spelling. DuckDB's
                    // rendering adds parentheses around binary operators,
                    // which must not change the lowerer's alias decisions.
                    vec![sql.get(item.start_pos as usize..item.end_pos as usize)
                        .filter(|expression| !expression.is_empty())
                        .unwrap_or(&item.expression_sql)
                        .to_string()]
                })
                .collect();
        }
    }
    let mut columns = Vec::new();

    let query = sql.trim().trim_end_matches(';').trim();
    let select_pos = match find_top_level_keyword(query, "SELECT", 0) {
        Some(pos) => pos,
        None => return columns,
    };
    let from_pos = match find_top_level_keyword(query, "FROM", select_pos) {
        Some(pos) => pos,
        None => return columns,
    };

    let select_start = select_pos + "SELECT".len();
    if select_start >= from_pos {
        return columns;
    }

    let select_content = &query[select_start..from_pos];

    // Split by comma, but be careful about nested parens
    let mut depth = 0;
    let mut current = String::new();
    let mut items = Vec::new();

    for c in select_content.chars() {
        match c {
            '(' => {
                depth += 1;
                current.push(c);
            }
            ')' => {
                depth -= 1;
                current.push(c);
            }
            ',' if depth == 0 => {
                items.push(current.trim().to_string());
                current = String::new();
            }
            _ => current.push(c),
        }
    }
    if !current.trim().is_empty() {
        items.push(current.trim().to_string());
    }

    // An expression over an aggregate's alias, such as `r / o`, is computed
    // from those aggregates and is not a grouping dimension. An input column of
    // the same name takes precedence over the alias, as it does in DuckDB.
    let input_columns = extract_from_clause_info(sql)
        .primary_table
        .map(|table| source_dimension_names(&table.name))
        .unwrap_or_default();
    let aggregate_aliases: Vec<String> = items
        .iter()
        .filter_map(|item| {
            let (expression, alias) = split_item_expr_and_alias(item);
            if !has_aggregate_function(item) && !looks_like_sql_aggregate_expr(expression) {
                return None;
            }
            let alias = alias?.trim();
            let alias = if alias.len() > 2 && alias[..2].eq_ignore_ascii_case("AS") {
                alias[2..].trim()
            } else {
                alias
            };
            let name = normalize_dimension_key(alias);
            (!name.is_empty() && !input_columns.contains(&name)).then_some(name)
        })
        .collect();

    // Filter out AGGREGATE() calls, literal constants, and extract column names
    for item in items {
        if has_aggregate_function(&item) {
            continue;
        }
        // Handle SELECT aliases without truncating nested CAST(... AS ...).
        let (col, _) = split_item_expr_and_alias(&item);
        if looks_like_sql_aggregate_expr(col) {
            continue;
        }
        if aggregate_aliases.iter().any(|alias| expr_mentions_identifier(col, alias)) {
            continue;
        }
        if is_star_select_expression(col) {
            continue;
        }
        if !col.is_empty() && !is_literal_constant(col) {
            columns.push(col.to_string());
        }
    }

    columns
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    #[test]
    fn test_trailing_cte_comma_keeps_consumer_context() {
        let sql = "WITH step1 AS (SELECT region, AVG(amount) AS avg_amount FROM sales GROUP BY ALL), \
                   SELECT year, AGGREGATE(order_count) AS cnt FROM sales_v \
                   JOIN step1 USING (region) WHERE amount > avg_amount HAVING cnt >= 1";
        let context = aggregate_context_sql(sql);
        assert!(context.starts_with("SELECT year,"));
        assert_eq!(extract_group_by_columns(context), vec!["year"]);
    }

    #[test]
    fn test_cast_dimension_preserves_internal_as() {
        let dimensions = extract_dimension_columns_from_select(
            "SELECT year, AGGREGATE(revenue), CAST(0 AS VARCHAR) AS label FROM sales_v",
        );
        assert_eq!(dimensions, vec!["year", "CAST(0 AS VARCHAR)"]);
        assert!(is_expression_dim("region[1:2]"));
    }

    #[test]
    fn test_all_warning_respects_restored_visible_context() {
        let dimensions = HashSet::from(["region".to_string()]);
        assert!(warning_for_at_all_ungrouped_where("revenue",
            &[ContextModifier::AllGlobal, ContextModifier::Visible],
            Some("region = 'N'"), &[], &dimensions).is_none());
        assert!(warning_for_at_all_ungrouped_where("revenue",
            &[ContextModifier::Visible, ContextModifier::AllGlobal],
            Some("region = 'N'"), &[], &dimensions).is_some());
    }

    fn overlay_test_view(name: &str) -> MeasureView {
        MeasureView {
            view_name: name.to_string(),
            measures: vec![ViewMeasure {
                column_name: "total".to_string(),
                expression: "SUM(amount)".to_string(),
                is_decomposable: true,
            }],
            base_query: "SELECT SUM(amount) AS total FROM source".to_string(),
            metadata_query_sql: None,
            base_table: Some("source".to_string()),
            base_relation_sql: Some("source".to_string()),
            projected_fact_id: None,
            retained_fact_id: None,
            volatile_projection: false,
            dimension_exprs: HashMap::new(),
            group_by_cols: Vec::new(),
        }
    }

    #[test]
    #[serial]
    fn test_definition_namespaces_are_isolated_and_nested() {
        let name = "definition_namespace_view";
        restore_measure_view(overlay_test_view(name));
        push_measure_view_namespace();
        assert!(get_measure_view(name).is_none());
        let mut local = overlay_test_view(name);
        local.measures[0].expression = "SUM(amount * 2)".to_string();
        restore_measure_view(local);
        std::thread::spawn(move || {
            assert_eq!(get_measure_view(name).unwrap().measures[0].expression, "SUM(amount)");
        }).join().unwrap();
        push_measure_view_namespace();
        assert!(get_measure_view(name).is_none());
        pop_measure_view_namespace();
        assert_eq!(get_measure_view(name).unwrap().measures[0].expression, "SUM(amount * 2)");
        pop_measure_view_namespace();
        assert_eq!(get_measure_view(name).unwrap().measures[0].expression, "SUM(amount)");
        drop_measure_view(name);
    }

    #[test]
    #[serial]
    fn test_first_projection_measure_preserves_create_header() {
        let result = process_create_view(
            "CREATE VIEW first_projection AS SELECT SUM(amount) AS MEASURE total FROM source",
        );
        assert!(result.error.is_none());
        assert_eq!(result.measures[0].expression, "SUM(amount)");
        assert!(result.clean_sql.starts_with("CREATE VIEW first_projection AS SELECT NULL AS total"));
        drop_measure_view("first_projection");
    }

    #[test]
    #[serial]
    fn test_temporary_overlay_isolates_threads_and_preserves_permanent_updates() {
        let name = "overlay_thread_view";
        restore_measure_view(overlay_test_view(name));
        let mut temporary = get_measure_view(name).unwrap();
        temporary.measures[0].expression = "SUM(amount * 10)".to_string();
        push_measure_view_overlay();
        set_measure_view_overlay(name, Some(temporary));

        // The worker runs while the temporary entry remains active here.
        std::thread::spawn(move || {
            let mut permanent = get_measure_view(name).unwrap();
            assert_eq!(permanent.measures[0].expression, "SUM(amount)");
            permanent.measures[0].expression = "SUM(amount * 2)".to_string();
            restore_measure_view(permanent);
        }).join().unwrap();
        assert_eq!(get_measure_view(name).unwrap().measures[0].expression, "SUM(amount * 10)");
        assert!(known_measure_names().contains("total"));
        pop_measure_view_overlay();
        assert_eq!(get_measure_view(name).unwrap().measures[0].expression, "SUM(amount * 2)");
        drop_measure_view(name);
    }

    #[test]
    #[serial]
    fn test_temporary_overlay_nested_permanent_bypass_and_local_drop() {
        let name = "overlay_nested_view";
        restore_measure_view(overlay_test_view(name));
        let mut temporary = get_measure_view(name).unwrap();
        temporary.measures[0].expression = "SUM(amount * 10)".to_string();
        push_measure_view_overlay();
        set_measure_view_overlay(name, Some(temporary));
        push_measure_view_overlay();
        bypass_measure_view_overlay(name);
        assert_eq!(get_measure_view(name).unwrap().measures[0].expression, "SUM(amount)");
        pop_measure_view_overlay();
        assert_eq!(get_measure_view(name).unwrap().measures[0].expression, "SUM(amount * 10)");
        assert!(drop_measure_view(name));
        assert!(get_measure_view(name).is_none());
        pop_measure_view_overlay();
        assert!(get_measure_view(name).is_some());
        drop_measure_view(name);
    }

    #[test]
    fn test_group_by_keyword_scan_preserves_utf8_offsets() {
        assert!(!has_group_by_anywhere(
            "SELECT 'café', AGGREGATE(revenue) FROM sales_v"
        ));
        assert!(has_group_by_anywhere(
            "SELECT 'café', region FROM sales_v GROUP BY region"
        ));
        // Unicode uppercasing shortens the dotless i, shifting whitespace offsets.
        assert!(has_group_by_anywhere(
            "SELECT 'ı', region FROM sales_v group by region"
        ));
        assert!(!has_group_by_anywhere("SELECT éGROUP BY region"));
        assert!(!has_group_by_anywhere("SELECT GROUP BYé"));

        let sql = "SELECT 'café', region FROM sales_v GROUP BY region";
        assert_eq!(
            sql.find("GROUP BY"),
            find_top_level_keyword(sql, "GROUP BY", 0)
        );
    }

    #[test]
    fn test_has_as_measure() {
        assert!(has_as_measure(
            "CREATE VIEW foo AS SELECT SUM(x) AS MEASURE revenue FROM t"
        ));
        assert!(!has_as_measure(
            "CREATE VIEW foo AS SELECT SUM(x) AS revenue FROM t"
        ));
    }

    #[test]
    fn test_has_aggregate_function() {
        assert!(has_aggregate_function("SELECT AGGREGATE(revenue) FROM foo"));
        assert!(has_aggregate_function("SELECT AGGREGATE (revenue) FROM foo"));
        assert!(has_aggregate_function("SELECT \"AGGREGATE\"(revenue) FROM foo"));
        assert!(has_aggregate_function("SELECT schema.AGGREGATE(revenue) FROM foo"));
        assert!(has_aggregate_function(
            "SELECT \"schema\".\"AGGREGATE\" (revenue) FROM foo"
        ));
        assert!(!has_aggregate_function("SELECT $$AGGREGATE(revenue)$$ AS note"));
        assert!(!has_aggregate_function(
            "SELECT $tag$AGGREGATE(revenue) AT (ALL)$tag$ AS note"
        ));
        assert!(!has_aggregate_function("SELECT TOTAL_AGGREGATE(revenue) FROM foo"));
        assert!(!has_aggregate_function("SELECT \"TOTAL_AGGREGATE\"(revenue) FROM foo"));
        assert!(!has_aggregate_function("SELECT myaggregate(revenue) FROM foo"));
        assert!(!has_aggregate_function("SELECT SUM(amount) FROM foo"));
    }

    #[test]
    fn test_is_window_expression_variants() {
        assert!(is_window_expression("SUM(amount) OVER (PARTITION BY year)"));
        assert!(is_window_expression("SUM(amount)\nOVER\t(\nORDER BY year\n)"));
        assert!(is_window_expression("SUM(amount) OVER running_win"));
        assert!(is_window_expression("SUM(amount)/*x*/OVER/*y*/running_win"));
        assert!(is_window_expression("SUM(amount)OVER(ORDER BY year)"));

        assert!(!is_window_expression("OVER(amount)"));
        assert!(!is_window_expression("cover(amount)"));
        assert!(!is_window_expression("'SUM(amount) OVER (ORDER BY year)'"));
    }

    #[test]
    fn test_measure_grouping_matches_quoted_qualified_dimensions() {
        let outer = vec!["o.\"year\"".to_string(), "o.region".to_string(),
                         "o.\"Fiscal.year\"".to_string(), "o.unrelated".to_string()];
        let view = vec!["year".to_string(), "region".to_string(), "\"Fiscal.year\"".to_string()];
        assert_eq!(filter_group_by_cols_for_measure(&outer, &view, &HashMap::new()), outer[..3]);
    }

    #[test]
    fn test_measure_grouping_keeps_expressions_over_view_dimensions() {
        let outer = vec!["region[1:2]".to_string(), "year".to_string(),
                         "year::VARCHAR".to_string(), "upper(unrelated)".to_string()];
        let view = vec!["year".to_string(), "region".to_string()];
        assert_eq!(filter_group_by_cols_for_measure(&outer, &view, &HashMap::new()), outer[..3]);
    }

    #[test]
    fn test_extract_dimension_columns_ignores_aggregate_with_space() {
        let cols = extract_dimension_columns_from_select(
            "SELECT region, AGGREGATE (revenue) FROM sales_v",
        );
        assert_eq!(cols, vec!["region".to_string()]);

        let cols = extract_dimension_columns_from_select(
            "SELECT region, AGGREGATE (revenue) AT (ALL region) FROM sales_v",
        );
        assert_eq!(cols, vec!["region".to_string()]);

        let cols = extract_dimension_columns_from_select(
            "SELECT AGGREGATE (revenue) FROM sales_v",
        );
        assert!(cols.is_empty());
    }

    #[test]
    fn test_extract_dimension_columns_excludes_standard_aggregates() {
        let cols = extract_dimension_columns_from_select(
            "SELECT region, COUNT(*) AS c, SUM(amount) AS s, ANY_VALUE(flag) AS f FROM sales GROUP BY ROLLUP(region)",
        );
        assert_eq!(cols, vec!["region".to_string()]);
    }

    #[test]
    fn test_extract_dimension_columns_excludes_star() {
        let cols = extract_dimension_columns_from_select(
            "SELECT * FROM (SELECT AGGREGATE(revenue) AS revenue FROM sales_v) s",
        );
        assert!(cols.is_empty());

        let cols = extract_dimension_columns_from_select(
            "SELECT s.* FROM (SELECT AGGREGATE(revenue) AS revenue FROM sales_v) s",
        );
        assert!(cols.is_empty());
    }

    #[test]
    fn test_extract_dimension_columns_keeps_non_aggregate_suffix() {
        let cols = extract_dimension_columns_from_select(
            "SELECT region, TOTAL_AGGREGATE(revenue) FROM sales_v",
        );
        assert_eq!(
            cols,
            vec!["region".to_string(), "TOTAL_AGGREGATE(revenue)".to_string()]
        );
    }

    #[test]
    fn test_extract_dimension_columns_ignores_quoted_and_qualified_aggregate() {
        let cols = extract_dimension_columns_from_select(
            "SELECT region, \"AGGREGATE\"(revenue) FROM sales_v",
        );
        assert_eq!(cols, vec!["region".to_string()]);

        let cols = extract_dimension_columns_from_select(
            "SELECT region, schema.AGGREGATE(revenue) FROM sales_v",
        );
        assert_eq!(cols, vec!["region".to_string()]);
    }

    #[test]
    fn test_is_literal_constant() {
        // Integers
        assert!(is_literal_constant("1000"));
        assert!(is_literal_constant("0"));
        assert!(is_literal_constant("-1"));
        assert!(is_literal_constant("+42"));

        // Floats
        assert!(is_literal_constant("3.14"));
        assert!(is_literal_constant("-0.5"));
        assert!(is_literal_constant("100.0"));

        // String literals
        assert!(is_literal_constant("'hello'"));
        assert!(is_literal_constant("'it''s a test'"));

        // NULL, TRUE, FALSE (case insensitive)
        assert!(is_literal_constant("NULL"));
        assert!(is_literal_constant("null"));
        assert!(is_literal_constant("TRUE"));
        assert!(is_literal_constant("true"));
        assert!(is_literal_constant("FALSE"));
        assert!(is_literal_constant("false"));

        // Date/time literals
        assert!(is_literal_constant("DATE '2023-01-01'"));
        assert!(is_literal_constant("TIMESTAMP '2023-01-01 00:00:00'"));
        assert!(is_literal_constant("INTERVAL '1 day'"));
        assert!(is_literal_constant("TIME '12:00:00'"));

        // Not constants
        assert!(!is_literal_constant("year"));
        assert!(!is_literal_constant("region"));
        assert!(!is_literal_constant("UPPER(region)"));
        assert!(!is_literal_constant("year + 1"));
        assert!(!is_literal_constant(""));
        assert!(!is_literal_constant("SUM(amount)"));
    }

    #[test]
    fn test_extract_dimension_columns_skips_literal_constants() {
        // Integer constant only
        let cols = extract_dimension_columns_from_select(
            "SELECT 1000, AGGREGATE(revenue) FROM sales_v",
        );
        assert!(cols.is_empty());

        // String literal only
        let cols = extract_dimension_columns_from_select(
            "SELECT 'hello', AGGREGATE(revenue) FROM sales_v",
        );
        assert!(cols.is_empty());

        // Mixed: dimension + constant
        let cols = extract_dimension_columns_from_select(
            "SELECT year, 1000, AGGREGATE(revenue) FROM sales_v",
        );
        assert_eq!(cols, vec!["year".to_string()]);

        // NULL constant
        let cols = extract_dimension_columns_from_select(
            "SELECT NULL, AGGREGATE(revenue) FROM sales_v",
        );
        assert!(cols.is_empty());

        // Float constant
        let cols = extract_dimension_columns_from_select(
            "SELECT 3.14, AGGREGATE(revenue) FROM sales_v",
        );
        assert!(cols.is_empty());

        // Negative integer
        let cols = extract_dimension_columns_from_select(
            "SELECT -1, AGGREGATE(revenue) FROM sales_v",
        );
        assert!(cols.is_empty());
    }

    #[test]
    #[serial]
    fn test_process_create_view_basic() {
        clear_measure_views();

        let sql =
            "CREATE VIEW orders_summary AS SELECT status, SUM(amount) AS MEASURE revenue FROM orders";
        let result = process_create_view(sql);

        assert!(result.is_measure_view);
        assert_eq!(result.view_name, Some("orders_summary".to_string()));
        assert_eq!(result.measures.len(), 1);
        assert_eq!(result.measures[0].column_name, "revenue");
        assert_eq!(result.measures[0].expression, "SUM(amount)");
        assert!(result.clean_sql.contains("AS revenue"));
        assert!(!result.clean_sql.contains("AS MEASURE"));
    }

    #[test]
    #[serial]
    fn test_process_create_view_sanitizes_non_ascii_comments() {
        clear_measure_views();

        let sql = r#"CREATE VIEW orders_comment AS
SELECT status, -- café
SUM(amount) AS MEASURE revenue /* 東京 */
FROM orders"#;
        let result = std::panic::catch_unwind(|| process_create_view(sql))
            .expect("non-ASCII comments must not panic");

        assert!(result.is_measure_view);
        assert!(result.error.is_none());
        assert_eq!(result.measures.len(), 1);
        assert_eq!(result.measures[0].column_name, "revenue");
        assert!(result.clean_sql.is_ascii());
        // Lowering replaces the measured expression and its leading comment.
        assert!(result.clean_sql.contains("NULL AS revenue"));
        assert!(result.clean_sql.contains("/*"));
        assert!(!result.clean_sql.contains("café"));
        assert!(!result.clean_sql.contains("東京"));
    }

    #[test]
    fn test_comment_sanitizer_preserves_non_comment_unicode() {
        let sql = "SELECT 'café -- literal', \"東京\" /* résumé */ FROM t -- 東京";
        let sanitized = sanitize_non_ascii_in_sql_comments(sql);

        assert!(sanitized.contains("'café -- literal'"));
        assert!(sanitized.contains("\"東京\""));
        assert!(!sanitized.contains("résumé"));
        assert!(!sanitized.ends_with("東京"));
        assert_eq!(sanitized.len(), sql.len());
    }

    #[test]
    fn test_comment_sanitizer_preserves_dollar_quoted_strings() {
        let sql = "SELECT $$-- café$$ AS label, $tag$/* 東京 */$tag$ AS note FROM t -- résumé";
        let sanitized = sanitize_non_ascii_in_sql_comments(sql);

        assert!(sanitized.contains("$$-- café$$"));
        assert!(sanitized.contains("$tag$/* 東京 */$tag$"));
        assert!(!sanitized.ends_with("résumé"));
        assert_eq!(sanitized.len(), sql.len());
    }

    #[test]
    fn test_comment_sanitizer_ignores_dollar_tags_inside_regular_strings() {
        let sql = "SELECT '$tag$' AS label FROM t -- $tag$ café";
        let sanitized = sanitize_non_ascii_in_sql_comments(sql);

        assert!(sanitized.contains("'$tag$'"));
        assert!(sanitized.contains("-- $tag$ caf"));
        assert!(!sanitized.ends_with("café"));
        assert!(sanitized.is_ascii());
        assert_eq!(sanitized.len(), sql.len());
    }

    #[test]
    fn test_comment_sanitizer_handles_comments_inside_list_brackets() {
        let sql = "SELECT [1, /* 東京 */ 2] AS xs FROM t -- résumé";
        let sanitized = sanitize_non_ascii_in_sql_comments(sql);

        assert!(sanitized.contains("[1, /*"));
        assert!(!sanitized.contains("東京"));
        assert!(!sanitized.ends_with("résumé"));
        assert!(sanitized.is_ascii());
        assert_eq!(sanitized.len(), sql.len());
    }

    #[test]
    fn test_comment_sanitizer_handles_quotes_inside_list_brackets() {
        let sql = "SELECT [']'] AS xs FROM t -- 東京";
        let sanitized = sanitize_non_ascii_in_sql_comments(sql);

        assert!(sanitized.contains("[']']"));
        assert!(!sanitized.ends_with("東京"));
        assert!(sanitized.is_ascii());
        assert_eq!(sanitized.len(), sql.len());
    }

    #[test]
    fn test_comment_sanitizer_handles_escape_string_quotes() {
        let sql = "SELECT E'can\\'t' AS label FROM sales -- 東京";
        let sanitized = sanitize_non_ascii_in_sql_comments(sql);

        assert!(sanitized.contains("E'can\\'t'"));
        assert!(!sanitized.ends_with("東京"));
        assert!(sanitized.is_ascii());
        assert_eq!(sanitized.len(), sql.len());
    }

    #[test]
    fn test_comment_sanitizer_handles_nested_block_comments() {
        let sql = "SELECT 1 /* outer /* inner */ 東京 */ FROM t -- résumé";
        let sanitized = sanitize_non_ascii_in_sql_comments(sql);

        assert!(sanitized.contains("/* outer /* inner */"));
        assert!(!sanitized.contains("東京"));
        assert!(!sanitized.ends_with("résumé"));
        assert!(sanitized.is_ascii());
        assert_eq!(sanitized.len(), sql.len());
    }

    #[test]
    fn test_comment_sanitizer_preserves_bracket_quoted_identifiers() {
        let sql = "SELECT [東京] FROM t -- résumé";
        let sanitized = sanitize_non_ascii_in_sql_comments(sql);

        assert!(sanitized.contains("[東京]"));
        assert!(!sanitized.ends_with("résumé"));
        assert_eq!(sanitized.len(), sql.len());
    }

    #[test]
    #[serial]
    fn test_process_create_view_case_expression() {
        clear_measure_views();

        let sql = "CREATE VIEW v AS SELECT year, CASE WHEN SUM(x) > 100 THEN 1 ELSE 0 END AS MEASURE flag FROM t GROUP BY year";
        let result = process_create_view(sql);

        eprintln!("Result: {result:?}");
        eprintln!("Measures: {:?}", result.measures);
        assert!(result.is_measure_view);
        assert_eq!(result.measures.len(), 1);
        assert_eq!(result.measures[0].column_name, "flag");
        assert_eq!(
            result.measures[0].expression,
            "CASE WHEN SUM(x) > 100 THEN 1 ELSE 0 END"
        );

        // Now test that AGGREGATE(flag) works
        let query_sql = "SELECT year, AGGREGATE(flag) FROM v GROUP BY year";
        let expand_result = std::panic::catch_unwind(|| expand_aggregate(query_sql))
            .unwrap_or_else(|_| expand_aggregate_with_at(query_sql));
        eprintln!("Expand result: {expand_result:?}");
        // This should have expanded AGGREGATE(flag) to something
        assert!(expand_result.had_aggregate);
    }

    #[test]
    #[serial]
    fn test_process_create_view_derived_measure() {
        clear_measure_views();

        // Create view with base measures and a derived measure
        let sql = "CREATE VIEW financials_v AS SELECT year, SUM(revenue) AS MEASURE revenue, SUM(cost) AS MEASURE cost, revenue - cost AS MEASURE profit FROM financials GROUP BY year";
        let result = process_create_view(sql);

        eprintln!("Clean SQL: {}", result.clean_sql);
        eprintln!("Measures: {:?}", result.measures);

        assert!(result.is_measure_view);
        assert_eq!(result.measures.len(), 3);

        // Check base measures
        assert_eq!(result.measures[0].column_name, "revenue");
        assert_eq!(result.measures[0].expression, "SUM(revenue)");
        assert_eq!(result.measures[1].column_name, "cost");
        assert_eq!(result.measures[1].expression, "SUM(cost)");

        // Check derived measure
        assert_eq!(result.measures[2].column_name, "profit");
        assert_eq!(result.measures[2].expression, "(SUM(revenue)) - (SUM(cost))");

        // Every virtual measure keeps a bindable column placeholder, including
        // derived measures; their expressions are evaluated during expansion.
        assert!(result.clean_sql.contains("NULL AS revenue"));
        assert!(result.clean_sql.contains("NULL AS cost"));
        assert!(result.clean_sql.contains("NULL AS profit"));
        assert!(!result.clean_sql.contains("revenue - cost"));
    }

    #[test]
    fn test_extract_measures_named_window_measure() {
        let sql = r#"CREATE VIEW sales_window_v AS
SELECT
    year,
    SUM(amount)
    OVER win AS MEASURE running_total
FROM sales
WINDOW win AS (ORDER BY year)"#;
        let (clean_sql, measures, view_name, _) = extract_measures_from_sql(sql).unwrap();

        assert_eq!(view_name, Some("sales_window_v".to_string()));
        assert_eq!(measures.len(), 1);
        assert_eq!(measures[0].column_name, "running_total");
        assert!(!measures[0].is_decomposable);
        assert!(!clean_sql.contains("NULL AS running_total"));
        assert!(clean_sql.contains("AS running_total"));
    }

    #[test]
    #[serial]
    fn test_process_create_view_without_group_by() {
        clear_measure_views();

        // Per the paper, views can define measures without GROUP BY
        let sql = r#"CREATE VIEW orders_extended AS
SELECT
    id,
    product,
    region,
    amount,
    SUM(amount) AS MEASURE revenue
FROM orders"#;
        let result = process_create_view(sql);

        eprintln!("is_measure_view: {}", result.is_measure_view);
        eprintln!("clean_sql: {}", result.clean_sql);
        eprintln!("measures: {:?}", result.measures);

        assert!(result.is_measure_view);
        assert_eq!(result.measures.len(), 1);
        assert_eq!(result.measures[0].column_name, "revenue");
        // The clean_sql should NOT contain the measure column at all for no-groupby views
        // because it can't be evaluated without a GROUP BY
    }

    #[test]
    fn test_has_at_syntax() {
        assert!(has_at_syntax(
            "SELECT AGGREGATE(revenue) AT (ALL status) FROM orders"
        ));
        assert!(!has_at_syntax("SELECT AGGREGATE(revenue) FROM orders"));
    }

    #[test]
    fn test_parse_at_modifier_all() {
        let result = parse_at_modifier("ALL status").unwrap();
        assert_eq!(result, ContextModifier::All("status".to_string()));
    }

    #[test]
    fn test_parse_at_modifier_set() {
        let result = parse_at_modifier("SET month = month - 1").unwrap();
        assert_eq!(
            result,
            ContextModifier::Set("month".to_string(), "month - 1".to_string())
        );
    }

    #[test]
    fn test_parse_at_modifier_where() {
        let result = parse_at_modifier("WHERE region = 'US'").unwrap();
        assert_eq!(result, ContextModifier::Where("region = 'US'".to_string()));
    }

    #[test]
    fn test_parse_at_modifier_where_strips_qualifier() {
        let result = parse_at_modifier("WHERE sales.region = 'US'").unwrap();
        assert_eq!(result, ContextModifier::Where("region = 'US'".to_string()));
    }

    #[test]
    fn test_extract_aggregate_with_at() {
        let sql = "SELECT status, AGGREGATE(revenue) AT (ALL status) FROM orders";
        let results = extract_aggregate_with_at(sql);

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, "revenue");
        assert_eq!(results[0].1, ContextModifier::All("status".to_string()));
    }

    #[test]
    fn test_extract_aggregate_skips_dollar_quoted_literals() {
        assert!(extract_all_aggregate_calls(
            "SELECT $$AGGREGATE(revenue)$$ AS note"
        )
        .is_empty());
        assert!(extract_aggregate_with_at_full(
            "SELECT $tag$AGGREGATE(revenue) AT (ALL)$tag$ AS note"
        )
        .is_empty());

        let calls = extract_all_aggregate_calls(
            "SELECT AGGREGATE(revenue), $$AGGREGATE(cost)$$ FROM sales_v",
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "revenue");
    }

    #[test]
    fn test_expand_at_to_sql_all() {
        // With no group_by_cols, AT (ALL dim) acts like grand total
        let expanded = expand_at_to_sql(
            "revenue",
            "SUM",
            &ContextModifier::All("status".to_string()),
            "orders",
            None,
            None,
            &[],
        );
        assert_eq!(expanded, "(SELECT SUM(revenue) FROM orders)");

        // With group_by_cols, AT (ALL dim) generates correlated subquery
        let expanded2 = expand_at_to_sql(
            "revenue",
            "SUM",
            &ContextModifier::All("region".to_string()),
            "sales_v",
            Some("_outer"),
            None,
            &["year".to_string(), "region".to_string()],
        );
        assert_eq!(
            expanded2,
            "(SELECT SUM(revenue) FROM sales_v _inner WHERE _inner.year IS NOT DISTINCT FROM _outer.year)"
        );
    }

    #[test]
    fn test_expand_at_to_sql_where() {
        let expanded = expand_at_to_sql(
            "revenue",
            "SUM",
            &ContextModifier::Where("orders.region = 'US'".to_string()),
            "orders",
            None,
            None,
            &[],
        );
        assert_eq!(
            expanded,
            "(SELECT SUM(revenue) FROM orders WHERE region = 'US')"
        );
    }

    #[test]
    fn test_expand_at_to_sql_set() {
        // With outer alias for proper correlation
        let expanded = expand_at_to_sql(
            "revenue",
            "SUM",
            &ContextModifier::Set("year".to_string(), "year - 1".to_string()),
            "sales_yearly",
            Some("_outer"),
            None,
            &[],
        );
        assert_eq!(
            expanded,
            "(SELECT SUM(revenue) FROM sales_yearly _inner WHERE _inner.year IS NOT DISTINCT FROM _outer.year - 1)"
        );
    }

    #[test]
    fn test_qualify_outer_reference() {
        assert_eq!(
            qualify_outer_reference("year - 1", "sales", "year"),
            "sales.year - 1"
        );
        assert_eq!(
            qualify_outer_reference("year + month", "t", "year"),
            "t.year + month"
        );
    }

    #[test]
    fn test_qualify_outer_reference_quoted_identifiers() {
        assert_eq!(
            qualify_outer_reference(r#"("year" - 1) + other.year + "other" . "year""#, "sales", "year"),
            r#"(sales."year" - 1) + other.year + "other" . "year""#
        );
        assert_eq!(
            qualify_outer_reference(r#""年" + '年' + "年額""#, "t", "年"),
            r#"t."年" + '年' + "年額""#
        );
        assert_eq!(
            qualify_outer_reference(r#""a""b" + 'a"b'"#, "t", r#""a""b""#),
            r#"t."a""b" + 'a"b'"#
        );
        assert_eq!(
            qualify_outer_reference("year (created_at) + year + CAST(x AS year) + x::year + 'year''s'", "t", "year"),
            "year (created_at) + t.year + CAST(x AS year) + x::year + 'year''s'"
        );
    }

    #[test]
    fn test_set_expression_requires_grouped_dimension() {
        let sql =
            "SELECT region, AGGREGATE(revenue) AT (SET year = year - 1) FROM sales_v";
        let result = expand_aggregate_with_at(sql);
        assert!(result.error.is_some());
        let message = result.error.unwrap();
        assert!(message.contains("SET year = year - 1"));
        assert!(message.contains("GROUP BY"));
    }

    #[test]
    fn test_set_expression_allows_grouped_dimension() {
        let sql =
            "SELECT year, region, AGGREGATE(revenue) AT (SET year = year - 1) FROM sales_v";
        let result = expand_aggregate_with_at(sql);
        assert!(result.error.is_none());
    }

    #[test]
    fn test_set_constant_allows_ungrouped_dimension() {
        let sql =
            "SELECT region, AGGREGATE(revenue) AT (SET year = 2023) FROM sales_v";
        let result = expand_aggregate_with_at(sql);
        assert!(result.error.is_none());
    }

    #[test]
    fn test_set_string_literal_allows_ungrouped_dimension() {
        let sql =
            "SELECT year, AGGREGATE(revenue) AT (SET region = 'region') FROM sales_v";
        let result = expand_aggregate_with_at(sql);
        assert!(result.error.is_none());
    }

    #[test]
    fn test_set_expression_requires_matching_grouping_alias() {
        let sql = "SELECT c.year, AGGREGATE(revenue) AT (SET year = year - 1) \
                   FROM orders_v o JOIN calendar_v c ON o.year = c.year \
                   GROUP BY c.year";
        let result = expand_aggregate_with_at(sql);
        assert!(result.error.is_some());
        let message = result.error.unwrap();
        assert!(message.contains("SET year = year - 1"));
    }

    #[test]
    fn test_set_expression_allows_matching_grouping_alias() {
        let sql = "SELECT o.year, AGGREGATE(revenue) AT (SET year = year - 1) FROM sales_v o GROUP BY o.year";
        let result = expand_aggregate_with_at(sql);
        assert!(result.error.is_none());
    }

    #[test]
    fn test_at_all_warns_for_where_filter_on_ungrouped_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some("year = 2024"),
            &["region".to_string()],
            &source_dims,
        )
        .unwrap();
        assert!(warning.contains("AT (ALL ...)"));
        assert!(warning.contains("year"));
    }

    #[test]
    fn test_at_all_does_not_warn_when_where_filter_dimension_is_grouped() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some("year = 2024"),
            &["year".to_string(), "region".to_string()],
            &source_dims,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_warns_for_quoted_where_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some(r#""year" = 2024"#),
            &["region".to_string()],
            &source_dims,
        )
        .unwrap();
        assert!(warning.contains("year"));
    }

    #[test]
    fn test_at_all_warns_for_schema_qualified_source_filter() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let source_qualifiers = HashSet::from([normalize_identifier_name("sales_v")]);
        let warning = warning_for_at_all_ungrouped_where_with_qualifiers(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some("main.sales_v.year = 2024"),
            &["region".to_string()],
            &source_dims,
            &source_qualifiers,
        )
        .unwrap();
        assert!(warning.contains("year"));
    }

    #[test]
    fn test_at_all_top_level_cte_uses_main_select_grouping_context() {
        let sql = "WITH noop AS (SELECT 1) \
                   SELECT year, region, AGGREGATE(revenue) AT (ALL year) AS region_total \
                   FROM sales_v GROUP BY year, region";
        let context_sql = aggregate_context_sql(sql);
        let from_info = extract_from_clause_info(context_sql);

        assert!(context_sql.trim_start().starts_with("SELECT year, region"));
        assert_eq!(extract_group_by_columns(context_sql), vec!["year", "region"]);
        assert_eq!(
            from_info.primary_table.map(|table| table.name),
            Some("sales_v".to_string())
        );
    }

    #[test]
    fn test_at_all_top_level_cte_warns_for_main_select_where_filter() {
        let sql = "WITH noop AS (SELECT 1) \
                   SELECT region, AGGREGATE(revenue) AT (ALL region) AS total_revenue \
                   FROM sales_v WHERE year = 2024 GROUP BY region";
        let context_sql = aggregate_context_sql(sql);
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            extract_where_clause(context_sql).as_deref(),
            &extract_group_by_columns(context_sql),
            &source_dims,
        )
        .unwrap();

        assert!(context_sql.trim_start().starts_with("SELECT region"));
        assert!(warning.contains("year"));
    }

    #[test]
    fn test_at_all_ctas_with_uses_main_select_grouping_context() {
        let sql = "CREATE TABLE out AS WITH noop AS (SELECT 1) \
                   SELECT year, region, AGGREGATE(revenue) AT (ALL region) AS region_total \
                   FROM sales_v GROUP BY year, region";
        let context_sql = aggregate_context_sql(sql);

        assert!(context_sql.trim_start().starts_with("SELECT year, region"));
        assert!(context_sql.contains("FROM sales_v"));
        assert!(context_sql.contains("GROUP BY year, region"));
    }

    #[test]
    fn test_at_all_ctas_with_warns_for_main_select_where_filter() {
        let sql = "CREATE TABLE out AS WITH noop AS (SELECT 1) \
                   SELECT region, AGGREGATE(revenue) AT (ALL region) AS total_revenue \
                   FROM sales_v WHERE year = 2024 GROUP BY region";
        let context_sql = aggregate_context_sql(sql);
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            extract_where_clause(context_sql).as_deref(),
            &["region".to_string()],
            &source_dims,
        )
        .unwrap();

        assert!(context_sql.trim_start().starts_with("SELECT region"));
        assert!(warning.contains("year"));
    }

    #[test]
    fn insert_keeps_outer_grouping_after_scalar_measure_expansion() {
        let sql = "INSERT INTO dst (region, total) SELECT region, (SELECT SUM(x) FROM facts) \
                   FROM sales_v GROUP BY region";
        assert!(has_top_level_group_by(aggregate_context_sql(sql)));
        assert_eq!(extract_group_by_columns(aggregate_context_sql(sql)), vec!["region"]);
    }

    #[test]
    fn test_at_all_parenthesized_insert_warns_for_select_where_filter() {
        let sql = "INSERT INTO warning_insert_by_name_target BY NAME ( \
                   SELECT region, AGGREGATE(revenue) AT (ALL region) AS total_revenue \
                   FROM sales_v WHERE year = 2024 GROUP BY region \
                   )";
        let context_sql = aggregate_context_sql(sql);
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            extract_where_clause(context_sql).as_deref(),
            &extract_group_by_columns(context_sql),
            &source_dims,
        )
        .unwrap();

        assert!(context_sql.trim_start().starts_with("SELECT region"));
        assert!(warning.contains("year"));
    }

    #[test]
    fn test_at_all_parenthesized_insert_ignores_comment_parens_in_body() {
        let sql = "INSERT INTO warning_insert_by_name_target BY NAME ( \
                   SELECT region, AGGREGATE(revenue) AT (ALL region) AS total_revenue \
                   FROM sales_v /* ) */ WHERE year = 2024 GROUP BY region \
                   )";
        let context_sql = aggregate_context_sql(sql);
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let group_by_cols = vec!["region".to_string()];
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            extract_where_clause(context_sql).as_deref(),
            &group_by_cols,
            &source_dims,
        )
        .unwrap();

        assert!(context_sql.contains("WHERE year = 2024"));
        assert!(context_sql.contains("GROUP BY region"));
        assert!(warning.contains("year"));
    }

    #[test]
    fn test_at_all_warns_for_date_where_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("date"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some("date = DATE '2023-01-01'"),
            &["region".to_string()],
            &source_dims,
        )
        .unwrap();
        assert!(warning.contains("date"));
    }

    #[test]
    fn test_at_all_ignores_where_filter_line_comment_identifiers() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some("TRUE -- year"),
            &["region".to_string()],
            &source_dims,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_ignores_where_filter_dollar_quoted_literals() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some("$tag$year$tag$ = $tag$year$tag$"),
            &["region".to_string()],
            &source_dims,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_ignores_at_where_block_comment_identifiers() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[
                ContextModifier::All("region".to_string()),
                ContextModifier::Where("1 = 1 /* year */".to_string()),
            ],
            Some("year = 2024"),
            &["region".to_string()],
            &source_dims,
        )
        .unwrap();
        assert!(warning.contains("year"));
    }

    #[test]
    fn test_at_all_ignores_where_filter_subquery_identifiers() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some("EXISTS (/* calendar */ SELECT 1 FROM calendar c WHERE c.year = 2024)"),
            &["region".to_string()],
            &source_dims,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_warns_for_source_qualified_where_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let source_qualifiers = HashSet::from([
            normalize_identifier_name("sales_v"),
            normalize_identifier_name("s"),
        ]);
        let warning = warning_for_at_all_ungrouped_where_with_qualifiers(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some("s.year = 2024"),
            &["region".to_string()],
            &source_dims,
            &source_qualifiers,
        )
        .unwrap();
        assert!(warning.contains("year"));
    }

    #[test]
    fn test_at_all_ignores_non_source_qualified_where_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let source_qualifiers = HashSet::from([
            normalize_identifier_name("sales_v"),
            normalize_identifier_name("s"),
        ]);
        let warning = warning_for_at_all_ungrouped_where_with_qualifiers(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some("c.year = 2024"),
            &["region".to_string()],
            &source_dims,
            &source_qualifiers,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_ignores_non_source_quoted_qualified_where_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let source_qualifiers = HashSet::from([
            normalize_identifier_name("sales_v"),
            normalize_identifier_name("s"),
        ]);
        let warning = warning_for_at_all_ungrouped_where_with_qualifiers(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some(r#"c."year" = 2024"#),
            &["region".to_string()],
            &source_dims,
            &source_qualifiers,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_ignores_non_source_three_part_qualified_where_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let source_qualifiers = HashSet::from([
            normalize_identifier_name("sales_v"),
            normalize_identifier_name("s"),
        ]);
        let warning = warning_for_at_all_ungrouped_where_with_qualifiers(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some("main.calendar.year = 2023"),
            &["region".to_string()],
            &source_dims,
            &source_qualifiers,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_ignores_interval_unit_as_where_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
            normalize_identifier_name("dt"),
        ]);
        let source_qualifiers = HashSet::from([
            normalize_identifier_name("sales_v"),
            normalize_identifier_name("s"),
        ]);
        let warning = warning_for_at_all_ungrouped_where_with_qualifiers(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some("c.dt >= CURRENT_DATE - INTERVAL '1' YEAR"),
            &["region".to_string()],
            &source_dims,
            &source_qualifiers,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_interval_unit_does_not_encode_dropped_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
            normalize_identifier_name("dt"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[
                ContextModifier::All("region".to_string()),
                ContextModifier::Where("dt >= CURRENT_DATE - INTERVAL '1' YEAR".to_string()),
            ],
            Some("year = 2024"),
            &["region".to_string()],
            &source_dims,
        )
        .unwrap();
        assert!(warning.contains("year"));
    }

    #[test]
    fn test_at_all_ignores_extract_date_part_as_where_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
            normalize_identifier_name("dt"),
        ]);
        let source_qualifiers = HashSet::from([
            normalize_identifier_name("sales_v"),
            normalize_identifier_name("s"),
        ]);
        let warning = warning_for_at_all_ungrouped_where_with_qualifiers(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some("EXTRACT(YEAR FROM c.dt) = 2024"),
            &["region".to_string()],
            &source_dims,
            &source_qualifiers,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_extract_date_part_does_not_encode_dropped_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
            normalize_identifier_name("dt"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[
                ContextModifier::All("region".to_string()),
                ContextModifier::Where("EXTRACT(YEAR FROM dt) = 2024".to_string()),
            ],
            Some("year = 2024"),
            &["region".to_string()],
            &source_dims,
        )
        .unwrap();
        assert!(warning.contains("year"));
    }

    #[test]
    fn test_at_all_ignores_cast_target_type_as_where_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("date"),
            normalize_identifier_name("region"),
            normalize_identifier_name("dt"),
        ]);
        let source_qualifiers = HashSet::from([
            normalize_identifier_name("sales_v"),
            normalize_identifier_name("s"),
        ]);
        let warning = warning_for_at_all_ungrouped_where_with_qualifiers(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some("CAST(c.dt AS DATE) = DATE '2023-01-01'"),
            &["region".to_string()],
            &source_dims,
            &source_qualifiers,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_ignores_postgres_cast_target_type_as_where_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("date"),
            normalize_identifier_name("region"),
            normalize_identifier_name("dt"),
        ]);
        let source_qualifiers = HashSet::from([
            normalize_identifier_name("sales_v"),
            normalize_identifier_name("s"),
        ]);
        let warning = warning_for_at_all_ungrouped_where_with_qualifiers(
            "revenue",
            &[ContextModifier::All("region".to_string())],
            Some("c.dt::DATE = DATE '2023-01-01'"),
            &["region".to_string()],
            &source_dims,
            &source_qualifiers,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_cast_target_does_not_encode_dropped_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("date"),
            normalize_identifier_name("region"),
            normalize_identifier_name("dt"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[
                ContextModifier::All("region".to_string()),
                ContextModifier::Where("CAST(dt AS DATE) = DATE '2023-01-01'".to_string()),
            ],
            Some("date = DATE '2023-01-01'"),
            &["region".to_string()],
            &source_dims,
        )
        .unwrap();
        assert!(warning.contains("date"));
    }

    #[test]
    fn test_at_all_does_not_warn_when_at_where_encodes_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[
                ContextModifier::All("region".to_string()),
                ContextModifier::Where("year = 2024".to_string()),
            ],
            Some("year = 2024"),
            &["region".to_string()],
            &source_dims,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_warns_when_filter_only_in_overwritten_at_where() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
            normalize_identifier_name("category"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[
                ContextModifier::All("region".to_string()),
                ContextModifier::Where("category = 'A'".to_string()),
                ContextModifier::Where("year = 2024".to_string()),
            ],
            Some("year = 2024"),
            &["region".to_string()],
            &source_dims,
        )
        .unwrap();
        assert!(warning.contains("year"));
    }

    #[test]
    fn test_at_all_does_not_warn_when_filter_in_effective_at_where() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
            normalize_identifier_name("category"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[
                ContextModifier::All("region".to_string()),
                ContextModifier::Where("year = 2024".to_string()),
                ContextModifier::Where("category = 'A'".to_string()),
            ],
            Some("year = 2024"),
            &["region".to_string()],
            &source_dims,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_does_not_warn_when_set_encodes_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[
                ContextModifier::All("region".to_string()),
                ContextModifier::Set("year".to_string(), "2024".to_string()),
            ],
            Some("year = 2024"),
            &["region".to_string()],
            &source_dims,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_does_not_warn_when_expression_set_encodes_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("order_date"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[
                ContextModifier::All("region".to_string()),
                ContextModifier::Set("MONTH(order_date)".to_string(), "2".to_string()),
            ],
            Some("MONTH(order_date) = 2"),
            &["region".to_string()],
            &source_dims,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_expression_set_does_not_encode_base_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("order_date"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[
                ContextModifier::All("region".to_string()),
                ContextModifier::Set("MONTH(order_date)".to_string(), "2".to_string()),
            ],
            Some("order_date = DATE '2023-02-10'"),
            &["region".to_string()],
            &source_dims,
        )
        .unwrap();
        assert!(warning.contains("order_date"));
    }

    #[test]
    fn test_at_all_expression_set_does_not_match_expression_only_in_comment() {
        let source_dims = HashSet::from([
            normalize_identifier_name("order_date"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[
                ContextModifier::All("region".to_string()),
                ContextModifier::Set("MONTH(order_date)".to_string(), "2".to_string()),
            ],
            Some("order_date = DATE '2023-02-10' /* MONTH(order_date) */"),
            &["region".to_string()],
            &source_dims,
        )
        .unwrap();
        assert!(warning.contains("order_date"));
    }

    #[test]
    fn test_at_all_expression_set_does_not_match_expression_only_in_dollar_quote() {
        let source_dims = HashSet::from([
            normalize_identifier_name("order_date"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[
                ContextModifier::All("region".to_string()),
                ContextModifier::Set("MONTH(order_date)".to_string(), "2".to_string()),
            ],
            Some("order_date = DATE '2023-02-10' AND $tag$MONTH(order_date)$tag$ = 'x'"),
            &["region".to_string()],
            &source_dims,
        )
        .unwrap();
        assert!(warning.contains("order_date"));
    }

    #[test]
    fn test_at_all_preserves_warning_through_fallback_expansion_result() {
        let mut result = AggregateExpandResult {
            had_aggregate: true,
            expanded_sql: "SELECT SUM(revenue) FROM sales_v".to_string(),
            error: None,
            warnings: vec!["existing warning".to_string()],
        };

        append_unique_warnings(
            &mut result,
            vec![
                "AT (ALL ...) dropped year".to_string(),
                "existing warning".to_string(),
            ],
        );

        assert_eq!(result.warnings.len(), 2);
        assert!(
            result
                .warnings
                .contains(&"AT (ALL ...) dropped year".to_string())
        );
    }

    #[test]
    fn test_at_all_does_not_warn_when_visible_preserves_outer_where() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[
                ContextModifier::All("region".to_string()),
                ContextModifier::Visible,
            ],
            Some("year = 2024"),
            &["region".to_string()],
            &source_dims,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_retains_visible_filters_when_other_dimension_is_set() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[
                ContextModifier::All("region".to_string()),
                ContextModifier::Visible,
                ContextModifier::Set("category".to_string(), "CURRENT(category)".to_string()),
            ],
            Some("year = 2024"),
            &["region".to_string()],
            &source_dims,
        );
        assert!(warning.is_none());
    }

    #[test]
    fn test_at_all_warns_when_grouped_filter_dimension_is_removed() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[ContextModifier::All("year".to_string())],
            Some("year = 2024"),
            &["year".to_string(), "region".to_string()],
            &source_dims,
        )
        .unwrap();
        assert!(warning.contains("year"));
    }

    #[test]
    fn test_at_all_global_warns_for_where_filter_dimension() {
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);
        let warning = warning_for_at_all_ungrouped_where(
            "revenue",
            &[ContextModifier::AllGlobal],
            Some("year = 2024"),
            &["region".to_string()],
            &source_dims,
        )
        .unwrap();
        assert!(warning.contains("year"));
    }

    #[test]
    fn test_extract_agg_function() {
        assert_eq!(extract_agg_function("SUM(amount)"), "SUM");
        assert_eq!(extract_agg_function("count(*)"), "COUNT");
        assert_eq!(extract_agg_function("AVG(price)"), "AVG");
    }

    #[test]
    fn test_extract_group_by_columns() {
        let sql = "SELECT status, AGGREGATE(revenue) FROM orders_summary GROUP BY status";
        let cols = extract_group_by_columns(sql);
        assert_eq!(cols, vec!["status".to_string()]);

        let sql2 = "SELECT status, region FROM t GROUP BY status, region ORDER BY status";
        let cols2 = extract_group_by_columns(sql2);
        assert_eq!(cols2, vec!["status".to_string(), "region".to_string()]);

        let sql3 = "SELECT status, AGGREGATE(revenue) FROM orders_summary GROUP BY 1";
        let cols3 = extract_group_by_columns(sql3);
        assert_eq!(cols3, vec!["status".to_string()]);

        let sql4 = "SELECT status, region, AGGREGATE(revenue) FROM orders_summary GROUP BY 1, 2";
        let cols4 = extract_group_by_columns(sql4);
        assert_eq!(cols4, vec!["status".to_string(), "region".to_string()]);
    }

    #[test]
    fn test_expand_curly_braces() {
        assert_eq!(
            expand_curly_braces("SELECT {revenue} FROM t"),
            "SELECT AGGREGATE(revenue) FROM t"
        );
    }

    #[test]
    fn test_measure_identifier_decoding() {
        for (sql, qualifier, name) in [
            ("Revenue", None, "revenue"),
            (r#""Rev""Enue""#, None, "rev\"enue"),
            (r#""net.revenue""#, None, "net.revenue"),
            (r#""v.name"."Rev""Enue""#, Some("v.name"), "rev\"enue"),
            (r#""""quoted""""#, None, "\"quoted\""),
            ("売上", None, "売上"),
            ("集計.売上", Some("集計"), "売上"),
            (r#"catalog.schema."v.name".Revenue"#, Some("v.name"), "revenue"),
            ("v /* qualifier */ . Revenue", Some("v"), "revenue"),
            ("[net.revenue]", None, "net.revenue"),
            ("`net``revenue`", None, "net`revenue"),
        ] {
            assert_eq!(
                parse_simple_measure_ref(sql),
                Some((qualifier.map(str::to_string), name.to_string())),
                "{sql}"
            );
            assert_eq!(strip_measure_qualifier(sql).to_ascii_lowercase(), name);
        }
        assert_eq!(normalize_identifier_name("rev\"enue"), "rev\"enue");
        assert_eq!(
            extract_last_qualified_identifier(r#"schema."view.with""quotes""#),
            Some("view.with\"quotes".to_string())
        );
    }

    #[test]
    fn context_dimensions_compare_each_identifier_in_the_path() {
        assert!(same_context_dimension(r#""Detail"."year""#, "detail.year"));
        assert!(!same_context_dimension("detail.year", "extra.year"));
        assert!(!same_context_dimension(r#""detail.year""#, "detail.year"));
        assert!(!same_context_dimension("first.detail.year", "second.detail.year"));
    }

    #[test]
    fn test_set_removes_canonical_quoted_dimension_correlation() {
        let groups = vec!["\"year\"".to_string()];
        let modifier = ContextModifier::Set("year".to_string(), "2022".to_string());
        assert_eq!(
            expand_at_to_sql("amount", "SUM", &modifier, "sales", Some("s"), None, &groups),
            "(SELECT SUM(amount) FROM sales _inner WHERE _inner.year IS NOT DISTINCT FROM 2022)"
        );
        assert_eq!(
            expand_at_to_sql("amount", "SUM", &ContextModifier::All("year".to_string()),
                "sales", Some("s"), None, &groups),
            "(SELECT SUM(amount) FROM sales)"
        );
        assert_eq!(
            expand_modifiers_to_sql("amount", "SUM", &[ContextModifier::Visible, modifier],
                "sales", Some("s"), None, &groups),
            "(SELECT SUM(amount) FROM sales _inner WHERE _inner.year IS NOT DISTINCT FROM 2022)"
        );
    }

    #[test]
    fn test_current_qualifier_preserves_quoted_aliases() {
        assert_eq!(qualify_current_dimension("\"year\"", Some("Outer alias")),
            "\"Outer alias\".\"year\"");
        assert_eq!(qualify_current_dimension("\"year\"", Some("\"Outer alias\"")),
            "\"Outer alias\".\"year\"");
        assert_eq!(qualify_current_dimension("v.\"year\"", Some("Outer alias")), "v.\"year\"");
    }

    #[test]
    fn test_measure_identifier_rejects_expressions_and_incomplete_references() {
        for sql in [
            "", "123", "revenue + 1", "sum(revenue)", "a b", "a..b", "a.",
            ".a", "a,b", "'revenue'", "\"unterminated", "a.\"unterminated",
            "\"revenue\"suffix", "revenue::int",
        ] {
            assert_eq!(parse_simple_measure_ref(sql), None, "{sql}");
            assert_eq!(extract_last_qualified_identifier(sql), None, "{sql}");
        }
    }

    #[test]
    fn test_curly_braces_preserve_sql_literals_and_trivia() {
        for sql in [
            "SELECT '{revenue}', 'it''s {revenue}'",
            r#"SELECT "{revenue}", "escaped""{revenue}""name""#,
            r"SELECT E'escaped\' {revenue}', E'\\{revenue}'",
            "SELECT $$ {revenue} $$, $tag$ {revenue} $tag$",
            "SELECT 1 -- {revenue}\n/* {revenue} */",
            "SELECT 1 /* outer /* nested */ {revenue} */",
            "SELECT {'revenue': 1}, {revenue: 1}, MAP {'revenue': 1}",
            "SELECT {}, {revenue, other}, {revenue + other}, {123}",
            "SELECT {revenue", "SELECT {revenue /* unfinished",
            "SELECT '{revenue}", "SELECT $$ {revenue}",
            "SELECT '日本語', café FROM t",
        ] {
            assert!(!has_curly_brace_measure(sql), "{sql}");
            assert_eq!(expand_curly_braces(sql), sql);
        }
    }

    #[test]
    fn test_curly_braces_recognize_qualified_quoted_and_unicode_references() {
        for reference in [
            "revenue", "v.revenue", "schema.v.revenue", "売上", "v.売上",
            r#""net revenue""#, r#""view"."net""revenue""#,
            " /* dimension */ v /* qualifier */ . revenue ",
        ] {
            let sql = format!("SELECT '日本語', {{{reference}}} AT (ALL) FROM t");
            assert!(has_curly_brace_measure(&sql), "{sql}");
            assert_eq!(
                expand_curly_braces(&sql),
                format!("SELECT '日本語', AGGREGATE({reference}) AT (ALL) FROM t")
            );
        }
    }

    #[test]
    fn test_curly_braces_expand_only_measure_references_in_mixed_sql() {
        let sql = "SELECT '{literal}', {revenue}, {'nested': {other}}, $$ {text} $$ /* {comment} */ FROM t";
        assert!(has_curly_brace_measure(sql));
        assert_eq!(
            expand_curly_braces(sql),
            "SELECT '{literal}', AGGREGATE(revenue), {'nested': AGGREGATE(other)}, $$ {text} $$ /* {comment} */ FROM t"
        );
    }

    #[test]
    #[ignore = "requires C++ parser FFI"]
    #[serial]
    fn test_rewrite_measure_at_refs() {
        clear_measure_views();
        store_measure_view(
            "sales_v",
            vec![ViewMeasure {
                column_name: "revenue".to_string(),
                expression: "SUM(amount)".to_string(),
                is_decomposable: true,
            }],
            "SELECT year, SUM(amount) AS revenue FROM sales GROUP BY year",
            Some("sales".to_string()),
        );

        let sql = "SELECT revenue AT (VISIBLE) FROM sales_v";
        let rewritten = rewrite_measure_at_refs(sql).unwrap();
        assert_eq!(rewritten, "SELECT AGGREGATE(revenue) AT (VISIBLE) FROM sales_v");
        assert!(has_measure_at_refs(sql));
    }

    #[test]
    #[serial]
    fn test_rewrite_measure_at_refs_skips_dollar_literals() {
        clear_measure_views();
        store_measure_view(
            "sales_v",
            vec![ViewMeasure {
                column_name: "revenue".to_string(),
                expression: "SUM(amount)".to_string(),
                is_decomposable: true,
            }],
            "SELECT year, SUM(amount) AS revenue FROM sales GROUP BY year",
            Some("sales".to_string()),
        );

        let sql = "INSERT INTO notes VALUES ($tag$revenue AT (ALL)$tag$)";
        assert_eq!(rewrite_measure_at_refs(sql).unwrap(), sql);
        assert!(!has_measure_at_refs(sql));
    }

    #[test]
    #[ignore = "requires C++ parser FFI"]
    #[serial]
    fn test_rewrite_implicit_measure_refs_uses_default_context() {
        clear_measure_views();
        store_measure_view(
            "sales_v",
            vec![ViewMeasure {
                column_name: "revenue".to_string(),
                expression: "SUM(amount)".to_string(),
                is_decomposable: true,
            }],
            "SELECT year, SUM(amount) AS revenue FROM sales GROUP BY year",
            Some("sales".to_string()),
        );

        let sql = "SELECT year, revenue FROM sales_v GROUP BY year";
        let rewritten = rewrite_implicit_measure_refs(sql, MeasureProjection::Evaluate);
        assert!(rewritten.contains("AGGREGATE(revenue) /*YARDSTICK_DEFAULT*/"));
    }

    #[test]
    fn test_rewrite_implicit_measure_refs_fallback_with_at_syntax() {
        let known_measures = HashSet::from([normalize_identifier_name("sumRevenue")]);
        let sql = "SELECT o.prodName, COUNT(*) AS c, o.sumRevenue AT (VISIBLE) AS rViz, o.sumRevenue AS r FROM paper_orders_v o GROUP BY ROLLUP(o.prodName)";
        let rewritten = rewrite_implicit_measure_refs_fallback(sql, &known_measures);

        assert!(rewritten.contains("o.sumRevenue AT (VISIBLE)"));
        assert!(rewritten.contains("AGGREGATE(o.sumRevenue) /*YARDSTICK_DEFAULT*/ AS r"));
    }

    #[test]
    fn test_has_implicit_measure_refs_fallback_ignores_count() {
        let known_measures = HashSet::from([normalize_identifier_name("sumRevenue")]);
        let sql = "SELECT o.prodName, COUNT(*) AS c, o.sumRevenue AT (VISIBLE) AS rViz, o.sumRevenue AS r FROM paper_orders_v o GROUP BY ROLLUP(o.prodName)";
        assert!(has_implicit_measure_refs_fallback(sql, &known_measures));

        let sql_no_plain_measure = "SELECT o.prodName, COUNT(*) AS c, o.sumRevenue AT (VISIBLE) AS rViz FROM paper_orders_v o GROUP BY ROLLUP(o.prodName)";
        assert!(!has_implicit_measure_refs_fallback(
            sql_no_plain_measure,
            &known_measures
        ));
    }

    #[test]
    fn test_extract_view_query_preserves_native_headers() {
        for header in [
            "CREATE/* header */VIEW v AS",
            "CREATE OR/* replacement */REPLACE TEMP VIEW v AS",
            "CREATE VIEW IF NOT EXISTS main.v AS",
            r#"CREATE VIEW "main"."quoted""view" AS"#,
            r#"CREATE VIEW main.v ("AS", other) AS"#,
        ] {
            let sql = format!("{header}/* query */SELECT year + 1 AS next_year FROM sales");
            assert_eq!(
                extract_view_query(&sql),
                Some("SELECT year + 1 AS next_year FROM sales".to_string()),
                "{sql}",
            );
        }
        assert_eq!(extract_view_query("CREATE TABLE v AS SELECT 1"), None);
    }

    #[test]
    fn test_extract_view_name() {
        assert_eq!(
            extract_view_name("CREATE VIEW foo AS SELECT 1"),
            Some("foo".to_string())
        );
        assert_eq!(
            extract_view_name("CREATE OR REPLACE VIEW bar AS SELECT 1"),
            Some("bar".to_string())
        );
        assert_eq!(
            extract_view_name("CREATE TEMP VIEW temp_foo AS SELECT 1"),
            Some("temp_foo".to_string())
        );
        assert_eq!(
            extract_view_name("CREATE OR REPLACE TEMPORARY VIEW temp_bar AS SELECT 1"),
            Some("temp_bar".to_string())
        );
        assert_eq!(
            extract_view_name("/* declaration */ CREATE VIEW catalog.schema.foo AS SELECT 1"),
            Some("foo".to_string())
        );
        assert_eq!(
            extract_view_name("-- declaration\nCREATE VIEW IF /* gap */ NOT EXISTS \"schema\".\"foo.bar\" (x) AS SELECT 1"),
            Some("foo.bar".to_string())
        );
        assert_eq!(
            extract_view_name("CREATE /* gap */ OR REPLACE VIEW \"foo\"\"bar\" AS SELECT 1"),
            Some("foo\"bar".to_string())
        );
    }

    #[test]
    #[serial]
    fn test_drop_measure_view_from_sql() {
        clear_measure_views();
        store_measure_view(
            "Orders_V",
            vec![ViewMeasure {
                column_name: "revenue".to_string(),
                expression: "SUM(amount)".to_string(),
                is_decomposable: true,
            }],
            "SELECT year, SUM(amount) AS revenue FROM orders GROUP BY year",
            Some("orders".to_string()),
        );

        assert!(get_measure_view("orders_v").is_some());
        assert!(get_measure_view("ORDERS_V").is_some());
        assert!(!drop_measure_view_from_sql(
            "DROP VIEW orders_v /* invalid tail */ extra"
        ));
        assert!(get_measure_view("orders_v").is_some());
        assert!(drop_measure_view_from_sql("DROP VIEW orders_v;"));
        assert!(get_measure_view("orders_v").is_none());

        store_measure_view(
            "sales_v",
            vec![ViewMeasure {
                column_name: "new_revenue".to_string(),
                expression: "SUM(new_amount)".to_string(),
                is_decomposable: true,
            }],
            "SELECT year, SUM(new_amount) AS new_revenue FROM sales GROUP BY year",
            Some("sales".to_string()),
        );
        restore_measure_view(MeasureView {
            view_name: "Sales_V".to_string(),
            measures: vec![ViewMeasure {
                column_name: "revenue".to_string(),
                expression: "SUM(amount)".to_string(),
                is_decomposable: true,
            }],
            base_query: "SELECT year, SUM(amount) AS revenue FROM sales GROUP BY year".to_string(),
            metadata_query_sql: None,
            base_table: Some("sales".to_string()),
            base_relation_sql: None,
            projected_fact_id: None,
            retained_fact_id: None,
            volatile_projection: false,
            dimension_exprs: HashMap::new(),
            group_by_cols: vec!["year".to_string()],
        });
        let restored = get_measure_view("sales_v").unwrap();
        assert_eq!(restored.view_name, "Sales_V");
        assert_eq!(restored.measures[0].column_name, "revenue");
        let views = measure_views_snapshot();
        assert!(views.contains_key("Sales_V"));
        assert!(!views.contains_key("sales_v"));
        drop(views);
        clear_measure_views();
    }

    #[test]
    fn test_extract_drop_view_name_variants() {
        assert_eq!(
            extract_drop_view_name("DROP VIEW IF EXISTS analytics.orders_v"),
            Some("orders_v".to_string())
        );
        assert_eq!(
            extract_drop_view_name("drop view if exists \"Analytics\".\"Order.View\""),
            Some("Order.View".to_string())
        );
        assert_eq!(
            extract_drop_view_name("DROP VIEW /* keep */ IF EXISTS [dbo].[Orders View]"),
            Some("Orders View".to_string())
        );
        assert_eq!(
            extract_drop_view_name("DROP VIEW orders_v CASCADE"),
            Some("orders_v".to_string())
        );
        assert_eq!(
            extract_drop_view_name("DROP VIEW orders_v RESTRICT;"),
            Some("orders_v".to_string())
        );
        assert_eq!(extract_drop_view_name("DROP VIEW orders_v extra"), None);
    }

    #[test]
    fn test_extract_base_relation_sql_with_cte() {
        let view_query = "WITH base AS (SELECT * FROM orders) \
                          SELECT year, COUNT(*) AS cnt FROM base GROUP BY year";
        let base_relation = extract_base_relation_sql(view_query, &fact_projection(view_query, false).unwrap()).unwrap();
        assert_eq!(
            base_relation,
            "WITH base AS (SELECT * FROM orders) SELECT * FROM base"
        );
    }

    #[test]
    fn test_extract_table_name_from_sql() {
        assert_eq!(
            extract_table_name_from_sql("SELECT * FROM orders"),
            Some("orders".to_string())
        );
        assert_eq!(
            extract_table_name_from_sql("SELECT a, b FROM sales_summary GROUP BY a"),
            Some("sales_summary".to_string())
        );
    }

    #[test]
    #[serial]
    fn test_expand_aggregate_with_at_set() {
        // Setup: register a measure view
        clear_measure_views();
        store_measure_view(
            "sales_yearly",
            vec![ViewMeasure {
                column_name: "revenue".to_string(),
                expression: "SUM(amount)".to_string(),
                is_decomposable: true,
            }],
            "SELECT year, SUM(amount) AS revenue FROM sales GROUP BY year",
            Some("sales".to_string()),
        );

        // Test AT (SET) expansion
        let sql = "SELECT year, AGGREGATE(revenue), AGGREGATE(revenue) AT (SET year = year - 1) AS prev_year FROM sales_yearly";
        let result = expand_aggregate_with_at(sql);

        eprintln!("Expanded SQL: {}", result.expanded_sql);
        assert!(result.had_aggregate);
        assert!(result.expanded_sql.contains("_outer"));
        assert!(result.expanded_sql.contains("_inner"));
    }

    #[test]
    #[serial]
    fn test_expand_aggregate_no_group_by() {
        // Test that queries without GROUP BY get implicit GROUP BY with dimension columns
        clear_measure_views();
        store_measure_view(
            "sales_v",
            vec![ViewMeasure {
                column_name: "revenue".to_string(),
                expression: "SUM(amount)".to_string(),
                is_decomposable: true,
            }],
            "SELECT year, region, SUM(amount) AS revenue FROM sales GROUP BY ALL",
            Some("sales".to_string()),
        );

        let sql = r#"SELECT year, region, AGGREGATE(revenue) AS revenue, AGGREGATE(revenue) AT (ALL region) AS year_total, AGGREGATE(revenue) / AGGREGATE(revenue) AT (ALL region) AS pct FROM sales_v"#;
        let result = expand_aggregate_with_at(sql);

        eprintln!("Expanded SQL: {}", result.expanded_sql);
        assert!(result.had_aggregate);
        // Should have GROUP BY with explicit columns (not GROUP BY ALL)
        let upper = result.expanded_sql.to_uppercase();
        assert!(upper.contains("GROUP BY"));
        assert!(upper.contains("YEAR"));
        assert!(upper.contains("REGION"));
        // Should correlate on year (not region, since AT ALL region removes it)
        assert!(result.expanded_sql.contains("_inner.year IS NOT DISTINCT FROM _outer.year"));
    }

    #[test]
    fn test_parse_current_in_expr() {
        assert_eq!(
            parse_current_in_expr("CURRENT year - 1"),
            "CURRENT year - 1"
        );
        assert_eq!(
            parse_current_in_expr("CURRENT year + CURRENT month"),
            "CURRENT year + CURRENT month"
        );
        assert_eq!(parse_current_in_expr("year - 1"), "year - 1");
    }

    #[test]
    fn test_parse_at_modifier_with_current() {
        let result = parse_at_modifier("SET year = CURRENT year - 1").unwrap();
        assert_eq!(
            result,
            ContextModifier::Set("year".to_string(), "CURRENT year - 1".to_string())
        );
    }

    #[test]
    fn test_resolve_current_in_expr_uses_null_when_unconstrained() {
        let resolved = resolve_current_in_expr(
            "CURRENT year - 1",
            &[String::from("region")],
            None,
            None,
        );
        assert_eq!(resolved, "NULL - 1");
    }

    #[test]
    fn test_resolve_current_in_expr_uses_dimension_when_grouped() {
        let resolved = resolve_current_in_expr(
            "CURRENT year - 1",
            &[String::from("year")],
            None,
            None,
        );
        assert_eq!(resolved, "year - 1");
    }

    #[test]
    fn test_resolve_current_in_expr_uses_dimension_when_where_constrained() {
        let resolved = resolve_current_in_expr(
            "CURRENT year - 1",
            &[],
            Some("year = 2024"),
            None,
        );
        assert_eq!(resolved, "year - 1");
    }

    #[test]
    fn test_chained_at_modifiers() {
        // Multiple ALL modifiers should combine to AllGlobal
        let sql = "SELECT AGGREGATE(revenue) AT (ALL year) AT (ALL region) FROM t";
        let results = extract_aggregate_with_at(sql);

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, ContextModifier::AllGlobal);
    }

    #[test]
    fn test_parse_at_modifier_all_global() {
        // The parser expects closing paren to distinguish AT (ALL) from AT (ALL dim)
        // Test via extract_aggregate_with_at instead
        let sql = "SELECT AGGREGATE(revenue) AT (ALL) FROM t";
        let results = extract_aggregate_with_at(sql);

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, ContextModifier::AllGlobal);
    }

    #[test]
    fn test_parse_at_modifier_visible() {
        let result = parse_at_modifier("VISIBLE").unwrap();
        assert_eq!(result, ContextModifier::Visible);
    }

    #[test]
    fn test_expand_at_to_sql_all_global() {
        let expanded = expand_at_to_sql(
            "revenue",
            "SUM",
            &ContextModifier::AllGlobal,
            "orders",
            None,
            None,
            &[],
        );
        assert_eq!(expanded, "(SELECT SUM(revenue) FROM orders)");
    }

    #[test]
    fn test_expand_at_to_sql_visible() {
        let expanded = expand_at_to_sql(
            "revenue",
            "SUM",
            &ContextModifier::Visible,
            "orders",
            None,
            None,
            &[],
        );
        // VISIBLE without outer_where returns simple aggregate
        assert_eq!(expanded, "SUM(revenue)");
    }

    #[test]
    fn test_expand_at_to_sql_visible_with_outer_where() {
        let expanded = expand_at_to_sql(
            "revenue",
            "SUM",
            &ContextModifier::Visible,
            "orders",
            None,
            Some("region = 'US'"),
            &[],
        );
        // VISIBLE with outer_where applies the WHERE clause
        assert_eq!(
            expanded,
            "(SELECT SUM(revenue) FROM orders WHERE region = 'US')"
        );
    }

    #[test]
    fn test_extract_where_clause() {
        let sql = "SELECT x FROM t WHERE region = 'US' GROUP BY x";
        assert_eq!(extract_where_clause(sql), Some("region = 'US'".to_string()));

        let sql2 = "SELECT x FROM t GROUP BY x";
        assert_eq!(extract_where_clause(sql2), None);

        let sql3 = "SELECT x FROM t WHERE a = 1 AND b = 2 ORDER BY x";
        assert_eq!(
            extract_where_clause(sql3),
            Some("a = 1 AND b = 2".to_string())
        );

        let sql4 = "SELECT $tag$WHERE year = 2023$tag$ AS note, region, \
                    AGGREGATE(revenue) AT (ALL region) FROM sales_v GROUP BY region";
        assert_eq!(extract_where_clause(sql4), None);
    }

    #[test]
    fn test_expand_modifiers_to_sql_chained_all() {
        // Chaining AT (ALL region) AT (ALL category) should correlate on remaining dims (year)
        let modifiers = vec![
            ContextModifier::All("region".to_string()),
            ContextModifier::All("category".to_string()),
        ];
        let group_by = vec![
            "year".to_string(),
            "region".to_string(),
            "category".to_string(),
        ];
        let expanded = expand_modifiers_to_sql(
            "revenue",
            "SUM",
            &modifiers,
            "sales_v",
            Some("_outer"),
            None,
            &group_by,
        );
        // Should correlate on year only (not grand total)
        assert_eq!(
            expanded,
            "(SELECT SUM(revenue) FROM sales_v _inner WHERE _inner.year IS NOT DISTINCT FROM _outer.year)"
        );
    }

    #[test]
    fn test_expand_modifiers_all_dims_removed() {
        // When all GROUP BY dimensions are removed, should produce grand total
        let modifiers = vec![
            ContextModifier::All("year".to_string()),
            ContextModifier::All("region".to_string()),
        ];
        let group_by = vec!["year".to_string(), "region".to_string()];
        let expanded = expand_modifiers_to_sql(
            "revenue", "SUM", &modifiers, "sales_v", None, None, &group_by,
        );
        assert_eq!(expanded, "(SELECT SUM(revenue) FROM sales_v)");
    }

    #[test]
    fn test_expand_modifiers_set_then_all() {
        // SET year = year - 1, then ALL year should produce grand total (SET is overridden)
        let modifiers = vec![
            ContextModifier::Set("year".to_string(), "year - 1".to_string()),
            ContextModifier::All("year".to_string()),
        ];
        let group_by = vec!["year".to_string()];
        let expanded = expand_modifiers_to_sql(
            "revenue",
            "SUM",
            &modifiers,
            "sales_v",
            Some("_outer"),
            None,
            &group_by,
        );
        // ALL year should override SET year, resulting in grand total
        assert_eq!(expanded, "(SELECT SUM(revenue) FROM sales_v)");
    }

    #[test]
    fn test_legacy_declaration_input_scopes() {
        // R38. These occurrences of y belong to the input relation, a
        // window name or a local query, even if y is also the output name.
        for formula in [
            "SUM(amount) FILTER (WHERE y=1)",
            "SUM(amount) FILTER (WHERE y = 'a ) AS MEASURE z,')",
            "SUM(amount) FILTER (WHERE y=1) OVER (PARTITION BY y ORDER BY amount)",
            "SUM(amount) OVER y",
            "CAST(SUM(amount) AS schema_name.y)",
            "percentile_cont(0.5) WITHIN GROUP (ORDER BY y)",
            "SUM(amount) + (SELECT max(y) FROM facts)",
        ] {
            let sql = format!("CREATE VIEW v AS SELECT {formula} AS MEASURE y FROM facts");
            let (_, measures, _, _) = extract_measures_from_sql(&sql)
                .unwrap_or_else(|error| panic!("{formula}: {error}"));
            assert_eq!(measures[0].expression, formula);
        }
        let (_, measures, _, _) = extract_measures_from_sql(
            r#"CREATE VIEW v AS SELECT
                SUM(amount) FILTER (WHERE y=1) AS MEASURE y,
                CAST(y AS INTEGER) AS MEASURE "integer",
                y::DECIMAL(10,2) AS MEASURE "decimal",
                y AT (ALL) AS MEASURE shifted
            FROM facts"#,
        ).unwrap();
        let filtered = "SUM(amount) FILTER (WHERE y=1)";
        assert_eq!(measures[1].expression, format!("CAST(({filtered}) AS INTEGER)"));
        assert_eq!(measures[2].expression, format!("({filtered})::DECIMAL(10,2)"));
        assert_eq!(measures[3].expression, format!("(AGGREGATE({filtered}) AT (ALL))"));
        let error = extract_measures_from_sql(
            "CREATE VIEW v AS SELECT SUM(amount) AS MEASURE m,
             AGGREGATE(m) FILTER (WHERE y=1) AS MEASURE f FROM facts",
        ).unwrap_err();
        assert!(error.to_string().contains("require the native frontend"));
    }

    #[test]
    fn test_legacy_set_scalar_select() {
        // R22. Without native scope metadata a source-free literal SELECT
        // still does not need the outer row.
        let depends = |expr: &str| has_row_dependent_set(
            &[ContextModifier::Set("y".into(), expr.into())], "SELECT 1 FROM facts",
        );
        assert!(!depends("(SELECT 2)"));
        assert!(depends("(SELECT facts.r)"));
    }

    #[test]
    fn test_legacy_declaration_references() {
        let (_, measures, _, _) = extract_measures_from_sql(
            r#"CREATE VIEW sales_v AS SELECT year,
                SUM(amount) AS MEASURE "Gross revenue",
                SUM(expense) AS MEASURE cost,
                "Gross revenue" - cost AS MEASURE profit,
                ROUND(profit / "Gross revenue", 2) AS MEASURE margin,
                CASE WHEN status = 'cost' THEN cost ELSE 0 END AS MEASURE guarded,
                SUM(cost) + cost AS MEASURE combined
            FROM sales"#,
        ).unwrap();
        assert_eq!(measures[2].expression, "(SUM(amount)) - (SUM(expense))");
        assert_eq!(measures[3].expression, "ROUND(((SUM(amount)) - (SUM(expense))) / (SUM(amount)), 2)");
        assert_eq!(measures[4].expression, "CASE WHEN status = 'cost' THEN (SUM(expense)) ELSE 0 END");
        assert_eq!(measures[5].expression, "SUM(cost) + (SUM(expense))");
        assert!(extract_measures_from_sql(
            "CREATE VIEW bad AS SELECT b AS MEASURE a, a AS MEASURE b FROM sales"
        ).is_err());
    }

    #[test]
    fn test_extract_table_and_alias() {
        // No alias
        assert_eq!(
            extract_table_and_alias_from_sql("SELECT * FROM orders"),
            Some(("orders".to_string(), None))
        );

        // With alias (no AS)
        assert_eq!(
            extract_table_and_alias_from_sql("SELECT * FROM orders o"),
            Some(("orders".to_string(), Some("o".to_string())))
        );

        // With AS keyword
        assert_eq!(
            extract_table_and_alias_from_sql("SELECT * FROM sales_v AS s"),
            Some(("sales_v".to_string(), Some("s".to_string())))
        );

        // With WHERE clause after
        assert_eq!(
            extract_table_and_alias_from_sql("SELECT * FROM orders o WHERE x = 1"),
            Some(("orders".to_string(), Some("o".to_string())))
        );

        // With GROUP BY after (no alias)
        assert_eq!(
            extract_table_and_alias_from_sql("SELECT x FROM orders GROUP BY x"),
            Some(("orders".to_string(), None))
        );

        // Quoted qualified names with dots inside identifiers
        assert_eq!(
            extract_table_and_alias_from_sql(
                "SELECT * FROM \"sales.schema\".\"orders.table\" o WHERE 1=1"
            ),
            Some(("orders.table".to_string(), Some("o".to_string())))
        );

        // Alias after comments (no AS)
        assert_eq!(
            extract_table_and_alias_from_sql("SELECT * FROM orders /* source */ o"),
            Some(("orders".to_string(), Some("o".to_string())))
        );

        // Alias after comments (with AS)
        assert_eq!(
            extract_table_and_alias_from_sql("SELECT * FROM orders AS /* source */ o"),
            Some(("orders".to_string(), Some("o".to_string())))
        );
    }

    #[test]
    fn test_insert_primary_table_alias_after_nested_lists() {
        let sql = "SELECT list_transform([row([1, 2], ']')], lambda x: x[1]) FROM sales_v";
        assert_eq!(insert_primary_table_alias(sql, "_outer"), Some(format!("{sql} _outer")));
    }

    #[test]
    fn test_insert_primary_table_alias_skips_comments() {
        let sql = "SELECT year, AGGREGATE(revenue) AT (SET year = year - 1) FROM sales_v /* c */ GROUP BY year";
        let updated = insert_primary_table_alias(sql, "_outer").unwrap();
        assert!(updated.contains("FROM sales_v _outer /* c */ GROUP BY"));

        let sql_with_alias = "SELECT year FROM sales_v /* c */ s GROUP BY year";
        assert!(insert_primary_table_alias(sql_with_alias, "_outer").is_none());
    }

    #[test]
    #[serial]
    fn test_expand_with_user_alias() {
        // Setup: register a measure view
        clear_measure_views();
        store_measure_view(
            "sales_v",
            vec![ViewMeasure {
                column_name: "revenue".to_string(),
                expression: "SUM(amount)".to_string(),
                is_decomposable: true,
            }],
            "SELECT year, SUM(amount) AS revenue FROM sales GROUP BY year",
            Some("sales".to_string()),
        );

        // Test with user-provided alias "s"
        let sql = "SELECT s.year, AGGREGATE(revenue) AT (SET year = year - 1) FROM sales_v s GROUP BY s.year";
        let result = expand_aggregate_with_at(sql);

        eprintln!("Expanded SQL: {}", result.expanded_sql);
        assert!(result.had_aggregate);
        // Should use "s" not "_outer"
        assert!(result.expanded_sql.contains("s.year"));
        assert!(!result.expanded_sql.contains("_outer"));
    }

    #[test]
    fn test_extract_alias_multiline() {
        // Test with newline before alias (as in actual SQL test)
        let sql = "SELECT s.year
FROM sales_yearly s
GROUP BY s.year";
        let result = extract_table_and_alias_from_sql(sql);
        eprintln!("Result: {result:?}");
        assert_eq!(
            result,
            Some(("sales_yearly".to_string(), Some("s".to_string())))
        );
    }

    // =========================================================================
    // JOIN Support Tests (using FFI parser)
    // =========================================================================

    #[test]
    #[ignore = "requires C++ library to be linked"]
    fn test_extract_from_clause_info_simple() {
        let sql = "SELECT * FROM orders";
        let info = extract_from_clause_info_ffi(sql);
        assert_eq!(info.tables.len(), 1);
        assert!(info.tables.contains_key("orders"));
        assert_eq!(info.primary_table.as_ref().unwrap().name, "orders");
        assert!(!info.primary_table.as_ref().unwrap().has_alias);
    }

    #[test]
    #[ignore = "requires C++ library to be linked"]
    fn test_extract_from_clause_info_with_alias() {
        let sql = "SELECT * FROM orders o";
        let info = extract_from_clause_info_ffi(sql);
        assert_eq!(info.tables.len(), 1);
        assert!(info.tables.contains_key("o"));
        let pt = info.primary_table.as_ref().unwrap();
        assert_eq!(pt.name, "orders");
        assert_eq!(pt.effective_name, "o");
        assert!(pt.has_alias);
    }

    #[test]
    #[ignore = "requires C++ library to be linked"]
    fn test_extract_from_clause_info_join() {
        let sql = "SELECT * FROM orders o JOIN customers c ON o.customer_id = c.id";
        let info = extract_from_clause_info_ffi(sql);
        eprintln!("Tables: {:?}", info.tables);
        assert_eq!(info.tables.len(), 2);
        assert!(info.tables.contains_key("o"));
        assert!(info.tables.contains_key("c"));
        assert_eq!(info.tables.get("o").unwrap().name, "orders");
        assert_eq!(info.tables.get("c").unwrap().name, "customers");
    }

    #[test]
    #[ignore = "requires C++ library to be linked"]
    fn test_extract_from_clause_info_multiple_joins() {
        let sql = "SELECT * FROM orders o \
                   JOIN customers c ON o.customer_id = c.id \
                   LEFT JOIN products p ON o.product_id = p.id";
        let info = extract_from_clause_info_ffi(sql);
        assert_eq!(info.tables.len(), 3);
        assert!(info.tables.contains_key("o"));
        assert!(info.tables.contains_key("c"));
        assert!(info.tables.contains_key("p"));
    }

    #[test]
    #[serial]
    fn test_resolve_measure_source() {
        clear_measure_views();
        store_measure_view(
            "orders_v",
            vec![ViewMeasure {
                column_name: "revenue".to_string(),
                expression: "SUM(amount)".to_string(),
                is_decomposable: true,
            }],
            "SELECT year, SUM(amount) AS revenue FROM orders GROUP BY year",
            Some("orders".to_string()),
        );

        // Should find revenue in orders_v
        let resolved = resolve_measure_source("revenue", "fallback");
        assert_eq!(resolved.agg_fn, "SUM");
        assert_eq!(resolved.source_view, "orders_v");
        assert!(resolved.is_decomposable);
        assert_eq!(resolved.base_table, Some("orders".to_string()));

        // Unknown measure should fallback
        let resolved2 = resolve_measure_source("unknown", "fallback");
        assert_eq!(resolved2.agg_fn, "SUM");
        assert_eq!(resolved2.source_view, "fallback");
        assert!(resolved2.is_decomposable); // Fallback assumes decomposable
    }

    #[test]
    #[ignore = "requires C++ library to be linked"]
    fn test_find_alias_for_view() {
        let sql = "SELECT * FROM orders_v o JOIN customers c ON o.id = c.order_id";
        let info = extract_from_clause_info_ffi(sql);

        // orders_v has alias "o"
        assert_eq!(find_alias_for_view(&info, "orders_v"), Some("o"));

        // customers has alias "c"
        assert_eq!(find_alias_for_view(&info, "customers"), Some("c"));

        // nonexistent table
        assert_eq!(find_alias_for_view(&info, "nonexistent"), None);
    }

    #[test]
    fn test_extract_from_clause_info_string_fallback_join_aliases() {
        let sql = "SELECT r.region, AGGREGATE(refunds) AT (ALL region) \
                   FROM fact_orders_v o JOIN fact_returns_v r ON o.id = r.order_id";
        let info = extract_from_clause_info(sql);

        assert_eq!(info.primary_table.as_ref().unwrap().name, "fact_orders_v");
        assert_eq!(find_alias_for_view(&info, "fact_orders_v"), Some("o"));
        assert_eq!(find_alias_for_view(&info, "fact_returns_v"), Some("r"));
    }

    #[test]
    #[serial]
    fn test_expand_aggregate_with_join_measure_from_first_table() {
        clear_measure_views();
        store_measure_view(
            "orders_v",
            vec![ViewMeasure {
                column_name: "revenue".to_string(),
                expression: "SUM(amount)".to_string(),
                is_decomposable: true,
            }],
            "SELECT year, SUM(amount) AS revenue FROM orders GROUP BY year",
            Some("orders".to_string()),
        );

        // Query with JOIN - measure should expand using orders_v
        let sql = "SELECT o.year, c.name, AGGREGATE(revenue) AT (ALL) \
                   FROM orders_v o JOIN customers c ON o.customer_id = c.id";
        let result = expand_aggregate_with_at(sql);

        eprintln!("Expanded SQL: {}", result.expanded_sql);
        assert!(result.had_aggregate);
        // The subquery should be FROM orders_v (the measure's source view)
        assert!(result.expanded_sql.contains("FROM orders_v"));
    }

    #[test]
    #[serial]
    fn test_expand_aggregate_with_join_measure_from_second_table() {
        clear_measure_views();
        store_measure_view(
            "orders_v",
            vec![ViewMeasure {
                column_name: "revenue".to_string(),
                expression: "SUM(amount)".to_string(),
                is_decomposable: true,
            }],
            "SELECT year, SUM(amount) AS revenue FROM orders GROUP BY year",
            Some("orders".to_string()),
        );

        // Query with measure's source table as SECOND table in JOIN
        // This is the key test - previously would have used "customers" as table
        let sql = "SELECT c.name, AGGREGATE(revenue) AT (ALL) \
                   FROM customers c JOIN orders_v o ON c.order_id = o.id";
        let result = expand_aggregate_with_at(sql);

        eprintln!("Expanded SQL: {}", result.expanded_sql);
        assert!(result.had_aggregate);
        // Recompute from the measure's base rows even when its view is second.
        assert!(result.error.is_none());
        assert!(result.expanded_sql.contains("(SELECT SUM(amount) FROM (SELECT * FROM orders))"));
        assert!(result.expanded_sql.contains("FROM customers c JOIN orders_v o ON c.order_id = o.id"));
    }

    #[test]
    fn test_at_all_warns_for_joined_measure_alias_where_filter() {
        let sql = "SELECT r.region, AGGREGATE(refunds) AT (ALL region) AS all_region_refunds \
                   FROM fact_orders_v o JOIN fact_returns_v r ON o.id = r.order_id";
        let from_info = extract_from_clause_info(sql);
        let mut source_qualifiers = HashSet::from([normalize_identifier_name("fact_returns_v")]);
        if let Some(alias) = find_alias_for_view(&from_info, "fact_returns_v") {
            source_qualifiers.insert(normalize_identifier_name(alias));
        }
        let source_dims = HashSet::from([
            normalize_identifier_name("year"),
            normalize_identifier_name("region"),
        ]);

        let warning = warning_for_at_all_ungrouped_where_with_qualifiers(
            "refunds",
            &[ContextModifier::All("region".to_string())],
            Some("r.year = 2023"),
            &["r.region".to_string()],
            &source_dims,
            &source_qualifiers,
        )
        .unwrap();

        assert!(warning.contains("year"));
    }

    #[test]
    fn test_compatibility_modifier_expressions() {
        assert_eq!(parse_at_modifier("ALL y + 1").unwrap(), ContextModifier::All("y + 1".into()));
        assert_eq!(
            parse_at_modifier("SET MONTH(d) + 1 IN (1, coalesce(2, 3))").unwrap(),
            ContextModifier::SetIn("MONTH(d) + 1".into(), "(1, coalesce(2, 3))".into()),
        );
        assert_eq!(
            resolve_current_in_expr("CURRENT MONTH(d) + CURRENT(y + 1)", &["MONTH(d)".into()], None, None),
            "MONTH(d) + NULL",
        );
    }

    #[test]
    fn test_parse_at_modifier_ad_hoc_dimension() {
        // Ad hoc dimension with function expression
        let result = parse_at_modifier("SET MONTH(order_date) = 2").unwrap();
        assert_eq!(
            result,
            ContextModifier::Set("MONTH(order_date)".to_string(), "2".to_string())
        );

        // ALL with function expression
        let result = parse_at_modifier("ALL YEAR(created_at)").unwrap();
        assert_eq!(result, ContextModifier::All("YEAR(created_at)".to_string()));

        // Nested function
        let result = parse_at_modifier("SET EXTRACT(month FROM date) = 6").unwrap();
        assert_eq!(
            result,
            ContextModifier::Set("EXTRACT(month FROM date)".to_string(), "6".to_string())
        );
    }

    #[test]
    fn test_at_where_quoted_identifier_qualification() {
        let dimensions = HashMap::new();
        assert_eq!(
            qualify_where_for_inner_with_dimensions(r#"("year" = 2023) AND "年" = 1 AND "a""b" = 2"#, &dimensions),
            r#"(_inner."year" = 2023) AND _inner."年" = 1 AND _inner."a""b" = 2"#
        );
        assert_eq!(
            qualify_where_for_inner_with_dimensions(r#"t."year" = "t" . "年" AND "AND" = 'year''s 年'"#, &dimensions),
            r#"t."year" = "t" . "年" AND _inner."AND" = 'year''s 年'"#
        );
        assert_eq!(
            qualify_where_for_inner_with_dimensions(r#"CAST("year" AS INTEGER) = "year"::INTEGER AND YEAR (created_at) = 2023 AND created_at > DATE '2022-01-01' + INTERVAL '1' YEAR"#, &dimensions),
            r#"CAST(_inner."year" AS INTEGER) = _inner."year"::INTEGER AND YEAR (_inner.created_at) = 2023 AND _inner.created_at > DATE '2022-01-01' + INTERVAL '1' YEAR"#
        );
    }

    #[test]
    fn test_at_where_quoted_dimension_substitution() {
        let dimensions = HashMap::from([
            ("year".to_string(), r#"YEAR("created_at")"#.to_string()),
            ("a\"b".to_string(), "amount + 1".to_string()),
            ("年".to_string(), "year".to_string()),
        ]);
        assert_eq!(
            qualify_where_for_inner_with_dimensions(r#""Year" = 2023 AND "a""b" > 0 AND "年" = 1 AND label = 'Year'"#, &dimensions),
            r#"(YEAR(_inner."created_at")) = 2023 AND (_inner.amount + 1) > 0 AND (_inner.year) = 1 AND _inner.label = 'Year'"#
        );
    }

    #[test]
    fn test_strip_at_where_quoted_qualifiers() {
        let condition = r#"("sales" . "year" = 2023) AND db."sales"."年" = 'sales.年' AND t."a""b" > 0 AND "a.b" = 1"#;
        let stripped = strip_at_where_qualifiers(condition);
        assert_eq!(
            stripped,
            r#"("year" = 2023) AND "年" = 'sales.年' AND "a""b" > 0 AND "a.b" = 1"#
        );
        assert_eq!(
            qualify_where_for_inner_with_dimensions(&stripped, &HashMap::new()),
            r#"(_inner."year" = 2023) AND _inner."年" = 'sales.年' AND _inner."a""b" > 0 AND _inner."a.b" = 1"#
        );
        assert_eq!(
            strip_at_where_qualifiers(r#"schema."function" (t."year") = 't.year''s' AND t."year"::schema.my_type = 1"#),
            r#"schema."function" ("year") = 't.year''s' AND "year"::schema.my_type = 1"#
        );
    }

    #[test]
    fn test_at_where_preserves_named_parameters() {
        let dimensions = HashMap::from([("year".to_string(), "sale_year".to_string())]);
        assert_eq!(
            qualify_where_for_inner_with_dimensions("year = $year AND i = $input_value", &dimensions),
            "(_inner.sale_year) = $year AND _inner.i = $input_value"
        );
    }

    #[test]
    fn test_qualify_where_for_inner_with_functions() {
        // Function calls should not get _inner. prefix
        assert_eq!(
            qualify_where_for_inner("MONTH(order_date) = 2"),
            "MONTH(_inner.order_date) = 2"
        );

        // Multiple columns in function
        assert_eq!(
            qualify_where_for_inner("DATEDIFF(start_date, end_date) > 30"),
            "DATEDIFF(_inner.start_date, _inner.end_date) > 30"
        );

        // Mix of functions and plain columns
        assert_eq!(
            qualify_where_for_inner("year = 2023 AND MONTH(date) = 6"),
            "_inner.year = 2023 AND MONTH(_inner.date) = 6"
        );

        // DATE literal keyword should not get _inner. prefix
        assert_eq!(
            qualify_where_for_inner("year between date '2023-01-01' and date '2025-01-01'"),
            "_inner.year between date '2023-01-01' and date '2025-01-01'"
        );
        assert_eq!(
            qualify_where_for_inner("event_time >= time '10:30:00'"),
            "_inner.event_time >= time '10:30:00'"
        );
        assert_eq!(
            qualify_where_for_inner("created_at < timestamp '2025-01-01 00:00:00'"),
            "_inner.created_at < timestamp '2025-01-01 00:00:00'"
        );
        assert_eq!(
            qualify_where_for_inner("created_at < timestamptz '2025-01-01 00:00:00+00'"),
            "_inner.created_at < timestamptz '2025-01-01 00:00:00+00'"
        );
        assert_eq!(
            qualify_where_for_inner("duration > interval '1 day'"),
            "_inner.duration > interval '1 day'"
        );

        // Interval with date part OUTSIDE the string literal (SQL standard syntax)
        assert_eq!(
            qualify_where_for_inner("col > interval '30' days"),
            "_inner.col > interval '30' days"
        );
        assert_eq!(
            qualify_where_for_inner("make_date(year,1,1) between '2023-01-01' and '2023-01-01' + interval '30' days"),
            "make_date(_inner.year,1,1) between '2023-01-01' and '2023-01-01' + interval '30' days"
        );
        // Various date parts
        assert_eq!(
            qualify_where_for_inner("col + interval '2' hours"),
            "_inner.col + interval '2' hours"
        );
        assert_eq!(
            qualify_where_for_inner("col + interval '1' year"),
            "_inner.col + interval '1' year"
        );
        assert_eq!(
            qualify_where_for_inner("col + interval '6' months"),
            "_inner.col + interval '6' months"
        );
        // year as column name should still be qualified
        assert_eq!(
            qualify_where_for_inner("year > 2020 AND col + interval '1' year < col2"),
            "_inner.year > 2020 AND _inner.col + interval '1' year < _inner.col2"
        );
    }

    #[test]
    fn test_qualify_where_for_outer_basic() {
        assert_eq!(
            qualify_where_for_outer("region = 'US'", "o"),
            "o.region = 'US'"
        );
        assert_eq!(
            qualify_where_for_outer("sales.region = 'US'", "o"),
            "sales.region = 'US'"
        );
        assert_eq!(
            qualify_where_for_outer("cast(order_date as date) = date '2023-01-01'", "o"),
            "cast(o.order_date as date) = date '2023-01-01'"
        );
        // Interval with date part outside string literal
        assert_eq!(
            qualify_where_for_outer("col + interval '30' days > col2", "o"),
            "o.col + interval '30' days > o.col2"
        );
    }

    #[test]
    fn test_qualify_where_subquery_in_clause() {
        // Subquery in WHERE clause should be passed through verbatim
        assert_eq!(
            qualify_where_for_inner_fallback("year in (select year from sales)"),
            "_inner.year in (select year from sales)"
        );

        // WITH-based subquery
        assert_eq!(
            qualify_where_for_inner_fallback("year in (with cte as (select 2023) select * from cte)"),
            "_inner.year in (with cte as (select 2023) select * from cte)"
        );

        // Subquery with whitespace before SELECT
        assert_eq!(
            qualify_where_for_inner_fallback("year in ( select year from sales )"),
            "_inner.year in ( select year from sales )"
        );

        // Non-subquery parens should still qualify inner columns
        assert_eq!(
            qualify_where_for_inner_fallback("(year > 2020 AND region = 'US')"),
            "(_inner.year > 2020 AND _inner.region = 'US')"
        );

        // outer fallback
        assert_eq!(
            qualify_where_for_outer_fallback("year in (select year from sales)", "_outer"),
            "_outer.year in (select year from sales)"
        );

        // Mixed: regular conditions + subquery
        assert_eq!(
            qualify_where_for_inner_fallback("region = 'US' AND year in (select year from sales)"),
            "_inner.region = 'US' AND _inner.year in (select year from sales)"
        );

        // Nested subquery
        assert_eq!(
            qualify_where_for_inner_fallback("id in (select id from t where x in (select x from t2))"),
            "_inner.id in (select id from t where x in (select x from t2))"
        );

        // Identifiers starting with "select" or "with" should NOT be treated as subqueries
        assert_eq!(
            qualify_where_for_inner_fallback("(select1 > 0)"),
            "(_inner.select1 > 0)"
        );
        assert_eq!(
            qualify_where_for_inner_fallback("(with_flag = 1)"),
            "(_inner.with_flag = 1)"
        );

        // Double-quoted identifiers containing parens should not break depth tracking
        assert_eq!(
            qualify_where_for_inner_fallback(r#"id in (select "a)" from t) AND region = 'US'"#),
            r#"_inner.id in (select "a)" from t) AND _inner.region = 'US'"#
        );

        // Block comments containing parens should not break depth tracking
        assert_eq!(
            qualify_where_for_inner_fallback("id in (select id /* ) */ from t) AND region = 'US'"),
            "_inner.id in (select id /* ) */ from t) AND _inner.region = 'US'"
        );

        // Line comments containing parens should not break depth tracking
        assert_eq!(
            qualify_where_for_inner_fallback("id in (select id -- )\nfrom t) AND region = 'US'"),
            "_inner.id in (select id -- )\nfrom t) AND _inner.region = 'US'"
        );
    }

    // =========================================================================
    // COUNT(DISTINCT) / Non-Decomposable Measure Tests
    // =========================================================================

    #[test]
    fn test_is_count_distinct() {
        // Should detect COUNT(DISTINCT ...)
        assert!(is_count_distinct("COUNT(DISTINCT user_id)"));
        assert!(is_count_distinct("COUNT( DISTINCT customer_id)"));
        assert!(is_count_distinct("count(distinct name)"));

        // Should NOT detect regular COUNT or other aggregates
        assert!(!is_count_distinct("COUNT(user_id)"));
        assert!(!is_count_distinct("COUNT(*)"));
        assert!(!is_count_distinct("SUM(amount)"));
        assert!(!is_count_distinct("AVG(price)"));
    }

    #[test]
    fn test_is_non_decomposable() {
        assert!(is_non_decomposable("COUNT(DISTINCT user_id)"));
        assert!(is_non_decomposable("median(value)"));
        assert!(is_non_decomposable("percentile_cont(0.5) within group (order by value)"));
        assert!(is_non_decomposable("quantile_cont(value, 0.5)"));
        assert!(is_non_decomposable("quantile_disc(value, 0.5)"));
        assert!(is_non_decomposable("mode(value)"));

        assert!(!is_non_decomposable("SUM(value)"));
        assert!(!is_non_decomposable("AVG(value)"));
    }

    #[test]
    fn test_rewrite_percentile_within_group() {
        let sql = "SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY value) AS p50";
        let rewritten = rewrite_percentile_within_group(sql);
        assert!(rewritten.contains("QUANTILE_CONT(value, 0.5)"));
    }

    #[test]
    fn test_rewrite_percentile_preserves_source_bytes() {
        for sql in [
            "SELECT '東京', 'ß', 売上 FROM t",
            "SELECT 'PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY value)'",
            "SELECT $$PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY value)$$",
            "SELECT 1 /* PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY value) */",
            r"SELECT E'escaped\' PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY value)'",
        ] {
            assert_eq!(rewrite_percentile_within_group(sql), sql);
        }
        let sql = "SELECT '東京', PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY 売上), 'ß'";
        assert_eq!(
            rewrite_percentile_within_group(sql),
            "SELECT '東京', QUANTILE_CONT(売上, 0.5), 'ß'"
        );
    }

    #[test]
    #[serial]
    fn test_process_create_view_count_distinct() {
        clear_measure_views();

        let sql = "CREATE VIEW orders_v AS \
                   SELECT year, region, COUNT(DISTINCT customer_id) AS MEASURE unique_customers \
                   FROM orders";
        let result = process_create_view(sql);

        eprintln!("Result: {result:?}");
        eprintln!("Clean SQL: {}", result.clean_sql);

        assert!(result.is_measure_view);
        assert_eq!(result.measures.len(), 1);
        assert_eq!(result.measures[0].column_name, "unique_customers");
        assert_eq!(
            result.measures[0].expression,
            "COUNT(DISTINCT customer_id)"
        );

        // Verify the view gets the measure registered
        let mv = get_measure_view("orders_v").unwrap();
        assert!(!mv.measures[0].is_decomposable); // COUNT DISTINCT is non-decomposable
        assert_eq!(mv.base_table, Some("orders".to_string()));

        assert!(result.clean_sql.contains("NULL AS unique_customers"));
        assert!(!has_top_level_group_by(&result.clean_sql));
    }


    #[test]
    #[serial]
    fn test_expand_count_distinct_plain_aggregate() {
        clear_measure_views();

        // Register a view with COUNT(DISTINCT) measure
        store_measure_view(
            "orders_v",
            vec![ViewMeasure {
                column_name: "unique_customers".to_string(),
                expression: "COUNT(DISTINCT customer_id)".to_string(),
                is_decomposable: false,
            }],
            "SELECT year, region FROM orders GROUP BY year, region",
            Some("orders".to_string()),
        );

        // DISTINCT cannot be re-aggregated from per-group counts. Recompute
        // from base rows, correlated to every dimension in the query context.
        let sql = "SELECT year, region, AGGREGATE(unique_customers) FROM orders_v GROUP BY year, region";
        let result = expand_aggregate_with_at(sql);

        eprintln!("Expanded SQL: {}", result.expanded_sql);
        assert!(result.had_aggregate);
        assert!(result.error.is_none());
        assert!(result.expanded_sql.contains("COUNT(DISTINCT customer_id)"));
        assert!(result.expanded_sql.contains("FROM (SELECT * FROM orders) _inner"));
        assert!(result.expanded_sql.contains("_inner.year IS NOT DISTINCT FROM orders_v.year"));
        assert!(result.expanded_sql.contains("_inner.region IS NOT DISTINCT FROM orders_v.region"));
    }

    #[test]
    #[serial]
    fn test_expand_count_distinct_at_where() {
        clear_measure_views();

        store_measure_view(
            "orders_v",
            vec![ViewMeasure {
                column_name: "unique_customers".to_string(),
                expression: "COUNT(DISTINCT customer_id)".to_string(),
                is_decomposable: false,
            }],
            "SELECT year, region FROM orders GROUP BY year, region",
            Some("orders".to_string()),
        );

        // AT (WHERE) should work with COUNT(DISTINCT)
        let sql = "SELECT year, AGGREGATE(unique_customers) AT (WHERE region = 'US') \
                   FROM orders_v GROUP BY year";
        let result = expand_aggregate_with_at(sql);

        eprintln!("Expanded SQL: {}", result.expanded_sql);
        assert!(result.had_aggregate);
        assert!(result.error.is_none());
        // Should contain the WHERE condition in the subquery
        assert!(
            result.expanded_sql.contains("region = 'US'")
                || result.expanded_sql.contains("_inner.region = 'US'")
        );
    }

    #[test]
    #[serial]
    fn test_expand_count_distinct_at_all() {
        clear_measure_views();

        store_measure_view(
            "orders_v",
            vec![ViewMeasure {
                column_name: "unique_customers".to_string(),
                expression: "COUNT(DISTINCT customer_id)".to_string(),
                is_decomposable: false,
            }],
            "SELECT year, region FROM orders GROUP BY year, region",
            Some("orders".to_string()),
        );

        // AT (ALL region) should recompute COUNT(DISTINCT) with remaining context
        let sql = "SELECT year, AGGREGATE(unique_customers) AT (ALL region) \
                   FROM orders_v GROUP BY year";
        let result = expand_aggregate_with_at(sql);

        eprintln!("Expanded SQL: {}", result.expanded_sql);
        assert!(result.had_aggregate);
        assert!(result.error.is_none());
        assert!(result.expanded_sql.contains("COUNT(DISTINCT customer_id)"));
        assert!(result.expanded_sql.contains("FROM (SELECT * FROM orders) _inner"));
        assert!(result.expanded_sql.contains("_inner.year IS NOT DISTINCT FROM _outer.year"));
        assert!(!result.expanded_sql.contains("_inner.region"));
    }

    #[test]
    #[serial]
    fn test_expand_count_distinct_at_all_global() {
        clear_measure_views();

        store_measure_view(
            "orders_v",
            vec![ViewMeasure {
                column_name: "unique_customers".to_string(),
                expression: "COUNT(DISTINCT customer_id)".to_string(),
                is_decomposable: false,
            }],
            "SELECT year, region FROM orders GROUP BY year, region",
            Some("orders".to_string()),
        );

        // AT (ALL) - grand total should recompute COUNT(DISTINCT)
        let sql = "SELECT year, AGGREGATE(unique_customers) AT (ALL) \
                   FROM orders_v GROUP BY year";
        let result = expand_aggregate_with_at(sql);

        assert!(result.had_aggregate);
        assert!(result.error.is_none());
        assert!(result.expanded_sql.contains("COUNT(DISTINCT customer_id)"));
        assert!(result.expanded_sql.contains("FROM (SELECT * FROM orders"));
        assert!(!result.expanded_sql.contains("_inner."));
    }

    #[test]
    #[serial]
    fn test_expand_count_distinct_at_set() {
        clear_measure_views();

        store_measure_view(
            "orders_v",
            vec![ViewMeasure {
                column_name: "unique_customers".to_string(),
                expression: "COUNT(DISTINCT customer_id)".to_string(),
                is_decomposable: false,
            }],
            "SELECT year, region FROM orders GROUP BY year, region",
            Some("orders".to_string()),
        );

        // AT (SET year = year - 1) should recompute COUNT(DISTINCT)
        let sql = "SELECT year, AGGREGATE(unique_customers) AT (SET year = year - 1) \
                   FROM orders_v GROUP BY year";
        let result = expand_aggregate_with_at(sql);

        assert!(result.had_aggregate);
        assert!(result.error.is_none());
        assert!(result.expanded_sql.contains("COUNT(DISTINCT customer_id)"));
        assert!(result.expanded_sql.contains("FROM (SELECT * FROM orders) _inner"));
        assert!(result.expanded_sql.contains("_inner.year IS NOT DISTINCT FROM _outer.year - 1"));
    }

    #[test]
    #[serial]
    fn test_expand_count_distinct_uses_base_relation_join_where() {
        clear_measure_views();

        let mut views = MEASURE_VIEWS.lock().unwrap();
        views.insert(
            "orders_v".to_string(),
            MeasureView {
                view_name: "orders_v".to_string(),
                measures: vec![ViewMeasure {
                    column_name: "unique_customers".to_string(),
                    expression: "COUNT(DISTINCT customer_id)".to_string(),
                    is_decomposable: false,
                }],
                base_query: "SELECT year, region FROM orders".to_string(),
                projected_fact_id: None,
                retained_fact_id: None,
                volatile_projection: false,
                metadata_query_sql: None,
                base_table: None,
                base_relation_sql: Some(
                    "SELECT * FROM orders o JOIN regions r ON o.region_id = r.id WHERE o.status = 'paid'"
                        .to_string(),
                ),
                dimension_exprs: HashMap::new(),
                group_by_cols: Vec::new(),
            },
        );
        drop(views);

        let sql =
            "SELECT year, AGGREGATE(unique_customers) FROM orders_v GROUP BY year";
        let result = expand_aggregate_with_at(sql);

        assert!(result.had_aggregate);
        assert!(result.error.is_none());
        assert!(result.expanded_sql.contains("(SELECT COUNT(DISTINCT customer_id) FROM (SELECT * FROM orders o"));
        assert!(result.expanded_sql.contains("_inner.year IS NOT DISTINCT FROM orders_v.year"));
        assert!(result.expanded_sql.contains("JOIN regions r ON o.region_id = r.id"));
        assert!(result.expanded_sql.contains("o.status = 'paid'"));
    }

    #[test]
    #[serial]
    fn test_expand_count_distinct_alias_dimension_expr() {
        clear_measure_views();

        let mut dimension_exprs = HashMap::new();
        dimension_exprs.insert(
            "year".to_string(),
            "date_trunc('year', order_date)".to_string(),
        );

        let mut views = MEASURE_VIEWS.lock().unwrap();
        views.insert(
            "orders_v".to_string(),
            MeasureView {
                view_name: "orders_v".to_string(),
                measures: vec![ViewMeasure {
                    column_name: "unique_customers".to_string(),
                    expression: "COUNT(DISTINCT customer_id)".to_string(),
                    is_decomposable: false,
                }],
                base_query: "SELECT year FROM orders".to_string(),
                metadata_query_sql: None,
                base_table: None,
                base_relation_sql: Some("SELECT * FROM orders".to_string()),
                projected_fact_id: None,
                retained_fact_id: None,
                volatile_projection: false,
                dimension_exprs,
                group_by_cols: Vec::new(),
            },
        );
        drop(views);

        let sql = "SELECT year, region, AGGREGATE(unique_customers) AT (ALL region) \
                   FROM orders_v GROUP BY year, region";
        let result = expand_aggregate_with_at(sql);

        assert!(result.had_aggregate);
        assert!(result.error.is_none());
        assert!(result.expanded_sql.contains("COUNT(DISTINCT customer_id)"));
        assert!(result.expanded_sql.contains("FROM (SELECT * FROM orders) _inner"));
        assert!(result.expanded_sql.contains(
            "date_trunc('year', _inner.order_date) IS NOT DISTINCT FROM _outer.year"
        ));
        assert!(!result.expanded_sql.contains("_inner.region"));
    }

    #[test]
    #[serial]
    fn test_expand_count_distinct_set_op_base_relation() {
        clear_measure_views();

        store_measure_view(
            "orders_v",
            vec![ViewMeasure {
                column_name: "unique_customers".to_string(),
                expression: "COUNT(DISTINCT customer_id)".to_string(),
                is_decomposable: false,
            }],
            "SELECT year, region, customer_id FROM a UNION ALL SELECT year, region, customer_id FROM b",
            None,
        );

        let sql =
            "SELECT year, AGGREGATE(unique_customers) FROM orders_v GROUP BY year";
        let result = expand_aggregate_with_at(sql);

        assert!(result.had_aggregate);
        assert!(result.error.is_none());
        assert!(result.expanded_sql.contains("(SELECT COUNT(DISTINCT customer_id)"));
        assert!(result.expanded_sql.contains("_inner.year IS NOT DISTINCT FROM orders_v.year"));
        assert!(result.expanded_sql.contains(
            "FROM (SELECT * FROM (SELECT year, region, customer_id FROM a UNION ALL SELECT year, region, customer_id FROM b)) _inner"
        ));
    }

    #[test]
    fn test_is_expression_dim() {
        // Simple column references
        assert!(!is_expression_dim("region"));
        assert!(!is_expression_dim("t.region"));
        assert!(!is_expression_dim("year"));
        // Expression dimensions
        assert!(is_expression_dim("region || 'foo'"));
        assert!(is_expression_dim("amount + 1"));
        assert!(is_expression_dim("price * quantity"));
        assert!(is_expression_dim("a - b"));
        assert!(is_expression_dim("x / y"));
        assert!(is_expression_dim("MONTH(date)"));
        assert!(is_expression_dim("CASE WHEN x = 1 THEN 'a' ELSE 'b' END"));
    }

    #[test]
    fn test_strip_table_qualifier() {
        // Strips the specified table qualifier from columns
        assert_eq!(strip_table_qualifier("sales_v.region || 'foo'", "sales_v"), "region || 'foo'");
        assert_eq!(strip_table_qualifier("t.year + 1", "t"), "year + 1");
        // No-op when no qualifier or doesn't match
        assert_eq!(strip_table_qualifier("region || 'foo'", "sales_v"), "region || 'foo'");
        assert_eq!(strip_table_qualifier("year", "t"), "year");
        // String literals with dots are preserved
        assert_eq!(strip_table_qualifier("region || 'a.b'", "sales_v"), "region || 'a.b'");
        // Preserves non-matching qualifiers (schema-qualified, struct field access)
        assert_eq!(strip_table_qualifier("my_schema.bucket(ts)", "sales_v"), "my_schema.bucket(ts)");
        assert_eq!(strip_table_qualifier("payload.city || 'x'", "sales_v"), "payload.city || 'x'");
        // Case insensitive match
        assert_eq!(strip_table_qualifier("Sales_V.region || 'foo'", "sales_v"), "region || 'foo'");
        // Preserves schema-qualified function even when qualifier matches table name
        assert_eq!(strip_table_qualifier("s.bucket(ts)", "s"), "s.bucket(ts)");
        assert_eq!(strip_table_qualifier("s.year + s.bucket(ts)", "s"), "year + s.bucket(ts)");
        // Preserves schema-qualified function with space before paren
        assert_eq!(strip_table_qualifier("s.bucket (ts)", "s"), "s.bucket (ts)");
        // Quoted table qualifiers
        assert_eq!(strip_table_qualifier(r#""s".region || 'foo'"#, "s"), "region || 'foo'");
        assert_eq!(strip_table_qualifier(r#""Sales_V".region || 'x'"#, "sales_v"), "region || 'x'");
        // Quoted column after qualifier
        assert_eq!(strip_table_qualifier(r#"s."Region" || 'x'"#, "s"), r#""Region" || 'x'"#);
    }

    #[test]
    #[serial]
    fn test_expression_dimension_correlation() {
        // Test that expression dimensions (e.g., region || 'foo') generate valid
        // correlation using ANY_VALUE on the outer side (issue #29)
        clear_measure_views();
        store_measure_view(
            "sales_v",
            vec![ViewMeasure {
                column_name: "revenue".to_string(),
                expression: "SUM(amount)".to_string(),
                is_decomposable: true,
            }],
            "SELECT year, region, SUM(amount) AS revenue FROM sales GROUP BY ALL",
            Some("sales".to_string()),
        );

        let sql = "SELECT region || 'foo' as regionfoo, AGGREGATE(revenue) FROM sales_v";
        let result = expand_aggregate_with_at(sql);

        eprintln!("Expanded SQL: {}", result.expanded_sql);
        assert!(result.had_aggregate);
        assert!(result.error.is_none());
        // Should use ANY_VALUE for the outer expression reference
        assert!(
            result.expanded_sql.contains("ANY_VALUE("),
            "Expected ANY_VALUE wrapper for expression dimension, got: {}",
            result.expanded_sql
        );
        // The source view itself can qualify the outer reference. Its entire
        // expression must remain inside ANY_VALUE for grouped correlation.
        assert!(result.expanded_sql.contains(
            "_inner.region || 'foo' IS NOT DISTINCT FROM ANY_VALUE(sales_v.region || 'foo')"
        ));
        assert!(result.expanded_sql.contains("GROUP BY region || 'foo'"));
    }
}
