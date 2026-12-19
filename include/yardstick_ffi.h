/**
 * yardstick_ffi.h - C FFI for DuckDB parser integration
 *
 * Flat C structs for passing data between C++ (DuckDB) and Rust (yardstick-rs).
 * All memory is allocated by Rust and freed via explicit free functions.
 */

#ifndef YARDSTICK_FFI_H
#define YARDSTICK_FFI_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Consult the current measure namespace without treating placeholder columns as dimensions. */
bool yardstick_is_measure_column(const char* view_name, const char* column_name);

/* Query-local namespace used by configured definition tables. */
void yardstick_push_measure_view_namespace(void);
void yardstick_pop_measure_view_namespace(void);
void yardstick_rename_measure_view(const char* old_name, const char* new_name);

/* Borrow a native catalog snapshot and copy its definition into this binding. */
void yardstick_import_measure_view(const char* key, const void* snapshot);
void yardstick_alias_measure_view(const char *source, const char *key, const char *const *names,
                                 const char *const *aliases, size_t count);
char *yardstick_measure_query(const char *key);
char *yardstick_measure_formula(const char *key, const char *column);
char *yardstick_projected_fact_id(const char *key);
void yardstick_project_measure_view(const char *source, const char *key, const char *rows,
                                   const char *projection, const char *const *names,
                                   const char *const *expressions, const char *const *formulas, size_t count,
                                   const char *fact_id, bool volatile_projection);

/* =============================================================================
 * AT Modifier Types (matches ContextModifier enum in Rust)
 * ============================================================================= */

typedef enum {
    YARDSTICK_AT_NONE = 0,      /* No modifier */
    YARDSTICK_AT_ALL_GLOBAL,    /* AT (ALL) - grand total */
    YARDSTICK_AT_ALL_DIM,       /* AT (ALL dimension) */
    YARDSTICK_AT_SET,           /* AT (SET dimension = expr) */
    YARDSTICK_AT_WHERE,         /* AT (WHERE condition) */
    YARDSTICK_AT_VISIBLE,       /* AT (VISIBLE) */
    YARDSTICK_AT_SET_IN,        /* AT (SET dimension IN (expr, ...)) */
} YardstickAtType;

/* Single AT modifier */
typedef struct {
    YardstickAtType type;
    const char* dimension;      /* For ALL_DIM, SET: dimension name (NULL otherwise) */
    const char* value;          /* For SET: expression value; for WHERE: condition */
} YardstickAtModifier;

/* =============================================================================
 * Aggregate Call Information
 * ============================================================================= */

/* Information about a single AGGREGATE() call in SQL */
typedef struct {
    const char* measure_name;   /* e.g., "revenue" */
    uint32_t start_pos;         /* byte position in original SQL */
    uint32_t end_pos;           /* byte position (exclusive) */

    /* AT modifier chain (supports multiple: AGGREGATE(x) AT (...) AT (...)) */
    YardstickAtModifier* modifiers;
    size_t modifier_count;
    const char* call_sql;       /* Native call AST, without enclosing AT suffixes */
    bool is_window;
    bool has_decorations;
    bool export_state;
    uint32_t argument_start; /* Native argument byte offset, inside any surrounding parentheses */
} YardstickAggregateCall;

/* List of all AGGREGATE() calls found in SQL */
typedef struct {
    YardstickAggregateCall* calls;
    size_t count;
    const char* error;          /* NULL if success */
    bool native_parsed;        /* Complete grammar-validated source spans */
} YardstickAggregateCallList;

/* Complete source definitions used for query-local window lineage. */
typedef struct {
    const char* key;
    const char* relation_name;
    const char* alias;
    const char* clean_select_sql;
    bool grouped;
    const char* const* dimension_names;
    const char* const* dimension_expressions;
    size_t dimension_count;
} YardstickWindowSource;

typedef struct {
    const char* marker_name;
    const char* source_key;
    const char* expression_sql;
    const YardstickAtModifier* modifiers;
    size_t modifier_count;
} YardstickWindowCall;

char* yardstick_decorate_measure(
    const char* expression, const char* call_sql,
    const char* const* dimension_names, const char* const* dimension_expressions, size_t dimension_count,
    const char* const* qualifiers, size_t qualifier_count,
    const char* const* binding_ctes, size_t binding_cte_count, char** error);
char* yardstick_window_marker(const char* call_sql, const char* marker_name, char** error);
/* Trace a measure column through a CTE to the view that defines it. Returns
 * "view.column", or NULL when the relation is not a CTE. A result together with
 * an error means a relation on the path removed rows. */
char* yardstick_resolve_measure_reference(const char* relation, const char* column,
                                         const char* const* binding_ctes, size_t binding_cte_count,
                                         char** error);
char* yardstick_rewrite_measure_windows(
    const char* sql, const YardstickWindowSource* sources, size_t source_count,
    const YardstickWindowCall* calls, size_t call_count,
    const char* const* visible_ctes, size_t visible_cte_count,
    const char* const* binding_ctes, size_t binding_cte_count, char** error);

/* Grammar-owned CURRENT references, relative to the supplied expression. */
typedef struct {
    const char* dimension;
    uint32_t start_pos;
    uint32_t end_pos;
} YardstickCurrentReference;

typedef struct {
    YardstickCurrentReference* references;
    size_t count;
    const char* error;
} YardstickCurrentReferenceList;

YardstickCurrentReferenceList* yardstick_find_current_references(const char* expression);
void yardstick_free_current_reference_list(YardstickCurrentReferenceList* references);
/* SQL list of possible dimension values. NULL means no finite proof.
 * A residual predicate may still constrain choices from another modifier. */
char* yardstick_current_choices(const char* predicate, const char* dimension,
                               const char* qualifier, const char* type_reference, char** residual);
char* yardstick_current_domain(const char* values, const char* type_reference, bool null_safe);
/* Shared scalar and window choice operations. Free results with yardstick_free. */
char* yardstick_current_intersection(const char* left, const char* right);
char* yardstick_current_singleton(const char* domain);
/* Structural expression equality, including identifier and literal semantics. */
int32_t yardstick_expressions_equal(const char* left, const char* right);
/* Rebind a visible filter to recomputation rows, preserving nested/outer scopes.
 * NULL with no error means unavailable. Text and errors use yardstick_free_string. */
char* yardstick_rewrite_visible_filter(const char* expression, const char* local_alias,
                                     const char* const* dimension_names,
                                     const char* const* dimension_expressions, size_t dimension_count,
                                     const char* const* excluded_dimensions, size_t excluded_count,
                                     const char* const* binding_ctes, size_t binding_count,
                                     const char* const* outer_queries, size_t outer_count,
                                     char** outer_expression, char** error);

/* Complete native SELECT scopes, including nested queries and set operands. */
typedef struct {
    uint32_t start_pos;
    uint32_t end_pos;
    bool recursive;
} YardstickCteDefinition;

typedef struct {
    uint32_t start_pos;
    uint32_t end_pos;
    const char** visible_ctes;
    size_t visible_cte_count;
    YardstickCteDefinition* cte_definitions;
    bool relation_input; /* CTE, derived table, or view projection */
} YardstickQueryScope;

typedef struct {
    YardstickQueryScope* scopes;
    size_t count;
} YardstickQueryScopeList;

YardstickQueryScopeList* yardstick_find_query_scopes(const char* sql);
void yardstick_free_query_scopes(YardstickQueryScopeList* scopes);

/* =============================================================================
 * SELECT Clause Information
 * ============================================================================= */

/* Information about a single SELECT item */
typedef struct {
    const char* expression_sql; /* Raw SQL text, e.g., "SUM(amount)" */
    const char* alias;          /* Alias if present, NULL otherwise */
    uint32_t start_pos;         /* byte position in original SQL */
    uint32_t end_pos;           /* byte position (exclusive) */
    bool is_aggregate;          /* Contains SUM/COUNT/AVG/MIN/MAX */
    bool is_star;               /* True if SELECT * or table.* */
    bool is_measure_ref;        /* True if references AGGREGATE() */
    bool parameter_scalar;      /* No row dependencies to group by */
    bool contains_subquery;     /* Group outer dependencies instead of the subquery expression */
    bool contains_window;       /* Window expressions are not implicit grouping keys */
    const char* reference_column; /* Native direct column reference, decoded */
    const char* reference_qualifier; /* Native direct qualifier, decoded or NULL */
    const char** subquery_dimensions; /* Outer column references required by this projection */
    size_t subquery_dimension_count;
} YardstickSelectItem;

/* Information about FROM clause tables */
typedef struct {
    const char* table_name;     /* Original table name */
    const char* alias;          /* Alias if present (NULL = same as table_name) */
    bool is_subquery;           /* True if derived table */
    bool schema_qualified;     /* A qualified catalog reference cannot resolve to a CTE */
} YardstickTableRef;

/* Source edit contingent on resolving the named operand as a measure. */
typedef struct {
    const char* column;
    const char* qualifier;
    uint32_t start_pos;
    uint32_t end_pos;
    const char* replacement; /* NULL for a default-context column */
    bool in_where;
    bool star;
    bool expand_alias; /* Substitute the original SELECT expression before lowering this clause. */
    bool outer_capture; /* An explicit operand must bind in an enclosing SELECT. */
    uint32_t lambda_start; /* Enclosing lambda call span, or 0/0 outside a lambda. */
    uint32_t lambda_end;
    uint32_t volatile_start; /* Compound operand sharing one volatile AT. */
    uint32_t volatile_end;
} YardstickMeasureReference;

/* A joined grouping key. A NULL inner_key partitions only VISIBLE membership. */
typedef struct {
    const char* source;
    const char* outer_key;
    const char* inner_key;
} YardstickJoinEquality;

/* Full SELECT clause information */
typedef struct {
    YardstickSelectItem* items;
    size_t item_count;

    YardstickTableRef* tables;  /* All tables including JOINs */
    size_t table_count;
    const char* primary_table;  /* First table in FROM (convenience) */

    /* GROUP BY info */
    const char** group_by_cols; /* Column expressions in GROUP BY */
    size_t group_by_count;
    bool has_group_by;
    bool group_by_all;          /* True if GROUP BY ALL */
    bool has_aggregate;         /* Ordinary aggregate in this SELECT scope, including ORDER BY */

    /* WHERE clause */
    const char* where_clause;   /* NULL if none */

    const char* error;          /* NULL if success */
    bool native_parsed;         /* Exact expression-only spans and scoped references */
    YardstickMeasureReference* at_references;
    size_t at_reference_count;
    const char* measure_binding_error; /* Resolved semantic error, never a parser fallback. */
    bool has_join; /* Includes SEMI/ANTI joins with only one visible binding. */
    bool has_sample; /* Sampling changes row membership before aggregation. */
    const char** join_names; /* Unambiguous output names and their bound expressions. */
    const char** join_expressions;
    size_t join_name_count;
    YardstickJoinEquality* join_equalities;
    size_t join_equality_count;
    const char* join_alias_sql; /* Resolved whole-join aliases, preserving the measure's source domain. */
    /* Supplied only for a declaration's executable SELECT. */
    bool expands_rows;
    bool needs_projection; /* Scoped expressions must retain their original bindings. */
    bool volatile_projection;
    const char* replay_query_sql; /* WHERE and QUALIFY aliases resolved in their original scope */
    const char** replay_reserved_names; /* Private-looking names already present in the input payload. */
    size_t replay_reserved_count;
    const char* expanded_group_sql; /* Fact identities assigned before a GROUP BY expansion. */
} YardstickSelectInfo;

/* =============================================================================
 * Expression Parse Result
 * ============================================================================= */

/* Parsed expression information */
typedef struct {
    const char* sql;            /* Normalized SQL text */
    const char* aggregate_func; /* "SUM", "COUNT", etc. or NULL if not aggregate */
    const char* inner_expr;     /* For SUM(x), this is "x"; NULL otherwise */
    bool is_aggregate;
    bool is_identifier;         /* True if just a column reference */
    const char* error;          /* NULL if success */
    bool is_scalar;             /* Parser reports no column/subquery dependency, not foldability */
    size_t argument_count;      /* Top-level function arguments, including ROW fields */
} YardstickExpressionInfo;

/* =============================================================================
 * Measure Definition (for CREATE VIEW AS MEASURE)
 * ============================================================================= */

typedef struct {
    const char* column_name;    /* Measure name, e.g., "revenue" */
    const char* expression;     /* Measure expression, e.g., "SUM(amount)" */
    const char* aggregate_func; /* Extracted agg function or NULL for derived */
    bool is_derived;            /* True if references other measures */
    uint32_t expr_start;        /* Native source range starts at expression */
    uint32_t name_end;          /* Exclusive native source range ends after alias */
    const char* alias_sql;      /* Native alias source spelling for SQL emission */
} YardstickMeasureDef;

/* Result from parsing CREATE VIEW with AS MEASURE */
typedef struct {
    bool is_measure_view;
    const char* view_name;
    const char* clean_sql;      /* Exact source when native_parsed, otherwise legacy SQL */
    YardstickMeasureDef* measures;
    size_t measure_count;
    const char* error;
    bool native_parsed;        /* Native declaration list is authoritative, including empty */
    const char* metadata_query_sql; /* SELECT with effective view output aliases, for metadata only */
    const char* inherited_query_sql; /* Projection over the input measure's contributing rows */
    const char* inherited_fact_id;   /* Original identity for overlapping input groups */
    bool requires_binding;     /* Column-list metadata needs bind-time lifecycle handling */
} YardstickCreateViewInfo;

/* =============================================================================
 * SQL Replacement Operation
 * ============================================================================= */

/* Single replacement in SQL text */
typedef struct {
    uint32_t start_pos;
    uint32_t end_pos;
    const char* replacement;
} YardstickReplacement;

/* =============================================================================
 * FFI Functions - Aggregate Detection
 * ============================================================================= */

/**
 * Find all AGGREGATE() calls in SQL, including AT modifiers.
 *
 * @param sql  The SQL string to parse
 * @return Allocated list of aggregate calls. Caller must free with
 *         yardstick_free_aggregate_list(). Check error field for failures.
 */
YardstickAggregateCallList* yardstick_find_aggregates(const char* sql);

/**
 * Free an aggregate call list returned by yardstick_find_aggregates().
 */
void yardstick_free_aggregate_list(YardstickAggregateCallList* list);

/* =============================================================================
 * FFI Functions - SELECT Analysis
 * ============================================================================= */

/**
 * Parse SELECT statement and extract clause information.
 *
 * @param sql  The SQL SELECT statement
 * @return Allocated select info. Caller must free with yardstick_free_select_info().
 */
YardstickSelectInfo* yardstick_parse_select(const char* sql);
YardstickSelectInfo* yardstick_parse_select_with_ctes(const char* sql,
    const char* const* binding_ctes, size_t binding_cte_count, bool fact_projection);

/**
 * Inline SELECT aliases inside complex ORDER BY expressions when they reference
 * a SELECT alias whose expression contains a subquery. Returns NULL when no
 * rewrite is needed or parsing fails.
 */
char* yardstick_inline_order_by_subquery_aliases(const char* sql);
bool yardstick_requires_select_alias_binding(const char* sql);
char* yardstick_inline_order_by_subquery_aliases_with_ctes(const char* sql,
    const char* const* binding_ctes, size_t binding_cte_count);

/**
 * Free a select info structure.
 */
void yardstick_free_select_info(YardstickSelectInfo* info);

/* =============================================================================
 * FFI Functions - Expression Parsing
 * ============================================================================= */

/**
 * Parse a single SQL expression (for measure definitions).
 *
 * @param expr  The expression to parse, e.g., "SUM(amount)"
 * @return Allocated expression info. Caller must free with yardstick_free_expression_info().
 */
YardstickExpressionInfo* yardstick_parse_expression(const char* expr);

/**
 * Free an expression info structure.
 */
void yardstick_free_expression_info(YardstickExpressionInfo* info);

/* =============================================================================
 * FFI Functions - CREATE VIEW Processing
 * ============================================================================= */

/**
 * Parse CREATE VIEW with AS MEASURE syntax.
 *
 * @param sql  The CREATE VIEW statement
 * @return Allocated create view info. Caller must free with yardstick_free_create_view_info().
 */
YardstickCreateViewInfo* yardstick_parse_create_view(const char* sql);

/**
 * Free a create view info structure.
 */
void yardstick_free_create_view_info(YardstickCreateViewInfo* info);

/* =============================================================================
 * FFI Functions - SQL Rewriting
 * ============================================================================= */

/**
 * Apply multiple replacements to SQL (handles position adjustments).
 * Replacements are applied in order; positions refer to original SQL.
 *
 * @param sql           Original SQL string
 * @param replacements  Array of replacement operations
 * @param count         Number of replacements
 * @return Allocated string with replacements applied. Caller must free with
 *         yardstick_free_string().
 */
char* yardstick_apply_replacements(
    const char* sql,
    const YardstickReplacement* replacements,
    size_t count
);

/**
 * Replace a single range in SQL.
 *
 * @param sql         Original SQL string
 * @param start       Start byte position
 * @param end         End byte position (exclusive)
 * @param replacement Replacement text
 * @return Allocated string with replacement. Caller must free with yardstick_free_string().
 */
char* yardstick_replace_range(
    const char* sql,
    uint32_t start,
    uint32_t end,
    const char* replacement
);

/* A non-NULL dimension selects only outer references to that dimension. */
char* yardstick_qualify_expression(const char* expr, const char* qualifier, const char* dimension);

/**
 * Free a string allocated by yardstick functions.
 */
void yardstick_free_string(char* ptr);

/* =============================================================================
 * FFI Functions - Measure Expansion
 * ============================================================================= */

/**
 * Expand a single AGGREGATE() call to SQL.
 *
 * @param measure_name   Name of the measure being aggregated
 * @param agg_func       Aggregation function: "SUM", "COUNT", etc.
 * @param modifiers      Array of AT modifiers (can be NULL)
 * @param modifier_count Number of modifiers
 * @param table_name     Source table name
 * @param outer_alias    Outer query alias (can be NULL)
 * @param outer_where    Outer query WHERE clause (can be NULL)
 * @param group_by_cols  Array of GROUP BY column names (can be NULL)
 * @param group_by_count Number of GROUP BY columns
 * @return Allocated string with expanded SQL. Caller must free with yardstick_free_string().
 */
char* yardstick_expand_aggregate_call(
    const char* measure_name,
    const char* agg_func,
    const YardstickAtModifier* modifiers,
    size_t modifier_count,
    const char* table_name,
    const char* outer_alias,
    const char* outer_where,
    const char* const* group_by_cols,
    size_t group_by_count
);

/* =============================================================================
 * Existing FFI Functions (backward compatibility)
 * ============================================================================= */

/* These match the current ffi.rs interface */

struct YardstickCreateViewResult {
    bool is_measure_view;
    char* view_name;
    char* clean_sql;
    char* error;
};

struct YardstickAggregateResult {
    bool had_aggregate;
    char* expanded_sql;
    char* error;
    char* warnings;
};

struct YardstickMeasureAggResult {
    char* aggregation;
    char* view_name;
};

bool yardstick_has_as_measure(const char* sql);
bool yardstick_has_aggregate(const char* sql);
bool yardstick_drop_measure_view_from_sql(const char* sql);
bool yardstick_has_curly_brace(const char* sql);
bool yardstick_has_at_syntax(const char* sql);

char* yardstick_expand_curly_braces(const char* sql);
char* yardstick_extract_view_name(const char* sql);
char* yardstick_extract_drop_view_name(const char* sql);
void* yardstick_snapshot_measure_view(const char* view_name);
void* yardstick_empty_measure_view_snapshot(void);
void yardstick_restore_measure_view_snapshot(const char* view_name, void* snapshot);
void yardstick_free_measure_view_snapshot(void* snapshot);
struct YardstickCreateViewResult yardstick_process_create_view(const char* sql);
struct YardstickAggregateResult yardstick_expand_aggregate(const char* sql);
struct YardstickAggregateResult yardstick_expand_inherited_projection(const char* sql);
struct YardstickMeasureAggResult yardstick_get_measure_aggregation(const char* column_name);

void yardstick_free(char* ptr);
void yardstick_free_create_view_result(struct YardstickCreateViewResult result);
void yardstick_free_aggregate_result(struct YardstickAggregateResult result);
void yardstick_free_measure_agg_result(struct YardstickMeasureAggResult result);

#ifdef __cplusplus
}
#endif

#endif /* YARDSTICK_FFI_H */
