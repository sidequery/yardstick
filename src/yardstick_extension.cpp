#define DUCKDB_EXTENSION_MAIN

#include "yardstick_extension.hpp"
#include "yardstick_parser_compat.hpp"
#include "duckdb/main/client_config.hpp"
#include "duckdb/main/client_data.hpp"
#include "duckdb/main/database_manager.hpp"
#include "duckdb/catalog/catalog_search_path.hpp"
#include "yardstick_parser_extension.hpp"
#include "frontend_peg.hpp"
#include "measure_windows.hpp"
#include "aggregate_decorations.hpp"
#include "aggregate_state.hpp"
#include "definition_store.hpp"
#include "duckdb/parser/statement/multi_statement.hpp"
#include "duckdb/parser/statement/prepare_statement.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/parser_extension.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/parser/parsed_data/create_scalar_function_info.hpp"
#include "duckdb/parser/statement/explain_statement.hpp"
#include "duckdb/parser/statement/extension_statement.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/view_catalog_entry.hpp"
#include "duckdb/catalog/entry_lookup_info.hpp"
#include "duckdb/parser/statement/create_statement.hpp"
#include "duckdb/parser/statement/drop_statement.hpp"
#include "duckdb/parser/statement/alter_statement.hpp"
#include "duckdb/parser/parsed_data/alter_table_info.hpp"
#include "duckdb/parser/parsed_data/create_view_info.hpp"
#include "duckdb/parser/parsed_data/create_table_info.hpp"
#include "duckdb/parser/parsed_data/drop_info.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/parser/statement/insert_statement.hpp"
#include "duckdb/parser/tableref/subqueryref.hpp"
#include "duckdb/parser/tableref/basetableref.hpp"
#if YARDSTICK_GRAMMAR_EXTENSION
#include "duckdb/parser/parsed_data/create_macro_info.hpp"
#include "native_statement_traversal.hpp"
#include "duckdb/common/re2_regex.hpp"
#include "duckdb/parser/expression/parameter_expression.hpp"
#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/expression/lambda_expression.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "duckdb/planner/bind_context.hpp"
#include "duckdb/parser/expression/star_expression.hpp"
#include "duckdb/parser/parsed_expression_iterator.hpp"
#include "duckdb/parser/query_node/recursive_cte_node.hpp"
#include "duckdb/parser/query_node/select_node.hpp"
#include "duckdb/parser/query_node/set_operation_node.hpp"
#include "duckdb/parser/expression/subquery_expression.hpp"
#include "duckdb/parser/tableref/emptytableref.hpp"
#include "duckdb/parser/tableref/joinref.hpp"
#endif
#include "duckdb/planner/operator/logical_create.hpp"
#include "duckdb/planner/operator/logical_prepare.hpp"
#include <exception>
#include <map>
#include <optional>
#include "duckdb/logging/logger.hpp"

#include <algorithm>
#include <type_traits>
#include <utility>

// Include FFI types header
#include "yardstick_ffi.h"

// Forward declare C++ parser FFI functions (defined in yardstick_parser_ffi.cpp)
extern "C" {
    YardstickAggregateCallList* yardstick_find_aggregates(const char* sql);
    void yardstick_free_aggregate_list(YardstickAggregateCallList* list);
    YardstickSelectInfo* yardstick_parse_select(const char* sql);
    void yardstick_free_select_info(YardstickSelectInfo* info);
    YardstickExpressionInfo* yardstick_parse_expression(const char* expr);
    void yardstick_free_expression_info(YardstickExpressionInfo* info);
    YardstickCreateViewInfo* yardstick_parse_create_view(const char* sql);
    void yardstick_free_create_view_info(YardstickCreateViewInfo* info);
    char* yardstick_replace_range(const char* sql, uint32_t start, uint32_t end, const char* replacement);
    char* yardstick_apply_replacements(const char* sql, const YardstickReplacement* replacements, size_t count);
    char* yardstick_qualify_expression(const char* expr, const char* qualifier, const char* dimension);
    void yardstick_free_string(char* ptr);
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
}

// Rust FFI - Julian Hyde "Measures in SQL" (arXiv:2406.00251)
// Note: Struct types (YardstickCreateViewResult, YardstickAggregateResult, etc.)
// are already defined in yardstick_ffi.h
extern "C" {
    char *yardstick_rewrite_percentile_within_group(const char *sql);
    bool yardstick_has_as_measure(const char *sql);
    bool yardstick_has_aggregate(const char *sql);
    bool yardstick_drop_measure_view_from_sql(const char *sql);
    char *yardstick_extract_view_name(const char *sql);
    char *yardstick_extract_drop_view_name(const char *sql);
    void *yardstick_snapshot_measure_view(const char *view_name);
    void *yardstick_empty_measure_view_snapshot();
    void yardstick_restore_measure_view_snapshot(const char *view_name, void *snapshot);
    void yardstick_free_measure_view_snapshot(void *snapshot);
    YardstickCreateViewResult yardstick_process_create_view(const char *sql);
    YardstickAggregateResult yardstick_expand_aggregate(const char *sql);
    void yardstick_free(char *ptr);
    void yardstick_free_create_view_result(YardstickCreateViewResult result);
    void yardstick_free_aggregate_result(YardstickAggregateResult result);

    // Initialize parser FFI function pointers in Rust
    void yardstick_init_parser_ffi(
        YardstickAggregateCallList* (*find_aggregates)(const char*),
        void (*free_aggregate_list)(YardstickAggregateCallList*),
        YardstickSelectInfo* (*parse_select)(const char*, const char* const*, size_t, bool),
        void (*free_select_info)(YardstickSelectInfo*),
        YardstickExpressionInfo* (*parse_expression)(const char*),
        void (*free_expression_info)(YardstickExpressionInfo*),
        YardstickCreateViewInfo* (*parse_create_view)(const char*),
        void (*free_create_view_info)(YardstickCreateViewInfo*),
        char* (*replace_range)(const char*, uint32_t, uint32_t, const char*),
        char* (*apply_replacements)(const char*, const YardstickReplacement*, size_t),
        char* (*qualify_expression)(const char*, const char*, const char*),
        char* (*inline_order_by_subquery_aliases)(const char*, const char* const*, size_t),
        void (*free_string)(char*),
        char* (*expand_aggregate_call)(const char*, const char*, const YardstickAtModifier*, size_t, const char*, const char*, const char*, const char* const*, size_t),
        YardstickCurrentReferenceList* (*find_current_references)(const char*),
        void (*free_current_references)(YardstickCurrentReferenceList*),
        char* (*current_choices)(const char*, const char*, const char*, const char*, char**),
        char* (*current_domain)(const char*, const char*, bool),
        int32_t (*expressions_equal)(const char*, const char*),
        YardstickQueryScopeList* (*find_query_scopes)(const char*),
        void (*free_query_scopes)(YardstickQueryScopeList*),
        char* (*rewrite_visible_filter)(const char*, const char*, const char* const*, const char* const*, size_t,
                                        const char* const*, size_t, const char* const*, size_t,
                                        const char* const*, size_t, char**, char**),
        char* (*decorate_measure)(const char*, const char*, const char* const*, const char* const*, size_t,
                                  const char* const*, size_t, const char* const*, size_t, char**),
        char* (*window_marker)(const char*, const char*, char**),
        char* (*rewrite_measure_windows)(const char*, const YardstickWindowSource*, size_t,
                                         const YardstickWindowCall*, size_t, const char* const*, size_t,
                                         const char* const*, size_t, char**),
        char* (*resolve_measure_reference)(const char*, const char*, const char* const*, size_t, char**)
    );
}

namespace duckdb {

// Rewrites must preserve the caller's grammar while avoiding parser-override
// recursion. Outside an override, legacy callers retain the default parser.
static ParserOptions YardstickParserOptions() {
#if YARDSTICK_GRAMMAR_EXTENSION
    if (auto *options = CurrentNativeYardstickParserOptions()) {
        return *options;
    }
#endif
    return YardstickBuiltinParserOptions();
}

static std::string RewritePercentileWithinGroup(const std::string &sql) {
    // Canonicalize before registration so stored expressions and executable SQL
    // share the same percentile lowering on every supported DuckDB version.
    char *rewritten = yardstick_rewrite_percentile_within_group(sql.c_str());
    if (!rewritten) {
        throw InvalidInputException("Failed to normalize percentile expressions");
    }
    std::string result(rewritten);
    yardstick_free(rewritten);
    return result;
}

//=============================================================================
// TABLE FUNCTION: yardstick(sql) - Execute SQL with AGGREGATE() expansion
//=============================================================================

static std::string AggregateWarnings(YardstickAggregateResult &result);
void HandleAggregateWarnings(ClientContext &context, const string &warnings);


#if YARDSTICK_GRAMMAR_EXTENSION
struct DeferredMeasureFunctionInfo : public TableFunctionInfo {
    explicit DeferredMeasureFunctionInfo(shared_ptr<ParserExtensionInfo> parser_info_p)
        : parser_info(std::move(parser_info_p)) {
    }
    shared_ptr<ParserExtensionInfo> parser_info;
};
#endif


static void YardstickWarningFunction(DataChunk &input, ExpressionState &state, Vector &result) {
    if (input.ColumnCount() > 0 && input.size() > 0) {
        auto warnings = input.data[0].GetValue(0);
        if (!warnings.IsNull()) {
            HandleAggregateWarnings(state.GetContext(), warnings.GetValue<string>());
        }
    }
    result.SetVectorType(VectorType::CONSTANT_VECTOR);
    ConstantVector::SetNull(result, false);
    ConstantVector::GetData<bool>(result)[0] = true;
}

//=============================================================================
// PARSER EXTENSION
//=============================================================================

// Check if query starts with SEMANTIC keyword (case insensitive)
static bool StartsWithSemantic(const std::string &query, std::string &stripped_query) {
    size_t start = 0;
    while (start < query.size() && std::isspace(query[start])) {
        start++;
    }

    const char *prefix = "SEMANTIC";
    size_t prefix_len = 8;

    if (query.size() - start < prefix_len) {
        return false;
    }

    for (size_t i = 0; i < prefix_len; i++) {
        if (std::toupper(query[start + i]) != prefix[i]) {
            return false;
        }
    }

    if (start + prefix_len < query.size() && !std::isspace(query[start + prefix_len])) {
        return false;
    }

    stripped_query = query.substr(start + prefix_len);
    return true;
}

static std::vector<std::string> SplitSqlStatements(const std::string &sql) {
    if (sql.find(';') == std::string::npos) {
        return {sql};
    }
    // Both DuckDB lexers expose statement terminators as operator tokens.
    // Slice the original bytes so escapes, dollar tags and comments survive
    // deferred parsing with the same spelling as in the caller's batch.
    std::vector<std::string> statements;
    size_t start = 0;
    for (const auto &token : Parser::Tokenize(sql)) {
        if (token.type == SimplifiedTokenType::SIMPLIFIED_TOKEN_OPERATOR && sql[token.start] == ';') {
            statements.push_back(sql.substr(start, token.start - start));
            start = token.start + 1;
        }
    }
    statements.push_back(sql.substr(start));
    return statements;
}

static bool IsIdentifierChar(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

static size_t SkipWhitespaceAndComments(const std::string &sql, size_t pos) {
    while (pos < sql.size()) {
        if (std::isspace(static_cast<unsigned char>(sql[pos]))) {
            pos++;
            continue;
        }
        if (pos + 1 < sql.size() && sql[pos] == '-' && sql[pos + 1] == '-') {
            pos += 2;
            while (pos < sql.size() && sql[pos] != '\n') {
                pos++;
            }
            continue;
        }
        if (pos + 1 < sql.size() && sql[pos] == '/' && sql[pos + 1] == '*') {
            pos += 2;
            idx_t depth = 1;
            while (depth && pos + 1 < sql.size()) {
                if (sql[pos] == '/' && sql[pos + 1] == '*') {
                    depth++;
                    pos += 2;
                } else if (sql[pos] == '*' && sql[pos + 1] == '/') {
                    depth--;
                    pos += 2;
                } else {
                    pos++;
                }
            }
            if (depth) return sql.size();
            continue;
        }
        break;
    }
    return pos;
}

static bool ConsumeKeyword(const std::string &sql, size_t &pos, const char *keyword) {
    size_t keyword_len = strlen(keyword);
    if (pos + keyword_len > sql.size()) {
        return false;
    }
    for (size_t i = 0; i < keyword_len; i++) {
        if (std::toupper(static_cast<unsigned char>(sql[pos + i])) != keyword[i]) {
            return false;
        }
    }
    if (pos + keyword_len < sql.size() && IsIdentifierChar(sql[pos + keyword_len])) {
        return false;
    }
    pos += keyword_len;
    return true;
}

#if YARDSTICK_GRAMMAR_EXTENSION
string NormalizeNativeMeasureShorthand(const string &sql) {
    // DuckDB synthesizes stars without source offsets in TABLE t and FROM t.
    // Give each one a span, including inside DDL, CTEs and set operands.
    std::unique_ptr<YardstickQueryScopeList, decltype(&yardstick_free_query_scopes)> scopes(
        FindNativeYardstickQueryScopes(sql.c_str(), true), yardstick_free_query_scopes);
    auto normalized = sql;
    for (idx_t i = scopes ? scopes->count : 0; i > 0; i--) {
        auto &scope = scopes->scopes[i - 1];
        size_t pos = scope.start_pos;
        if (ConsumeKeyword(sql, pos, "SUMMARIZE") || ConsumeKeyword(sql, pos, "DESCRIBE") ||
            ConsumeKeyword(sql, pos, "DESC")) {
            normalized.insert(pos, " SELECT * FROM ");
        } else if (ConsumeKeyword(sql, pos, "TABLE")) {
            normalized.replace(scope.start_pos, pos - scope.start_pos, "SELECT * FROM");
        } else if (ConsumeKeyword(sql, pos, "FROM")) {
            auto fragment = sql.substr(scope.start_pos, scope.end_pos - scope.start_pos);
            Parser parser(*CurrentNativeYardstickParserOptions());
            if (!ParseNativeYardstickQuery(fragment, parser) || parser.statements.size() != 1 ||
                parser.statements[0]->type != StatementType::SELECT_STATEMENT) continue;
            auto &node = *parser.statements[0]->Cast<SelectStatement>().node;
            if (node.type != QueryNodeType::SELECT_NODE) continue;
            auto &items = node.Cast<SelectNode>().select_list;
            if (items.size() == 1 && items[0]->GetExpressionClass() == ExpressionClass::STAR &&
                !items[0]->GetQueryLocation().IsValid()) normalized.insert(scope.start_pos, "SELECT * ");
        }
    }
    return normalized;
}

string LowerNativeMeasureStatement(const string &sql, bool *inline_measures) {
    // A failed layout probe may fall back to compatibility parsing. Reject
    // unsafe table function arguments before any lowering path can do so.
    Parser inputs(*CurrentNativeYardstickParserOptions());
    auto routed = sql;
    if (ParseNativeDefinitionSources(sql, inputs) && inputs.statements.size() == 1) {
        ValidateNativeProbeInputs(*inputs.statements[0]);
        routed = NormalizeNativeDmlInputs(sql, *inputs.statements[0]);
    }
    auto normalized = NormalizeNativeMeasureShorthand(ExpandStaticQuerySources(routed));
    auto lowered = LowerInlineMeasureDeclarations(normalized);
    if (inline_measures) *inline_measures = lowered != normalized;
    return lowered;
}
#endif

static bool StartsWithCreateViewStatement(const std::string &sql) {
    size_t pos = SkipWhitespaceAndComments(sql, 0);
    if (!ConsumeKeyword(sql, pos, "CREATE")) {
        return false;
    }

    pos = SkipWhitespaceAndComments(sql, pos);
    if (ConsumeKeyword(sql, pos, "OR")) {
        pos = SkipWhitespaceAndComments(sql, pos);
        if (!ConsumeKeyword(sql, pos, "REPLACE")) {
            return false;
        }
        pos = SkipWhitespaceAndComments(sql, pos);
    }

    if (ConsumeKeyword(sql, pos, "TEMPORARY") ||
        ConsumeKeyword(sql, pos, "TEMP")) {
        pos = SkipWhitespaceAndComments(sql, pos);
    }

    return ConsumeKeyword(sql, pos, "VIEW");
}

static bool IsTemporaryCreateViewStatement(const std::string &sql) {
    size_t pos = SkipWhitespaceAndComments(sql, 0);
    if (!ConsumeKeyword(sql, pos, "CREATE")) {
        return false;
    }

    pos = SkipWhitespaceAndComments(sql, pos);
    if (ConsumeKeyword(sql, pos, "OR")) {
        pos = SkipWhitespaceAndComments(sql, pos);
        if (!ConsumeKeyword(sql, pos, "REPLACE")) {
            return false;
        }
        pos = SkipWhitespaceAndComments(sql, pos);
    }

    return ConsumeKeyword(sql, pos, "TEMPORARY") ||
           ConsumeKeyword(sql, pos, "TEMP");
}

static bool StartsWithDropViewStatement(const std::string &sql) {
    size_t pos = SkipWhitespaceAndComments(sql, 0);
    if (!ConsumeKeyword(sql, pos, "DROP")) {
        return false;
    }
    pos = SkipWhitespaceAndComments(sql, pos);
    return ConsumeKeyword(sql, pos, "VIEW");
}

static bool StartsWithSelectStatement(const std::string &sql) {
    size_t pos = SkipWhitespaceAndComments(sql, 0);
    return ConsumeKeyword(sql, pos, "SELECT");
}

struct MeasureRewriteResult {
    bool had_measure_view = false;
    bool had_aggregate = false;
    std::string rewritten_sql;
    std::string error;
};

struct MeasureViewSnapshot {
    std::string view_name;
    void *snapshot = nullptr;
};

static void RestoreMeasureViewSnapshots(std::vector<MeasureViewSnapshot> &snapshots) {
    for (auto it = snapshots.rbegin(); it != snapshots.rend(); ++it) {
        yardstick_restore_measure_view_snapshot(it->view_name.c_str(), it->snapshot);
    }
    snapshots.clear();
}

static void FreeMeasureViewSnapshots(std::vector<MeasureViewSnapshot> &snapshots) {
    for (auto &snapshot : snapshots) {
        yardstick_free_measure_view_snapshot(snapshot.snapshot);
    }
    snapshots.clear();
}

static MeasureViewSnapshot SnapshotMeasureView(const std::string &view_name) {
    return {view_name, yardstick_snapshot_measure_view(view_name.c_str())};
}

static bool EqualsCaseInsensitive(const std::string &left, const std::string &right) {
    if (left.size() != right.size()) {
        return false;
    }
    for (idx_t i = 0; i < left.size(); i++) {
        if (std::tolower(static_cast<unsigned char>(left[i])) !=
            std::tolower(static_cast<unsigned char>(right[i]))) {
            return false;
        }
    }
    return true;
}

static bool RemoveCaseInsensitive(std::vector<std::string> &values, const std::string &value) {
    bool removed = false;
    for (auto it = values.begin(); it != values.end();) {
        if (EqualsCaseInsensitive(*it, value)) {
            it = values.erase(it);
            removed = true;
        } else {
            ++it;
        }
    }
    return removed;
}

static bool ContainsCaseInsensitive(const std::vector<std::string> &values, const std::string &value) {
    for (auto &candidate : values) {
        if (EqualsCaseInsensitive(candidate, value)) {
            return true;
        }
    }
    return false;
}

static bool RestoreAndRemoveTemporarySnapshot(std::vector<MeasureViewSnapshot> &snapshots,
                                              const std::string &view_name) {
    bool restored = false;
    for (auto it = snapshots.begin(); it != snapshots.end();) {
        if (EqualsCaseInsensitive(it->view_name, view_name)) {
            if (!restored) {
                yardstick_restore_measure_view_snapshot(it->view_name.c_str(), it->snapshot);
                restored = true;
            } else {
                yardstick_free_measure_view_snapshot(it->snapshot);
            }
            it = snapshots.erase(it);
        } else {
            ++it;
        }
    }
    return restored;
}

static bool HasMeasureSnapshot(const std::vector<MeasureViewSnapshot> &snapshots,
                               const std::string &view_name) {
    for (auto &snapshot : snapshots) {
        if (EqualsCaseInsensitive(snapshot.view_name, view_name)) {
            return true;
        }
    }
    return false;
}

static bool TransferTemporarySnapshotForPermanentDrop(std::vector<MeasureViewSnapshot> &temporary_snapshots,
                                                      const std::string &view_name,
                                                      std::vector<MeasureViewSnapshot> &rollback_snapshots) {
    for (auto &snapshot : temporary_snapshots) {
        if (EqualsCaseInsensitive(snapshot.view_name, view_name)) {
            rollback_snapshots.push_back({snapshot.view_name, snapshot.snapshot});
            snapshot.snapshot = yardstick_empty_measure_view_snapshot();
            return true;
        }
    }
    return false;
}

static bool RestoreShadowedPermanentMetadata(std::vector<MeasureViewSnapshot> &temporary_snapshots,
                                             const std::string &view_name) {
    for (auto &snapshot : temporary_snapshots) {
        if (EqualsCaseInsensitive(snapshot.view_name, view_name)) {
            void *permanent_snapshot = snapshot.snapshot;
            snapshot.snapshot = yardstick_snapshot_measure_view(snapshot.view_name.c_str());
            yardstick_restore_measure_view_snapshot(snapshot.view_name.c_str(), permanent_snapshot);
            return true;
        }
    }
    return false;
}

static void RestoreTemporaryMetadata(std::vector<MeasureViewSnapshot> &temporary_snapshots,
                                     const std::vector<std::string> &view_names) {
    for (auto &view_name : view_names) {
        for (auto &snapshot : temporary_snapshots) {
            if (EqualsCaseInsensitive(snapshot.view_name, view_name)) {
                void *permanent_snapshot = yardstick_snapshot_measure_view(snapshot.view_name.c_str());
                yardstick_restore_measure_view_snapshot(snapshot.view_name.c_str(), snapshot.snapshot);
                snapshot.snapshot = permanent_snapshot;
                break;
            }
        }
    }
}

static bool IsUnqualifiedOrTemporarySchemaReference(const std::vector<std::string> &qualified_name);

static bool TableRefMatchesView(const std::vector<std::string> &table_name,
                                const std::string &view_name,
                                bool qualified_permanent) {
    if (table_name.empty() || !EqualsCaseInsensitive(table_name.back(), view_name)) {
        return false;
    }
    bool temporary_reference = IsUnqualifiedOrTemporarySchemaReference(table_name);
    return qualified_permanent ? !temporary_reference : temporary_reference;
}

static std::string SelectPortionForTableAnalysis(const std::string &sql) {
    auto start = SkipWhitespaceAndComments(sql, 0);
    if (ConsumeKeyword(sql, start, "FROM")) return sql;
    std::string dollar_quote_end;
    bool in_single_quote = false;
    bool in_double_quote = false;
    bool in_line_comment = false;
    bool in_block_comment = false;
    idx_t depth = 0;

    for (idx_t i = 0; i < sql.size(); i++) {
        char c = sql[i];
        char next = i + 1 < sql.size() ? sql[i + 1] : '\0';

        if (in_line_comment) {
            if (c == '\n') {
                in_line_comment = false;
            }
            continue;
        }
        if (in_block_comment) {
            if (c == '*' && next == '/') {
                in_block_comment = false;
                i++;
            }
            continue;
        }
        if (!dollar_quote_end.empty()) {
            if (sql.compare(i, dollar_quote_end.size(), dollar_quote_end) == 0) {
                i += dollar_quote_end.size() - 1;
                dollar_quote_end.clear();
            }
            continue;
        }
        if (in_single_quote) {
            if (c == '\'' && next == '\'') {
                i++;
            } else if (c == '\'') {
                in_single_quote = false;
            }
            continue;
        }
        if (in_double_quote) {
            if (c == '"' && next == '"') {
                i++;
            } else if (c == '"') {
                in_double_quote = false;
            }
            continue;
        }

        if (c == '-' && next == '-') {
            in_line_comment = true;
            i++;
            continue;
        }
        if (c == '/' && next == '*') {
            in_block_comment = true;
            i++;
            continue;
        }
        if (c == '\'') {
            in_single_quote = true;
            continue;
        }
        if (c == '"') {
            in_double_quote = true;
            continue;
        }
        if (c == '$') {
            idx_t tag_end = i + 1;
            while (tag_end < sql.size() && sql[tag_end] != '$') {
                char tag_char = sql[tag_end];
                if (!std::isalnum(static_cast<unsigned char>(tag_char)) && tag_char != '_') {
                    break;
                }
                tag_end++;
            }
            if (tag_end < sql.size() && sql[tag_end] == '$') {
                dollar_quote_end = sql.substr(i, tag_end - i + 1);
                i = tag_end;
                continue;
            }
        }

        if (c == '(') {
            depth++;
            continue;
        }
        if (c == ')' && depth > 0) {
            depth--;
            continue;
        }

        size_t pos = i;
        if (depth == 0 && ConsumeKeyword(sql, pos, "WITH")) {
            return sql.substr(i);
        }

        pos = i;
        if (depth == 0 && ConsumeKeyword(sql, pos, "SELECT")) {
            return sql.substr(i);
        }
        pos = i;
        if (depth == 0 && (i == 0 || !IsIdentifierChar(sql[i - 1])) && ConsumeKeyword(sql, pos, "PIVOT")) {
            return sql.substr(i);
        }
    }

    return sql;
}

static std::vector<std::string> ReadQualifiedIdentifier(const std::string &sql, size_t &pos) {
    std::vector<std::string> parts;
    while (pos < sql.size()) {
        std::string part;
        if (sql[pos] == '"') {
            pos++;
            bool closed = false;
            while (pos < sql.size()) {
                if (sql[pos] == '"' && pos + 1 < sql.size() && sql[pos + 1] == '"') {
                    part += '"';
                    pos += 2;
                    continue;
                }
                if (sql[pos] == '"') {
                    pos++;
                    closed = true;
                    break;
                }
                part += sql[pos++];
            }
            if (!closed || part.empty()) {
                return {};
            }
        } else {
            size_t start = pos;
            while (pos < sql.size() && IsIdentifierChar(sql[pos])) {
                pos++;
            }
            if (pos == start) {
                return {};
            }
            part = sql.substr(start, pos - start);
        }
        parts.push_back(std::move(part));
        pos = SkipWhitespaceAndComments(sql, pos);
        if (pos == sql.size() || sql[pos] != '.') {
            return parts;
        }
        pos = SkipWhitespaceAndComments(sql, pos + 1);
    }
    return {}; // A trailing dot does not form a qualified identifier.
}

static bool IsUnqualifiedOrTemporarySchemaReference(const std::vector<std::string> &qualified_name) {
    if (qualified_name.size() < 2) {
        return true;
    }

    auto &schema = qualified_name[qualified_name.size() - 2];
    return EqualsCaseInsensitive(schema, "temp") ||
           EqualsCaseInsensitive(schema, "temporary") ||
           EqualsCaseInsensitive(schema, "pg_temp");
}

static bool IsExtractFromKeyword(const std::string &sql, idx_t from_pos) {
    idx_t depth = 0;
    for (idx_t i = from_pos; i > 0; i--) {
        char c = sql[i - 1];
        if (c == ')') {
            depth++;
            continue;
        }
        if (c != '(') {
            continue;
        }
        if (depth > 0) {
            depth--;
            continue;
        }

        idx_t token_end = i - 1;
        while (token_end > 0 && std::isspace(static_cast<unsigned char>(sql[token_end - 1]))) {
            token_end--;
        }
        idx_t token_start = token_end;
        while (token_start > 0 && IsIdentifierChar(sql[token_start - 1])) {
            token_start--;
        }
        return EqualsCaseInsensitive(sql.substr(token_start, token_end - token_start), "EXTRACT");
    }
    return false;
}

static bool StatementTextReadsFromView(const std::string &sql,
                                       const std::string &view_name,
                                       bool qualified_permanent, bool include_table_shorthand = false) {
    std::string dollar_quote_end;
    bool in_single_quote = false;
    bool in_double_quote = false;
    bool in_line_comment = false;
    bool in_block_comment = false;

    for (idx_t i = 0; i < sql.size(); i++) {
        char c = sql[i];
        char next = i + 1 < sql.size() ? sql[i + 1] : '\0';

        if (in_line_comment) {
            if (c == '\n') {
                in_line_comment = false;
            }
            continue;
        }
        if (in_block_comment) {
            if (c == '*' && next == '/') {
                in_block_comment = false;
                i++;
            }
            continue;
        }
        if (!dollar_quote_end.empty()) {
            if (sql.compare(i, dollar_quote_end.size(), dollar_quote_end) == 0) {
                i += dollar_quote_end.size() - 1;
                dollar_quote_end.clear();
            }
            continue;
        }
        if (in_single_quote) {
            if (c == '\'' && next == '\'') {
                i++;
            } else if (c == '\'') {
                in_single_quote = false;
            }
            continue;
        }
        if (in_double_quote) {
            if (c == '"' && next == '"') {
                i++;
            } else if (c == '"') {
                in_double_quote = false;
            }
            continue;
        }

        if (c == '-' && next == '-') {
            in_line_comment = true;
            i++;
            continue;
        }
        if (c == '/' && next == '*') {
            in_block_comment = true;
            i++;
            continue;
        }
        if (c == '\'') {
            in_single_quote = true;
            continue;
        }
        if (c == '"') {
            in_double_quote = true;
            continue;
        }
        if (c == '$') {
            idx_t tag_end = i + 1;
            while (tag_end < sql.size() && sql[tag_end] != '$') {
                char tag_char = sql[tag_end];
                if (!std::isalnum(static_cast<unsigned char>(tag_char)) && tag_char != '_') {
                    break;
                }
                tag_end++;
            }
            if (tag_end < sql.size() && sql[tag_end] == '$') {
                dollar_quote_end = sql.substr(i, tag_end - i + 1);
                i = tag_end;
                continue;
            }
        }

        if (i > 0 && IsIdentifierChar(sql[i - 1])) continue;
        size_t pos = i;
        bool from_keyword = ConsumeKeyword(sql, pos, "FROM");
        if (from_keyword && IsExtractFromKeyword(sql, i)) {
            continue;
        }
        if (!from_keyword && !ConsumeKeyword(sql, pos, "JOIN") && !ConsumeKeyword(sql, pos, "PIVOT") &&
            !(include_table_shorthand && ConsumeKeyword(sql, pos, "TABLE"))) {
            continue;
        }

        pos = SkipWhitespaceAndComments(sql, pos);
        auto table_name = ReadQualifiedIdentifier(sql, pos);
        if (!table_name.empty() && TableRefMatchesView(table_name, view_name, qualified_permanent)) {
            return true;
        }
    }

    return false;
}

static bool StatementReadsFromView(const std::string &sql,
                                   const std::string &view_name,
                                   bool qualified_permanent = false) {
    std::string select_sql = SelectPortionForTableAnalysis(sql);
    YardstickSelectInfo *info = yardstick_parse_select(select_sql.c_str());
    if (!info || info->error) {
        if (info) {
            yardstick_free_select_info(info);
        }
        return StatementTextReadsFromView(select_sql, view_name, qualified_permanent);
    }

    bool found = false;
    bool has_subquery = false;
    for (idx_t i = 0; i < info->table_count; i++) {
        if (info->tables[i].is_subquery) {
            has_subquery = true;
            continue;
        }
        // Parser FFI exposes the decoded final name, without qualification.
        // Preserve literal dots here; qualified permanent references are
        // resolved by the source-aware fallback below.
        if (!qualified_permanent && info->tables[i].table_name &&
            EqualsCaseInsensitive(info->tables[i].table_name, view_name)) {
            found = true;
            break;
        }
    }

    size_t select_pos = SkipWhitespaceAndComments(select_sql, 0);
    bool starts_with_with = ConsumeKeyword(select_sql, select_pos, "WITH");
    select_pos = SkipWhitespaceAndComments(select_sql, 0);
    bool starts_with_pivot = ConsumeKeyword(select_sql, select_pos, "PIVOT");
    yardstick_free_select_info(info);
    // Dynamic top-level PIVOT starts with a generated enum declaration, so
    // SELECT inspection can return no root table even though its source is read.
    return found || ((qualified_permanent || starts_with_with || starts_with_pivot || has_subquery) &&
                     StatementTextReadsFromView(select_sql, view_name, qualified_permanent));
}

struct DropViewInfo {
    std::string sql;
    std::string view_name;
    bool targets_temporary_view = true;
};

static bool ExtractDropViewInfoFromSql(const std::string &sql, DropViewInfo &drop_view) {
    size_t pos = SkipWhitespaceAndComments(sql, 0);
    if (!ConsumeKeyword(sql, pos, "DROP")) {
        return false;
    }
    pos = SkipWhitespaceAndComments(sql, pos);
    if (!ConsumeKeyword(sql, pos, "VIEW")) {
        return false;
    }
    pos = SkipWhitespaceAndComments(sql, pos);
    if (ConsumeKeyword(sql, pos, "IF")) {
        pos = SkipWhitespaceAndComments(sql, pos);
        if (!ConsumeKeyword(sql, pos, "EXISTS")) {
            return false;
        }
        pos = SkipWhitespaceAndComments(sql, pos);
    }

    auto qualified_name = ReadQualifiedIdentifier(sql, pos);
    if (qualified_name.empty()) {
        return false;
    }
    pos = SkipWhitespaceAndComments(sql, pos);
    if (ConsumeKeyword(sql, pos, "CASCADE") ||
        ConsumeKeyword(sql, pos, "RESTRICT")) {
        pos = SkipWhitespaceAndComments(sql, pos);
    }
    while (pos < sql.size() && sql[pos] == ';') {
        pos++;
        pos = SkipWhitespaceAndComments(sql, pos);
    }
    if (pos < sql.size()) {
        return false;
    }

    drop_view.sql = sql;
    drop_view.view_name = qualified_name.back();
    drop_view.targets_temporary_view = IsUnqualifiedOrTemporarySchemaReference(qualified_name);
    return true;
}

static bool SnapshotAndDropMeasureViewFromSql(const std::string &sql,
                                              const std::string &view_name,
                                              bool targets_temporary_view,
                                              std::vector<MeasureViewSnapshot> &temporary_snapshots,
                                              std::vector<std::string> &pending_temporary_views,
                                              std::vector<std::string> &used_temporary_views,
                                              std::vector<MeasureViewSnapshot> &snapshots) {
    if (targets_temporary_view && HasMeasureSnapshot(temporary_snapshots, view_name)) {
        RemoveCaseInsensitive(pending_temporary_views, view_name);
        RemoveCaseInsensitive(used_temporary_views, view_name);
        yardstick_drop_measure_view_from_sql(sql.c_str());
        RestoreAndRemoveTemporarySnapshot(temporary_snapshots, view_name);
        return true;
    }
    if (!targets_temporary_view &&
        TransferTemporarySnapshotForPermanentDrop(temporary_snapshots, view_name, snapshots)) {
        return true;
    }

    snapshots.push_back(SnapshotMeasureView(view_name));
    yardstick_drop_measure_view_from_sql(sql.c_str());
    return true;
}

static string EscapeSqlStringLiteral(const string &sql) {
    string escaped_sql;
    for (char c : sql) {
        if (c == '\'') {
            escaped_sql += "''";
        } else {
            escaped_sql += c;
        }
    }
    return escaped_sql;
}

static std::string AggregateWarnings(YardstickAggregateResult &result) {
    return result.warnings ? string(result.warnings) : string();
}

static bool WarningsAsErrors(ClientContext &context) {
    Value setting;
    if (!context.TryGetCurrentSetting("warnings_as_errors", setting) || setting.IsNull()) {
        return false;
    }
    return setting.GetValue<bool>();
}

void HandleAggregateWarnings(ClientContext &context, const string &warnings) {
    if (warnings.empty()) {
        return;
    }
    if (WarningsAsErrors(context)) {
        throw InvalidInputException("%s", warnings);
    }
    DUCKDB_LOG_WARNING(context, "%s", warnings.c_str());
}

static string YardstickWrapperSql(const string &expanded_sql, const string &warnings) {
    string wrapper_sql = "SELECT * FROM system.main.yardstick('" + EscapeSqlStringLiteral(expanded_sql) + "'";
    if (!warnings.empty()) {
        wrapper_sql += ", '" + EscapeSqlStringLiteral(warnings) + "'";
    }
    wrapper_sql += ")";
    return wrapper_sql;
}

static string WrapYardstickSelect(const string &sql) {
    return YardstickWrapperSql(sql, "");
}

static string WarningStatementSql(const string &warnings) {
    return "SELECT yardstick_warning('" + EscapeSqlStringLiteral(warnings) + "')";
}

static bool ParsesAsSingleSelect(const string &sql) {
    Parser parser(YardstickParserOptions());
    try {
        parser.ParseQuery(sql);
    } catch (...) {
        return false;
    }
    return parser.statements.size() == 1 &&
           parser.statements[0]->type == StatementType::SELECT_STATEMENT;
}

static bool IsKeywordBoundary(char c) {
    return !std::isalnum(static_cast<unsigned char>(c)) && c != '_';
}

static idx_t FindTopLevelKeyword(const string &sql, const string &keyword, idx_t start = 0) {
    idx_t depth = 0;
    for (idx_t i = start; i < sql.size(); i++) {
        char c = sql[i];
        if (c == '\'') {
            i++;
            while (i < sql.size()) {
                if (sql[i] == '\'' && i + 1 < sql.size() && sql[i + 1] == '\'') {
                    i += 2;
                    continue;
                }
                if (sql[i] == '\'') {
                    break;
                }
                i++;
            }
            continue;
        }
        if (c == '"') {
            i++;
            while (i < sql.size()) {
                if (sql[i] == '"' && i + 1 < sql.size() && sql[i + 1] == '"') {
                    i += 2;
                    continue;
                }
                if (sql[i] == '"') {
                    break;
                }
                i++;
            }
            continue;
        }
        if (c == '-' && i + 1 < sql.size() && sql[i + 1] == '-') {
            i += 2;
            while (i < sql.size() && sql[i] != '\n' && sql[i] != '\r') {
                i++;
            }
            continue;
        }
        if (c == '/' && i + 1 < sql.size() && sql[i + 1] == '*') {
            i += 2;
            while (i + 1 < sql.size() && !(sql[i] == '*' && sql[i + 1] == '/')) {
                i++;
            }
            if (i + 1 < sql.size()) {
                i++;
            }
            continue;
        }
        if (c == '(') {
            depth++;
            continue;
        }
        if (c == ')' && depth > 0) {
            depth--;
            continue;
        }
        if (depth != 0 || i + keyword.size() > sql.size()) {
            continue;
        }
        bool matched = true;
        for (idx_t j = 0; j < keyword.size(); j++) {
            if (std::toupper(static_cast<unsigned char>(sql[i + j])) != keyword[j]) {
                matched = false;
                break;
            }
        }
        if (!matched) {
            continue;
        }
        bool left_ok = i == 0 || IsKeywordBoundary(sql[i - 1]);
        bool right_ok = i + keyword.size() >= sql.size() || IsKeywordBoundary(sql[i + keyword.size()]);
        if (left_ok && right_ok) {
            return i;
        }
    }
    return std::string::npos;
}

#if YARDSTICK_GRAMMAR_EXTENSION
// The lowered body validates the declaration. Keep its semantic inputs
// in the catalog so later invocations and PREPARE see replacements.
void RetainSemanticMacro(BoundStatement &bound, SQLStatement &original, const string &sql) {
    if (bound.plan->type != LogicalOperatorType::LOGICAL_CREATE_MACRO ||
        original.type != StatementType::CREATE_STATEMENT) return;
    auto &create = *original.Cast<CreateStatement>().info;
    if (create.type != CatalogType::MACRO_ENTRY && create.type != CatalogType::TABLE_MACRO_ENTRY) return;
    auto &macros = create.Cast<CreateMacroInfo>().macros;
    auto &target = bound.plan->Cast<LogicalCreate>().info->Cast<CreateMacroInfo>();
    // Keep the SQL in a real query source for callers DuckDB binds directly
    // (including other macros). This preserves AT suffixes outside the AST.
    if (macros.size() == 1 && macros[0]->parameters.empty()) {
        auto as = FindTopLevelKeyword(sql, "AS");
        if (as == string::npos) throw ParserException("Expected AS in CREATE MACRO");
        auto start = SkipWhitespaceAndComments(sql, as + 2);
        bool table = ConsumeKeyword(sql, start, "TABLE");
        auto body = (table ? "" : "SELECT ") + sql.substr(start);
        auto wrapper = "SELECT * FROM system.main.query('" + EscapeSqlStringLiteral(body) + "')";
        Parser parser(*CurrentNativeYardstickParserOptions());
        parser.ParseQuery(sql.substr(0, start) + (table ? " " + wrapper : "(" + wrapper + ")"));
        target.macros = std::move(parser.statements[0]->Cast<CreateStatement>().info->Cast<CreateMacroInfo>().macros);
    } else {
        // Parameter references must remain expressions for substitution.
        if (StringUtil::Contains(create.ToString(), "__yardstick_at")) {
            throw BinderException("An AT modifier in a parameterized or overloaded macro requires a separate view");
        }
        target.macros = std::move(macros);
    }
}
#endif

static idx_t SkipSqlWhitespace(const string &sql, idx_t i) {
    while (i < sql.size() && std::isspace(static_cast<unsigned char>(sql[i]))) {
        i++;
    }
    return i;
}

static idx_t SkipSqlWhitespaceAndComments(const string &sql, idx_t i) {
    while (i < sql.size()) {
        i = SkipSqlWhitespace(sql, i);
        if (i + 1 < sql.size() && sql[i] == '-' && sql[i + 1] == '-') {
            i += 2;
            while (i < sql.size() && sql[i] != '\n' && sql[i] != '\r') {
                i++;
            }
            continue;
        }
        if (i + 1 < sql.size() && sql[i] == '/' && sql[i + 1] == '*') {
            i += 2;
            while (i + 1 < sql.size() && !(sql[i] == '*' && sql[i + 1] == '/')) {
                i++;
            }
            if (i + 1 < sql.size()) {
                i += 2;
            }
            continue;
        }
        return i;
    }
    return i;
}

static bool KeywordAt(const string &sql, idx_t pos, const string &keyword) {
    if (pos + keyword.size() > sql.size()) {
        return false;
    }
    for (idx_t i = 0; i < keyword.size(); i++) {
        if (std::toupper(static_cast<unsigned char>(sql[pos + i])) != keyword[i]) {
            return false;
        }
    }
    bool left_ok = pos == 0 || IsKeywordBoundary(sql[pos - 1]);
    bool right_ok = pos + keyword.size() >= sql.size() || IsKeywordBoundary(sql[pos + keyword.size()]);
    return left_ok && right_ok;
}

static string StripTrailingSemicolon(string sql) {
    StringUtil::RTrim(sql);
    if (!sql.empty() && sql.back() == ';') {
        sql.pop_back();
        StringUtil::RTrim(sql);
    }
    return sql;
}

static idx_t FindMatchingParen(const string &sql, idx_t open_pos) {
    if (open_pos >= sql.size() || sql[open_pos] != '(') {
        return std::string::npos;
    }
    idx_t depth = 0;
    for (idx_t i = open_pos; i < sql.size(); i++) {
        char c = sql[i];
        if (c == '\'') {
            i++;
            while (i < sql.size()) {
                if (sql[i] == '\'' && i + 1 < sql.size() && sql[i + 1] == '\'') {
                    i += 2;
                    continue;
                }
                if (sql[i] == '\'') {
                    break;
                }
                i++;
            }
            continue;
        }
        if (c == '"') {
            i++;
            while (i < sql.size()) {
                if (sql[i] == '"' && i + 1 < sql.size() && sql[i + 1] == '"') {
                    i += 2;
                    continue;
                }
                if (sql[i] == '"') {
                    break;
                }
                i++;
            }
            continue;
        }
        if (c == '-' && i + 1 < sql.size() && sql[i + 1] == '-') {
            i += 2;
            while (i < sql.size() && sql[i] != '\n' && sql[i] != '\r') {
                i++;
            }
            continue;
        }
        if (c == '/' && i + 1 < sql.size() && sql[i + 1] == '*') {
            i += 2;
            while (i + 1 < sql.size() && !(sql[i] == '*' && sql[i + 1] == '/')) {
                i++;
            }
            if (i + 1 < sql.size()) {
                i++;
            }
            continue;
        }
        if (c == '(') {
            depth++;
        } else if (c == ')') {
            depth--;
            if (depth == 0) {
                return i;
            }
        }
    }
    return std::string::npos;
}

static bool IsWrappedInParens(const string &sql) {
    idx_t start = SkipSqlWhitespace(sql, 0);
    if (start >= sql.size() || sql[start] != '(') {
        return false;
    }
    idx_t close = FindMatchingParen(sql, start);
    if (close == std::string::npos) {
        return false;
    }
    idx_t tail = SkipSqlWhitespace(sql, close + 1);
    return tail == sql.size() || sql[tail] == ';';
}

static string UnwrapQueryBody(string sql) {
    sql = StripTrailingSemicolon(sql);
    while (IsWrappedInParens(sql)) {
        idx_t start = SkipSqlWhitespace(sql, 0);
        idx_t close = FindMatchingParen(sql, start);
        sql = sql.substr(start + 1, close - start - 1);
        sql = StripTrailingSemicolon(sql);
    }
    return sql;
}

static string WarningWrappedSelectSql(const string &query_sql, const string &warnings) {
    string query = UnwrapQueryBody(query_sql);
    return "WITH __yardstick_warning AS MATERIALIZED (" + WarningStatementSql(warnings) +
           "), __yardstick_query AS MATERIALIZED (\n" + query +
           "\n) SELECT __yardstick_query.* FROM __yardstick_warning CROSS JOIN __yardstick_query";
}

static idx_t FindParenthesizedQueryBodyAfter(const string &sql, idx_t start) {
    idx_t i = start;
    while (i < sql.size()) {
        i = SkipSqlWhitespace(sql, i);
        if (i >= sql.size()) {
            return std::string::npos;
        }
        if (sql[i] == '(') {
            auto close = FindMatchingParen(sql, i);
            if (close == std::string::npos) {
                return std::string::npos;
            }
            auto body_start = SkipSqlWhitespaceAndComments(sql, i + 1);
            if (KeywordAt(sql, body_start, "SELECT") || KeywordAt(sql, body_start, "WITH")) {
                return i;
            }
            i = close + 1;
            continue;
        }
        i++;
    }
    return std::string::npos;
}

static bool TryWarningWrappedNonSelectSql(const string &expanded_sql,
                                          const string &warnings,
                                          string &rewritten_sql) {
    // Keep warnings inside EXPLAIN's statement. Prepending a warning SELECT
    // executes it even for a nonexecuting EXPLAIN and adds a second result.
    Parser parser(YardstickParserOptions());
    parser.ParseQuery(expanded_sql);
    if (parser.statements.size() == 1 && parser.statements[0]->type == StatementType::EXPLAIN_STATEMENT) {
        auto &explain = parser.statements[0]->Cast<ExplainStatement>();
        rewritten_sql = expanded_sql;
        if (explain.explain_type == ExplainType::EXPLAIN_ANALYZE) {
            string body = explain.stmt->ToString();
            string warning_body;
            if (explain.stmt->type == StatementType::SELECT_STATEMENT) {
                warning_body = WarningWrappedSelectSql(body, warnings);
            } else if (!TryWarningWrappedNonSelectSql(body, warnings, warning_body)) {
                return false;
            }
            Parser body_parser(YardstickParserOptions());
            body_parser.ParseQuery(warning_body);
            explain.stmt = std::move(body_parser.statements[0]);
            rewritten_sql = explain.ToString();
        }
        return true;
    }
    string trimmed = expanded_sql;
    StringUtil::LTrim(trimmed);
    string upper = StringUtil::Upper(trimmed);

    auto insert_pos = FindTopLevelKeyword(expanded_sql, "INSERT");
    if (insert_pos != std::string::npos) {
        auto select_pos = FindTopLevelKeyword(expanded_sql, "SELECT", insert_pos + strlen("INSERT"));
        auto with_pos = FindTopLevelKeyword(expanded_sql, "WITH", insert_pos + strlen("INSERT"));
        idx_t body_pos = std::string::npos;
        if (select_pos != std::string::npos && with_pos != std::string::npos) {
            body_pos = select_pos < with_pos ? select_pos : with_pos;
        } else if (select_pos != std::string::npos) {
            body_pos = select_pos;
        } else {
            body_pos = with_pos;
        }
        if (body_pos != std::string::npos) {
            rewritten_sql = expanded_sql.substr(0, body_pos) +
                            WarningWrappedSelectSql(expanded_sql.substr(body_pos), warnings);
            return true;
        }
        body_pos = FindParenthesizedQueryBodyAfter(expanded_sql, insert_pos + strlen("INSERT"));
        if (body_pos != std::string::npos) {
            rewritten_sql = expanded_sql.substr(0, body_pos) +
                            WarningWrappedSelectSql(expanded_sql.substr(body_pos), warnings);
            return true;
        }
    }

    auto create_pos = FindTopLevelKeyword(expanded_sql, "CREATE");
    auto table_pos = create_pos == std::string::npos
                         ? std::string::npos
                         : FindTopLevelKeyword(expanded_sql, "TABLE", create_pos + strlen("CREATE"));
    auto as_pos = table_pos == std::string::npos
                      ? std::string::npos
                      : FindTopLevelKeyword(expanded_sql, "AS", table_pos + strlen("TABLE"));
    if (as_pos != std::string::npos && !StringUtil::StartsWith(upper, "CREATE VIEW")) {
        auto body_pos = SkipSqlWhitespace(expanded_sql, as_pos + strlen("AS"));
        if (body_pos < expanded_sql.size()) {
            rewritten_sql = expanded_sql.substr(0, as_pos + strlen("AS")) + " " +
                            WarningWrappedSelectSql(expanded_sql.substr(body_pos), warnings);
            return true;
        }
    }

    return false;
}

#if YARDSTICK_GRAMMAR_EXTENSION
static string BindExpandedBatchSelectAliases(const string &sql) {
    Parser parser(YardstickParserOptions());
    parser.ParseQuery(sql);
    if (parser.statements.size() != 1) return sql;
    auto &statement = *parser.statements[0];
    unique_ptr<SelectStatement> *select = nullptr;
    if (statement.type == StatementType::CREATE_STATEMENT) {
        auto &info = *statement.Cast<CreateStatement>().info;
        if (info.type == CatalogType::TABLE_ENTRY) {
            select = &info.Cast<CreateTableInfo>().query;
        }
    } else if (statement.type == StatementType::INSERT_STATEMENT) {
        select = &statement.Cast<InsertStatement>().node->select_statement;
    }
    if (!select || !*select) return sql;
    auto query = (*select)->ToString();
    if (!yardstick_requires_select_alias_binding(query.c_str())) return sql;
    Parser scoped(YardstickParserOptions());
    scoped.ParseQuery("SELECT * FROM system.main.yardstick_scoped('" + EscapeSqlStringLiteral(query) + "')");
    *select = unique_ptr_cast<SQLStatement, SelectStatement>(std::move(scoped.statements[0]));
    return statement.ToString();
}
#endif

static MeasureRewriteResult RewriteMeasureViewsStatementByStatement(
        const std::string &query,
        std::vector<MeasureViewSnapshot> &permanent_snapshots) {
    MeasureRewriteResult rewrite_result;
    std::vector<std::string> rewritten_statements;
    std::vector<MeasureViewSnapshot> temporary_snapshots;
    std::vector<std::string> pending_temporary_views;
    std::vector<std::string> used_temporary_views;
    std::vector<DropViewInfo> deferred_drop_views;
    bool catalog_statement_seen = false;
    bool executable_since_catalog_mutation = false;
    auto cleanup_temporary_measure_views = [&temporary_snapshots]() {
        RestoreMeasureViewSnapshots(temporary_snapshots);
    };
    auto apply_deferred_drop_views = [&](const std::string &skip_view_name = "") {
        for (auto &drop_view : deferred_drop_views) {
            if (!skip_view_name.empty() &&
                EqualsCaseInsensitive(drop_view.view_name, skip_view_name)) {
                continue;
            }
            SnapshotAndDropMeasureViewFromSql(drop_view.sql, drop_view.view_name,
                                              drop_view.targets_temporary_view,
                                              temporary_snapshots, pending_temporary_views,
                                              used_temporary_views,
                                              permanent_snapshots);
        }
        deferred_drop_views.clear();
    };
    auto has_deferred_drop_view = [&](const std::string &view_name) {
        for (auto &drop_view : deferred_drop_views) {
            if (EqualsCaseInsensitive(drop_view.view_name, view_name)) {
                return true;
            }
        }
        return false;
    };

    for (auto statement : SplitSqlStatements(query)) {
        StringUtil::Trim(statement);
        if (statement.empty()) {
            continue;
        }

        auto statement_body = statement.substr(SkipWhitespaceAndComments(statement, 0));
        std::string semantic_statement_body;
        if (StartsWithSemantic(statement_body, semantic_statement_body)) {
            statement_body = semantic_statement_body;
        }
        DropViewInfo drop_view;
        bool starts_with_drop_view = StartsWithDropViewStatement(statement_body);
        if (starts_with_drop_view && catalog_statement_seen && executable_since_catalog_mutation) {
            rewrite_result.error = "AS MEASURE batches cannot apply catalog changes after executable statements";
            cleanup_temporary_measure_views();
            return rewrite_result;
        }
        if (ExtractDropViewInfoFromSql(statement_body, drop_view)) {
            if (catalog_statement_seen && executable_since_catalog_mutation) {
                rewrite_result.error = "AS MEASURE batches cannot apply catalog changes after executable statements";
                cleanup_temporary_measure_views();
                return rewrite_result;
            }
            catalog_statement_seen = true;
            if (rewrite_result.had_measure_view) {
                SnapshotAndDropMeasureViewFromSql(statement_body, drop_view.view_name,
                                                  drop_view.targets_temporary_view,
                                                  temporary_snapshots, pending_temporary_views,
                                                  used_temporary_views,
                                                  permanent_snapshots);
            } else {
                deferred_drop_views.push_back(drop_view);
            }
            executable_since_catalog_mutation = false;
            rewritten_statements.push_back(statement_body);
            continue;
        }

        bool statement_has_measure = yardstick_has_as_measure(statement_body.c_str());
        std::string native_view_name;
#if YARDSTICK_GRAMMAR_EXTENSION
        if (auto *native = FindNativeYardstickMeasures(statement_body.c_str())) {
            statement_has_measure = native->is_measure_view;
            if (native->view_name) {
                native_view_name = native->view_name;
            }
            if (native->error) {
                rewrite_result.error = native->error;
            }
            yardstick_free_create_view_info(native);
            if (!rewrite_result.error.empty()) {
                cleanup_temporary_measure_views();
                return rewrite_result;
            }
        }
#endif
        if (statement_has_measure && StartsWithCreateViewStatement(statement_body)) {
            if (catalog_statement_seen && executable_since_catalog_mutation) {
                rewrite_result.error = "AS MEASURE batches cannot apply catalog changes after executable statements";
                cleanup_temporary_measure_views();
                return rewrite_result;
            }
            catalog_statement_seen = true;

            std::string rewritten_statement = RewritePercentileWithinGroup(statement_body);
            bool is_temporary_measure_view = IsTemporaryCreateViewStatement(statement_body);
            std::string view_name = native_view_name;
            if (view_name.empty()) {
                char *extracted_view_name = yardstick_extract_view_name(rewritten_statement.c_str());
                if (extracted_view_name) {
                    view_name = extracted_view_name;
                    yardstick_free(extracted_view_name);
                }
            }
            MeasureViewSnapshot snapshot;
            bool has_snapshot = false;
            if (!view_name.empty()) {
                snapshot = SnapshotMeasureView(view_name);
                has_snapshot = true;
            }
            bool preapplied_deferred_drop = false;
            if (is_temporary_measure_view && !view_name.empty() &&
                has_deferred_drop_view(view_name)) {
                apply_deferred_drop_views();
                if (has_snapshot) {
                    yardstick_free_measure_view_snapshot(snapshot.snapshot);
                    snapshot = SnapshotMeasureView(view_name);
                }
                preapplied_deferred_drop = true;
            }
            YardstickCreateViewResult result = yardstick_process_create_view(rewritten_statement.c_str());

            if (result.error) {
                rewrite_result.error = result.error;
                yardstick_free_create_view_result(result);
                if (has_snapshot) {
                    yardstick_free_measure_view_snapshot(snapshot.snapshot);
                }
                cleanup_temporary_measure_views();
                return rewrite_result;
            }

            if (result.is_measure_view) {
                rewrite_result.had_measure_view = true;
                executable_since_catalog_mutation = false;
                if (view_name.empty() && result.view_name) {
                    view_name = result.view_name;
                }
                if (!preapplied_deferred_drop) {
                    apply_deferred_drop_views(view_name);
                }
                if (is_temporary_measure_view && !view_name.empty()) {
                    if (has_snapshot) {
                        temporary_snapshots.push_back(snapshot);
                        pending_temporary_views.push_back(view_name);
                        has_snapshot = false;
                    }
                } else if (has_snapshot) {
                    permanent_snapshots.push_back(snapshot);
                    has_snapshot = false;
                }
                rewritten_statements.push_back(result.clean_sql);
            } else {
                rewritten_statements.push_back(statement);
            }

            if (has_snapshot) {
                yardstick_free_measure_view_snapshot(snapshot.snapshot);
            }
            yardstick_free_create_view_result(result);
            continue;
        }

        std::string aggregate_statement = statement_body;
        std::string semantic_stripped;
        if (StartsWithSemantic(aggregate_statement, semantic_stripped)) {
            aggregate_statement = semantic_stripped;
        }

        if (!yardstick_has_aggregate(aggregate_statement.c_str())) {
            rewritten_statements.push_back(statement);
            if (catalog_statement_seen) {
                executable_since_catalog_mutation = true;
            }
            continue;
        }

        std::vector<std::string> read_temporary_views;
        for (auto &view_name : pending_temporary_views) {
            if (StatementReadsFromView(aggregate_statement, view_name)) {
                read_temporary_views.push_back(view_name);
            }
        }
        if (!read_temporary_views.empty() && StartsWithSelectStatement(aggregate_statement)) {
            rewrite_result.error = "TEMPORARY AS MEASURE views cannot be returned directly from a statement batch";
            cleanup_temporary_measure_views();
            return rewrite_result;
        }

        std::vector<std::string> restored_shadowed_permanent_views;
        for (auto &view_name : pending_temporary_views) {
            if (StatementReadsFromView(aggregate_statement, view_name, true) &&
                RestoreShadowedPermanentMetadata(temporary_snapshots, view_name)) {
                restored_shadowed_permanent_views.push_back(view_name);
            }
        }

        YardstickAggregateResult result = yardstick_expand_aggregate(aggregate_statement.c_str());
        if (result.error) {
            RestoreTemporaryMetadata(temporary_snapshots, restored_shadowed_permanent_views);
            yardstick_free_aggregate_result(result);
            rewritten_statements.push_back(statement);
            if (catalog_statement_seen) {
                executable_since_catalog_mutation = true;
            }
            continue;
        }

        if (result.had_aggregate) {
            rewrite_result.had_aggregate = true;
            bool reads_pending_temporary_view = !read_temporary_views.empty();
            for (auto &view_name : read_temporary_views) {
                if (!ContainsCaseInsensitive(used_temporary_views, view_name)) {
                    used_temporary_views.push_back(view_name);
                }
            }
            string expanded_sql(result.expanded_sql);
            string warnings = AggregateWarnings(result);
#if YARDSTICK_GRAMMAR_EXTENSION
            if (!pending_temporary_views.empty()) {
                // Semantic lowering finishes before the temporary metadata is
                // restored. Only alias binding waits for the caller's catalog,
                // after the preceding CREATE TEMP VIEW has executed.
                expanded_sql = BindExpandedBatchSelectAliases(expanded_sql);
            }
#endif
            if (ParsesAsSingleSelect(expanded_sql)) {
                if (reads_pending_temporary_view) {
                    rewrite_result.error = "TEMPORARY AS MEASURE views cannot be returned directly from a statement batch";
                    yardstick_free_aggregate_result(result);
                    RestoreTemporaryMetadata(temporary_snapshots, restored_shadowed_permanent_views);
                    cleanup_temporary_measure_views();
                    return rewrite_result;
                }
                rewritten_statements.push_back(YardstickWrapperSql(expanded_sql, warnings));
            } else {
                if (!warnings.empty()) {
                    string warning_sql;
                    if (TryWarningWrappedNonSelectSql(expanded_sql, warnings, warning_sql)) {
                        rewritten_statements.push_back(warning_sql);
                    } else {
                        rewritten_statements.push_back(WarningStatementSql(warnings) + ";\n" + expanded_sql);
                    }
                } else {
                    rewritten_statements.push_back(expanded_sql);
                }
            }
        } else {
            rewritten_statements.push_back(statement);
        }
        RestoreTemporaryMetadata(temporary_snapshots, restored_shadowed_permanent_views);
        if (catalog_statement_seen) {
            executable_since_catalog_mutation = true;
        }
        yardstick_free_aggregate_result(result);
    }

    for (auto &view_name : pending_temporary_views) {
        if (ContainsCaseInsensitive(used_temporary_views, view_name)) {
            continue;
        }
        rewrite_result.error = "TEMPORARY AS MEASURE views must be used in the same statement batch as AGGREGATE()";
        cleanup_temporary_measure_views();
        return rewrite_result;
    }

    for (idx_t i = 0; i < rewritten_statements.size(); i++) {
        if (i > 0) {
            rewrite_result.rewritten_sql += ";\n";
        }
        rewrite_result.rewritten_sql += rewritten_statements[i];
    }

    cleanup_temporary_measure_views();
    return rewrite_result;
}

#if YARDSTICK_TOKEN_PARSE_FN
// DuckDB main: parse_function receives the post-PEG-failure token tail rather
// than the query string. Yardstick rewrites queries earlier, in
// yardstick_parser_override (which sees the full query string), so there is
// nothing to do here -- decline and let DuckDB proceed.
ParserExtensionParseResult yardstick_parse(ParserExtensionInfo *,
                                            const vector<SimpleToken> &) {
    return ParserExtensionParseResult();
}
#else
ParserExtensionParseResult yardstick_parse(ParserExtensionInfo *, const string &query) {
    // Legacy DuckDB may call this after parser overrides have declined.
    // Actual lowering needs the caller's transaction, including for DDL.
    string sql;
    if (!StartsWithSemantic(query, sql)) sql = query;
    // The string callback receives a single statement, so a batch-scoped
    // declaration here would have no consumer or cleanup boundary.
    if (IsTemporaryCreateViewStatement(sql) && yardstick_has_as_measure(sql.c_str())) {
        return ParserExtensionParseResult("TEMPORARY AS MEASURE views must be used in the same statement batch as AGGREGATE()");
    }
    if (!yardstick_has_as_measure(sql.c_str()) && !yardstick_has_aggregate(sql.c_str()) &&
        !HasCatalogReference(sql)) return ParserExtensionParseResult();
    return ParserExtensionParseResult(make_uniq_base<ParserExtensionParseData, YardstickDefinitionParseData>(
        sql, YardstickBuiltinParserOptions()));
}
#endif // YARDSTICK_TOKEN_PARSE_FN

//=============================================================================
// PARSER OVERRIDE: intercepts ALL queries before DuckDB's native parser
//=============================================================================

#if YARDSTICK_GRAMMAR_EXTENSION
// Give every '?' the identifier assigned by DuckDB, including in scalar
// subqueries and AT modifiers. Re-rendering the whole AST loses measure syntax.
static bool NumberNativeParameters(string &body, SQLStatement &statement, idx_t offset) {
    std::map<idx_t, pair<idx_t, string>, std::greater<idx_t>> slots;
    std::function<void(unique_ptr<ParsedExpression> &)> visit = [&](unique_ptr<ParsedExpression> &expr) {
        if (expr->GetExpressionClass() == ExpressionClass::PARAMETER) {
            auto location = expr->GetQueryLocation();
            if (!location.IsValid() || location.Start() < offset || location.End() > offset + body.size()) return;
            auto start = location.Start() - offset;
            if (body[start] == '?') slots[start] = {location.End() - location.Start(), expr->ToString()};
        } else if (expr->GetExpressionClass() == ExpressionClass::SUBQUERY) {
            auto &subquery = expr->Cast<SubqueryExpression>();
            ParsedExpressionIterator::EnumerateQueryNodeChildren(*subquery.SubqueryMutable()->node, visit);
        }
        ParsedExpressionIterator::EnumerateChildren(*expr, visit);
    };
    if (!EnumerateNativeStatementExpressions(statement, visit)) return false;
    for (auto &slot : slots) body.replace(slot.first, slot.second.first, slot.second.second);
    return true;
}
#endif

static unique_ptr<YardstickDefinitionStatement> MakeDefinitionStatement(
    const string &sql, const ParserOptions &options, SQLStatement *parsed = nullptr,
    idx_t offset = 0) {
    auto data = make_uniq<YardstickDefinitionParseData>(sql, options);
    auto &body = data->sql;
    auto statement = make_uniq<YardstickDefinitionStatement>(YardstickParserExtension(), std::move(data));
    unique_ptr<SQLStatement> syntax_statement;
    if (!parsed) {
        auto syntax_options = options;
#if YARDSTICK_GRAMMAR_EXTENSION
        syntax_options = *CurrentNativeYardstickParserOptions();
#endif
        syntax_options.extensions = nullptr;
        try {
            Parser syntax(syntax_options);
#if YARDSTICK_GRAMMAR_EXTENSION
            if (!ParseNativeDefinitionSources(sql, syntax))
#endif
            {
                syntax.ParseQuery(sql);
            }
            if (syntax.statements.size() == 1) {
                syntax_statement = std::move(syntax.statements[0]);
                parsed = syntax_statement.get();
            }
        } catch (const std::exception &error) {
            if (ErrorData(error).Type() != ExceptionType::PARSER) throw;
            // Compatibility syntax is parsed after Yardstick lowering.
        }
    }
    if (!parsed) return statement;
    statement->named_param_map = parsed->named_param_map;
#if YARDSTICK_GRAMMAR_EXTENSION
    statement->has_anonymous_parameters = parsed->has_anonymous_parameters;
#endif
    // Lowering can copy a filter into multiple subqueries. Give each
    // anonymous parameter its original number before expansion.
    if (!statement->named_param_map.empty() && sql.find('?') != string::npos) {
#if YARDSTICK_GRAMMAR_EXTENSION
        if (offset != DConstants::INVALID_INDEX && NumberNativeParameters(body, *parsed, offset)) return statement;
#endif
        idx_t start = 0, number = 0;
        body.clear();
        for (auto &token : Parser::Tokenize(sql)) {
            if (token.type != SimplifiedTokenType::SIMPLIFIED_TOKEN_OPERATOR) continue;
            if (sql[token.start] != '?' && sql[token.start] != '$') continue;
            // DuckDB numbers the next '?' after the highest positional
            // parameter already encountered, including repeated $n and ?n.
            if (token.start + 1 < sql.size() && std::isdigit(static_cast<unsigned char>(sql[token.start + 1]))) {
                auto slot = std::stoull(sql.substr(token.start + 1));
                number = MaxValue<idx_t>(number, slot);
                continue;
            }
            if (sql[token.start] != '?') continue;
            body.append(sql, start, token.start - start);
            body += "$" + std::to_string(++number);
            start = token.start + 1;
        }
        body.append(sql, start);
    }
    return statement;
}

// The compatibility grammar cannot parse AT until lowering. Replace each
// modifier with an arithmetic suffix containing its original parameters, so
// DuckDB still checks the statement type and registers parameters in order.
// This probe is only parsed. The binder gets the original measure expressions.
static string PrepareCompatibilityProbe(const string &sql, idx_t as_pos) {
    string probe;
    idx_t cursor = 0;
    auto tokens = Parser::Tokenize(sql);
    for (idx_t i = 0; i < tokens.size(); i++) {
        auto start = tokens[i].start;
        if (start <= as_pos || !KeywordAt(sql, start, "AT")) continue;
        auto open = SkipWhitespaceAndComments(sql, start + 2);
        auto close = FindMatchingParen(sql, open);
        if (close == string::npos) continue;
        probe.append(sql, cursor, start - cursor);
        while (i + 1 < tokens.size() && tokens[i + 1].start <= close) {
            auto &token = tokens[++i];
            if (token.type != SimplifiedTokenType::SIMPLIFIED_TOKEN_OPERATOR) continue;
            if (sql[token.start] != '?' && sql[token.start] != '$') continue;
            auto end = token.start + 1;
            while (end < close && IsIdentifierChar(sql[end])) end++;
            probe += " + " + sql.substr(token.start, end - token.start);
        }
        cursor = close + 1;
    }
    if (cursor == 0) return "";
    probe.append(sql, cursor);
    return probe;
}

// Rebinding already expanded SQL would retain the old measure expression
// after replacement, rollback, a TEMP shadow or a change of definition store.
static BoundStatement BindDefinitionPrepare(ClientContext &context, Binder &parent, const string &sql,
                                             const ParserOptions &options) {
    auto as_pos = FindTopLevelKeyword(sql, "AS");
    if (as_pos == string::npos) throw ParserException("Expected AS in PREPARE");
    // DuckDB's PREPARE grammar decides which statements are preparable.
    // Substituting a dummy SELECT here lets DDL mutate TEMP metadata at bind.
    auto syntax_options = options;
#if YARDSTICK_GRAMMAR_EXTENSION
    syntax_options = *CurrentNativeYardstickParserOptions();
#endif
    syntax_options.extensions = nullptr;
    Parser parser(syntax_options);
    bool compatibility_probe = false;
    try {
#if YARDSTICK_GRAMMAR_EXTENSION
        if (!ParseNativeDefinitionSources(sql, parser))
#endif
        {
            parser.ParseQuery(sql);
        }
    } catch (const std::exception &error) {
        if (ErrorData(error).Type() != ExceptionType::PARSER) throw;
        auto probe = PrepareCompatibilityProbe(sql, as_pos);
        if (probe.empty()) throw;
        compatibility_probe = true;
        parser.statements.clear();
        parser.ParseQuery(probe);
    }
    if (parser.statements.size() != 1 || parser.statements[0]->type != StatementType::PREPARE_STATEMENT) {
        throw ParserException("Expected a single PREPARE statement");
    }
    auto &prepare = parser.statements[0]->Cast<PrepareStatement>();
    auto binder = Binder::CreateBinder(context, &parent);
    auto deferred = MakeDefinitionStatement(sql.substr(as_pos + 2), options, prepare.statement.get(),
                                            compatibility_probe ? DConstants::INVALID_INDEX : as_pos + 2);
    // Preserve DuckDB's duplicate result names and deferred parameter typing
    // whenever the parsed statement has no semantic inputs.
    if (!compatibility_probe && !NeedsYardstickBinding(context, *prepare.statement)) {
        auto bound = binder->Bind(*parser.statements[0]);
        // Keep the original native plan. On catalog invalidation the same
        // name can denote a new measure view, even the session's first one.
        bound.plan->Cast<LogicalPrepare>().prepared->unbound_statement = std::move(deferred);
        return bound;
    }
    auto &body = static_cast<YardstickDefinitionParseData &>(*deferred->parse_data);
    body.initial_parameter_bind = !deferred->named_param_map.empty();
    prepare.statement = std::move(deferred);
    return binder->Bind(*parser.statements[0]);
}


static string BatchTemporaryMeasureName(const string &sql) {
    auto start = SkipWhitespaceAndComments(sql, 0);
    if (ConsumeKeyword(sql, start, "EXPLAIN")) {
        auto create = FindTopLevelKeyword(sql, "CREATE", start);
        if (create == string::npos) return "";
        // EXPLAIN alone only plans the view. ANALYZE executes its DDL.
        Parser parser(YardstickBuiltinParserOptions());
        parser.ParseQuery(sql.substr(0, create) + " SELECT true");
        if (parser.statements[0]->Cast<ExplainStatement>().explain_type != ExplainType::EXPLAIN_ANALYZE) return "";
        start = create;
    }
    auto body = sql.substr(start);
    if (!IsTemporaryCreateViewStatement(body) || !yardstick_has_as_measure(body.c_str())) return "";
#if YARDSTICK_GRAMMAR_EXTENSION
    std::unique_ptr<YardstickCreateViewInfo, decltype(&yardstick_free_create_view_info)> native(
        FindNativeYardstickMeasures(body.c_str()), yardstick_free_create_view_info);
    if (native && native->requires_binding) return ""; // Session-scoped column list.
#endif
    auto name = yardstick_extract_view_name(body.c_str());
    if (!name) return "";
    auto result = StringUtil::Lower(name);
    yardstick_free(name);
    return result;
}

#if YARDSTICK_GRAMMAR_EXTENSION
// Preflight runs before the TEMP view (and possibly its input tables) exist.
// Preserve output positions through inline projections so a relation column
// list renames exactly the same slots that DuckDB will expose at bind time.
struct BatchColumns {
    Identifier alias;
    vector<Identifier> names;
    vector<idx_t> measures;
    bool needs_layout = false;

    bool IsMeasure(const Identifier &name) const {
        for (auto pos : measures) {
            if (name == names[pos]) return true;
        }
        return false;
    }

    bool ReferencesMeasure(const ParsedExpression &expr, const std::unordered_set<string> &locals = {}) {
        if (measures.empty()) return false;
        if (expr.GetExpressionClass() == ExpressionClass::LAMBDA) {
            auto &lambda = expr.Cast<LambdaExpression>();
            auto parameters = locals;
            if (AddYardstickLambdaBindings(lambda, parameters)) return ReferencesMeasure(lambda.Right(), parameters);
        }
        string field;
        auto row = NativeRowReference(expr, field);
        if (row && locals.count(StringUtil::Lower(row->GetColumnName().GetIdentifierName()))) return false;
        if (row && row->GetColumnName() == alias && std::find(names.begin(), names.end(), alias) == names.end()) {
            return field.empty() || IsMeasure(Identifier(field));
        }
        if (expr.GetExpressionClass() == ExpressionClass::COLUMN_REF) {
            auto &parts = expr.Cast<ColumnRefExpression>().ColumnNames();
            if (locals.count(StringUtil::Lower(parts.front().GetIdentifierName()))) return false;
            return (parts.size() == 1 || parts[parts.size() - 2] == alias) && IsMeasure(parts.back());
        }
        bool referenced = false;
        if (expr.GetExpressionClass() == ExpressionClass::STAR) {
            auto &star = expr.Cast<StarExpression>();
            if (!star.IsColumns()) return false; // count(*) has no column dependency.
            ExpandStar(star, [&](idx_t, bool measure) { referenced |= measure; });
            return referenced;
        }
        ParsedExpressionIterator::EnumerateChildren(expr, [&](const ParsedExpression &child) {
            referenced |= ReferencesMeasure(child, locals);
        });
        return referenced;
    }

    // Let DuckDB select names without ever probing the consumer's FROM.
    // Only repeatable selectors may be evaluated during preflight.
    vector<Identifier> SelectedNames(const ParsedExpression &expr) {
        if (!CurrentNativeYardstickClientContext()) {
            needs_layout = true;
            return {};
        }
        auto columns = make_uniq<SelectNode>();
        columns->from_table = make_uniq<EmptyTableRef>();
        for (auto &name : names) {
            auto slot = ConstantExpression::FromValue(Value());
            slot->SetAlias(name);
            columns->select_list.push_back(std::move(slot));
        }
        auto rows = make_uniq<SelectStatement>();
        rows->node = std::move(columns);
        SelectNode probe;
        probe.from_table = make_uniq<SubqueryRef>(std::move(rows), alias);
        probe.select_list.push_back(expr.Copy());
        return BindNativeYardstickProbe(probe).names;
    }

    void ExpandStar(const StarExpression &star, const std::function<void(idx_t, bool)> &emit) {
        if (!star.RelationName().empty() && star.RelationName() != alias) return;
        unique_ptr<duckdb_re2::Regex> filter;
        if (star.Expression()) {
            if (star.Expression()->GetExpressionClass() != ExpressionClass::CONSTANT) {
                if (names.empty()) return;
                if (CurrentNativeYardstickClientContext() && !ContextExpressionCanRepeat(*star.Expression())) {
                    throw BinderException("TEMP batch COLUMNS selector must be repeatable");
                }
                for (auto &selected : SelectedNames(star)) {
                    auto it = std::find(names.begin(), names.end(), selected);
                    if (it != names.end()) emit(it - names.begin(), IsMeasure(selected));
                }
                return;
            }
            filter = make_uniq<duckdb_re2::Regex>(star.Expression()->Cast<ConstantExpression>().GetLiteral().text);
        }
        for (idx_t i = 0; i < names.size(); i++) {
            auto &name = names[i];
            duckdb_re2::Match match;
            if (filter && !duckdb_re2::RegexSearch(name.GetIdentifierName(), match, *filter)) continue;
            if (star.ExcludeList().count(QualifiedColumnName(alias, name))) continue;
            auto replacement = star.ReplaceList().find(name);
            bool measure = replacement == star.ReplaceList().end()
                ? std::find(measures.begin(), measures.end(), i) != measures.end()
                : ReferencesMeasure(*replacement->second);
            emit(i, measure);
        }
    }
};

struct BatchProjection {
    // Resolve the declaration first. Its output becomes the source for each
    // consumer, using the same projection and alias rules on both sides.
    BatchColumns source;
    bool needs_layout = false;
    bool consumed = false;

    // A CTE body sees the bindings of its defining scope, not the nested
    // query that happens to read it. Exclude the body while resolving it.
    struct Scope {
        QueryNode &query;
        const Scope *outer;
        const CommonTableExpressionInfo *active = nullptr;
        const Identifier *recursive_name = nullptr;
    };

    BatchColumns Input(const Scope &scope, TableRef &ref) {
        BatchColumns input;
        auto alias = ref.alias;
        if (ref.type == TableReferenceType::SUBQUERY) {
            input = Project(*ref.Cast<SubqueryRef>().subquery->node, &scope);
        } else if (ref.type == TableReferenceType::BASE_TABLE) {
            auto &base = ref.Cast<BaseTableRef>();
            if (alias.empty()) alias = base.Table();
            auto &qualified = base.GetQualifiedName();
            auto owner = &scope;
            CommonTableExpressionInfo *cte = nullptr;
            if (qualified.Schema().empty() && qualified.Catalog().empty()) {
                for (; owner; owner = owner->outer) {
                    if (owner->recursive_name && *owner->recursive_name == base.Table()) return {};
                    for (auto &entry : owner->query.cte_map.map) {
                        if (entry.second.get() == owner->active) break;
                        if (entry.first == base.Table()) {
                            cte = entry.second.get();
                            break;
                        }
                    }
                    if (cte) break;
                }
            }
            if (cte) {
                Scope definition {owner->query, owner->outer, cte};
                input = Project(*cte->query_node, &definition);
                if (!input.names.empty()) {
                    input.names = BindContext::AliasColumnNames(base.Table(), input.names, cte->aliases);
                }
            } else if (base.Table() == source.alias &&
                       (qualified.Schema().empty() || qualified.Catalog() == "temp" ||
                        IsUnqualifiedOrTemporarySchemaReference({qualified.Schema().GetIdentifierName(),
                                                                  base.Table().GetIdentifierName()}))) {
                input = source;
            }
        }
        input.alias = alias;
        if (!input.names.empty()) {
            input.names = BindContext::AliasColumnNames(alias, input.names, ref.column_name_alias);
        }
        return input;
    }

    BatchColumns Project(QueryNode &query, const Scope *outer = nullptr, TableRef *binding = nullptr,
                         vector<JoinRef *> joins = {}) {
        Scope scope {query, outer};
        if (query.type == QueryNodeType::RECURSIVE_CTE_NODE) {
            auto &cte = query.Cast<RecursiveCTENode>();
            auto output = Project(*cte.left, &scope);
            // Only the recursive term sees the working table. Its reads
            // cannot establish a use of a same-named TEMP view.
            scope.recursive_name = &cte.ctename;
            Project(*cte.right, &scope);
            return output;
        }
        if (query.type == QueryNodeType::SET_OPERATION_NODE) {
            BatchColumns result;
            for (auto &arm : query.Cast<SetOperationNode>().children) {
                auto output = Project(*arm, &scope);
                if (result.names.empty()) result = std::move(output);
            }
            return result;
        }
        if (query.type != QueryNodeType::SELECT_NODE) return {};
        auto &select = query.Cast<SelectNode>();
        if (!binding) binding = select.from_table.get();
        // Each side of a join can independently supply the TEMP measure.
        if (binding && binding->type == TableReferenceType::JOIN && !source.measures.empty()) {
            auto &join = binding->Cast<JoinRef>();
            joins.push_back(&join);
            auto left = Project(query, outer, join.left.get(), joins);
            auto right = Project(query, outer, join.right.get(), std::move(joins));
            return left.measures.empty() ? std::move(right) : std::move(left);
        }
        BatchColumns input, output;
        if (binding) input = Input(scope, *binding);
        auto inspect = [&](const unique_ptr<ParsedExpression> &expr) {
            if (!expr) return;
            consumed |= input.ReferencesMeasure(*expr);
            ParsedExpressionIterator::VisitExpression<SubqueryExpression>(*expr, [&](const SubqueryExpression &sub) {
                Project(*sub.Subquery()->node, &scope);
                if (input.measures.empty() || consumed) return;
                // Local FROM columns and lambdas shadow outer captures. Use
                // the same scope walk as declaration binding at every depth.
                if (!CurrentNativeYardstickClientContext()) {
                    needs_layout = true;
                    return;
                }
                auto copy = sub.Copy();
                VisitDeclarationCaptures(copy, binding, [&](ParsedExpression &capture) {
                    consumed |= input.ReferencesMeasure(capture);
                }, false);
            });
        };
        // Predicates see child bindings. Each enclosing join and the SELECT
        // see the name exposed by the completed join.
        for (auto it = joins.rbegin(); it != joins.rend(); ++it) {
            auto join = *it;
            inspect(join->condition);
            for (auto &column : join->using_columns) consumed |= input.IsMeasure(column);
            if (!join->alias.empty()) input.alias = join->alias;
        }
        inspect(select.where_clause);
        inspect(select.having);
        inspect(select.qualify);
        for (auto &key : select.groups.group_expressions) inspect(key);
        ParsedExpressionIterator::EnumerateQueryNodeModifiers(query, inspect);
        for (auto &expr : select.select_list) {
            auto kind = expr->GetExpressionClass();
            if (auto filter = FilteredStar(*expr)) {
                if (source.alias.empty() || !CurrentNativeYardstickClientContext()) {
                    needs_layout = true;
                    continue;
                }
                auto &args = filter->GetArguments();
                auto &star = args[0].GetExpression().Cast<StarExpression>();
                if (input.names.empty() || (!star.RelationName().empty() && star.RelationName() != input.alias)) continue;
                if (args[1].GetExpression().GetExpressionClass() != ExpressionClass::CONSTANT) {
                    throw BinderException("TEMP batch star patterns must be literals");
                }
                for (auto &name : input.SelectedNames(*expr)) {
                    if (input.IsMeasure(name)) {
                        consumed = true;
                        output.measures.push_back(output.names.size());
                    }
                    output.names.push_back(name);
                }
                continue;
            }
            if (kind != ExpressionClass::STAR) {
                inspect(expr);
                bool declaration = source.measures.empty() && kind == ExpressionClass::FUNCTION &&
                                   expr->Cast<FunctionExpression>().FunctionName() == "__yardstick_measure";
                if (declaration || (!input.measures.empty() && input.ReferencesMeasure(*expr))) {
                    output.measures.push_back(output.names.size());
                }
                output.names.push_back(expr->GetName());
                continue;
            }
            auto &star = expr->Cast<StarExpression>();
            if (source.alias.empty() && input.names.empty()) needs_layout = true;
            input.ExpandStar(star, [&](idx_t i, bool measure) {
                if (measure) output.measures.push_back(output.names.size());
                output.names.push_back(input.names[i]);
                consumed |= measure;
            });
        }
        needs_layout |= input.needs_layout;
        return output;
    }
};

// Return no decision for statement forms owned by the compatibility
// parser (e.g. a dynamic PIVOT). For native queries an AGGREGATE on an
// unrelated relation must never establish use of the TEMP view.
static std::optional<bool> BatchQueryConsumes(const string &select_sql, BatchProjection &projection) {
    Parser parser(YardstickParserOptions());
    if (!ParseNativeYardstickQuery(select_sql, parser) || parser.statements.size() != 1 ||
        parser.statements[0]->type != StatementType::SELECT_STATEMENT) return std::nullopt;
    auto &node = *parser.statements[0]->Cast<SelectStatement>().node;
    if (node.type == QueryNodeType::SELECT_NODE) {
        auto &input = node.Cast<SelectNode>().from_table;
        if (input && input->type == TableReferenceType::PIVOT) return std::nullopt;
    }
    projection.Project(node);
    return projection.consumed;
}
#else
struct BatchColumns {};
#endif

using BatchConsumers = vector<YardstickTemporaryBatch::Consumer>;

// False means the binder must finish validation when CREATE supplies the layout.
static bool ValidateBatchConsumers(const string &declaration, const BatchConsumers &consumers,
                                   const BatchColumns &source) {
    bool used = false;
    for (auto &consumer : consumers) {
        auto &sql = consumer.sql;
        auto &name = consumer.binding;
        DropViewInfo drop;
        if (ExtractDropViewInfoFromSql(sql, drop) && drop.targets_temporary_view &&
            StringUtil::CIEquals(drop.view_name, name)) {
            used = true;
            break;
        }
        auto select = SelectPortionForTableAnalysis(sql);
        std::optional<bool> consumes;
#if YARDSTICK_GRAMMAR_EXTENSION
        if (!source.measures.empty()) {
            BatchProjection projection;
            projection.source = source;
            projection.source.alias = Identifier(name);
            consumes = BatchQueryConsumes(select, projection);
            if (projection.needs_layout) return false;
        }
#endif
        if (!consumes.has_value()) {
            // Compatibility syntax has no native projection tree.
            consumes = yardstick_has_aggregate(sql.c_str());
            if (!*consumes) {
                yardstick_push_measure_view_namespace();
                auto probe = yardstick_process_create_view(declaration.c_str());
                consumes = !probe.error && yardstick_has_aggregate(select.c_str());
                yardstick_free_create_view_result(probe);
                yardstick_pop_measure_view_namespace();
            }
        }
        if (!*consumes) continue;
        bool direct = StartsWithSelectStatement(sql);
#if YARDSTICK_GRAMMAR_EXTENSION
        if (!direct) {
            Parser parser(YardstickParserOptions());
            direct = ParseNativeYardstickQuery(sql, parser) && parser.statements.size() == 1 &&
                     parser.statements[0]->type == StatementType::SELECT_STATEMENT;
        }
#endif
        if (direct) throw ParserException("TEMPORARY AS MEASURE views cannot be returned directly from a statement batch");
        used = true;
    }
    if (!used) {
        throw ParserException("TEMPORARY AS MEASURE views must be used in the same statement batch as AGGREGATE()");
    }
    return true;
}

static shared_ptr<YardstickTemporaryBatch> ValidateTemporaryBatch(
    const std::vector<string> &statements, const vector<std::pair<string, idx_t>> &batch_temporary_declarations) {
    if (batch_temporary_declarations.empty()) return nullptr;
    auto batch = make_shared_ptr<YardstickTemporaryBatch>();
    for (auto &declaration : batch_temporary_declarations) {
        auto &name = declaration.first;
        auto sql = statements[declaration.second];
        StringUtil::Trim(sql);
        BatchConsumers consumers;
        string binding = name;
        for (idx_t i = declaration.second + 1; i < statements.size(); i++) {
#if YARDSTICK_GRAMMAR_EXTENSION
            auto pos = SkipWhitespaceAndComments(statements[i], 0);
            if (ConsumeKeyword(statements[i], pos, "ALTER")) {
                pos = SkipWhitespaceAndComments(statements[i], pos);
                if (!ConsumeKeyword(statements[i], pos, "VIEW")) continue;
                Parser parser(YardstickBuiltinParserOptions());
                parser.ParseQuery(statements[i]);
                auto &alter = *parser.statements[0]->Cast<AlterStatement>().info;
                if (alter.type != AlterType::ALTER_VIEW) continue;
                auto &target = alter.GetQualifiedName();
                if (alter.Cast<AlterViewInfo>().alter_view_type != AlterViewType::RENAME_VIEW ||
                    target.Name() != Identifier(binding) ||
                    (!target.Catalog().empty() && target.Catalog() != "temp") ||
                    (target.Catalog().empty() && !target.Schema().empty() &&
                     !IsUnqualifiedOrTemporarySchemaReference({target.Schema().GetIdentifierName(), binding}))) {
                    continue;
                }
                binding = alter.Cast<RenameViewInfo>().new_view_name.GetIdentifierName();
                continue;
            }
#endif
            // The SELECT summary only exposes root FROM bindings. A set
            // operation or nested query can use the view solely in a child.
            auto candidate = statements[i];
#if YARDSTICK_GRAMMAR_EXTENSION
            candidate = ExpandStaticQuerySources(candidate, true);
            Parser parsed(YardstickParserOptions());
            if (ParseNativeYardstickQuery(candidate, parsed) && parsed.statements.size() == 1 &&
                BatchReadsTemporaryView(*parsed.statements[0], Identifier(binding))) {
                consumers.push_back({std::move(candidate), binding});
                continue;
            }
#endif
            if (StartsWithDropViewStatement(candidate) || StatementReadsFromView(candidate, binding) ||
                StatementTextReadsFromView(SelectPortionForTableAnalysis(candidate), binding, false, true)) {
                consumers.push_back({std::move(candidate), binding});
            }
        }
#if YARDSTICK_GRAMMAR_EXTENSION
        BatchProjection projection;
        Parser ddl(YardstickParserOptions());
        if (ParseNativeYardstickQuery(sql, ddl) && ddl.statements.size() == 1 &&
            ddl.statements[0]->type == StatementType::CREATE_STATEMENT) {
            auto &view = ddl.statements[0]->Cast<CreateStatement>().info->Cast<CreateViewInfo>();
            projection.source = projection.Project(*view.query->node);
            projection.source.alias = view.GetViewName();
            if (projection.needs_layout && !consumers.empty()) {
                batch->pending.push_back({sql, std::move(consumers)});
                continue;
            }
        }
        if (!ValidateBatchConsumers(sql, consumers, projection.source)) {
            batch->pending.push_back({sql, std::move(consumers)});
        }
#else
        ValidateBatchConsumers(sql, consumers, {});
#endif
    }
    return batch;
}

#if YARDSTICK_GRAMMAR_EXTENSION
static vector<unique_ptr<SQLStatement>> DeferMeasureColumnListBatch(string &query) {
    if (CurrentNativeYardstickClientContext()) {
        return {};
    }
    bool requires_binding = false;
    vector<std::pair<string, idx_t>> batch_temporary_declarations;
    auto statements = SplitSqlStatements(query);
    for (idx_t statement_index = 0; statement_index < statements.size(); statement_index++) {
        auto &sql = statements[statement_index];
        string semantic_stripped;
        auto prefix = SkipWhitespaceAndComments(sql, 0);
        if (StartsWithSemantic(sql.substr(prefix), semantic_stripped)) {
            sql = sql.substr(0, prefix) + semantic_stripped;
            requires_binding = true;
        }
        bool create_view = StartsWithCreateViewStatement(sql);
        // Even in autocommit a later statement in the batch may never run.
        // Retain the raw query until its own transaction starts.
        requires_binding |= create_view || ConsumeKeyword(sql, prefix, "PREPARE") ||
                            StartsWithDropViewStatement(sql) || yardstick_has_as_measure(sql.c_str()) ||
                            HasCatalogReference(sql) || yardstick_has_aggregate(sql.c_str()) ||
                            RequiresNativeMeasurePivotBinding(sql);
        auto name = BatchTemporaryMeasureName(sql);
        if (!name.empty()) batch_temporary_declarations.emplace_back(std::move(name), statement_index);
    }
    // Simple TEMP declarations retain the statement-batch lifecycle, including
    // unused-view validation and restoring shadowed metadata after lowering.
    if (!requires_binding) {
        return {};
    }
    auto temporary_batch = ValidateTemporaryBatch(statements, batch_temporary_declarations);
    vector<unique_ptr<SQLStatement>> deferred;
    vector<YardstickDeferredParseData *> batch_statements;
    auto options = *CurrentNativeYardstickParserOptions();
    for (auto &sql : statements) {
        StringUtil::Trim(sql);
        if (SkipWhitespaceAndComments(sql, 0) == sql.size()) {
            continue;
        }
        auto pivot_binding = PrepareNativeMeasurePivotBinding(sql);
        sql = std::move(pivot_binding.sql);
        auto append_statement = [&](unique_ptr<SQLStatement> statement) {
            if (pivot_binding.preparations.empty()) {
                deferred.push_back(std::move(statement));
                return;
            }
            // DuckDB executes dynamic pivot enum preparation before binding
            // the final query, in the same transaction as the user statement.
            auto multi = make_uniq<MultiStatement>();
            for (auto &preparation : pivot_binding.preparations) {
                auto preparation_sql = preparation->query.empty() ? preparation->ToString() : preparation->query;
                if (yardstick_has_aggregate(preparation_sql.c_str())) {
                    // A domain query may read a subquery that computes measures.
                    // Lower those calls in the same session before enum binding.
                    preparation = make_uniq<ExtensionStatement>(YardstickParserExtension(),
                        make_uniq_base<ParserExtensionParseData, YardstickDeferredParseData>(preparation_sql, options));
                }
                multi->statements.push_back(std::move(preparation));
            }
            multi->statements.push_back(std::move(statement));
            deferred.push_back(std::move(multi));
        };
        // Transaction and setting statements must retain their engine-visible
        // types so statement preprocessing preserves session semantics.
        Parser parser(options);
        if (!ParseNativeYardstickQuery(sql, parser) && !StartsWithCreateViewStatement(sql) &&
            !yardstick_has_aggregate(sql.c_str()) && !HasCatalogReference(sql)) parser.ParseQuery(sql);
        if (parser.statements.size() == 1 &&
            (parser.statements[0]->type == StatementType::TRANSACTION_STATEMENT ||
             parser.statements[0]->type == StatementType::SET_STATEMENT ||
             parser.statements[0]->type == StatementType::PRAGMA_STATEMENT ||
             parser.statements[0]->type == StatementType::EXECUTE_STATEMENT)) {
            append_statement(std::move(parser.statements[0]));
        } else if (parser.statements.size() == 1 &&
                   parser.statements[0]->type == StatementType::SELECT_STATEMENT && !temporary_batch &&
                   yardstick_has_aggregate(sql.c_str())) {
            Parser wrapper_parser(options);
            wrapper_parser.ParseQuery("SELECT * FROM system.main.yardstick_scoped('" + EscapeSqlStringLiteral(sql) + "')");
            auto statement = std::move(wrapper_parser.statements[0]);
            statement->named_param_map = parser.statements[0]->named_param_map;
            statement->has_anonymous_parameters = parser.statements[0]->has_anonymous_parameters;
            append_statement(std::move(statement));
        } else {
            auto data = make_uniq<YardstickDeferredParseData>(sql, options, temporary_batch);
            if (temporary_batch) batch_statements.push_back(data.get());
            auto statement = make_uniq<YardstickDefinitionStatement>(YardstickParserExtension(),
                std::move(data));
            if (parser.statements.size() == 1) {
                statement->named_param_map = parser.statements[0]->named_param_map;
                statement->has_anonymous_parameters = parser.statements[0]->has_anonymous_parameters;
            }
            append_statement(std::move(statement));
        }
    }
    if (!batch_statements.empty()) batch_statements.back()->completes_temporary_batch = true;
    return deferred;
}
#endif

ParserOverrideResult yardstick_parser_override(ParserExtensionInfo *info,
                                                const std::string &query,
                                                ParserOptions &options) {
    bool defer_binding = RouteYardstickDefinitionStatements(query, options);
#if !YARDSTICK_GRAMMAR_EXTENSION
    if (!YardstickDefinitionParsingBypassed()) {
        string body;
        defer_binding |= yardstick_has_as_measure(query.c_str()) || yardstick_has_aggregate(query.c_str()) ||
                         HasCatalogReference(query) ||
                         StartsWithSemantic(query.substr(SkipWhitespaceAndComments(query, 0)), body);
    }
#endif
    if (defer_binding) {
        auto batch = SplitSqlStatements(query);
#if YARDSTICK_GRAMMAR_EXTENSION
        NativeYardstickParseScope definition_parse_scope(info, options);
#endif
        vector<std::pair<string, idx_t>> declarations;
        for (idx_t index = 0; index < batch.size(); index++) {
            auto &sql = batch[index];
            string body;
            if (StartsWithSemantic(sql.substr(SkipWhitespaceAndComments(sql, 0)), body)) sql = std::move(body);
            auto name = BatchTemporaryMeasureName(sql);
            if (!name.empty()) declarations.emplace_back(std::move(name), index);
        }
        auto temporary_batch = ValidateTemporaryBatch(batch, declarations);
        YardstickDeferredParseData *last_temporary = nullptr;
        vector<unique_ptr<SQLStatement>> statements;
        for (auto &sql : batch) {
            StringUtil::Trim(sql);
            if (SkipWhitespaceAndComments(sql, 0) == sql.size()) continue;
            string definition_body;
            if (StartsWithSemantic(sql.substr(SkipWhitespaceAndComments(sql, 0)), definition_body)) {
                sql = std::move(definition_body);
            }
            auto pos = SkipWhitespaceAndComments(sql, 0);
            auto prepare_pos = pos;
            bool is_prepare = ConsumeKeyword(sql, prepare_pos, "PREPARE");
            // Keep engine-visible session/transaction statements intact. The
            // setting can be selected earlier in this very statement batch.
            bool engine_statement = false;
            for (auto keyword : {"SET", "RESET", "BEGIN", "START", "COMMIT", "ROLLBACK", "ABORT", "ATTACH",
                                 "DETACH", "LOAD", "INSTALL", "PRAGMA", "EXECUTE"}) {
                auto next = pos;
                if (ConsumeKeyword(sql, next, keyword)) {
                    engine_statement = true;
                    break;
                }
            }
            if (engine_statement) {
                Parser parser(YardstickBuiltinParserOptions());
                parser.ParseQuery(sql);
                for (auto &statement : parser.statements) statements.push_back(std::move(statement));
                continue;
            }
            auto statement = MakeDefinitionStatement(sql, options);
            if (temporary_batch || is_prepare) {
                auto data = make_uniq<YardstickDeferredParseData>(sql, options, temporary_batch);
                if (temporary_batch) last_temporary = data.get();
                statement->parse_data = std::move(data);
            }
            statements.push_back(std::move(statement));
        }
        if (last_temporary) last_temporary->completes_temporary_batch = true;
        return ParserOverrideResult(std::move(statements));
    }
#if YARDSTICK_GRAMMAR_EXTENSION
    NativeYardstickParseScope native_scope(info, options);
#endif
    // The native batch splitter handles SEMANTIC on each statement.
    std::string sql_to_check = query;

#if YARDSTICK_GRAMMAR_EXTENSION
    try {
        auto deferred = DeferMeasureColumnListBatch(sql_to_check);
        if (!deferred.empty()) {
            return ParserOverrideResult(std::move(deferred));
        }
    } catch (std::exception &error) {
        return ParserOverrideResult(error);
    }
#endif

    bool native_has_measure = false;
    bool native_parsed = false;
#if YARDSTICK_GRAMMAR_EXTENSION
    native_parsed = NormalizeYardstickGrammar(info, options, sql_to_check, native_has_measure);
#endif

    // Check for DROP VIEW on measure views
    if (yardstick_drop_measure_view_from_sql(sql_to_check.c_str())) {
        // Catalog cleanup done; let DuckDB handle the actual DROP
        return ParserOverrideResult();
    }

    bool had_measure_rewrite = false;
    std::vector<MeasureViewSnapshot> permanent_snapshots;
    if (native_parsed ? native_has_measure : yardstick_has_as_measure(sql_to_check.c_str())) {
        auto measure_rewrite = RewriteMeasureViewsStatementByStatement(sql_to_check, permanent_snapshots);
        if (!measure_rewrite.error.empty()) {
            RestoreMeasureViewSnapshots(permanent_snapshots);
            try {
                throw ParserException(measure_rewrite.error);
            } catch (std::exception &e) {
                return ParserOverrideResult(e);
            }
        }
        if (measure_rewrite.had_measure_view) {
            had_measure_rewrite = true;
            sql_to_check = std::move(measure_rewrite.rewritten_sql);
        }
    }

    // Check for AGGREGATE() function
    if (!had_measure_rewrite && yardstick_has_aggregate(sql_to_check.c_str())) {
        YardstickAggregateResult result = yardstick_expand_aggregate(sql_to_check.c_str());

        if (result.error) {
            if (native_parsed && result.had_aggregate) {
                // Native discovery distinguishes measure calls from DuckDB's
                // list aggregate. Retrying a failed semantic rewrite through
                // compatibility lowering can silently lose query correlations.
                string error_msg(result.error);
                yardstick_free_aggregate_result(result);
                RestoreMeasureViewSnapshots(permanent_snapshots);
                // DISPLAY_EXTENSION_ERROR is ignored in DuckDB's fallback
                // override mode. This is a recognized semantic failure, so it
                // must propagate instead of inviting another parser attempt.
                throw ParserException(error_msg);
            }
            // Expansion failed: this might not be a yardstick AGGREGATE() call
            // (e.g. DuckDB's built-in list aggregate function). Fall through to
            // the native parser in case it can handle the query.
            yardstick_free_aggregate_result(result);
            RestoreMeasureViewSnapshots(permanent_snapshots);
            return ParserOverrideResult();
        }

        if (result.had_aggregate) {
            string expanded_sql(result.expanded_sql);
            string warnings = AggregateWarnings(result);
            yardstick_free_aggregate_result(result);

            // Validate the expanded SQL parses. If expansion produced garbage
            // (e.g. because AGGREGATE() was actually DuckDB's list aggregate
            // function, not a yardstick measure), fall through to the native parser.
            Parser validation_parser(YardstickParserOptions());
            try {
                validation_parser.ParseQuery(expanded_sql);
            } catch (...) {
                RestoreMeasureViewSnapshots(permanent_snapshots);
                return ParserOverrideResult();
            }

            // For SELECT statements, wrap in yardstick() table function so that
            // any remaining AGGREGATE() calls get a second expansion pass.
            // For non-SELECT (CTAS, INSERT...SELECT), return parsed statements
            // directly to preserve the caller's transaction context.
            bool is_select = !validation_parser.statements.empty() &&
                             validation_parser.statements[0]->type == StatementType::SELECT_STATEMENT;

            if (is_select) {
                string wrapper_sql = YardstickWrapperSql(expanded_sql, warnings);
                Parser parser(YardstickParserOptions());
                parser.ParseQuery(wrapper_sql);
                RestoreMeasureViewSnapshots(permanent_snapshots);
                return ParserOverrideResult(std::move(parser.statements));
            }

            if (!warnings.empty()) {
                string warning_sql;
                if (TryWarningWrappedNonSelectSql(expanded_sql, warnings, warning_sql)) {
                    Parser parser(YardstickParserOptions());
                    parser.ParseQuery(warning_sql);
                    RestoreMeasureViewSnapshots(permanent_snapshots);
                    return ParserOverrideResult(std::move(parser.statements));
                }
                Parser parser(YardstickParserOptions());
                parser.ParseQuery(WarningStatementSql(warnings) + "; " + expanded_sql);
                RestoreMeasureViewSnapshots(permanent_snapshots);
                return ParserOverrideResult(std::move(parser.statements));
            }

            RestoreMeasureViewSnapshots(permanent_snapshots);
            return ParserOverrideResult(std::move(validation_parser.statements));
        }

        yardstick_free_aggregate_result(result);
    }

    if (had_measure_rewrite) {
        try {
            Parser parser(YardstickParserOptions());
            parser.ParseQuery(sql_to_check);
            FreeMeasureViewSnapshots(permanent_snapshots);
            return ParserOverrideResult(std::move(parser.statements));
        } catch (std::exception &e) {
            RestoreMeasureViewSnapshots(permanent_snapshots);
            return ParserOverrideResult(e);
        }
    }

    RestoreMeasureViewSnapshots(permanent_snapshots);

    // Not a yardstick query; fall through to DuckDB's native parser
    return ParserOverrideResult();
}

class DeferredMeasureCatalogState : public ClientContextState {
public:
    struct TemporaryCatalogSnapshot {
        optional_idx original_oid;
        unique_ptr<CreateViewInfo> original_view;
    };
    using TemporaryCatalogSnapshots = std::map<string, std::shared_ptr<const TemporaryCatalogSnapshot>>;
    struct TemporaryBatchState {
        shared_ptr<YardstickTemporaryBatch> batch;
        TemporaryCatalogSnapshots shadows;
        TemporaryCatalogSnapshots cleanups;
    };
    TemporaryBatchState current_batch;
    TemporaryBatchState transaction_batch;
    string pending_session_replacement;
    bool completes_temporary_batch = false;
    void EnterTemporaryBatch(ClientContext &, const YardstickDeferredParseData &data) {
        if (!data.temporary_batch) return;
        if (current_batch.batch.get() != data.temporary_batch.get()) {
            RestoreTemporaryBatch();
            current_batch.batch = data.temporary_batch;
        }
        completes_temporary_batch = data.completes_temporary_batch;
    }
    void BeginTemporaryCreate(ClientContext &context, const string &view_name, bool simple_measure) {
        if (!current_batch.batch) return;
        auto name = StringUtil::Lower(view_name);
        if (!simple_measure) {
            // Keep the shadow on errors. Only a successful session declaration
            // supersedes a batch-only view of the same name.
            pending_session_replacement = name;
            return;
        }
        // Capture at the first simple declaration, since an earlier statement
        // in this batch may itself have created or replaced a session view.
        if (current_batch.shadows.count(name)) return;
        auto snapshot = std::make_shared<TemporaryCatalogSnapshot>();
        auto entry = LookupTemporary(context, name);
        if (entry) {
            snapshot->original_oid = entry->oid;
            if (entry->type == CatalogType::VIEW_ENTRY) {
                snapshot->original_view = unique_ptr_cast<CreateInfo, CreateViewInfo>(entry->GetInfo());
            }
        }
        current_batch.shadows.emplace(name, std::move(snapshot));
    }
    void RestoreTemporaryBatch() {
        if (!current_batch.batch) return;
        for (auto &saved : current_batch.shadows) {
            current_batch.cleanups[saved.first] = std::move(saved.second);
        }
        current_batch.shadows.clear();
        current_batch.batch.reset();
        completes_temporary_batch = false;
    }
    void TrackBatchRename(ClientContext &context, SQLStatement &statement) {
        if (!current_batch.batch || statement.type != StatementType::ALTER_STATEMENT) return;
        auto &alter = *statement.Cast<AlterStatement>().info;
        if (alter.type != AlterType::ALTER_VIEW) return;
        auto &view = alter.Cast<AlterViewInfo>();
        if (view.alter_view_type != AlterViewType::RENAME_VIEW) return;
        auto &rename = view.Cast<RenameViewInfo>();
#if YARDSTICK_NEW_EXPR_API
        auto &target = alter.GetQualifiedName();
        auto name = target.Name().GetIdentifierName();
        auto catalog = target.Catalog().GetIdentifierName();
        auto destination = rename.new_view_name.GetIdentifierName();
#else
        auto name = alter.name;
        auto catalog = alter.catalog;
        auto destination = rename.new_view_name;
#endif
        if (!catalog.empty() && !StringUtil::CIEquals(catalog, "temp")) return;
        if (!current_batch.shadows.count(StringUtil::Lower(name)) || !LookupTemporary(context, name)) return;
        // Restore the original shadow as well as cleaning the destination.
        // A failed rename leaves its destination's OID unchanged.
        BeginTemporaryCreate(context, destination, true);
    }
    void TransactionBegin(MetaTransaction &, ClientContext &) override {
        // A batch can span explicit transaction boundaries. Snapshot both the
        // active shadows and cleanup work inherited from a previous commit.
        transaction_batch = current_batch;
    }
    static optional_ptr<CatalogEntry> LookupTemporary(ClientContext &context, const string &name) {
#if YARDSTICK_NEW_EXPR_API
        EntryLookupInfo lookup(CatalogType::VIEW_ENTRY, QualifiedName(TEMP_CATALOG, DEFAULT_SCHEMA, Identifier(name)));
        return Catalog::GetEntry(context, lookup, OnEntryNotFound::RETURN_NULL);
#else
        EntryLookupInfo lookup(CatalogType::VIEW_ENTRY, name);
        return Catalog::GetEntry(context, TEMP_CATALOG, DEFAULT_SCHEMA, lookup, OnEntryNotFound::RETURN_NULL);
#endif
    }
    void QueryBegin(ClientContext &context) override {
        // QueryEnd has already committed or rolled back. Use the next query's
        // owning transaction, before binding, instead of reentering the context
        // or exposing leaked placeholder views to SELECT/duckdb_views().
        if (ValidChecker::IsInvalidated(context.ActiveTransaction())) return;
        for (auto &saved : current_batch.cleanups) {
            auto current = LookupTemporary(context, saved.first);
            auto &snapshot = *saved.second;
            if (snapshot.original_oid.IsValid()) {
                if (!snapshot.original_view || (current && current->oid == snapshot.original_oid.GetIndex()) ||
                    (current && current->type != CatalogType::VIEW_ENTRY)) continue;
                auto restored = snapshot.original_view->Copy();
                auto &view = restored->Cast<CreateViewInfo>();
                view.on_conflict = OnCreateConflict::REPLACE_ON_CONFLICT;
                Catalog::GetCatalog(context, TEMP_CATALOG).CreateView(context, view);
            } else if (current && current->type == CatalogType::VIEW_ENTRY) {
                DropInfo drop;
                drop.type = CatalogType::VIEW_ENTRY;
#if YARDSTICK_NEW_EXPR_API
                drop.SetQualifiedName(QualifiedName(TEMP_CATALOG, DEFAULT_SCHEMA, Identifier(saved.first)));
#else
                drop.catalog = TEMP_CATALOG;
                drop.schema = DEFAULT_SCHEMA;
                drop.name = saved.first;
#endif
                drop.if_not_found = OnEntryNotFound::RETURN_NULL;
                Catalog::GetCatalog(context, TEMP_CATALOG).DropEntry(context, drop);
            }
        }
        current_batch.cleanups.clear();
    }
    void QueryEnd(ClientContext &, optional_ptr<ErrorData> error) override {
        if (!pending_session_replacement.empty()) {
            if (!error || !error->HasError()) current_batch.shadows.erase(pending_session_replacement);
            pending_session_replacement.clear();
        }
        if ((error && error->HasError()) || completes_temporary_batch) {
            RestoreTemporaryBatch();
        }
    }
    void TransactionCommit(MetaTransaction &, ClientContext &) override {
        transaction_batch = {};
    }
    void TransactionRollback(MetaTransaction &, ClientContext &) override {
        // ROLLBACK inside a batch preserves prior committed shadows until
        // their consumer runs. A completed batch must stay out of scope.
        bool continuing = current_batch.batch && current_batch.batch == transaction_batch.batch;
        current_batch = std::move(transaction_batch);
        if (!continuing) RestoreTemporaryBatch();
        pending_session_replacement.clear();
    }
};

#if YARDSTICK_GRAMMAR_EXTENSION

static BoundStatement BindDeferredMeasureStatement(ClientContext &context, Binder &parent,
                                                    const YardstickDeferredParseData &data, bool plan_only = false) {
    NativeYardstickBindScope bind_scope(context, &parent);
    NativeYardstickParseScope parse_scope(nullptr, data.options);
    auto state = context.registered_state->GetOrCreate<DeferredMeasureCatalogState>("yardstick_deferred_catalog");
    state->EnterTemporaryBatch(context, data);
    // The outer PREPARE participates in this batch's TEMP cleanup. Its
    // saved body must instead use the namespace in force at EXECUTE.
    auto pos = SkipWhitespaceAndComments(data.sql, 0);
    if (ConsumeKeyword(data.sql, pos, "PREPARE")) {
        return BindDefinitionPrepare(context, parent, data.sql, data.options);
    }
    NativeCatalogBinding catalog(context);
    string sql = data.sql;
    string semantic_stripped;
    if (StartsWithSemantic(sql, semantic_stripped)) {
        sql = std::move(semantic_stripped);
    }
    try {
        Parser original_parser(*CurrentNativeYardstickParserOptions());
        ParseNativeYardstickQuery(sql, original_parser);
        if (original_parser.statements.size() == 1) {
            parse_scope.CaptureMacroParameters(*original_parser.statements[0]);
        }
        if (original_parser.statements.size() == 1 &&
            !(data.temporary_batch && IsTemporaryCreateViewStatement(sql)) &&
            !NeedsYardstickBinding(context, *original_parser.statements[0])) {
            auto binder = Binder::CreateBinder(context, &parent);
            return binder->Bind(*original_parser.statements[0]);
        }
        sql = RewriteNativeMeasurePivots(sql);
        bool explain_only = original_parser.statements.size() == 1 &&
                            original_parser.statements[0]->type == StatementType::EXPLAIN_STATEMENT &&
                            original_parser.statements[0]->Cast<ExplainStatement>().explain_type !=
                                ExplainType::EXPLAIN_ANALYZE;
        bool temporary_create = false;
        if (original_parser.statements.size() == 1 &&
            original_parser.statements[0]->type == StatementType::CREATE_STATEMENT) {
            auto &create = original_parser.statements[0]->Cast<CreateStatement>();
            if (create.info && create.info->type == CatalogType::VIEW_ENTRY) {
                auto &view = create.info->Cast<CreateViewInfo>();
                temporary_create = view.temporary;
                if (view.on_conflict == OnCreateConflict::IGNORE_ON_CONFLICT) {
                    // Let DuckDB resolve the exact target and skip an ignored
                    // body before Yardstick probes stars or changes metadata.
                    // Use the public binder API, including on Windows.
                    auto probe = original_parser.statements[0]->Copy();
                    // When the target does not exist the binder would also
                    // fold table function arguments in the unlowered body.
                    // This probe needs only the destination, never its rows.
                    auto &probe_view = probe->Cast<CreateStatement>().info->Cast<CreateViewInfo>();
                    auto body = std::move(probe_view.query->node);
                    auto placeholder = make_uniq<SelectNode>();
                    placeholder->from_table = make_uniq<EmptyTableRef>();
                    placeholder->select_list.push_back(ConstantExpression::FromValue(Value()));
                    probe_view.query->node = std::move(placeholder);
                    auto binder = Binder::CreateBinder(context, &parent);
                    try {
                        auto bound = binder->Bind(*probe);
                        if (bound.plan->type == LogicalOperatorType::LOGICAL_CREATE_VIEW &&
                            bound.plan->Cast<LogicalCreate>().info->Cast<CreateViewInfo>().binding_mode ==
                                CreateViewBindingMode::SKIP_BINDING) {
                            bound.plan->Cast<LogicalCreate>().info->Cast<CreateViewInfo>().query->node = std::move(body);
                            return bound;
                        }
                    } catch (const Exception &) {
                        // The placeholder may not match the view's header.
                        // Bind the real body after semantic lowering.
                    }
                }
            }
        }
        // Capture sources for forwarding and consuming views too. DuckDB's
        // binder later removes the target's own catalog from saved names.
        const bool view_declaration = StartsWithCreateViewStatement(sql);
        if (view_declaration) {
            sql = QualifyNativeMeasureSources(context, NormalizeNativeMeasureShorthand(ExpandStaticQuerySources(sql)),
                                              data.options);
        }
        bool inline_measures;
        auto lowered_inline = LowerNativeMeasureStatement(sql, &inline_measures);
        string declaration;
        if (inline_measures && view_declaration) declaration = sql;
        auto view_sql = view_declaration ? sql : string();
        sql = std::move(lowered_inline);
        std::unique_ptr<YardstickCreateViewInfo, decltype(&yardstick_free_create_view_info)> native(
            FindNativeYardstickMeasures(sql.c_str()), yardstick_free_create_view_info);
        if (native && native->error) {
            throw BinderException(native->error);
        }
        string measure_name;
        string consumed_query;
        if ((native && native->is_measure_view) ||
            (!native && StartsWithCreateViewStatement(sql) && yardstick_has_as_measure(sql.c_str()))) {
            if (native && native->inherited_query_sql && declaration.empty()) declaration = sql;
            auto lowered = yardstick_process_create_view(sql.c_str());
            string error = lowered.error ? lowered.error : "";
            if (lowered.view_name) measure_name = lowered.view_name;
            if (lowered.clean_sql) sql = lowered.clean_sql;
            yardstick_free_create_view_result(lowered);
            if (!error.empty()) throw BinderException(error);
            if (!plan_only && IsTemporaryCreateViewStatement(data.sql) && !measure_name.empty()) {
                state->BeginTemporaryCreate(context, measure_name, !native || !native->requires_binding);
            }
        } else {
            if (!plan_only && temporary_create && native && native->view_name) {
                // Inline lowering can turn a batch measure declaration into a
                // plain projection. Use the original DDL for its lifetime,
                // just as ValidateTemporaryBatch did before binding.
                state->BeginTemporaryCreate(context, native->view_name,
                                            inline_measures && !BatchTemporaryMeasureName(data.sql).empty());
            }
            if (yardstick_has_aggregate(sql.c_str())) {
                auto expanded = yardstick_expand_aggregate(sql.c_str());
                string error = expanded.error ? expanded.error : "";
                string warnings = AggregateWarnings(expanded);
                if (expanded.had_aggregate && expanded.expanded_sql) {
                    if (view_declaration) consumed_query = view_sql;
                    sql = expanded.expanded_sql;
                }
                yardstick_free_aggregate_result(expanded);
                if (!error.empty()) {
                    throw BinderException(error);
                }
                if (!explain_only && !plan_only) {
                    HandleAggregateWarnings(context, warnings);
                }
            }
        }
        Parser parser(*CurrentNativeYardstickParserOptions());
        if (!ParseNativeYardstickQuery(sql, parser)) {
            parser.ParseQuery(sql);
        }
        if (parser.statements.size() != 1) {
            throw BinderException("Deferred Yardstick binding requires one statement");
        }
        QualifyPermanentViewReferences(context, *parser.statements[0]);
        string projection;
        if (native && native->view_name && measure_name.empty() &&
            parser.statements[0]->type == StatementType::CREATE_STATEMENT && (inline_measures || HasCatalogReference(sql))) {
            auto &view = parser.statements[0]->Cast<CreateStatement>().info->Cast<CreateViewInfo>();
            auto statement = make_uniq<SelectStatement>();
            statement->node = view.query->node->Copy();
            SubqueryRef relation(std::move(statement));
            relation.column_name_alias = view.aliases;
            auto source = ProjectedMeasureSource(relation);
            if (!source.empty()) measure_name = native->view_name;
            if (!source.empty() && inline_measures) {
                std::unique_ptr<void, decltype(&yardstick_free_measure_view_snapshot)> snapshot(
                    yardstick_snapshot_measure_view(source.c_str()), yardstick_free_measure_view_snapshot);
                yardstick_import_measure_view(measure_name.c_str(), snapshot.get());
            } else {
                projection = source;
            }
        }
        if (!consumed_query.empty()) {
            // The lowered SELECT contains today's input formulas. Keep the
            // original semantic body in DuckDB's view so even a prepared
            // consumer resolves replacements under its current transaction.
            if (!measure_name.empty()) declaration = consumed_query;
            auto as_pos = FindTopLevelKeyword(consumed_query, "AS");
            if (as_pos == string::npos) throw ParserException("Expected AS in CREATE VIEW");
            Parser scoped(YardstickParserOptions());
            // The declaration already reported its warnings. The second
            // argument carries the (empty) set still owed to the reader.
            scoped.ParseQuery("SELECT * FROM system.main.yardstick('" + EscapeSqlStringLiteral(consumed_query.substr(as_pos + 2)) +
                              "', '')");
            auto &view = parser.statements[0]->Cast<CreateStatement>().info->Cast<CreateViewInfo>();
            view.query = unique_ptr_cast<SQLStatement, SelectStatement>(std::move(scoped.statements[0]));
        }
        if (!plan_only) state->TrackBatchRename(context, *parser.statements[0]);
        auto binder = Binder::CreateBinder(context, &parent);
        // Keep the exact qualified projection for independent lineage walks.
        // Re-resolving a stripped name against the caller can change databases.
        auto saved = !projection.empty() && declaration.empty() ? parser.statements[0]->Copy() : nullptr;
        auto bound = binder->Bind(*parser.statements[0]);
        if (original_parser.statements.size() == 1 && sql != data.sql) {
            RetainSemanticMacro(bound, *original_parser.statements[0], data.sql);
        }
        if (saved && bound.plan->type == LogicalOperatorType::LOGICAL_CREATE_VIEW) {
            auto &view = bound.plan->Cast<LogicalCreate>().info->Cast<CreateViewInfo>();
            view.query = std::move(saved->Cast<CreateStatement>().info->Cast<CreateViewInfo>().query);
        }
        // The configured store delegates TEMP DDL back here with a fresh
        // parse data object. The original batch belongs to the connection.
        auto batch = state->current_batch.batch;
        if (batch && bound.plan->type == LogicalOperatorType::LOGICAL_CREATE_VIEW) {
            for (auto &pending : batch->pending) {
                if (pending.declaration != data.sql) continue;
                auto &view = bound.plan->Cast<LogicalCreate>().info->Cast<CreateViewInfo>();
                BatchColumns source;
                source.alias = view.GetViewName();
                source.names = view.names;
                for (idx_t i = 0; i < source.names.size(); i++) {
                    if (yardstick_is_measure_column(measure_name.c_str(), source.names[i].GetIdentifierName().c_str())) {
                        source.measures.push_back(i);
                    }
                }
                if (!ValidateBatchConsumers(data.sql, pending.consumers, source)) {
                    throw BinderException("Could not resolve TEMP measure projection");
                }
            }
        }
        if (!measure_name.empty()) AttachMeasureDefinition(bound, measure_name, projection, declaration);
        return bound;
    } catch (...) {
        if (data.temporary_batch) state->RestoreTemporaryBatch();
        throw;
    }
}

static unique_ptr<TableRef> DeferredMeasureSelectBindReplace(ClientContext &context, TableFunctionBindInput &input) {
    if (input.binder) input.binder->GetStatementProperties().always_require_rebind = true;
    auto &info = input.info->Cast<DeferredMeasureFunctionInfo>();
    NativeYardstickBindScope bind_scope(context, input.binder.get());
    // StoredQueryBindReplace reports precomputed warnings before entering
    // this callback. Only a one-argument query still needs to emit them.
    bool report_warnings = input.inputs.size() == 1;
    if (YardstickDefinitionStoreConfigured(context)) {
        return YardstickDefinitionQueryRef(context, input.inputs[0].GetValue<string>(),
                                           YardstickContextParserOptions(context), info.parser_info.get(), report_warnings);
    }
    NativeYardstickParseScope parse_scope(info.parser_info.get(), YardstickContextParserOptions(context));
    NativeCatalogBinding catalog(context);
    string sql = input.inputs[0].GetValue<string>();
    Parser ordinary(*CurrentNativeYardstickParserOptions());
    if (ParseNativeYardstickQuery(sql, ordinary) && ordinary.statements.size() == 1 &&
        ordinary.statements[0]->type == StatementType::SELECT_STATEMENT &&
        !NeedsYardstickBinding(context, *ordinary.statements[0])) {
        return make_uniq<SubqueryRef>(unique_ptr_cast<SQLStatement, SelectStatement>(std::move(ordinary.statements[0])));
    }
    sql = LowerNativeMeasureStatement(RewriteNativeMeasurePivots(sql));
    if (yardstick_has_aggregate(sql.c_str())) {
        auto expanded = yardstick_expand_aggregate(sql.c_str());
        string error = expanded.error ? expanded.error : "";
        string warnings = AggregateWarnings(expanded);
        if (expanded.had_aggregate && expanded.expanded_sql) {
            sql = expanded.expanded_sql;
        }
        yardstick_free_aggregate_result(expanded);
        if (!error.empty()) {
            throw BinderException(error);
        }
        if (report_warnings) HandleAggregateWarnings(context, warnings);
    }
    if (auto *rewritten = yardstick_inline_order_by_subquery_aliases(sql.c_str())) {
        sql = rewritten;
        yardstick_free_string(rewritten);
    }
    Parser parser(*CurrentNativeYardstickParserOptions());
    if (!ParseNativeYardstickQuery(sql, parser)) {
        parser.ParseQuery(sql);
    }
    if (parser.statements.size() != 1 || parser.statements[0]->type != StatementType::SELECT_STATEMENT) {
        throw BinderException("Deferred Yardstick query requires one SELECT statement");
    }
    QualifyPermanentViewReferences(context, *parser.statements[0]);
    return make_uniq<SubqueryRef>(unique_ptr_cast<SQLStatement, SelectStatement>(std::move(parser.statements[0])));
}
#endif


#if !YARDSTICK_GRAMMAR_EXTENSION
// DuckDB 1.5 cannot parse AT modifiers before expansion. Prime the scoped
// namespace for those queries and for nested sources missed by its SELECT API.
void ImportLegacyMeasureSources(const string &sql) {
    for (auto &token : Parser::Tokenize(sql)) {
        if (token.type != SimplifiedTokenType::SIMPLIFIED_TOKEN_KEYWORD) continue;
        size_t pos = token.start;
        if (!ConsumeKeyword(sql, pos, "FROM") && !ConsumeKeyword(sql, pos, "JOIN")) continue;
        if (IsExtractFromKeyword(sql, token.start)) continue;
        pos = SkipWhitespaceAndComments(sql, pos);
        auto name = ReadQualifiedIdentifier(sql, pos);
        if (name.empty() || name.size() > 3 || (pos < sql.size() && sql[pos] == '(')) continue;
        BaseTableRef ref;
        ref.table_name = name.back();
        if (name.size() >= 2) ref.schema_name = name[name.size() - 2];
        if (name.size() == 3) ref.catalog_name = name[0];
        YardstickStoredRelationName(ref);
    }
}
#endif

BoundStatement BindYardstickUnstoredStatement(ClientContext &context, Binder &parent,
                                             const string &sql, const ParserOptions &options, bool plan_only) {
#if YARDSTICK_GRAMMAR_EXTENSION
    auto deferred_options = options;
    if (auto current = CurrentNativeYardstickParserOptions()) deferred_options = *current;
    return BindDeferredMeasureStatement(context, parent, YardstickDeferredParseData(sql, deferred_options), plan_only);
#else
    NativeCatalogBinding catalog(context);
    auto internal = options;
    internal.extensions = nullptr;
    string lowered = sql;
    string view_name;
    if (StartsWithCreateViewStatement(sql) && yardstick_has_as_measure(sql.c_str())) {
        auto normalized = QualifyNativeMeasureSources(context, RewritePercentileWithinGroup(sql), internal);
        auto result = yardstick_process_create_view(normalized.c_str());
        string error = result.error ? result.error : "";
        if (result.clean_sql) lowered = result.clean_sql;
        if (result.is_measure_view && result.view_name) view_name = result.view_name;
        yardstick_free_create_view_result(result);
        if (!error.empty()) throw ParserException(error);
        if (!plan_only && !view_name.empty() && IsTemporaryCreateViewStatement(sql)) {
            auto state = context.registered_state->GetOrCreate<DeferredMeasureCatalogState>("yardstick_deferred_catalog");
            state->BeginTemporaryCreate(context, view_name, true);
        }
    } else if (yardstick_has_aggregate(sql.c_str()) || HasCatalogReference(sql)) {
        ImportLegacyMeasureSources(sql);
        auto result = yardstick_expand_aggregate(sql.c_str());
        string error = result.error ? result.error : "";
        auto warnings = AggregateWarnings(result);
        if (result.had_aggregate && result.expanded_sql) lowered = result.expanded_sql;
        yardstick_free_aggregate_result(result);
        if (!error.empty()) throw BinderException(error);
        HandleAggregateWarnings(context, warnings);
    }
    Parser parser(internal);
    parser.ParseQuery(lowered);
    if (parser.statements.size() != 1) throw BinderException("Expected one Yardstick statement");
    QualifyPermanentViewReferences(context, *parser.statements[0]);
    if (!plan_only && parser.statements[0]->type == StatementType::ALTER_STATEMENT) {
        auto state = context.registered_state->Get<DeferredMeasureCatalogState>("yardstick_deferred_catalog");
        if (state) state->TrackBatchRename(context, *parser.statements[0]);
    }
    auto binder = Binder::CreateBinder(context, &parent);
    auto bound = binder->Bind(*parser.statements[0]);
    if (!view_name.empty()) AttachMeasureDefinition(bound, view_name);
    return bound;
#endif
}

ParserExtensionPlanResult yardstick_plan(ParserExtensionInfo *,
                                          ClientContext &context,
                                          unique_ptr<ParserExtensionParseData> parse_data) {
    // DuckDB catches unresolved parameter types here, before dispatching
    // operator extensions. Delay semantic probes as well as the final bind.
    auto definition = dynamic_cast<YardstickDefinitionParseData *>(parse_data.get());
    if (definition && definition->initial_parameter_bind) throw ParameterNotResolvedException();
    auto state = make_shared_ptr<YardstickState>(std::move(parse_data));
    context.registered_state->Remove("yardstick");
    context.registered_state->Insert("yardstick", state);
    throw BinderException("Use yardstick_bind instead");
}

BoundStatement yardstick_bind(ClientContext &context, Binder &binder,
                               OperatorExtensionInfo *info, SQLStatement &statement) {
#if !YARDSTICK_GRAMMAR_EXTENSION
    if (statement.type != StatementType::EXTENSION_STATEMENT && !YardstickDefinitionParsingBypassed()) {
        auto sql = statement.query.empty() ? context.GetCurrentQuery() : statement.query;
        if (statement.stmt_length > 0 && statement.stmt_location < sql.size()) {
            sql = sql.substr(statement.stmt_location, statement.stmt_length);
        }
        if (YardstickDefinitionStoreConfigured(context) || yardstick_has_aggregate(sql.c_str())) {
            return BindYardstickDefinitionStatement(context, binder,
                YardstickDefinitionParseData(sql, context.GetParserOptions()), nullptr);
        }
    }
#endif
    switch (statement.type) {
    case StatementType::EXTENSION_STATEMENT: {
        auto &ext_statement = dynamic_cast<ExtensionStatement &>(statement);

        if (ext_statement.extension.parse_function == yardstick_parse) {
            auto lookup = context.registered_state->Get<YardstickState>("yardstick");
            if (lookup) {
                auto state = (YardstickState *)lookup.get();
                if (auto *definition = dynamic_cast<YardstickDefinitionParseData *>(state->parse_data.get())) {
#if YARDSTICK_GRAMMAR_EXTENSION
                    auto *operator_info = dynamic_cast<YardstickOperatorInfo *>(info);
                    return BindYardstickDefinitionStatement(context, binder, *definition,
                        operator_info ? operator_info->parser_info.get() : nullptr);
#else
                    return BindYardstickDefinitionStatement(context, binder, *definition, nullptr);
#endif
                }
                if (auto *deferred = dynamic_cast<YardstickDeferredParseData *>(state->parse_data.get())) {
                    ParserExtensionInfo *parser_info = nullptr;
#if YARDSTICK_GRAMMAR_EXTENSION
                    auto pos = SkipWhitespaceAndComments(deferred->sql, 0);
                    bool explain_view = ConsumeKeyword(deferred->sql, pos, "EXPLAIN") &&
                                        yardstick_has_as_measure(deferred->sql.c_str());
                    if (!explain_view && !YardstickDefinitionStoreConfigured(context)) {
                        return BindDeferredMeasureStatement(context, binder, *deferred);
                    }
                    auto *operator_info = dynamic_cast<YardstickOperatorInfo *>(info);
                    if (operator_info) parser_info = operator_info->parser_info.get();
#endif
                    auto catalog = context.registered_state->GetOrCreate<DeferredMeasureCatalogState>(
                        "yardstick_deferred_catalog");
                    catalog->EnterTemporaryBatch(context, *deferred);
                    auto start = SkipWhitespaceAndComments(deferred->sql, 0);
                    if (ConsumeKeyword(deferred->sql, start, "PREPARE")) {
#if YARDSTICK_GRAMMAR_EXTENSION
                        NativeYardstickParseScope parse_scope(parser_info, deferred->options);
#endif
                        return BindDefinitionPrepare(context, binder, deferred->sql, deferred->options);
                    }
                    return BindYardstickDefinitionStatement(context, binder,
                        YardstickDefinitionParseData(deferred->sql, deferred->options), parser_info);
                }
                throw InternalException("Missing Yardstick binding data");
            }
            throw BinderException("Registered state not found");
        }

        // Non-yardstick extension statements should not be rewritten by yardstick.
        return {};
    }
    case StatementType::SELECT_STATEMENT: {
#if YARDSTICK_GRAMMAR_EXTENSION
        auto *operator_info = dynamic_cast<YardstickOperatorInfo *>(info);
        NativeYardstickBindScope bind_scope(context);
        NativeYardstickParseScope parse_scope(operator_info ? operator_info->parser_info.get() : nullptr,
                                              YardstickContextParserOptions(context));
#endif
        NativeCatalogBinding catalog(context);
        auto sql_to_check = statement.query.empty() ? context.GetCurrentQuery() : statement.query;

        if (yardstick_has_aggregate(sql_to_check.c_str())) {
            YardstickAggregateResult result = yardstick_expand_aggregate(sql_to_check.c_str());
            if (result.error) {
                string error_msg(result.error);
                yardstick_free_aggregate_result(result);
                throw BinderException("Failed to expand AGGREGATE: %s", error_msg);
            }

            if (result.had_aggregate) {
                string expanded_sql(result.expanded_sql);
                string warnings = AggregateWarnings(result);
                yardstick_free_aggregate_result(result);

                // Rebind through table function so rewritten SQL executes with normal planning
                string wrapper_sql = YardstickWrapperSql(expanded_sql, warnings);
                Parser parser(YardstickParserOptions());
                parser.ParseQuery(wrapper_sql);
                auto statements = std::move(parser.statements);

                if (statements.empty()) {
                    throw BinderException("Table function wrapper produced no statements");
                }

                auto yardstick_binder = Binder::CreateBinder(context);
                return yardstick_binder->Bind(*statements[0]);
            }

            yardstick_free_aggregate_result(result);
        }
        return {};
    }
    default:
        return {};
    }
}

//=============================================================================
// EXTENSION LOADING
//=============================================================================

static unique_ptr<TableRef> StoredQueryBindReplace(ClientContext &context, TableFunctionBindInput &input) {
    if (input.inputs.size() > 1) HandleAggregateWarnings(context, input.inputs[1].GetValue<string>());
    if (input.binder) input.binder->GetStatementProperties().always_require_rebind = true;
#if YARDSTICK_GRAMMAR_EXTENSION
    return DeferredMeasureSelectBindReplace(context, input);
#else
    auto sql = input.inputs[0].GetValue<string>();
    if (YardstickDefinitionStoreConfigured(context)) {
        return YardstickDefinitionQueryRef(context, sql, context.GetParserOptions(), nullptr);
    }
    NativeCatalogBinding catalog(context);
    ImportLegacyMeasureSources(sql);
    if (yardstick_has_aggregate(sql.c_str())) {
        auto expanded = yardstick_expand_aggregate(sql.c_str());
        string error = expanded.error ? expanded.error : "";
        auto warnings = AggregateWarnings(expanded);
        if (expanded.expanded_sql) sql = expanded.expanded_sql;
        yardstick_free_aggregate_result(expanded);
        if (!error.empty()) throw BinderException(error);
        HandleAggregateWarnings(context, warnings);
    }
    auto options = context.GetParserOptions();
    options.extensions = nullptr;
    Parser parser(options);
    parser.ParseQuery(sql);
    if (parser.statements.size() != 1 || parser.statements[0]->type != StatementType::SELECT_STATEMENT) {
        throw BinderException("yardstick() requires one SELECT statement");
    }
    return make_uniq<SubqueryRef>(unique_ptr_cast<SQLStatement, SelectStatement>(std::move(parser.statements[0])));
#endif
}

static void RegisterQueryFunction(ExtensionLoader &loader, TableFunction function,
                                  vector<string> parameter_names, const string &description,
                                  const string &example) {
    FunctionDescription documentation;
#if YARDSTICK_GRAMMAR_EXTENSION
    for (idx_t index = 0; index < parameter_names.size(); index++) {
        function.GetSignature().GetParameter(index).SetName(Identifier(parameter_names[index]));
    }
    for (auto &parameter : function.GetSignature().GetParameters()) {
        documentation.parameter_types.push_back(parameter.GetType());
    }
#else
    documentation.parameter_types = function.arguments;
#endif
    documentation.parameter_names = std::move(parameter_names);
    documentation.description = description;
    documentation.examples = {example};
    documentation.categories = {"query"};
    CreateTableFunctionInfo info(std::move(function));
    info.on_conflict = OnCreateConflict::ALTER_ON_CONFLICT;
    info.descriptions.push_back(std::move(documentation));
    loader.RegisterFunction(std::move(info));
}

static void PruneUnusedMeasureGrouping(LogicalOperator &op) {
    for (auto &child : op.children) {
        PruneUnusedMeasureGrouping(*child);
    }
    if (op.type != LogicalOperatorType::LOGICAL_LIMIT) {
        return;
    }
    auto &limit = op.Cast<LogicalLimit>();
    auto &output = *limit.children[0];
    if (limit.limit_val.Type() != LimitNodeType::CONSTANT_VALUE || limit.limit_val.GetConstantValue() != 1 ||
        limit.offset_val.Type() != LimitNodeType::UNSET || output.type != LogicalOperatorType::LOGICAL_PROJECTION ||
        output.expressions.size() != 1 || output.expressions[0]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
        output.expressions[0]->GetAlias() != "__yardstick_nonempty") {
        return;
    }

    // The outer expression only observes whether this plan yields a row.
    // Projections and nonempty grouping sets preserve that property. A filter
    // above the aggregate (HAVING) or a global aggregate can change it.
    auto *source = output.children[0].get();
    while (source->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        source = source->children[0].get();
    }
    if (source->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return;
    }
    auto &aggregate = source->Cast<LogicalAggregate>();
    if (aggregate.groups.empty() ||
        std::any_of(aggregate.grouping_sets.begin(), aggregate.grouping_sets.end(),
                    [](const GroupingSet &set) { return set.empty(); }) ||
        std::any_of(aggregate.groups.begin(), aggregate.groups.end(), [](const unique_ptr<Expression> &group) {
            auto type = group->GetExpressionClass();
            return type != ExpressionClass::BOUND_COLUMN_REF && type != ExpressionClass::BOUND_CONSTANT;
        })) {
        return;
    }
    // Keep grouping over computed inputs on the normal path. A scan and its
    // input filter can prove nonemptiness without evaluating any dimension.
    auto &group_input = *aggregate.children[0];
    auto &scan = group_input.type == LogicalOperatorType::LOGICAL_FILTER ? *group_input.children[0] : group_input;
    if (scan.type != LogicalOperatorType::LOGICAL_GET) {
        return;
    }
    auto input = std::move(aggregate.children[0]);
    output.children[0] = std::move(input);
}

static void LoadInternal(ExtensionLoader &loader) {
    RegisterYardstickAggregateStateFunctions(loader);
#if YARDSTICK_GRAMMAR_EXTENSION
    RegisterYardstickCurrentDomain(loader);
#endif
    // Initialize parser FFI function pointers before registering query entry points.
    yardstick_init_parser_ffi(
        yardstick_find_aggregates,
        yardstick_free_aggregate_list,
        yardstick_parse_select_with_ctes,
        yardstick_free_select_info,
        yardstick_parse_expression,
        yardstick_free_expression_info,
        yardstick_parse_create_view,
        yardstick_free_create_view_info,
        yardstick_replace_range,
        yardstick_apply_replacements,
        yardstick_qualify_expression,
        yardstick_inline_order_by_subquery_aliases_with_ctes,
        yardstick_free_string,
        yardstick_expand_aggregate_call,
        yardstick_find_current_references,
        yardstick_free_current_reference_list,
        yardstick_current_choices,
        yardstick_current_domain,
        yardstick_expressions_equal,
        yardstick_find_query_scopes,
        yardstick_free_query_scopes,
        yardstick_rewrite_visible_filter,
        yardstick_decorate_measure,
        yardstick_window_marker,
        yardstick_rewrite_measure_windows,
        yardstick_resolve_measure_reference
    );

    auto &db = loader.GetDatabaseInstance();
    auto &config = DBConfig::GetConfig(db);
    RegisterYardstickDefinitionStore(config);

    OptimizerExtension optimizer;
    optimizer.pre_optimize_function = [](OptimizerExtensionInput &, unique_ptr<LogicalOperator> &plan) {
        PruneUnusedMeasureGrouping(*plan);
    };
    OptimizerExtension::Register(config, std::move(optimizer));

    // Enable parser_override so yardstick intercepts queries before DuckDB's native parser.
    // FALLBACK mode: if our override doesn't handle the query, DuckDB's parser takes over.
    config.SetOptionByName("allow_parser_override_extension", Value("fallback"));

    // Register parser extension
    YardstickParserExtension parser;
#if YARDSTICK_GRAMMAR_EXTENSION
    parser.parser_info = RegisterYardstickGrammar(db);
#endif
    #if __has_include("duckdb/main/extension_callback_manager.hpp")
    ParserExtension::Register(config, parser);
    #else
    config.parser_extensions.push_back(parser);
    #endif

    // Register operator extension
    #if __has_include("duckdb/main/extension_callback_manager.hpp")
    OperatorExtension::Register(config, make_shared_ptr<YardstickOperatorExtension>(parser.parser_info));
    #else
    config.operator_extensions.push_back(make_uniq<YardstickOperatorExtension>(parser.parser_info));
    #endif

    // Register table function for AGGREGATE() expansion
    TableFunction query_func("yardstick", {LogicalType::VARCHAR},
                             nullptr, nullptr);
    query_func.bind_replace = StoredQueryBindReplace;
#if YARDSTICK_GRAMMAR_EXTENSION
    query_func.function_info = make_shared_ptr<DeferredMeasureFunctionInfo>(parser.parser_info);
#endif
    RegisterQueryFunction(loader, std::move(query_func), {"sql"},
                          "Execute a SQL query after expanding Yardstick measure references and AT modifiers.",
                          "SELECT * FROM yardstick('SELECT 1 AS value');");
    TableFunction query_func_with_warnings("yardstick", {LogicalType::VARCHAR, LogicalType::VARCHAR},
                                           nullptr, nullptr);
    query_func_with_warnings.bind_replace = StoredQueryBindReplace;
#if YARDSTICK_GRAMMAR_EXTENSION
    query_func_with_warnings.function_info = make_shared_ptr<DeferredMeasureFunctionInfo>(parser.parser_info);
#endif
    RegisterQueryFunction(loader, std::move(query_func_with_warnings), {"sql", "warnings"},
                          "Execute a Yardstick SQL query and report rewrite warnings from the supplied message.",
                          "SELECT * FROM yardstick('SELECT 1 AS value', '');");

#if YARDSTICK_GRAMMAR_EXTENSION
    TableFunction scoped_query("yardstick_scoped", {LogicalType::VARCHAR}, nullptr, nullptr);
    scoped_query.bind_replace = DeferredMeasureSelectBindReplace;
    scoped_query.function_info = make_shared_ptr<DeferredMeasureFunctionInfo>(parser.parser_info);
    RegisterQueryFunction(loader, std::move(scoped_query), {"sql"},
                          "Bind a Yardstick SELECT query in the caller's session and measure namespace.",
                          "SELECT * FROM yardstick_scoped('SELECT 1 AS value');");
#endif

    ScalarFunction warning_func("yardstick_warning", {LogicalType::VARCHAR}, LogicalType::BOOLEAN,
                                YardstickWarningFunction);
    warning_func.SetVolatile();
    warning_func.SetFallible();
#if YARDSTICK_GRAMMAR_EXTENSION
    warning_func.GetSignature().GetParameter(0).SetName("message");
#endif
    CreateScalarFunctionInfo warning_info(std::move(warning_func));
    warning_info.on_conflict = OnCreateConflict::ALTER_ON_CONFLICT;
    FunctionDescription warning_description;
    warning_description.parameter_names = {"message"};
    warning_description.description = "Report a Yardstick rewrite warning and return true, or fail when warnings_as_errors is enabled.";
    warning_description.examples = {"yardstick_warning('')"};
    warning_description.categories = {"utility"};
    warning_info.descriptions.push_back(std::move(warning_description));
    loader.RegisterFunction(std::move(warning_info));
}

void YardstickExtension::Load(ExtensionLoader &loader) {
    LoadInternal(loader);
}

std::string YardstickExtension::Version() const {
#ifdef EXT_VERSION_YARDSTICK
    return EXT_VERSION_YARDSTICK;
#else
    return "0.1.0";
#endif
}

} // namespace duckdb

extern "C" {

DUCKDB_CPP_EXTENSION_ENTRY(yardstick, loader) {
    duckdb::LoadInternal(loader);
}

}
