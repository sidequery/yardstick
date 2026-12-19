/**
 * yardstick_parser_ffi.cpp - C FFI implementation using DuckDB's native parser
 *
 * This file provides FFI functions that use DuckDB's parser to analyze SQL
 * and return results as C structs that can be consumed by Rust.
 *
 * Flow: Rust code -> calls C FFI functions -> C++ uses duckdb::Parser -> returns C structs to Rust
 */

#include "yardstick_ffi.h"
#include "yardstick_parser_compat.hpp"
#include "yardstick_compat.hpp"
#include "frontend_peg.hpp"
#include "aggregate_decorations.hpp"
#include "measure_windows.hpp"
#include "definition_store.hpp"
#include "duckdb/parser/statement/insert_statement.hpp"
#include "duckdb/parser/statement/create_statement.hpp"
#include "duckdb/parser/parsed_data/create_table_info.hpp"
#if YARDSTICK_GRAMMAR_EXTENSION
#include "duckdb/parser/peg/compiled_grammar.hpp"
#include "duckdb/parser/tableref/list.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/entry_lookup_info.hpp"
#include "duckdb/catalog/catalog_entry/scalar_function_catalog_entry.hpp"
#include "duckdb/planner/bound_statement.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/execution/expression_executor_state.hpp"
#include "duckdb/planner/bind_context.hpp"
#include "duckdb/planner/logical_operator.hpp"
#else
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#endif

#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/query_node.hpp"
#include "duckdb/parser/query_node/set_operation_node.hpp"
#include "duckdb/parser/query_node/recursive_cte_node.hpp"
#include "duckdb/parser/tableref/table_function_ref.hpp"
#include "duckdb/parser/tableref/expressionlistref.hpp"
#include "duckdb/parser/expression/lambda_expression.hpp"
#include "duckdb/parser/common_table_expression_info.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/parser/query_node/select_node.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/parser/parsed_expression.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/expression/star_expression.hpp"
#include "duckdb/parser/expression/comparison_expression.hpp"
#include "duckdb/parser/expression/conjunction_expression.hpp"
#include "duckdb/parser/expression/operator_expression.hpp"
#include "duckdb/parser/expression/case_expression.hpp"
#include "duckdb/parser/expression/cast_expression.hpp"
#include "duckdb/parser/expression/subquery_expression.hpp"
#include "duckdb/parser/expression/window_expression.hpp"
#include "duckdb/parser/expression/between_expression.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/parsed_expression_iterator.hpp"
#include "duckdb/parser/tableref.hpp"
#include "duckdb/parser/tableref/basetableref.hpp"
#include "duckdb/parser/tableref/emptytableref.hpp"
#include "duckdb/parser/tableref/joinref.hpp"
#include "duckdb/parser/tableref/subqueryref.hpp"
#include "duckdb/parser/group_by_node.hpp"
#include "duckdb/common/string_util.hpp"

#include <cctype>
#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <vector>
#include <string>
#include <unordered_map>
#include <unordered_set>

using namespace duckdb;

//=============================================================================
// Compatibility shims for DuckDB's expression-API refactor.
//
// DuckDB main made the ParsedExpression subclass fields private (exposing
// accessors instead) and introduced a dedicated Identifier type in place of
// std::string for names. DuckDB 1.5 and earlier expose public fields and use
// std::string. CMake probes the expression accessors directly and we route
// field access through these helpers, so the extension builds against both the
// stable line and main. Remove this shim once the minimum supported DuckDB has
// the new API.
//=============================================================================

namespace {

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

// Identifier/string -> raw string (case preserved). The Identifier overload only
// exists on the new API; the std::string overload covers the old API and any
// already-raw string.
#if YARDSTICK_NEW_EXPR_API
inline const std::string &YsName(const Identifier &id) { return id.GetIdentifierName(); }
#endif
inline const std::string &YsName(const std::string &s) { return s; }

// Parsed-expression accessors that differ between DuckDB releases. The context
// and grouping rewrites serve builds with and without the native grammar, so
// they reach the AST through these.
#if YARDSTICK_NEW_EXPR_API
using YsIdent = Identifier;
inline bool YsSameName(const Identifier &name, const std::string &other) { return name == Identifier(other); }
inline decltype(auto) YsColumnNames(ColumnRefExpression &c) { return c.ColumnNamesMutable(); }
inline decltype(auto) YsColumnNames(const ColumnRefExpression &c) { return c.ColumnNames(); }
inline decltype(auto) YsSubquery(SubqueryExpression &s) { return s.SubqueryMutable(); }
inline ProjectionIndex YsGroupIndex(idx_t index) { return ProjectionIndex(index); }
inline unique_ptr<ParsedExpression> YsConstant(Value value) { return ConstantExpression::FromValue(std::move(value)); }
inline decltype(auto) YsCaseElse(CaseExpression &c) { return c.ElseMutable(); }
inline QueryNode *YsCteNode(CommonTableExpressionInfo &cte) { return cte.query_node.get(); }
template <class T> decltype(auto) YsConstChildren(const T &e) { return e.GetChildren(); }
inline std::string YsStringLiteral(const ConstantExpression &c) { return c.GetLiteral().text; }
inline Value YsConstantValue(const ConstantExpression &c) { return c.GetLiteral().ToValue(); }
inline void YsClearAlias(ParsedExpression &e) { e.ClearAlias(); }
inline bool YsIsKeywordLambda(const LambdaExpression &l) {
    return l.GetLambdaSyntaxType() == LambdaSyntaxType::LAMBDA_KEYWORD;
}
inline decltype(auto) YsLambdaBody(LambdaExpression &l) { return l.RightMutable(); }
#else
using YsIdent = std::string;
inline bool YsSameName(const std::string &name, const std::string &other) { return StringUtil::CIEquals(name, other); }
inline vector<string> &YsColumnNames(ColumnRefExpression &c) { return c.column_names; }
inline const vector<string> &YsColumnNames(const ColumnRefExpression &c) { return c.column_names; }
inline unique_ptr<SelectStatement> &YsSubquery(SubqueryExpression &s) { return s.subquery; }
inline idx_t YsGroupIndex(idx_t index) { return index; }
inline unique_ptr<ParsedExpression> YsConstant(Value value) { return make_uniq<ConstantExpression>(std::move(value)); }
inline unique_ptr<ParsedExpression> &YsCaseElse(CaseExpression &c) { return c.else_expr; }
inline QueryNode *YsCteNode(CommonTableExpressionInfo &cte) { return cte.query ? cte.query->node.get() : nullptr; }
template <class T> const vector<unique_ptr<ParsedExpression>> &YsConstChildren(const T &e) { return e.children; }
inline std::string YsStringLiteral(const ConstantExpression &c) { return c.value.ToString(); }
inline Value YsConstantValue(const ConstantExpression &c) { return c.value; }
inline void YsClearAlias(ParsedExpression &e) { e.alias.clear(); }
inline bool YsIsKeywordLambda(const LambdaExpression &l) { return l.syntax_type == LambdaSyntaxType::LAMBDA_KEYWORD; }
inline unique_ptr<ParsedExpression> &YsLambdaBody(LambdaExpression &l) { return l.expr; }
#endif

inline const std::string &YsFuncName(const FunctionExpression &f) {
#if YARDSTICK_NEW_EXPR_API
    return f.FunctionName().GetIdentifierName();
#else
    return f.function_name;
#endif
}

// Direct child expressions (arguments) of a function/window call.
inline std::vector<ParsedExpression *> YsArgs(FunctionExpression &f) {
    std::vector<ParsedExpression *> out;
#if YARDSTICK_NEW_EXPR_API
    for (auto &arg : f.GetArgumentsMutable()) out.push_back(arg.GetExpressionMutable().get());
#else
    for (auto &child : f.children) out.push_back(child.get());
#endif
    return out;
}
inline std::vector<ParsedExpression *> YsArgs(WindowExpression &w) {
    std::vector<ParsedExpression *> out;
#if YARDSTICK_NEW_EXPR_API
    for (auto &arg : w.GetArgumentsMutable()) out.push_back(arg.GetExpressionMutable().get());
#else
    for (auto &child : w.children) out.push_back(child.get());
#endif
    return out;
}

inline ParsedExpression *YsFilter(FunctionExpression &f) {
#if YARDSTICK_NEW_EXPR_API
    return f.FilterMutable().get();
#else
    return f.filter.get();
#endif
}
inline ParsedExpression *YsFilter(WindowExpression &w) {
#if YARDSTICK_NEW_EXPR_API
    return w.FilterMutable().get();
#else
    return w.filter_expr.get();
#endif
}

inline ParsedExpression *YsLeft(ComparisonExpression &c) {
#if YARDSTICK_NEW_EXPR_API
    return c.LeftMutable().get();
#else
    return c.left.get();
#endif
}
inline ParsedExpression *YsRight(ComparisonExpression &c) {
#if YARDSTICK_NEW_EXPR_API
    return c.RightMutable().get();
#else
    return c.right.get();
#endif
}

inline std::vector<ParsedExpression *> YsChildren(ConjunctionExpression &c) {
    std::vector<ParsedExpression *> out;
#if YARDSTICK_NEW_EXPR_API
    for (auto &child : c.GetChildrenMutable()) out.push_back(child.get());
#else
    for (auto &child : c.children) out.push_back(child.get());
#endif
    return out;
}
inline std::vector<ParsedExpression *> YsChildren(OperatorExpression &o) {
    std::vector<ParsedExpression *> out;
#if YARDSTICK_NEW_EXPR_API
    for (auto &child : o.GetChildrenMutable()) out.push_back(child.get());
#else
    for (auto &child : o.children) out.push_back(child.get());
#endif
    return out;
}
inline std::vector<ParsedExpression *> YsPartitions(WindowExpression &w) {
    std::vector<ParsedExpression *> out;
#if YARDSTICK_NEW_EXPR_API
    for (auto &part : w.PartitionsMutable()) out.push_back(part.get());
#else
    for (auto &part : w.partitions) out.push_back(part.get());
#endif
    return out;
}

inline std::vector<CaseCheck> &YsCaseChecks(CaseExpression &c) {
#if YARDSTICK_NEW_EXPR_API
    return c.CaseChecksMutable();
#else
    return c.case_checks;
#endif
}
inline ParsedExpression *YsElse(CaseExpression &c) {
#if YARDSTICK_NEW_EXPR_API
    return c.ElseMutable().get();
#else
    return c.else_expr.get();
#endif
}

inline ParsedExpression *YsChild(CastExpression &c) {
#if YARDSTICK_NEW_EXPR_API
    return c.ChildMutable().get();
#else
    return c.child.get();
#endif
}
inline ParsedExpression *YsChild(SubqueryExpression &s) {
#if YARDSTICK_NEW_EXPR_API
    return s.GetChildMutable().get();
#else
    return s.child.get();
#endif
}
inline const ParsedExpression *YsChild(const SubqueryExpression &s) {
#if YARDSTICK_NEW_EXPR_API
    return s.GetChild().get();
#else
    return s.child.get();
#endif
}
// Mutable child slot of a subquery, for in-place rewrites.
inline unique_ptr<ParsedExpression> &YsChildRef(SubqueryExpression &s) {
#if YARDSTICK_NEW_EXPR_API
    return s.GetChildMutable();
#else
    return s.child;
#endif
}

inline ParsedExpression *YsInput(BetweenExpression &b) {
#if YARDSTICK_NEW_EXPR_API
    return b.InputMutable().get();
#else
    return b.input.get();
#endif
}
inline ParsedExpression *YsLower(BetweenExpression &b) {
#if YARDSTICK_NEW_EXPR_API
    return b.LowerBoundMutable().get();
#else
    return b.lower.get();
#endif
}
inline ParsedExpression *YsUpper(BetweenExpression &b) {
#if YARDSTICK_NEW_EXPR_API
    return b.UpperBoundMutable().get();
#else
    return b.upper.get();
#endif
}

inline size_t YsColumnNameCount(const ColumnRefExpression &c) {
#if YARDSTICK_NEW_EXPR_API
    return c.ColumnNames().size();
#else
    return c.column_names.size();
#endif
}
inline const std::string &YsTableQualifier(const ColumnRefExpression &c) {
#if YARDSTICK_NEW_EXPR_API
    return YsName(c.ColumnNames()[c.ColumnNames().size() - 2]);
#else
    return c.GetTableName();
#endif
}
inline void YsPrependQualifier(ColumnRefExpression &c, const std::string &qualifier) {
#if YARDSTICK_NEW_EXPR_API
    c.ColumnNamesMutable().insert(c.ColumnNamesMutable().begin(), Identifier(qualifier));
#else
    c.column_names.insert(c.column_names.begin(), qualifier);
#endif
}

inline const std::string &YsBaseTableName(const BaseTableRef &b) {
#if YARDSTICK_NEW_EXPR_API
    return b.Table().GetIdentifierName();
#else
    return b.table_name;
#endif
}

} // namespace

//=============================================================================
// Helper: Safe strdup that handles nullptr
//=============================================================================

static char* safe_strdup(const char* s) {
    if (!s) return nullptr;
    return strdup(s);
}

static char* safe_strdup(const std::string& s) {
    return strdup(s.c_str());
}

static bool IsBoundaryChar(char c) {
    return !std::isalnum(static_cast<unsigned char>(c)) && c != '_';
}

static std::string NormalizeAliasName(const std::string &alias) {
    return StringUtil::Lower(alias);
}

using TableQualifierSet = std::unordered_set<std::string>;

static bool IsPotentialOrderAliasRef(
    const ColumnRefExpression &colref,
    const TableQualifierSet &from_qualifiers,
    std::string &alias_name
) {
    if (!colref.IsQualified()) {
        alias_name = YsName(colref.GetColumnName());
        return true;
    }
    if (YsColumnNameCount(colref) == 2 &&
        StringUtil::CIEquals(YsTableQualifier(colref), "alias")) {
        if (from_qualifiers.find(NormalizeAliasName(YsTableQualifier(colref))) !=
            from_qualifiers.end()) {
            return false;
        }
        alias_name = YsName(colref.GetColumnName());
        return true;
    }
    return false;
}

static size_t SkipWhitespaceAndComments(const std::string& sql, size_t idx) {
    while (idx < sql.size()) {
        if (std::isspace(static_cast<unsigned char>(sql[idx]))) {
            idx++;
            continue;
        }
        if (sql[idx] == '-' && idx + 1 < sql.size() && sql[idx + 1] == '-') {
            idx += 2;
            while (idx < sql.size() && sql[idx] != '\n' && sql[idx] != '\r') {
                idx++;
            }
            continue;
        }
        if (sql[idx] == '/' && idx + 1 < sql.size() && sql[idx + 1] == '*') {
            idx += 2;
            while (idx + 1 < sql.size() && !(sql[idx] == '*' && sql[idx + 1] == '/')) {
                idx++;
            }
            if (idx + 1 < sql.size()) {
                idx += 2;
            } else {
                idx = sql.size();
            }
            continue;
        }
        break;
    }
    return idx;
}

static size_t FindMatchingParen(const std::string& sql, size_t open_pos) {
    size_t depth = 0;
    bool in_single = false;
    bool in_double = false;
    bool in_backtick = false;
    bool in_bracket = false;
    bool in_line_comment = false;
    bool in_block_comment = false;

    for (size_t i = open_pos; i < sql.size(); i++) {
        char c = sql[i];

        if (in_line_comment) {
            if (c == '\n' || c == '\r') {
                in_line_comment = false;
            }
            continue;
        }
        if (in_block_comment) {
            if (c == '*' && i + 1 < sql.size() && sql[i + 1] == '/') {
                in_block_comment = false;
                i++;
            }
            continue;
        }

        if (in_single) {
            if (c == '\'') {
                if (i + 1 < sql.size() && sql[i + 1] == '\'') {
                    i++;
                } else {
                    in_single = false;
                }
            }
            continue;
        }
        if (in_double) {
            if (c == '"') {
                if (i + 1 < sql.size() && sql[i + 1] == '"') {
                    i++;
                } else {
                    in_double = false;
                }
            }
            continue;
        }
        if (in_backtick) {
            if (c == '`') {
                in_backtick = false;
            }
            continue;
        }
        if (in_bracket) {
            if (c == ']') {
                in_bracket = false;
            }
            continue;
        }

        if (c == '\'') {
            in_single = true;
            continue;
        }
        if (c == '"') {
            in_double = true;
            continue;
        }
        if (c == '`') {
            in_backtick = true;
            continue;
        }
        if (c == '[') {
            in_bracket = true;
            continue;
        }
        if (c == '-' && i + 1 < sql.size() && sql[i + 1] == '-') {
            in_line_comment = true;
            i++;
            continue;
        }
        if (c == '/' && i + 1 < sql.size() && sql[i + 1] == '*') {
            in_block_comment = true;
            i++;
            continue;
        }

        if (c == '(') {
            depth++;
            continue;
        }
        if (c == ')') {
            if (depth == 0) {
                return i;
            }
            depth--;
            if (depth == 0) {
                return i;
            }
        }
    }

    return std::string::npos;
}

static size_t FindTopLevelFrom(const std::string& sql) {
    std::string upper = StringUtil::Upper(sql);
    const std::string keyword = "FROM";

    size_t depth = 0;
    bool in_single = false;
    bool in_double = false;
    bool in_backtick = false;
    bool in_bracket = false;
    bool in_line_comment = false;
    bool in_block_comment = false;

    for (size_t i = 0; i + keyword.size() <= upper.size(); i++) {
        char c = sql[i];

        if (in_line_comment) {
            if (c == '\n' || c == '\r') {
                in_line_comment = false;
            }
            continue;
        }
        if (in_block_comment) {
            if (c == '*' && i + 1 < sql.size() && sql[i + 1] == '/') {
                in_block_comment = false;
                i++;
            }
            continue;
        }

        if (in_single) {
            if (c == '\'') {
                if (i + 1 < sql.size() && sql[i + 1] == '\'') {
                    i++;
                } else {
                    in_single = false;
                }
            }
            continue;
        }
        if (in_double) {
            if (c == '"') {
                if (i + 1 < upper.size() && upper[i + 1] == '"') {
                    i++;
                } else {
                    in_double = false;
                }
            }
            continue;
        }
        if (in_backtick) {
            if (c == '`') {
                in_backtick = false;
            }
            continue;
        }
        if (in_bracket) {
            if (c == ']') {
                in_bracket = false;
            }
            continue;
        }

        if (c == '\'') {
            in_single = true;
            continue;
        }
        if (c == '"') {
            in_double = true;
            continue;
        }
        if (c == '-' && i + 1 < sql.size() && sql[i + 1] == '-') {
            in_line_comment = true;
            i++;
            continue;
        }
        if (c == '/' && i + 1 < sql.size() && sql[i + 1] == '*') {
            in_block_comment = true;
            i++;
            continue;
        }
        if (c == '`') {
            in_backtick = true;
            continue;
        }
        if (c == '[') {
            in_bracket = true;
            continue;
        }

        if (c == '(') {
            depth++;
            continue;
        }
        if (c == ')') {
            if (depth > 0) {
                depth--;
            }
            continue;
        }

        if (depth == 0 && upper.compare(i, keyword.size(), keyword) == 0) {
            char prev = i == 0 ? '\0' : upper[i - 1];
            char next = i + keyword.size() < upper.size() ? upper[i + keyword.size()] : '\0';
            if (IsBoundaryChar(prev) && IsBoundaryChar(next)) {
                return i;
            }
        }
    }

    return std::string::npos;
}

static size_t FindSelectItemEnd(const std::string& sql, size_t start, size_t from_pos) {
    if (start >= sql.size()) {
        return start;
    }
    size_t limit = from_pos == std::string::npos ? sql.size() : from_pos;
    size_t depth = 0;
    bool in_single = false;
    bool in_double = false;
    bool in_backtick = false;
    bool in_bracket = false;
    bool in_line_comment = false;
    bool in_block_comment = false;

    for (size_t i = start; i < limit; i++) {
        char c = sql[i];

        if (in_line_comment) {
            if (c == '\n' || c == '\r') {
                in_line_comment = false;
            }
            continue;
        }
        if (in_block_comment) {
            if (c == '*' && i + 1 < limit && sql[i + 1] == '/') {
                in_block_comment = false;
                i++;
            }
            continue;
        }

        if (in_single) {
            if (c == '\'') {
                if (i + 1 < limit && sql[i + 1] == '\'') {
                    i++;
                } else {
                    in_single = false;
                }
            }
            continue;
        }
        if (in_double) {
            if (c == '"') {
                if (i + 1 < limit && sql[i + 1] == '"') {
                    i++;
                } else {
                    in_double = false;
                }
            }
            continue;
        }
        if (in_backtick) {
            if (c == '`') {
                in_backtick = false;
            }
            continue;
        }
        if (in_bracket) {
            if (c == ']') {
                in_bracket = false;
            }
            continue;
        }

        if (c == '\'') {
            in_single = true;
            continue;
        }
        if (c == '"') {
            in_double = true;
            continue;
        }
        if (c == '-' && i + 1 < limit && sql[i + 1] == '-') {
            in_line_comment = true;
            i++;
            continue;
        }
        if (c == '/' && i + 1 < limit && sql[i + 1] == '*') {
            in_block_comment = true;
            i++;
            continue;
        }
        if (c == '`') {
            in_backtick = true;
            continue;
        }
        if (c == '[') {
            in_bracket = true;
            continue;
        }

        if (c == '(') {
            depth++;
            continue;
        }
        if (c == ')') {
            if (depth > 0) {
                depth--;
            }
            continue;
        }

        if (depth == 0 && c == ',') {
            return i;
        }
    }

    return limit;
}

static size_t FindAggregateCallEnd(const std::string& sql, size_t start) {
    std::string upper = StringUtil::Upper(sql);
    const std::string keyword = "AGGREGATE";
    if (start >= sql.size() || upper.compare(start, keyword.size(), keyword) != 0) {
        return start;
    }

    size_t i = SkipWhitespaceAndComments(sql, start + keyword.size());
    if (i >= sql.size() || sql[i] != '(') {
        return start;
    }

    size_t close = FindMatchingParen(sql, i);
    if (close == std::string::npos) {
        return start;
    }
    size_t end = close + 1;

    while (end < sql.size()) {
        size_t j = SkipWhitespaceAndComments(sql, end);
        if (j + 2 > sql.size()) {
            break;
        }
        if (upper.compare(j, 2, "AT") != 0) {
            break;
        }
        size_t k = SkipWhitespaceAndComments(sql, j + 2);
        if (k >= sql.size() || sql[k] != '(') {
            break;
        }
        size_t at_close = FindMatchingParen(sql, k);
        if (at_close == std::string::npos) {
            break;
        }
        end = at_close + 1;
    }

    return end;
}

//=============================================================================
// Helper: Check if expression is a standard aggregate function
//=============================================================================

static bool IsStandardAggregate(const std::string& name) {
    static const std::vector<std::string> aggregates = {
        "sum", "count", "avg", "min", "max",
        "first", "last", "any_value",
        "stddev", "stddev_pop", "stddev_samp",
        "variance", "var_pop", "var_samp",
        "string_agg", "listagg", "group_concat",
        "array_agg", "list", "count_star", "median", "mode",
        "quantile", "quantile_cont", "quantile_disc", "percentile_cont", "percentile_disc",
        "bool_and", "bool_or", "bit_and", "bit_or", "bit_xor"
    };
    std::string lower = StringUtil::Lower(name);
    for (const auto& agg : aggregates) {
        if (lower == agg) return true;
    }
    return false;
}

//=============================================================================
// Forward declarations for recursive AST walking
//=============================================================================

struct AggregateCallInfo {
    std::string measure_name;
    uint32_t start_pos;
    uint32_t end_pos;
    std::vector<YardstickAtModifier> modifiers;
};

static void FindAggregateCalls(ParsedExpression* expr, std::vector<AggregateCallInfo>& results,
                               const std::string& sql);
static void CollectTablesFromTableRef(TableRef* ref, std::vector<YardstickTableRef>& tables,
                                     const std::unordered_set<std::string>* cte_names = nullptr);
static bool ExpressionContainsMeasureRef(ParsedExpression* expr);
static void QualifyColumnRefs(ParsedExpression* expr, const std::string& qualifier);

//=============================================================================
// AST Walking: Find AGGREGATE() function calls
//=============================================================================

static void FindAggregateCalls(ParsedExpression* expr, std::vector<AggregateCallInfo>& results,
                               const std::string& sql) {
    if (!expr) return;

    switch (expr->GetExpressionClass()) {
        case ExpressionClass::FUNCTION: {
            auto* func = static_cast<FunctionExpression*>(expr);
            std::string lower_name = StringUtil::Lower(YsFuncName(*func));
            auto args = YsArgs(*func);

            if (lower_name == "aggregate") {
                AggregateCallInfo info;

                // Get measure name from first argument
                if (!args.empty()) {
                    // First argument should be measure name (column ref or string)
                    auto* first_arg = args[0];
                    if (first_arg->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                        auto* col = static_cast<ColumnRefExpression*>(first_arg);
                        info.measure_name = YsName(col->GetColumnName());
                    } else {
                        info.measure_name = first_arg->ToString();
                    }
                }

                // Get position from query_location
                optional_idx query_location = expr->GetQueryLocation();
                if (query_location.IsValid()) {
                    info.start_pos = static_cast<uint32_t>(query_location.GetIndex());
                } else {
                    info.start_pos = 0;
                }
                size_t end_pos = FindAggregateCallEnd(sql, info.start_pos);
                info.end_pos = static_cast<uint32_t>(end_pos);

                // Parse AT modifiers from remaining arguments
                // AT syntax in DuckDB typically appears as special function arguments
                // For now, we look for patterns like AT(ALL), AT(dimension), etc.
                for (size_t i = 1; i < args.size(); i++) {
                    auto* arg = args[i];

                    // Check if this is an AT modifier call
                    if (arg->GetExpressionClass() == ExpressionClass::FUNCTION) {
                        auto* at_func = static_cast<FunctionExpression*>(arg);
                        std::string at_name = StringUtil::Lower(YsFuncName(*at_func));

                        if (at_name == "at") {
                            YardstickAtModifier mod;
                            mod.dimension = nullptr;
                            mod.value = nullptr;

                            auto at_args = YsArgs(*at_func);
                            if (!at_args.empty()) {
                                auto* at_arg = at_args[0];
                                std::string at_arg_str = at_arg->ToString();
                                std::string at_arg_lower = StringUtil::Lower(at_arg_str);

                                if (at_arg_lower == "all" || at_arg_lower == "(all)") {
                                    mod.type = YARDSTICK_AT_ALL_GLOBAL;
                                } else if (at_arg_lower == "visible" || at_arg_lower == "(visible)") {
                                    mod.type = YARDSTICK_AT_VISIBLE;
                                } else if (at_arg_str.find("=") != std::string::npos) {
                                    // SET modifier: dimension = value
                                    mod.type = YARDSTICK_AT_SET;
                                    size_t eq_pos = at_arg_str.find("=");
                                    std::string dim = at_arg_str.substr(0, eq_pos);
                                    std::string val = at_arg_str.substr(eq_pos + 1);
                                    // Trim whitespace
                                    dim.erase(0, dim.find_first_not_of(" \t"));
                                    dim.erase(dim.find_last_not_of(" \t") + 1);
                                    val.erase(0, val.find_first_not_of(" \t"));
                                    val.erase(val.find_last_not_of(" \t") + 1);
                                    mod.dimension = safe_strdup(dim);
                                    mod.value = safe_strdup(val);
                                } else if (at_args.size() >= 2) {
                                    // WHERE modifier or ALL dimension
                                    auto* second = at_args[1];
                                    if (at_arg_lower == "all") {
                                        mod.type = YARDSTICK_AT_ALL_DIM;
                                        mod.dimension = safe_strdup(second->ToString());
                                    } else if (at_arg_lower == "where") {
                                        mod.type = YARDSTICK_AT_WHERE;
                                        mod.value = safe_strdup(second->ToString());
                                    }
                                } else {
                                    // Assume it's ALL dimension with single arg
                                    mod.type = YARDSTICK_AT_ALL_DIM;
                                    mod.dimension = safe_strdup(at_arg_str);
                                }
                            } else {
                                mod.type = YARDSTICK_AT_NONE;
                            }

                            info.modifiers.push_back(mod);
                        }
                    }
                }

                results.push_back(std::move(info));
            }

            // Recurse into function children
            for (auto* child : args) {
                FindAggregateCalls(child, results, sql);
            }
            if (auto* filter = YsFilter(*func)) {
                FindAggregateCalls(filter, results, sql);
            }
            break;
        }

        case ExpressionClass::COMPARISON: {
            auto* comp = static_cast<ComparisonExpression*>(expr);
            FindAggregateCalls(YsLeft(*comp), results, sql);
            FindAggregateCalls(YsRight(*comp), results, sql);
            break;
        }

        case ExpressionClass::CONJUNCTION: {
            auto* conj = static_cast<ConjunctionExpression*>(expr);
            for (auto* child : YsChildren(*conj)) {
                FindAggregateCalls(child, results, sql);
            }
            break;
        }

        case ExpressionClass::OPERATOR: {
            auto* op = static_cast<OperatorExpression*>(expr);
            for (auto* child : YsChildren(*op)) {
                FindAggregateCalls(child, results, sql);
            }
            break;
        }

        case ExpressionClass::CASE: {
            auto* case_expr = static_cast<CaseExpression*>(expr);
            for (auto& check : YsCaseChecks(*case_expr)) {
                FindAggregateCalls(check.when_expr.get(), results, sql);
                FindAggregateCalls(check.then_expr.get(), results, sql);
            }
            if (auto* else_expr = YsElse(*case_expr)) {
                FindAggregateCalls(else_expr, results, sql);
            }
            break;
        }

        case ExpressionClass::CAST: {
            auto* cast = static_cast<CastExpression*>(expr);
            FindAggregateCalls(YsChild(*cast), results, sql);
            break;
        }

        case ExpressionClass::SUBQUERY: {
            auto* subq = static_cast<SubqueryExpression*>(expr);
            if (auto* child = YsChild(*subq)) {
                FindAggregateCalls(child, results, sql);
            }
            // Note: We don't recurse into the subquery itself
            break;
        }

        case ExpressionClass::WINDOW: {
            auto* window = static_cast<WindowExpression*>(expr);
            for (auto* child : YsArgs(*window)) {
                FindAggregateCalls(child, results, sql);
            }
            for (auto* part : YsPartitions(*window)) {
                FindAggregateCalls(part, results, sql);
            }
            if (auto* filter = YsFilter(*window)) {
                FindAggregateCalls(filter, results, sql);
            }
            break;
        }

        case ExpressionClass::BETWEEN: {
            auto* between = static_cast<BetweenExpression*>(expr);
            FindAggregateCalls(YsInput(*between), results, sql);
            FindAggregateCalls(YsLower(*between), results, sql);
            FindAggregateCalls(YsUpper(*between), results, sql);
            break;
        }

        default:
            // COLUMN_REF, CONSTANT, STAR, etc. have no children
            break;
    }
}

//=============================================================================
// AST Walking: Collect tables from FROM clause
//=============================================================================

static void CollectTablesFromTableRef(TableRef* ref, std::vector<YardstickTableRef>& tables,
                                     const std::unordered_set<std::string>* cte_names) {
    if (!ref) return;

#if YARDSTICK_GRAMMAR_EXTENSION
    if ((cte_names || !ref->column_name_alias.empty()) &&
        (ref->type == TableReferenceType::BASE_TABLE || ref->type == TableReferenceType::SUBQUERY)) {
        auto key = ProjectedMeasureSource(*ref);
        if (!key.empty()) {
            YardstickTableRef projected {};
            projected.table_name = safe_strdup(key);
            auto alias = YsName(ref->alias);
            if (alias.empty()) alias = ref->type == TableReferenceType::BASE_TABLE
                ? YsBaseTableName(ref->Cast<BaseTableRef>()) : "unnamed_subquery";
            projected.alias = safe_strdup(alias);
            tables.push_back(projected);
            return;
        }
    }
#endif
    switch (ref->type) {
        case TableReferenceType::BASE_TABLE: {
            auto* base = static_cast<BaseTableRef*>(ref);
            YardstickTableRef t {};
            auto stored_name = duckdb::YardstickStoredRelationName(*base);
            t.table_name = safe_strdup(stored_name.empty() ? YsBaseTableName(*base) : stored_name);
            t.alias = base->alias.empty() ? nullptr : safe_strdup(YsName(base->alias));
            if (!stored_name.empty() && !t.alias) t.alias = safe_strdup(YsBaseTableName(*base));
            t.is_subquery = false;
#if YARDSTICK_GRAMMAR_EXTENSION
            t.schema_qualified = !base->GetQualifiedName().Schema().empty();
            if (cte_names && base->GetQualifiedName().Schema().empty() &&
                cte_names->count(StringUtil::Lower(YsBaseTableName(*base)))) {
                // A local CTE shadows the catalog view with the same name.
                t.is_subquery = true;
            }
#endif
            tables.push_back(t);
            break;
        }

        case TableReferenceType::JOIN: {
            auto* join = static_cast<JoinRef*>(ref);
            CollectTablesFromTableRef(join->left.get(), tables, cte_names);
            // SEMI and ANTI retain the right input for membership only.
            // It is not an owner of columns in the SELECT scope.
            if (join->type != JoinType::SEMI && join->type != JoinType::ANTI) {
                CollectTablesFromTableRef(join->right.get(), tables, cte_names);
            }
            break;
        }

        case TableReferenceType::SUBQUERY: {
            auto* subq = static_cast<SubqueryRef*>(ref);
            YardstickTableRef t {};
            t.table_name = subq->alias.empty() ? safe_strdup("(subquery)") : safe_strdup(YsName(subq->alias));
            t.alias = subq->alias.empty() ? nullptr : safe_strdup(YsName(subq->alias));
            t.is_subquery = true;
            tables.push_back(t);
            break;
        }

        case TableReferenceType::TABLE_FUNCTION: {
            // A table function participates in join membership even when
            // there is no top-level JOIN token (parentheses or comma joins).
            auto &function = ref->Cast<TableFunctionRef>().function;
            YardstickTableRef t {};
            t.table_name = safe_strdup(function && function->GetExpressionClass() == ExpressionClass::FUNCTION
                ? YsFuncName(function->Cast<FunctionExpression>()) : "(table function)");
            t.alias = ref->alias.empty() ? nullptr : safe_strdup(YsName(ref->alias));
            t.is_subquery = true;
            tables.push_back(t);
            break;
        }

#if YARDSTICK_GRAMMAR_EXTENSION
        case TableReferenceType::PIVOT:
            CollectTablesFromTableRef(ref->Cast<PivotRef>().source.get(), tables, cte_names);
            break;
#endif

        default:
            // EXPRESSION_LIST, etc.
            break;
    }
}

//=============================================================================
// AST Walking: Check if expression contains aggregate functions
//=============================================================================

#if !YARDSTICK_GRAMMAR_EXTENSION
static bool IsYardstickAggregate(const FunctionExpression &function) {
    return IsStandardAggregate(YsFuncName(function));
}
#endif

// A window preserves rows, but it can consume ordinary aggregates from
// this SELECT (for example SUM(SUM(x)) OVER ()). Enumerate its arguments
// and ordering expressions without entering child SELECTs.
static bool ExpressionContainsAggregate(const ParsedExpression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::FUNCTION &&
        IsYardstickAggregate(expr.Cast<FunctionExpression>())) return true;
    if (expr.GetExpressionType() == ExpressionType::GROUPING_FUNCTION) return true;
    bool found = false;
    ParsedExpressionIterator::EnumerateChildren(expr, [&](const ParsedExpression &child) {
        if (!found) found = ExpressionContainsAggregate(child);
    });
    return found;
}

//=============================================================================
// AST Walking: Check if expression references AGGREGATE() function
//=============================================================================

static bool ExpressionContainsMeasureRef(ParsedExpression* expr) {
    if (!expr) return false;

    switch (expr->GetExpressionClass()) {
        case ExpressionClass::LAMBDA:
            return ExpressionContainsMeasureRef(YsLambdaBody(expr->Cast<LambdaExpression>()).get());
        case ExpressionClass::FUNCTION: {
            auto* func = static_cast<FunctionExpression*>(expr);
            auto name = StringUtil::Lower(YsFuncName(*func));
            if ((name == "aggregate" && YsArgs(*func).size() == 1) ||
                name == "__yardstick_at" || name == "__yardstick_measure") {
                return true;
            }
            for (auto* child : YsArgs(*func)) {
                if (ExpressionContainsMeasureRef(child)) return true;
            }
            if (auto* filter = YsFilter(*func)) {
                if (ExpressionContainsMeasureRef(filter)) return true;
            }
            return false;
        }

        case ExpressionClass::COMPARISON: {
            auto* comp = static_cast<ComparisonExpression*>(expr);
            return ExpressionContainsMeasureRef(YsLeft(*comp)) ||
                   ExpressionContainsMeasureRef(YsRight(*comp));
        }

        case ExpressionClass::CONJUNCTION: {
            auto* conj = static_cast<ConjunctionExpression*>(expr);
            for (auto* child : YsChildren(*conj)) {
                if (ExpressionContainsMeasureRef(child)) return true;
            }
            return false;
        }

        case ExpressionClass::OPERATOR: {
            auto* op = static_cast<OperatorExpression*>(expr);
            for (auto* child : YsChildren(*op)) {
                if (ExpressionContainsMeasureRef(child)) return true;
            }
            return false;
        }

        case ExpressionClass::CASE: {
            auto* case_expr = static_cast<CaseExpression*>(expr);
            for (auto& check : YsCaseChecks(*case_expr)) {
                if (ExpressionContainsMeasureRef(check.when_expr.get())) return true;
                if (ExpressionContainsMeasureRef(check.then_expr.get())) return true;
            }
            auto* else_expr = YsElse(*case_expr);
            return else_expr && ExpressionContainsMeasureRef(else_expr);
        }

        case ExpressionClass::CAST: {
            auto* cast = static_cast<CastExpression*>(expr);
            return ExpressionContainsMeasureRef(YsChild(*cast));
        }

        case ExpressionClass::BETWEEN: {
            auto* between = static_cast<BetweenExpression*>(expr);
            return ExpressionContainsMeasureRef(YsInput(*between)) ||
                   ExpressionContainsMeasureRef(YsLower(*between)) ||
                   ExpressionContainsMeasureRef(YsUpper(*between));
        }

        default:
            return false;
    }
}

static void QualifyColumnRefs(ParsedExpression* expr, const std::string& qualifier) {
    if (!expr) return;

    switch (expr->GetExpressionClass()) {
        case ExpressionClass::COLUMN_REF: {
            auto* col = static_cast<ColumnRefExpression*>(expr);
            if (YsColumnNameCount(*col) == 1) {
                YsPrependQualifier(*col, qualifier);
            }
            break;
        }
        case ExpressionClass::FUNCTION: {
            auto* func = static_cast<FunctionExpression*>(expr);
            for (auto* child : YsArgs(*func)) {
                QualifyColumnRefs(child, qualifier);
            }
            if (auto* filter = YsFilter(*func)) {
                QualifyColumnRefs(filter, qualifier);
            }
            break;
        }
        case ExpressionClass::COMPARISON: {
            auto* comp = static_cast<ComparisonExpression*>(expr);
            QualifyColumnRefs(YsLeft(*comp), qualifier);
            QualifyColumnRefs(YsRight(*comp), qualifier);
            break;
        }
        case ExpressionClass::CONJUNCTION: {
            auto* conj = static_cast<ConjunctionExpression*>(expr);
            for (auto* child : YsChildren(*conj)) {
                QualifyColumnRefs(child, qualifier);
            }
            break;
        }
        case ExpressionClass::OPERATOR: {
            auto* op = static_cast<OperatorExpression*>(expr);
            for (auto* child : YsChildren(*op)) {
                QualifyColumnRefs(child, qualifier);
            }
            break;
        }
        case ExpressionClass::CASE: {
            auto* case_expr = static_cast<CaseExpression*>(expr);
            for (auto& check : YsCaseChecks(*case_expr)) {
                QualifyColumnRefs(check.when_expr.get(), qualifier);
                QualifyColumnRefs(check.then_expr.get(), qualifier);
            }
            if (auto* else_expr = YsElse(*case_expr)) {
                QualifyColumnRefs(else_expr, qualifier);
            }
            break;
        }
        case ExpressionClass::CAST: {
            auto* cast = static_cast<CastExpression*>(expr);
            QualifyColumnRefs(YsChild(*cast), qualifier);
            break;
        }
        case ExpressionClass::SUBQUERY: {
            auto* subq = static_cast<SubqueryExpression*>(expr);
            if (auto* child = YsChild(*subq)) {
                QualifyColumnRefs(child, qualifier);
            }
            break;
        }
        case ExpressionClass::WINDOW: {
            auto* window = static_cast<WindowExpression*>(expr);
            for (auto* child : YsArgs(*window)) {
                QualifyColumnRefs(child, qualifier);
            }
            for (auto* part : YsPartitions(*window)) {
                QualifyColumnRefs(part, qualifier);
            }
            if (auto* filter = YsFilter(*window)) {
                QualifyColumnRefs(filter, qualifier);
            }
            break;
        }
        case ExpressionClass::BETWEEN: {
            auto* between = static_cast<BetweenExpression*>(expr);
            QualifyColumnRefs(YsInput(*between), qualifier);
            QualifyColumnRefs(YsLower(*between), qualifier);
            QualifyColumnRefs(YsUpper(*between), qualifier);
            break;
        }
        default:
            break;
    }
}

//=============================================================================
// FFI implementation for CURRENT references and query scopes
//=============================================================================

extern "C" YardstickCurrentReferenceList* yardstick_find_current_references(const char* expression) {
#if YARDSTICK_GRAMMAR_EXTENSION
    return FindNativeYardstickCurrentReferences(expression);
#else
    return nullptr;
#endif
}

extern "C" YardstickQueryScopeList* yardstick_find_query_scopes(const char* sql) {
#if YARDSTICK_GRAMMAR_EXTENSION
    return FindNativeYardstickQueryScopes(sql);
#else
    return nullptr;
#endif
}

extern "C" void yardstick_free_query_scopes(YardstickQueryScopeList* list) {
    if (!list) {
        return;
    }
    for (size_t i = 0; i < list->count; i++) {
        for (size_t j = 0; j < list->scopes[i].visible_cte_count; j++) {
            free(const_cast<char*>(list->scopes[i].visible_ctes[j]));
        }
        delete[] list->scopes[i].visible_ctes;
        delete[] list->scopes[i].cte_definitions;
    }
    delete[] list->scopes;
    delete list;
}

extern "C" void yardstick_free_current_reference_list(YardstickCurrentReferenceList* list) {
    if (!list) {
        return;
    }
    for (size_t i = 0; i < list->count; i++) {
        free(const_cast<char*>(list->references[i].dimension));
    }
    delete[] list->references;
    free(const_cast<char*>(list->error));
    delete list;
}

extern "C" YardstickAggregateCallList* yardstick_find_aggregates(const char* sql) {
#if YARDSTICK_GRAMMAR_EXTENSION
    if (auto *native = FindNativeYardstickAggregates(sql)) {
        return native;
    }
#endif
    auto* result = new YardstickAggregateCallList();
    result->native_parsed = false;
    result->calls = nullptr;
    result->count = 0;
    result->error = nullptr;

    if (!sql) {
        result->error = safe_strdup("NULL SQL input");
        return result;
    }

    try {
        Parser parser(YardstickParserOptions());
        parser.ParseQuery(sql);

        if (parser.statements.empty()) {
            return result;
        }

        std::vector<AggregateCallInfo> aggregates;

        for (auto& stmt : parser.statements) {
            if (stmt->type != StatementType::SELECT_STATEMENT) {
                continue;
            }

            auto* select_stmt = static_cast<SelectStatement*>(stmt.get());
            if (!select_stmt->node || select_stmt->node->type != QueryNodeType::SELECT_NODE) {
                continue;
            }

            auto* select_node = static_cast<SelectNode*>(select_stmt->node.get());

            // Search in SELECT list
            for (auto& expr : select_node->select_list) {
                FindAggregateCalls(expr.get(), aggregates, sql);
            }

            // Search in WHERE clause
            if (select_node->where_clause) {
                FindAggregateCalls(select_node->where_clause.get(), aggregates, sql);
            }

            // Search in HAVING clause
            if (select_node->having) {
                FindAggregateCalls(select_node->having.get(), aggregates, sql);
            }

            // Search in GROUP BY expressions
            for (auto& expr : select_node->groups.group_expressions) {
                FindAggregateCalls(expr.get(), aggregates, sql);
            }
        }

        // Convert to C structs
        if (!aggregates.empty()) {
            result->count = aggregates.size();
            result->calls = new YardstickAggregateCall[result->count] {};

            for (size_t i = 0; i < aggregates.size(); i++) {
                auto& info = aggregates[i];
                auto& call = result->calls[i];

                call.measure_name = safe_strdup(info.measure_name);
                call.start_pos = info.start_pos;
                call.end_pos = info.end_pos;

                if (!info.modifiers.empty()) {
                    call.modifier_count = info.modifiers.size();
                    call.modifiers = new YardstickAtModifier[call.modifier_count];
                    for (size_t j = 0; j < info.modifiers.size(); j++) {
                        call.modifiers[j] = info.modifiers[j];
                    }
                } else {
                    call.modifiers = nullptr;
                    call.modifier_count = 0;
                }
            }
        }

    } catch (const std::exception& e) {
        result->error = safe_strdup(e.what());
    }

    return result;
}

//=============================================================================
// FFI Implementation: yardstick_free_aggregate_list
//=============================================================================

extern "C" void yardstick_free_aggregate_list(YardstickAggregateCallList* list) {
    if (!list) return;

    for (size_t i = 0; i < list->count; i++) {
        auto& call = list->calls[i];
        free(const_cast<char*>(call.measure_name));
        free(const_cast<char*>(call.call_sql));
        for (size_t j = 0; j < call.modifier_count; j++) {
            free(const_cast<char*>(call.modifiers[j].dimension));
            free(const_cast<char*>(call.modifiers[j].value));
        }
        delete[] call.modifiers;
    }
    delete[] list->calls;
    free(const_cast<char*>(list->error));
    delete list;
}

extern "C" char* yardstick_decorate_measure(
    const char* expression, const char* call_sql, const char* const* dimension_names,
    const char* const* dimension_expressions, size_t dimension_count,
    const char* const* qualifiers, size_t qualifier_count,
    const char* const* binding_ctes, size_t binding_cte_count, char** error) {
    if (error) *error = nullptr;
#if YARDSTICK_GRAMMAR_EXTENSION
    try {
        vector<pair<string, string>> dimensions;
        for (size_t i = 0; i < dimension_count; i++) {
            dimensions.emplace_back(dimension_names[i], dimension_expressions[i]);
        }
        vector<string> local_qualifiers;
        for (size_t i = 0; i < qualifier_count; i++) local_qualifiers.emplace_back(qualifiers[i]);
        auto options = YardstickParserOptions();
        vector<string> cte_queries;
        for (size_t i = 0; i < binding_cte_count; i++) cte_queries.emplace_back(binding_ctes[i]);
        NativeYardstickCteBindScope binding_scope(cte_queries, options);
        auto calls = YardstickParseExpressionList(call_sql, options);
        if (calls.size() != 1) throw ParserException("Expected one AGGREGATE call");
        // Window FILTER selects input rows in the lineage stage. DISTINCT and
        // argument ordering apply to the aggregate leaves being recomputed.
        const bool is_window = calls[0]->GetExpressionClass() == ExpressionClass::WINDOW;
        if (is_window) {
            auto &window = calls[0]->Cast<WindowExpression>();
            vector<unique_ptr<ParsedExpression>> arguments;
            for (auto &argument : window.GetArguments()) arguments.push_back(argument.GetExpression().Copy());
            auto orders = make_uniq<OrderModifier>();
            for (auto &order : window.ArgOrders()) {
                orders->orders.emplace_back(order.type, order.null_order, order.expression->Copy());
            }
            calls[0] = make_uniq<FunctionExpression>(Identifier("aggregate"), std::move(arguments),
                nullptr, std::move(orders), window.Distinct());
        }
        return safe_strdup(DecorateYardstickMeasureExpression(
            expression, calls[0]->ToString(), dimensions, local_qualifiers, options, is_window));
    } catch (const std::exception &exception) {
        if (error) *error = safe_strdup(exception.what());
    }
#endif
    return nullptr;
}

#if !YARDSTICK_GRAMMAR_EXTENSION
// CTE lineage needs the native frontend; without it no relation is traced.
extern "C" char* yardstick_resolve_measure_reference(const char*, const char*, const char* const*, size_t,
                                                    char** error) {
    if (error) *error = nullptr;
    return nullptr;
}
#endif

extern "C" char* yardstick_window_marker(const char* call_sql, const char* marker_name, char** error) {
    if (error) *error = nullptr;
#if YARDSTICK_GRAMMAR_EXTENSION
    try {
        auto expressions = YardstickParseExpressionList(call_sql, YardstickParserOptions());
        if (expressions.size() != 1 || expressions[0]->GetExpressionClass() != ExpressionClass::WINDOW) {
            throw ParserException("Expected one windowed AGGREGATE call");
        }
        auto &window = expressions[0]->Cast<WindowExpression>();
        window.SetFunctionName(marker_name);
        window.GetArgumentsMutable().clear();
        window.GetArgumentsMutable().emplace_back(ConstantExpression::FromValue(Value::INTEGER(0)));
        window.DistinctMutable() = false;
        return safe_strdup(window.ToString());
    } catch (const std::exception &exception) {
        if (error) *error = safe_strdup(exception.what());
    }
#endif
    return nullptr;
}

extern "C" char* yardstick_rewrite_measure_windows(
    const char* sql, const YardstickWindowSource* sources, size_t source_count,
    const YardstickWindowCall* calls, size_t call_count,
    const char* const* visible_ctes, size_t visible_cte_count,
    const char* const* binding_ctes, size_t binding_cte_count, char** error) {
    if (error) *error = nullptr;
#if YARDSTICK_GRAMMAR_EXTENSION
    try {
        vector<MeasureWindowSource> source_info;
        for (size_t i = 0; i < source_count; i++) {
            auto &source = sources[i];
            MeasureWindowSource info {source.key, source.relation_name, source.alias, source.clean_select_sql,
                                      source.grouped, {}};
            for (size_t j = 0; j < source.dimension_count; j++) {
                info.dimensions.emplace_back(source.dimension_names[j], source.dimension_expressions[j]);
            }
            source_info.push_back(std::move(info));
        }
        vector<MeasureWindowCall> call_info;
        for (size_t i = 0; i < call_count; i++) {
            auto &call = calls[i];
            MeasureWindowCall info {call.marker_name, call.source_key, call.expression_sql, {}};
            for (size_t j = 0; j < call.modifier_count; j++) {
                auto &modifier = call.modifiers[j];
                WindowContextType type;
                switch (modifier.type) {
                case YARDSTICK_AT_ALL_GLOBAL: type = WindowContextType::ALL_GLOBAL; break;
                case YARDSTICK_AT_ALL_DIM: type = WindowContextType::ALL; break;
                case YARDSTICK_AT_SET: type = WindowContextType::SET; break;
                case YARDSTICK_AT_SET_IN: type = WindowContextType::SET_IN; break;
                case YARDSTICK_AT_WHERE: type = WindowContextType::WHERE; break;
                case YARDSTICK_AT_VISIBLE: type = WindowContextType::VISIBLE; break;
                default: continue;
                }
                info.modifiers.push_back({type, modifier.dimension ? modifier.dimension : "",
                                         modifier.value ? modifier.value : ""});
            }
            call_info.push_back(std::move(info));
        }
        vector<string> cte_names;
        for (size_t i = 0; i < visible_cte_count; i++) {
            cte_names.push_back(visible_ctes[i]);
        }
        vector<string> cte_queries;
        for (size_t i = 0; i < binding_cte_count; i++) {
            cte_queries.push_back(binding_ctes[i]);
        }
        return safe_strdup(RewriteNativeMeasureWindows(sql, source_info, call_info, cte_names,
                                                      cte_queries, YardstickParserOptions()));
    } catch (const std::exception &exception) {
        if (error) *error = safe_strdup(exception.what());
    }
#endif
    return nullptr;
}

//=============================================================================
// FFI Implementation: yardstick_parse_select
//=============================================================================

#if YARDSTICK_GRAMMAR_EXTENSION
// Retain the binder's names before a rewrite can hide a missing qualifier
// or an ambiguity. SELECT * already coalesces columns joined with USING.
struct MeasureInputBindings {
    using ColumnKey = pair<string, string>;
    std::map<ColumnKey, LogicalType> column_types;
    std::unordered_set<string> ambiguous;
    vector<vector<Identifier>> qualified;
    std::unordered_map<string, unique_ptr<ParsedExpression>> join_columns;

    void BindJoinDimension(unique_ptr<ParsedExpression> &key) const {
        if (join_columns.empty() || key->HasSubquery() || key->GetExpressionClass() == ExpressionClass::LAMBDA) return;
        if (key->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
            auto &column = key->Cast<ColumnRefExpression>();
            if (column.IsQualified()) return;
            auto bound = join_columns.find(StringUtil::Lower(YsName(column.GetColumnName())));
            if (bound != join_columns.end()) key = bound->second->Copy();
            return;
        }
        ParsedExpressionIterator::EnumerateChildren(*key, [&](unique_ptr<ParsedExpression> &child) {
            BindJoinDimension(child);
        });
    }

    bool CanRewrite(const vector<Identifier> &names) const {
        if (names.empty()) return false;
        if (names.size() == 1) return !ambiguous.count(StringUtil::Lower(YsName(names.back())));
        if (names.size() == 2) return true; // Matched against the visible table alias below.
        return IsQualifiedInput(names);
    }

    bool IsQualifiedInput(const vector<Identifier> &names) const {
        return std::any_of(qualified.begin(), qualified.end(), [&](const vector<Identifier> &input) {
            return input.size() >= names.size() && std::equal(names.rbegin(), names.rend(), input.rbegin());
        });
    }

    // A qualified column in the same FROM takes priority over struct
    // access on a parameter. Parenthesized (param).field remains local.
    bool IsLambdaParameter(const vector<Identifier> &names, const std::unordered_set<string> &parameters) const {
        return parameters.count(StringUtil::Lower(YsName(names.front()))) &&
               (names.size() == 1 || !IsQualifiedInput(names));
    }

    const Identifier *ColumnQualifier(const ColumnRefExpression &column) const {
        if (column.IsQualified() || !CanRewrite(column.ColumnNames())) return nullptr;
        for (auto &input : qualified) {
            if (input.size() >= 2 && input.back() == column.GetColumnName()) return &input[input.size() - 2];
        }
        return nullptr;
    }
};

static std::unordered_set<string> SelectInputColumns(SelectNode &select, MeasureInputBindings *bindings = nullptr) {
    std::unordered_set<string> names;
    if (!CurrentNativeYardstickClientContext() || !select.from_table ||
        select.from_table->type == TableReferenceType::EMPTY_FROM) return names;
    auto probe = select.Copy();
    auto &layout = probe->Cast<SelectNode>();
    layout.select_list.clear();
    layout.select_list.push_back(make_uniq<StarExpression>());
    layout.groups = GroupByNode();
    layout.where_clause.reset();
    layout.having.reset();
    layout.qualify.reset();
    layout.modifiers.clear();
    layout.aggregate_handling = AggregateHandling::STANDARD_HANDLING;
    // The probe only needs the input names. ON can still contain semantic
    // expressions or grouping markers that are removed after this probe.
    std::function<void(TableRef &)> simplify_join = [&](TableRef &ref) {
        if (ref.type != TableReferenceType::JOIN) return;
        auto &join = ref.Cast<JoinRef>();
        simplify_join(*join.left);
        simplify_join(*join.right);
        if (join.condition && join.ref_type == JoinRefType::REGULAR) {
            join.condition = ConstantExpression::FromValue(Value::BOOLEAN(true));
        }
    };
    simplify_join(*layout.from_table);
    auto bound = BindNativeYardstickProbe(*probe);
    for (auto &name : bound.names) {
        auto inserted = names.insert(StringUtil::Lower(name.GetIdentifierName()));
        if (bindings && !inserted.second) bindings->ambiguous.insert(*inserted.first);
    }
    if (bindings) {
        if (select.from_table->type == TableReferenceType::JOIN) {
            for (idx_t i = 0; i < bound.extra_info.original_expressions.size(); i++) {
                auto name = StringUtil::Lower(YsName(bound.names[i]));
                if (bindings->ambiguous.count(name)) continue;
                auto expr = bound.extra_info.original_expressions[i]->Copy();
                ParsedExpressionIterator::VisitExpressionClassMutable(*expr, ExpressionClass::COLUMN_REF,
                    [&](ParsedExpression &column) {
                        auto &names = YsColumnNames(column.Cast<ColumnRefExpression>());
                        if (names.size() > 2) names.erase(names.begin(), names.end() - 2);
                    });
                YsClearAlias(*expr);
                bindings->join_columns.emplace(name, std::move(expr));
            }
        }
        for (idx_t i = 0; i < bound.extra_info.original_expressions.size(); ++i) {
            auto &expr = bound.extra_info.original_expressions[i];
            if (expr->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                auto &path = expr->Cast<ColumnRefExpression>().ColumnNames();
                bindings->qualified.push_back(path);
                if (path.size() >= 2) {
                    bindings->column_types.emplace(MeasureInputBindings::ColumnKey {
                        StringUtil::Lower(YsName(path[path.size() - 2])), StringUtil::Lower(YsName(path.back()))},
                        bound.types[i]);
                }
            }
        }
    }
    return names;
}
#endif

static unique_ptr<ParsedExpression> ResolveGroupingDimension(
    SelectNode &select, const ParsedExpression &dimension, const std::unordered_set<string> &input_columns) {
    const ParsedExpression *resolved = &dimension;
    if (dimension.GetExpressionClass() == ExpressionClass::CONSTANT) {
        auto value = YsConstantValue(dimension.Cast<ConstantExpression>());
        if (!value.IsNull() && value.type().IsIntegral()) {
            auto ordinal = value.GetValue<int64_t>();
            if (ordinal > 0 && idx_t(ordinal) <= select.select_list.size()) {
                resolved = select.select_list[ordinal - 1].get();
            }
        }
    } else if (dimension.GetExpressionClass() == ExpressionClass::COLUMN_REF) {
        auto &column = dimension.Cast<ColumnRefExpression>();
        auto name = StringUtil::Lower(YsName(column.GetColumnName()));
        if (!column.IsQualified() && !input_columns.count(name)) {
            for (auto &projection : select.select_list) {
                if (projection->HasAlias() && StringUtil::Lower(YsName(projection->GetAlias())) == name) {
                    resolved = projection.get();
                    break;
                }
            }
        }
    }
    auto result = resolved->Copy();
    YsClearAlias(*result);
    return result;
}

#if YARDSTICK_GRAMMAR_EXTENSION

// Resolve only lexical ownership here. An unqualified column below a sourced
// query needs schema binding; do not guess that it belongs to the outer query.
static void NativeRelationQualifiers(TableRef &ref, std::unordered_set<string> &qualifiers) {
    if (!ref.alias.empty()) {
        qualifiers.insert(StringUtil::Lower(YsName(ref.alias)));
    } else if (ref.type == TableReferenceType::BASE_TABLE) {
        qualifiers.insert(StringUtil::Lower(YsBaseTableName(ref.Cast<BaseTableRef>())));
    } else if (ref.type == TableReferenceType::TABLE_FUNCTION) {
        auto &function = ref.Cast<TableFunctionRef>().function;
        if (function && function->GetExpressionClass() == ExpressionClass::FUNCTION) {
            qualifiers.insert(StringUtil::Lower(YsFuncName(function->Cast<FunctionExpression>())));
        }
    }
    if (ref.type == TableReferenceType::JOIN) {
        auto &join = ref.Cast<JoinRef>();
        NativeRelationQualifiers(*join.left, qualifiers);
        NativeRelationQualifiers(*join.right, qualifiers);
    } else if (ref.type == TableReferenceType::PIVOT) {
        NativeRelationQualifiers(*ref.Cast<PivotRef>().source, qualifiers);
    }
}

static BoundStatement JoinInputLayout(TableRef &input, SelectNode &scope) {
    SelectNode probe;
    probe.from_table = input.Copy();
    probe.select_list.push_back(make_uniq<StarExpression>());
    return BindNativeYardstickProbe(probe, {&scope});
}

// Preserve column identity across merged keys and chains of equalities.
// Only conjunctive equalities prove equivalence. A general join predicate
// can still partition VISIBLE through IsJoinedGroupingKey below.
struct JoinEqualities {
    using Key = MeasureInputBindings::ColumnKey;
    using Projection = std::map<Key, Key>;
    std::map<Key, vector<Key>> edges;
    std::map<Key, LogicalType> types;
    // A computed correlation partitions visible rows, but cannot be
    // substituted for a source dimension in a bare measure or CURRENT.
    std::map<Key, TableQualifierSet> lateral_dependencies;

    static Key Column(const ColumnRefExpression &column) {
        auto &path = column.ColumnNames();
        return {path.size() < 2 ? "" : StringUtil::Lower(YsName(path[path.size() - 2])),
                StringUtil::Lower(YsName(path.back()))};
    }

    void Connect(const Key &left, const Key &right) {
        if (left.first.empty() || right.first.empty() || left == right) return;
        edges[left].push_back(right);
        edges[right].push_back(left);
    }

    // Remap a complete grouping expression, including the COALESCE that
    // DuckDB emits for FULL JOIN USING. Keep the original outer expression
    // for correlation, even when an inner column has a different name.
    void Map(const ParsedExpression &expr, vector<YardstickJoinEquality> &out) const {
        if (expr.HasSubquery() || expr.GetExpressionClass() == ExpressionClass::LAMBDA) return;
        TableQualifierSet membership;
        if (!lateral_dependencies.empty()) {
            ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(expr, [&](const ColumnRefExpression &column) {
                auto match = lateral_dependencies.find(Column(column));
                if (match != lateral_dependencies.end()) membership.insert(match->second.begin(), match->second.end());
            });
        }
        TableQualifierSet sources;
        for (auto &edge : edges) sources.insert(edge.first.first);
        for (auto &source : sources) {
            auto key = expr.Copy();
            bool changed = false, complete = true;
            ParsedExpressionIterator::VisitExpressionClassMutable(*key, ExpressionClass::COLUMN_REF,
                [&](ParsedExpression &item) {
                    auto &column = item.Cast<ColumnRefExpression>();
                    auto start = Column(column);
                    if (start.first == source) return;
                    vector<Key> pending {start};
                    std::set<Key> seen;
                    for (idx_t i = 0; i < pending.size(); ++i) {
                        auto current = pending[i];
                        if (!seen.insert(current).second) continue;
                        if (current.first == source) {
                            column.ColumnNamesMutable() = {Identifier(source), Identifier(current.second)};
                            changed = true;
                            return;
                        }
                        auto peers = edges.find(current);
                        if (peers == edges.end()) continue;
                        for (auto &peer : peers->second) {
                            // An implicit comparison cast does not make the
                            // input representations interchangeable inside a
                            // function, e.g. length('01') versus length(1).
                            if (expr.GetExpressionClass() != ExpressionClass::COLUMN_REF &&
                                (!types.count(current) || !types.count(peer) ||
                                 types.at(current) != types.at(peer))) continue;
                            pending.push_back(peer);
                        }
                    }
                    complete = false;
                });
            if (changed && complete) {
                membership.erase(source);
                out.push_back({safe_strdup(source), safe_strdup(expr.ToString()), safe_strdup(key->ToString())});
            }
        }
        for (auto &source : membership) {
            out.push_back({safe_strdup(source), safe_strdup(expr.ToString()), nullptr});
        }
    }

    void Predicate(ParsedExpression &predicate, const Projection *projection = nullptr,
                   const TableQualifierSet *outer = nullptr) {
        if (predicate.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
            for (auto child : YsChildren(predicate.Cast<ConjunctionExpression>())) Predicate(*child, projection, outer);
            return;
        }
        if (predicate.GetExpressionType() != ExpressionType::COMPARE_EQUAL &&
            predicate.GetExpressionType() != ExpressionType::COMPARE_NOT_DISTINCT_FROM) return;
        auto &cmp = predicate.Cast<ComparisonExpression>();
        auto resolve = [&](ParsedExpression &expr) -> Key {
            if (expr.GetExpressionClass() != ExpressionClass::COLUMN_REF) return {};
            auto &column = expr.Cast<ColumnRefExpression>();
            auto key = Column(column);
            if (!projection) return key;
            auto found = projection->find(key);
            if (found != projection->end()) return found->second;
            return outer->count(key.first) ? key : Key {};
        };
        Connect(resolve(*YsLeft(cmp)), resolve(*YsRight(cmp)));
    }

    void Lateral(JoinRef &join, SelectNode &scope, const MeasureInputBindings &bindings) {
        if (join.right->type != TableReferenceType::SUBQUERY || join.right->alias.empty()) return;
        auto &node = *join.right->Cast<SubqueryRef>().subquery->node;
        if (node.type != QueryNodeType::SELECT_NODE) return;
        auto &sub = node.Cast<SelectNode>();
        if (!sub.where_clause || !sub.from_table) return;
        TableQualifierSet outer, local;
        NativeRelationQualifiers(*join.left, outer);
        NativeRelationQualifiers(*sub.from_table, local);
        for (auto &name : local) outer.erase(name);
        bool correlated = false;
        auto condition = sub.where_clause->Copy();
        unique_ptr<BoundStatement> local_layout;
        ParsedExpressionIterator::VisitExpressionClassMutable(*condition, ExpressionClass::COLUMN_REF,
            [&](ParsedExpression &expr) {
                auto &column = expr.Cast<ColumnRefExpression>();
                if (column.IsQualified()) {
                    correlated |= outer.count(Column(column).first) != 0;
                    return;
                }
                auto *qualifier = bindings.ColumnQualifier(column);
                if (!qualifier || !outer.count(StringUtil::Lower(YsName(*qualifier)))) return;
                // A local input shadows an unqualified outer name even
                // when that input is absent from the projection.
                if (!local_layout) {
                    local_layout = make_uniq<BoundStatement>(JoinInputLayout(*sub.from_table, scope));
                }
                auto &names = local_layout->names;
                if (std::find(names.begin(), names.end(), column.GetColumnName()) != names.end()) return;
                YsPrependQualifier(column, YsName(*qualifier));
                correlated = true;
            });
        if (!correlated) return;
        // Expand projected stars and output aliases without binding the
        // correlated predicate outside its scope.
        auto probe = sub.Copy();
        probe->Cast<SelectNode>().where_clause.reset();
        try {
            auto bound = BindNativeYardstickProbe(*probe, {&scope});
            Projection projection;
            std::map<Key, vector<Key>> outputs;
            auto &aliases = join.right->column_name_alias;
            for (idx_t i = 0; i < bound.extra_info.original_expressions.size(); ++i) {
                auto &expr = bound.extra_info.original_expressions[i];
                auto name = i < aliases.size() ? aliases[i] : bound.names[i];
                auto target = Column(ColumnRefExpression(name, join.right->alias));
                ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(*expr, [&](const ColumnRefExpression &column) {
                    auto key = Column(column);
                    outputs[key].push_back(target);
                    outputs[{"", key.second}].push_back(target);
                });
                if (expr->GetExpressionClass() != ExpressionClass::COLUMN_REF) continue;
                auto &column = expr->Cast<ColumnRefExpression>();
                auto inserted = projection.emplace(Column(column), target);
                // A projected input may appear at several output positions.
                if (!inserted.second) Connect(inserted.first->second, target);
                projection.emplace(Key {"", Column(column).second}, target);
            }
            Predicate(*condition, &projection, &outer);
            // Preserve each conjunct's own dependencies. A separate filter
            // on a label does not make that label a grouping key.
            std::function<void(ParsedExpression &)> dependencies = [&](ParsedExpression &predicate) {
                if (predicate.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
                    for (auto child : YsChildren(predicate.Cast<ConjunctionExpression>())) dependencies(*child);
                    return;
                }
                TableQualifierSet owners;
                vector<Key> keys;
                ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(predicate, [&](const ColumnRefExpression &column) {
                    auto key = Column(column);
                    if (outer.count(key.first)) owners.insert(key.first);
                    auto found = outputs.find(key);
                    if (found != outputs.end()) keys.insert(keys.end(), found->second.begin(), found->second.end());
                });
                for (auto &key : keys) lateral_dependencies[key].insert(owners.begin(), owners.end());
            };
            dependencies(*condition);
        } catch (const BinderException &) {
            // Other clauses can themselves require LATERAL scope. Never
            // mistake a same-named inner column for the caller's dimension.
            throw BinderException("Unable to bind lateral join dimensions for a measure");
        }
    }

    void BoundPredicate(ParsedExpression &predicate, const MeasureInputBindings &bindings) {
        auto copy = predicate.Copy();
        bindings.BindJoinDimension(copy);
        Predicate(*copy);
    }

    void Visit(TableRef &ref, SelectNode &scope, const MeasureInputBindings &bindings) {
        if (ref.type != TableReferenceType::JOIN) return;
        auto &join = ref.Cast<JoinRef>();
        Visit(*join.left, scope, bindings);
        Visit(*join.right, scope, bindings);
        if (join.condition) BoundPredicate(*join.condition, bindings);
        Lateral(join, scope, bindings);
        if (join.ref_type != JoinRefType::NATURAL && join.using_columns.empty()) return;
        // Bind the two layouts separately so only actual common columns
        // can connect the two inputs of a NATURAL or USING join.
        auto columns = [&](TableRef &input) {
            auto bound = JoinInputLayout(input, scope);
            std::map<string, Key> result;
            for (idx_t i = 0; i < bound.extra_info.original_expressions.size(); ++i) {
                auto &expr = bound.extra_info.original_expressions[i];
                auto &name = bound.names[i];
                if (join.ref_type != JoinRefType::NATURAL &&
                    std::find(join.using_columns.begin(), join.using_columns.end(), name) == join.using_columns.end()) continue;
                // A FULL USING output is the binder's COALESCE of its
                // contributing keys. Keep it connected through the next join.
                if (expr->GetExpressionClass() != ExpressionClass::COLUMN_REF &&
                    expr->GetExpressionType() != ExpressionType::OPERATOR_COALESCE) continue;
                ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(*expr, [&](const ColumnRefExpression &column) {
                    auto key = Column(column);
                    auto inserted = result.emplace(StringUtil::Lower(YsName(name)), key);
                    if (!inserted.second) Connect(inserted.first->second, key);
                    if (expr->GetExpressionClass() == ExpressionClass::COLUMN_REF) types.emplace(key, bound.types[i]);
                });
            }
            return result;
        };
        auto left = columns(*join.left);
        auto right = columns(*join.right);
        for (auto &entry : left) {
            auto peer = right.find(entry.first);
            if (peer != right.end()) Connect(entry.second, peer->second);
        }
    }
};

// A correlated FROM cannot bind independently. Project just its names from
// a lateral join so the parent is available, but contributes no local names.
static std::unordered_set<string> NestedInputColumns(SelectNode &select, SelectNode &outer,
                                                      MeasureInputBindings *bindings = nullptr) {
    try {
        return SelectInputColumns(select, bindings);
    } catch (const std::exception &) {
        auto local = make_uniq<SelectStatement>();
        auto inputs = make_uniq<SelectNode>();
        inputs->select_list.push_back(make_uniq<StarExpression>());
        inputs->from_table = select.from_table->Copy();
        local->node = std::move(inputs);
        Identifier alias("__yardstick_nested_inputs");
        auto join = make_uniq<JoinRef>(JoinRefType::CROSS);
        join->left = outer.from_table->Copy();
        join->right = make_uniq<SubqueryRef>(std::move(local), alias);
        SelectNode probe;
        probe.select_list.push_back(make_uniq<StarExpression>(alias));
        probe.from_table = std::move(join);
        auto bound = BindNativeYardstickProbe(probe, {&outer, &select});
        std::unordered_set<string> columns;
        std::unordered_set<string> qualifiers;
        if (bindings) NativeRelationQualifiers(*select.from_table, qualifiers);
        for (auto &name : bound.names) {
            columns.insert(StringUtil::Lower(name.GetIdentifierName()));
            if (qualifiers.size() == 1) {
                bindings->qualified.push_back({Identifier(*qualifiers.begin()), name});
            }
        }
        return columns;
    }
}

struct NestedExpressionScope {
    bool unqualified_outer = true;
    bool nested = false;
    bool aggregate_input = false;
    std::unordered_set<string> shadowed;
    std::unordered_set<string> aliases;
    std::unordered_map<string, Identifier> local_inputs;
    QueryLocation lambda_call;
};

static vector<string> NativeSubqueryDimensions(
    ParsedExpression &projection, SelectNode &outer,
    const std::function<void(ParsedExpression &, const NestedExpressionScope &)> &rewrite = {}, bool nested_only = false,
    bool resolve_captures = false,
    const std::function<void(const ParsedExpression &, bool)> &check_capture = {}) {
    using Scope = NestedExpressionScope;
    std::unordered_set<string> outer_qualifiers;
    NativeRelationQualifiers(*outer.from_table, outer_qualifiers);
    auto belongs_to_outer = [&](const ColumnRefExpression &column, const Scope &scope) {
        auto &names = column.ColumnNames();
        // A local struct or lambda parameter owns its fields, even if the
        // root has the same spelling as an outer relation.
        if (scope.aliases.count(StringUtil::Lower(YsName(names.front())))) return false;
        if (names.size() == 1 || !scope.nested) return scope.unqualified_outer;
        auto qualifier = StringUtil::Lower(YsName(names[names.size() - 2]));
        // Rewriting also records unresolved captures for the next enclosing
        // SELECT. Grouping and validation only own this SELECT's bindings.
        return (outer_qualifiers.count(qualifier) || (resolve_captures && rewrite)) &&
               !scope.shadowed.count(qualifier);
    };
    vector<string> dimensions;
    std::function<void(ParsedExpression &, const Scope &)> expression;
    std::function<void(QueryNode &, Scope)> query;
    std::function<void(TableRef &, const Scope &)> table;
    expression = [&](ParsedExpression &expr, const Scope &scope) {
        // The grouping visitor skips aggregates owned entirely by an outer
        // SELECT. Validation must still see their inputs with the same lexical
        // bindings, including inputs mixed with a child SELECT's own columns.
        if (check_capture && scope.nested) {
            auto kind = expr.GetExpressionClass();
            bool window = kind == ExpressionClass::WINDOW;
            bool function = kind == ExpressionClass::FUNCTION;
            bool measure = function && StringUtil::CIEquals(YsFuncName(expr.Cast<FunctionExpression>()), "aggregate") &&
                           expr.Cast<FunctionExpression>().GetArguments().size() == 1;
            if (window || measure || (function && IsYardstickAggregate(expr.Cast<FunctionExpression>()))) {
                auto input = scope;
                input.aggregate_input = true;
                ParsedExpressionIterator::EnumerateChildren(expr, [&](ParsedExpression &child) {
                    if (measure && &child == &expr.Cast<FunctionExpression>().GetArguments()[0].GetExpression()) return;
                    expression(child, input);
                });
                return;
            }
        }
        if (scope.nested && expr.GetExpressionClass() == ExpressionClass::FUNCTION) {
            auto &fn = expr.Cast<FunctionExpression>();
            auto local_input = [&](const ParsedExpression &operand) {
                bool local = false;
                ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(operand,
                    [&](const ColumnRefExpression &column) { local |= !belongs_to_outer(column, scope); });
                return local;
            };
            // Preserve the whole call when lifting a captured measure. Its
            // suffix or FILTER must travel with it outside the lambda body.
            bool measure = StringUtil::CIEquals(YsFuncName(fn), "aggregate") && YsArgs(fn).size() == 1;
            if (resolve_captures && rewrite && fn.GetArguments().size() == 1 &&
                (YsFuncName(fn) == "__yardstick_at" || measure)) {
                // A local scalar beside a captured measure does not own the
                // context operator. Keep its boundary until the owner can
                // distribute it over just the outer measure leaves.
                bool captured = false;
                ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(fn.GetArguments()[0].GetExpression(),
                    [&](const ColumnRefExpression &column) { captured |= belongs_to_outer(column, scope); });
                if (captured) {
                    rewrite(fn, scope);
                    return;
                }
            }
            if (measure) return;
            // DuckDB binds a SQL aggregate in the nearest scope supplying
            // an input. A mixed local/outer aggregate still needs the outer
            // key, while (SELECT sum(outer.y)) aggregates the outer rows.
            if (IsYardstickAggregate(fn) && !local_input(fn)) return;
            if (!scope.lambda_call.IsValid() && fn.GetQueryLocation().IsValid()) {
                auto args = YsArgs(fn);
                if (std::any_of(args.begin(), args.end(), [](const ParsedExpression *arg) {
                        return arg->GetExpressionClass() == ExpressionClass::LAMBDA;
                    })) {
                    auto body = scope;
                    body.lambda_call = fn.GetQueryLocation();
                    for (auto *arg : args) {
                        expression(*arg, arg->GetExpressionClass() == ExpressionClass::LAMBDA ? body : scope);
                    }
                    return;
                }
            }
        }
        if (expr.GetExpressionClass() == ExpressionClass::LAMBDA) {
            auto &lambda = expr.Cast<LambdaExpression>();
            if (YsIsKeywordLambda(lambda)) {
                auto body_scope = scope;
                string error;
                for (auto &parameter : lambda.ExtractColumnRefExpressions(error)) {
                    auto &column = parameter.get().Cast<ColumnRefExpression>();
                    body_scope.aliases.insert(StringUtil::Lower(YsName(column.GetColumnName())));
                }
                expression(*YsLambdaBody(lambda), body_scope);
                return;
            }
        }
        // Subqueries in an aggregate decoration (notably FILTER) are
        // evaluated against the contributing rows, not the outer group.
        if (nested_only && !scope.nested && expr.GetExpressionClass() == ExpressionClass::FUNCTION) {
            auto &fn = expr.Cast<FunctionExpression>();
            if (IsYardstickAggregate(fn) ||
                (StringUtil::CIEquals(YsFuncName(fn), "aggregate") && YsArgs(fn).size() == 1)) return;
        }
        // A correlated row field is a single input. Visiting just the row
        // operand would expand every field and lose the requested grain.
        if (scope.nested && resolve_captures && (rewrite || check_capture)) {
            string field;
            auto row = NativeRowReference(expr, field, outer.from_table.get());
            if (row) {
                auto name = StringUtil::Lower(YsName(row->GetColumnName()));
                if (scope.shadowed.count(name)) return;
                if (!field.empty() && outer_qualifiers.count(name) && belongs_to_outer(*row, scope)) {
                    if (check_capture) check_capture(expr, scope.aggregate_input);
                    else rewrite(expr, scope);
                    return;
                }
            }
        }
        if (expr.GetExpressionClass() == ExpressionClass::COLUMN_REF) {
            if (belongs_to_outer(expr.Cast<ColumnRefExpression>(), scope) && (!nested_only || scope.nested)) {
                if (check_capture) {
                    check_capture(expr, scope.aggregate_input);
                    return;
                }
                auto sql = expr.ToString();
                if (std::find(dimensions.begin(), dimensions.end(), sql) == dimensions.end()) {
                    dimensions.push_back(std::move(sql));
                }
                if (rewrite) {
                    rewrite(expr, scope);
                }
            }
        } else if (expr.GetExpressionClass() == ExpressionClass::SUBQUERY) {
            query(*expr.Cast<SubqueryExpression>().SubqueryMutable()->node, scope);
        }
        ParsedExpressionIterator::EnumerateChildren(expr, [&](ParsedExpression &child) { expression(child, scope); });
    };
    table = [&](TableRef &ref, const Scope &scope) {
        if (ref.type == TableReferenceType::SUBQUERY) {
            query(*ref.Cast<SubqueryRef>().subquery->node, scope);
        } else if (ref.type == TableReferenceType::JOIN) {
            auto &join = ref.Cast<JoinRef>();
            table(*join.left, scope);
            table(*join.right, scope);
            if (join.condition) {
                expression(*join.condition, scope);
            }
        } else if (ref.type == TableReferenceType::PIVOT) {
            auto &pivot = ref.Cast<PivotRef>();
            table(*pivot.source, scope);
            for (auto &aggregate : pivot.aggregates) {
                expression(*aggregate, scope);
            }
        } else {
            ParsedExpressionIterator::EnumerateTableRefChildren(ref,
                [&](unique_ptr<ParsedExpression> &expr) { expression(*expr, scope); });
            if (ref.type == TableReferenceType::TABLE_FUNCTION) {
                auto &subquery = ref.Cast<TableFunctionRef>().subquery;
                if (subquery) {
                    query(*subquery->node, scope);
                }
            }
        }
    };
    query = [&](QueryNode &node, Scope scope) {
        scope.nested = true;
        for (auto &cte : node.cte_map.map) {
            if (cte.second->query_node) {
                query(*cte.second->query_node, scope);
            }
        }
        if (node.type == QueryNodeType::SELECT_NODE) {
            auto &select = node.Cast<SelectNode>();
            if (select.from_table->type != TableReferenceType::EMPTY_FROM) {
                // A sourced child can still reference a name missing from
                // its own inputs. Preserve inner bindings whenever possible.
                if (resolve_captures && scope.unqualified_outer && CurrentNativeYardstickClientContext()) {
                    try {
                        MeasureInputBindings bindings;
                        auto local = NestedInputColumns(select, outer, rewrite ? &bindings : nullptr);
                        scope.aliases.insert(local.begin(), local.end());
                        for (auto &name : local) scope.local_inputs.erase(name);
                        for (auto &input : bindings.qualified) {
                            if (input.size() < 2) continue;
                            auto name = StringUtil::Lower(YsName(input.back()));
                            if (!bindings.ambiguous.count(name)) {
                                scope.local_inputs.emplace(name, input[input.size() - 2]);
                            }
                        }
                    } catch (const std::exception &) {
                        scope.unqualified_outer = false;
                    }
                } else {
                    scope.unqualified_outer = false;
                }
                NativeRelationQualifiers(*select.from_table, scope.shadowed);
            }
            for (auto &expr : select.select_list) {
                expression(*expr, scope);
                if (expr->HasAlias()) {
                    scope.aliases.insert(StringUtil::Lower(YsName(expr->GetAlias())));
                }
            }
            for (auto &expr : select.groups.group_expressions) {
                auto key = scope;
                key.aggregate_input = true;
                expression(*expr, key);
            }
            for (auto *expr : {select.where_clause.get(), select.having.get(), select.qualify.get()}) {
                if (expr) {
                    expression(*expr, scope);
                }
            }
            table(*select.from_table, scope);
        } else if (node.type == QueryNodeType::SET_OPERATION_NODE) {
            for (auto &child : node.Cast<SetOperationNode>().children) {
                query(*child, scope);
            }
        } else if (node.type == QueryNodeType::RECURSIVE_CTE_NODE) {
            auto &recursive = node.Cast<RecursiveCTENode>();
            query(*recursive.left, scope);
            query(*recursive.right, scope);
        } else {
            throw ParserException("Unsupported subquery grouping scope");
        }
        ParsedExpressionIterator::EnumerateQueryNodeModifiers(node,
            [&](unique_ptr<ParsedExpression> &expr) { expression(*expr, scope); });
    };
    expression(projection, Scope {});
    return dimensions;
}

// Indirection nodes can cover only their suffix, e.g. [1:1] or AT (ALL).
// Include their operands, keeping SELECT aliases and neighboring projections
// outside the replacement range.
static QueryLocation MeasureExpressionSpan(const ParsedExpression &expression, idx_t source_length) {
    QueryLocation span;
    std::function<void(const ParsedExpression &)> include = [&](const ParsedExpression &node) {
        auto part = node.GetQueryLocation();
        if (part.IsValid() && part.length && part.End() <= source_length) span = span.Merge(part);
        ParsedExpressionIterator::EnumerateChildren(node, include);
    };
    include(expression);
    return span;
}

// Parentheses around operands have no AST node. For (m+n) AT (ALL),
// the merged source starts at m but still contains the closing parenthesis.
// Only the missing outer delimiters can lie outside the merged span.
static string MeasureExpressionSQL(const string &sql, QueryLocation span, idx_t *leading_parens = nullptr) {
    auto expression = sql.substr(span.Start(), span.length);
    idx_t missing_left = 0;
    idx_t depth = 0;
    for (auto &token : Parser::Tokenize(expression)) {
        if (expression[token.start] == '(') depth++;
        if (expression[token.start] == ')') {
            if (depth) depth--;
            else missing_left++;
        }
    }
    if (leading_parens) *leading_parens = missing_left;
    return string(missing_left, '(') + expression + string(depth, ')');
}

static bool HasProjectionColumns(const ParsedExpression &expression) {
    if (expression.GetExpressionClass() == ExpressionClass::STAR) return expression.Cast<StarExpression>().IsColumns();
    bool found = false;
    ParsedExpressionIterator::EnumerateChildren(expression, [&](const ParsedExpression &child) {
        if (!found) found = HasProjectionColumns(child);
    });
    return found;
}

// Keep the surrounding expression unbound. It can refer to a previous SELECT
// alias or call AGGREGATE, both of which require the final projection context.
// DuckDB expands identical COLUMNS operands together, once per matched column.
static void ExpandComputedColumns(SelectNode &layout, const SelectNode &owner, const ParsedExpression &target) {
    const StarExpression *columns = nullptr;
    bool unpack = false;
    std::function<void(const ParsedExpression &)> inspect = [&](const ParsedExpression &node) {
        unpack |= node.GetExpressionType() == ExpressionType::OPERATOR_UNPACK;
        if (node.GetExpressionClass() == ExpressionClass::STAR) {
            auto &star = node.Cast<StarExpression>();
            if (!star.IsColumns()) return;
            if (columns && !columns->Equals(star)) {
                throw BinderException("Multiple different COLUMNS in the same expression are not supported");
            }
            columns = &star;
            return;
        }
        ParsedExpressionIterator::EnumerateChildren(node, inspect);
    };
    inspect(target);
    if (!columns) throw BinderException("Expected a COLUMNS projection");
    // REPLACE can refer to an earlier alias or to AGGREGATE. Neither is
    // available to a one-item schema probe. Bind NULL at those locations
    // and put the original expression back before inspecting dependencies.
    std::unordered_map<idx_t, const ParsedExpression *> replacements;
    auto stage = [&](ParsedExpression &expr) {
        ParsedExpressionIterator::VisitExpressionClassMutable(expr, ExpressionClass::STAR,
            [&](ParsedExpression &node) {
                for (auto &entry : node.Cast<StarExpression>().ReplaceListMutable()) {
                    auto &original = columns->ReplaceList().at(entry.first);
                    auto location = original->GetQueryLocation();
                    if (!location.IsValid()) continue;
                    replacements[location.Start()] = original.get();
                    entry.second = ConstantExpression::FromValue(Value());
                    entry.second->SetQueryLocation(location);
                }
            });
    };
    std::function<void(unique_ptr<ParsedExpression> &)> restore = [&](unique_ptr<ParsedExpression> &node) {
        if (replacements.empty()) return;
        auto location = node->GetQueryLocation();
        if (node->GetExpressionClass() == ExpressionClass::CONSTANT && location.IsValid()) {
            auto found = replacements.find(location.Start());
            if (found != replacements.end()) {
                auto value = found->second->Copy();
                if (node->HasAlias()) value->SetAlias(node->GetAlias());
                node = std::move(value);
            }
            return;
        }
        ParsedExpressionIterator::EnumerateChildren(*node, restore);
    };
    if (unpack) {
        // UNPACK inserts arguments into its containing call instead of
        // producing a list of copies of that call. Keep preceding aliases
        // visible without binding their possibly unevaluated formulas.
        layout.select_list.clear();
        for (auto &item : owner.select_list) {
            if (item.get() == &target) break;
            if (!item->HasAlias()) continue;
            auto placeholder = ConstantExpression::FromValue(Value());
            placeholder->SetAlias(item->GetAlias());
            layout.select_list.push_back(std::move(placeholder));
        }
        layout.select_list.push_back(target.Copy());
        stage(*layout.select_list.back());
        auto bound = BindNativeYardstickProbe(layout);
        layout.select_list.clear();
        auto &expanded = bound.extra_info.original_expressions.back();
        restore(expanded);
        // DuckDB infers struct field names from the unpacked columns. Once
        // a column is lowered to a scalar subquery that name would be lost.
        std::function<void(ParsedExpression &)> name_fields = [&](ParsedExpression &expr) {
            ParsedExpressionIterator::EnumerateChildren(expr, name_fields);
            if (expr.GetExpressionClass() == ExpressionClass::FUNCTION) {
                auto &fn = expr.Cast<FunctionExpression>();
                if (fn.FunctionName() != "struct_pack") return;
                for (auto &arg : fn.GetArgumentsMutable()) {
                    if (arg.HasName() || (!arg.GetExpression().HasAlias() &&
                        arg.GetExpression().GetExpressionClass() != ExpressionClass::COLUMN_REF)) continue;
                    auto name = arg.GetExpression().GetName();
                    arg = FunctionArgument(name, std::move(arg.GetExpressionMutable()));
                }
            }
        };
        name_fields(*expanded);
        if (replacements.empty()) expanded->SetAlias(bound.names.back());
        else if (!expanded->HasAlias()) expanded->SetAlias(expanded->GetName());
        layout.select_list.push_back(std::move(expanded));
        return;
    }
    // DuckDB names a scalar expression around COLUMNS using the original
    // argument (or the substituted expression), even for a renamed star.
    // Probe the complete expression only for those name-changing modifiers.
    vector<Identifier> scalar_names;
    if (!target.HasAlias() && (!columns->RenameList().empty() || !columns->ReplaceList().empty())) {
        try {
            auto scalar_probe = layout.Copy();
            // Preserve the names DuckDB derives from a replacement using
            // an earlier alias, without rebinding that alias's formula.
            auto &list = scalar_probe->Cast<SelectNode>().select_list;
            for (auto &item : owner.select_list) {
                if (item.get() == &target) break;
                if (!item->HasAlias()) continue;
                auto placeholder = ConstantExpression::FromValue(Value());
                placeholder->SetAlias(item->GetAlias());
                list.insert(list.end() - 1, std::move(placeholder));
            }
            auto aliases = list.size() - 1;
            scalar_names = BindNativeYardstickProbe(*scalar_probe).names;
            if (aliases <= scalar_names.size()) scalar_names.erase(scalar_names.begin(), scalar_names.begin() + aliases);
        } catch (const std::exception &) {
            // A previous alias or semantic call can require the final SELECT.
        }
    }
    layout.select_list[0] = columns->Copy();
    stage(*layout.select_list[0]);
    if (target.HasAlias()) layout.select_list[0]->SetAlias(target.GetAlias());
    ExpandNativeMeasureProjectionStars(layout);
    for (idx_t i = 0; i < layout.select_list.size(); ++i) {
        auto &projection = layout.select_list[i];
        restore(projection);
        auto expression = target.Copy();
        std::function<void(unique_ptr<ParsedExpression> &)> substitute = [&](unique_ptr<ParsedExpression> &node) {
            if (node->GetExpressionClass() == ExpressionClass::STAR && node->Cast<StarExpression>().IsColumns()) {
                node = projection->Copy();
                node->ClearAlias();
                return;
            }
            ParsedExpressionIterator::EnumerateChildren(*node, substitute);
        };
        substitute(expression);
        if (scalar_names.size() == layout.select_list.size()) expression->SetAlias(scalar_names[i]);
        else if (projection->HasAlias()) expression->SetAlias(projection->GetAlias());
        projection = std::move(expression);
    }
}

static QueryLocation BalancedExpressionSpan(const ParsedExpression &expression, const string &sql, bool projection_star) {
    auto span = MeasureExpressionSpan(expression, sql.size());
    if (!span.IsValid()) return span;
    // The AST can point at the inner star of COLUMNS(*) or a parenthesized
    // target. Leaving those parentheses makes the expanded list a single ROW.
    vector<idx_t> offsets;
    for (auto &token : Parser::Tokenize(sql)) {
        if (token.type != SimplifiedTokenType::SIMPLIFIED_TOKEN_COMMENT) offsets.push_back(token.start);
    }
    auto begin = std::lower_bound(offsets.begin(), offsets.end(), span.Start());
    if (begin == offsets.end()) return span;
    auto end = std::lower_bound(begin, offsets.end(), span.End());
    // A binary operator can have only the merged locations of its children.
    // Restore missing delimiters on either operand before peeling wrappers.
    auto extend_left = [&]() {
        --begin;
        if (projection_star && begin != offsets.begin() && StringUtil::CIEquals(sql.substr(begin[-1], 7), "columns")) {
            --begin;
        }
    };
    idx_t depth = 0;
    for (auto token = begin; token != end; ++token) {
        if (sql[*token] == '(') ++depth;
        if (sql[*token] != ')') continue;
        if (depth) --depth;
        else if (begin != offsets.begin() && sql[begin[-1]] == '(') extend_left();
    }
    auto right = span.End();
    while (depth && end != offsets.end() && sql[*end] == ')') {
        right = *end + 1;
        --depth;
        ++end;
    }
    // For (t).m AT (...) the field node can cover only t).m. Retain any
    // surrounding function parentheses and the projection's own alias.
    if (!projection_star) return QueryLocation(*begin, right - *begin);
    while (begin != offsets.begin() && end != offsets.end() && sql[begin[-1]] == '(' && sql[*end] == ')') {
        // DISTINCT ON owns the outer parentheses around its key list.
        if (begin - offsets.begin() >= 2) {
            auto previous = begin[-2];
            if ((StringUtil::CIEquals(sql.substr(previous, 2), "on") && IsBoundaryChar(sql[previous + 2])) ||
                StringUtil::CIEquals(sql.substr(previous, 11), "struct_pack")) break;
        }
        extend_left();
        ++end;
    }
    if (expression.HasAlias()) {
        // Consume the alias on its own side of the target. FROM can precede
        // the SELECT list, and the following clause need not be FROM at all.
        if (begin - offsets.begin() >= 2 && sql[begin[-1]] == ':') {
            begin -= 2;
        } else if (end != offsets.end()) {
            if (StringUtil::CIEquals(sql.substr(*end, 2), "as") && IsBoundaryChar(sql[*end + 2])) ++end;
            if (end != offsets.end()) ++end;
        }
    }
    auto limit = end == offsets.end() ? sql.size() : *end;
    while (limit > span.End() && std::isspace(static_cast<unsigned char>(sql[limit - 1]))) --limit;
    return QueryLocation(*begin, limit - *begin);
}

QueryLocation duckdb::NativeExpressionSpan(const ParsedExpression &expression, const string &sql) {
    return BalancedExpressionSpan(expression, sql, false);
}

QueryLocation duckdb::NativeProjectionSpan(const ParsedExpression &expression, const string &sql) {
    if (HasProjectionColumns(expression)) return {};
    return BalancedExpressionSpan(expression, sql, true);
}

static void SetStarInput(YardstickMeasureReference &slot, const ColumnRefExpression &column) {
    auto &names = column.ColumnNames();
    slot.column = safe_strdup(YsName(names.back()));
    if (names.size() > 1) slot.qualifier = safe_strdup(YsName(names[names.size() - 2]));
}

// Like a computed projection, expand the clause before rewriting its leaves.
// The next parse then sees ordinary column references in their original
// clause, including WHERE's row context and ORDER BY's grouped context.
enum class StarClause { WHERE, ORDER, DISTINCT_ON };

static void ExpandClauseColumns(const SelectNode &owner, const ParsedExpression &target, const string &sql,
                                vector<YardstickMeasureReference> &references, StarClause clause, const OrderByNode *order) {
    auto probe = owner.Copy();
    auto &layout = probe->Cast<SelectNode>();
    layout.groups = GroupByNode();
    layout.where_clause.reset();
    layout.having.reset();
    layout.qualify.reset();
    layout.modifiers.clear();
    layout.aggregate_handling = AggregateHandling::STANDARD_HANDLING;
    // DuckDB represents ORDER BY ALL with a synthetic, unlocated star.
    // Its ordinals refer to the output of SELECT, not to the FROM layout.
    bool all = order && target.GetExpressionClass() == ExpressionClass::STAR && !target.GetQueryLocation().IsValid();
    QueryLocation span;
    if (all) {
        idx_t depth = 0;
        bool order_token = false, order_by = false;
        for (auto &token : Parser::Tokenize(sql)) {
            if (token.type == SimplifiedTokenType::SIMPLIFIED_TOKEN_COMMENT) continue;
            if (sql[token.start] == '(') ++depth;
            if (sql[token.start] == ')' && depth) --depth;
            if (depth) continue;
            if (order_by && StringUtil::CIEquals(sql.substr(token.start, 3), "all")) {
                span = QueryLocation(token.start, 3);
                break;
            }
            order_by = order_token && StringUtil::CIEquals(sql.substr(token.start, 2), "by");
            order_token = StringUtil::CIEquals(sql.substr(token.start, 5), "order");
        }
        if (!span.IsValid()) return;
        ExpandNativeMeasureProjectionStars(layout);
    } else {
        layout.select_list.clear();
        layout.select_list.push_back(target.Copy());
        if (target.GetExpressionClass() == ExpressionClass::STAR || FilteredStar(target)) {
            ExpandNativeMeasureProjectionStars(layout);
        } else {
            ExpandComputedColumns(layout, owner, target);
        }
        span = BalancedExpressionSpan(target, sql, true);
    }
    auto append = [&]() -> YardstickMeasureReference & {
        references.emplace_back();
        auto &slot = references.back();
        slot.star = true;
        slot.start_pos = span.Start();
        slot.end_pos = span.End();
        return slot;
    };
    vector<string> parts;
    for (auto &expr : layout.select_list) {
        if (all) {
            if (expr->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                SetStarInput(append(), expr->Cast<ColumnRefExpression>());
            }
            expr = ConstantExpression::FromValue(Value::INTEGER(parts.size() + 1));
        } else {
            ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(*expr, [&](const ColumnRefExpression &column) {
                SetStarInput(append(), column);
            });
        }
        expr->ClearAlias();
        if (clause == StarClause::WHERE) {
            parts.push_back("(" + expr->ToString() + ")");
        } else if (order && &expr != &layout.select_list.back()) {
            parts.push_back(OrderByNode(order->type, order->null_order, std::move(expr)).ToString());
        } else {
            // The source text after the span includes the final direction.
            parts.push_back(expr->ToString());
        }
    }
    append().replacement = safe_strdup(StringUtil::Join(parts, clause == StarClause::WHERE ? " AND " : ", ") + " ");
}

// Alias inlining happens before DuckDB can apply its own side-effect
// check. Inspect scalar calls at the definition, including expanded macros.
static bool AliasMayHaveSideEffects(const ParsedExpression &alias, SelectNode &owner,
                                    const vector<unique_ptr<ParsedExpression>> &modifier_values) {
    auto &context = *CurrentNativeYardstickClientContext();
    bool unsafe = false;
    auto check_plan = [&](const ParsedExpression &expr) {
        SelectNode probe;
        probe.select_list.push_back(expr.Copy());
        probe.from_table = owner.from_table->Copy();
        try {
            unsafe = NativeReplayIsVolatile(probe, {&owner});
        } catch (const std::exception &) {
            unsafe = true;
        }
    };
    std::function<void(const ParsedExpression &)> visit = [&](const ParsedExpression &expr) {
        if (unsafe) return;
        ParsedExpressionIterator::EnumerateChildren(expr, visit);
        if (unsafe) return;
        if (expr.GetExpressionClass() == ExpressionClass::SUBQUERY) {
            // The text of a subquery hides volatile inputs behind views
            // and table macros. Bind in its original correlation scope.
            check_plan(expr);
            return;
        }
        if (expr.GetExpressionClass() != ExpressionClass::FUNCTION) return;
        auto &fn = expr.Cast<FunctionExpression>();
        if (YsFuncName(fn) == "__yardstick_at") {
            auto suffix = fn.GetQueryLocation();
            for (auto &value : modifier_values) {
                auto span = value->GetQueryLocation();
                if (suffix.IsValid() && span.IsValid() && span.Start() >= suffix.Start() && span.End() <= suffix.End()) {
                    visit(*value);
                }
            }
            return;
        }
        auto entry = Catalog::GetEntry(context, EntryLookupInfo(CatalogType::SCALAR_FUNCTION_ENTRY, fn.GetQualifiedName()),
                                       OnEntryNotFound::RETURN_NULL);
        if (!entry) return;
        if (entry->type == CatalogType::SCALAR_FUNCTION_ENTRY) {
            for (auto &overload : entry->Cast<ScalarFunctionCatalogEntry>().functions.functions) {
                unsafe |= overload->GetStability() == FunctionStability::VOLATILE;
            }
        } else if (entry->type == CatalogType::MACRO_ENTRY) {
            check_plan(fn);
        }
    };
    visit(alias);
    return unsafe;
}

static SelectNode *ImplicitJoinProjection(TableRef &ref) {
    if (ref.type != TableReferenceType::SUBQUERY) return nullptr;
    auto &node = *ref.Cast<SubqueryRef>().subquery->node;
    if (node.type != QueryNodeType::SELECT_NODE) return nullptr;
    auto &input = node.Cast<SelectNode>();
    if (!input.from_table || input.from_table->type != TableReferenceType::JOIN || input.select_list.size() != 1 ||
        input.select_list[0]->GetExpressionClass() != ExpressionClass::STAR ||
        input.select_list[0]->GetQueryLocation().IsValid()) return nullptr;
    return &input;
}

// These forms need a distinct evaluation stage. If left for DuckDB to
// bind directly they can aggregate the NULL placeholder or lose a modifier.
static string UnsupportedMeasureContext(SelectNode &select, const std::vector<YardstickTableRef> &sources,
                                        const MeasureInputBindings &bindings,
                                        const std::unordered_set<string> &input_columns,
                                        const std::unordered_set<string> &grouped_inputs,
                                        const std::unordered_set<string> &cte_names,
                                        const vector<unique_ptr<ParsedExpression>> &modifier_values) {
    string error;
    auto *visible_sources = &sources;
    constexpr auto bare = "A bare measure cannot be used as an aggregate or window input. "
                          "Evaluate it in a separate SELECT first.";
    constexpr auto group = "A measure cannot be used as a GROUP BY key. Evaluate it in a separate SELECT first.";
    constexpr auto join_input = "A measure cannot be used in JOIN ON. Evaluate it in a separate SELECT first.";
    std::unordered_set<string> qualifiers, repeated;
    std::unordered_map<string, const ParsedExpression *> aliases;
    std::unordered_map<string, const ParsedExpression *> clause_aliases;
    std::unordered_set<const ParsedExpression *> inlined_aliases;
    std::unordered_set<string> parameters;
    // ORDER BY alias reads the projected slot directly. An expression
    // around that alias instead needs the definition inlined again.
    std::unordered_set<const ParsedExpression *> order_keys;
    for (auto &modifier : select.modifiers) {
        if (modifier->type == ResultModifierType::ORDER_MODIFIER) {
            for (auto &key : modifier->Cast<OrderModifier>().orders) order_keys.insert(key.expression.get());
        }
    }
    for (auto &source : sources) {
        if (!source.table_name) continue;
        auto name = StringUtil::Lower(source.alias ? source.alias : source.table_name);
        if (!qualifiers.insert(name).second) repeated.insert(name);
    }
    auto row_input = [&](const ParsedExpression &expr, string &field) -> const ColumnRefExpression * {
        auto row = NativeRowReference(expr, field, select.from_table.get());
        if (!row) return nullptr;
        auto key = StringUtil::Lower(YsName(row->GetColumnName()));
        if (input_columns.count(key) || aliases.count(key) || parameters.count(key)) return nullptr;
        return row;
    };
    auto simple_operand = [&](const ParsedExpression &expr) {
        string field;
        return expr.GetExpressionClass() == ExpressionClass::COLUMN_REF || (row_input(expr, field) && !field.empty());
    };
    std::function<void(const ParsedExpression &, const char *, bool)> visit =
        [&](const ParsedExpression &expr, const char *unsupported, bool inside_measure) {
        if (!error.empty()) return;
        auto kind = expr.GetExpressionClass();
        // Some contexts (correlated aggregate inputs and ON) are checked
        // before a rewrite can normalize a row to individual columns.
        if (unsupported) {
            string field;
            if (auto row = row_input(expr, field)) {
                auto &name = row->GetColumnName();
                if (!field.empty()) {
                    visit(ColumnRefExpression(Identifier(field), name), unsupported, inside_measure);
                    return;
                }
                for (auto &input : bindings.qualified) {
                    if (input.size() < 2 || input[input.size() - 2] != name) continue;
                    visit(ColumnRefExpression(input.back(), name), unsupported, inside_measure);
                }
            }
        }
        if (kind == ExpressionClass::COLUMN_REF) {
            auto &names = expr.Cast<ColumnRefExpression>().ColumnNames();
            auto name = StringUtil::Lower(YsName(names.front()));
            if (bindings.IsLambdaParameter(names, parameters)) return;
            auto &visible = inside_measure || unsupported || clause_aliases.empty() ||
                            grouped_inputs.count(name) ? aliases : clause_aliases;
            if (names.size() == 1 && visible.count(name) && !order_keys.count(&expr) &&
                inlined_aliases.count(visible.at(name)) &&
                AliasMayHaveSideEffects(*visible.at(name), select, modifier_values)) {
                error = "Cannot reuse a volatile or unproven SELECT alias: " + name;
                return;
            }
            if (unsupported && names.size() == 1 && aliases.count(name)) {
                auto projection = aliases.at(name);
                // Only earlier aliases are visible from the projection.
                aliases.erase(name);
                visit(*projection, unsupported, inside_measure);
                aliases[name] = projection;
                return;
            }
            if (!bindings.CanRewrite(names)) {
                if (inside_measure) {
                    error = names.size() == 1 ? "Ambiguous reference to column " + expr.ToString()
                                              : "Invalid qualified measure reference " + expr.ToString();
                }
                return;
            }
            if (!unsupported && repeated.empty()) return;
            for (auto &source : *visible_sources) {
                if (source.is_subquery || !source.table_name) continue;
                auto alias = source.alias ? source.alias : source.table_name;
                if (names.size() > 1 && !StringUtil::CIEquals(YsName(names[names.size() - 2]), alias)) continue;
                if (yardstick_is_measure_column(source.table_name, YsName(names.back()).c_str())) {
                    // Correlated SQL addresses its outer source by relation
                    // name. Schema qualification alone cannot distinguish two
                    // bindings with the same name once those SQL aliases exist.
                    if (repeated.count(StringUtil::Lower(alias))) {
                        error = "Use distinct relation aliases to evaluate measure " + expr.ToString();
                    } else if (unsupported) {
                        error = unsupported;
                    }
                    return;
                }
            }
            return;
        }
        if (kind == ExpressionClass::SUBQUERY) {
            auto nested = expr.Copy();
            NativeSubqueryDimensions(*nested, select, {}, true, true,
                [&](const ParsedExpression &capture, bool aggregate_input) {
                    visit(capture, aggregate_input ? bare : unsupported, inside_measure);
                });
        }
        if (kind == ExpressionClass::LAMBDA) {
            auto &lambda = expr.Cast<LambdaExpression>();
            if (YsIsKeywordLambda(lambda)) {
                auto saved = parameters;
                string message;
                for (auto &parameter : lambda.ExtractColumnRefExpressions(message)) {
                    auto &column = parameter.get().Cast<ColumnRefExpression>();
                    parameters.insert(StringUtil::Lower(YsName(column.GetColumnName())));
                }
                visit(lambda.Right(), unsupported, inside_measure);
                parameters = std::move(saved);
                return;
            }
        }
        constexpr auto compound = "Decorated AGGREGATE requires a single measure column. "
                                  "Apply the decoration to each measure separately.";
        constexpr auto nested = "Nested AGGREGATE calls are unsupported. Use a separate SELECT for each stage.";
        if (kind == ExpressionClass::WINDOW) {
            auto &window = expr.Cast<WindowExpression>();
            bool measure = StringUtil::CIEquals(YsName(window.FunctionName()), "aggregate") &&
                           window.GetArguments().size() == 1;
            ParsedExpressionIterator::EnumerateChildren(expr, [&](const ParsedExpression &value) {
                bool operand = measure && &value == &window.GetArguments()[0].GetExpression();
                bool simple = simple_operand(value);
                visit(value, operand ? (simple ? nullptr : compound) : bare, operand);
            });
            return;
        }
        if (kind == ExpressionClass::FUNCTION) {
            auto &fn = expr.Cast<FunctionExpression>();
            auto &name = YsFuncName(fn);
            if (StringUtil::CIEquals(name, "aggregate") && fn.GetArguments().size() == 1) {
                auto &value = fn.GetArguments()[0].GetExpression();
                bool decorated = fn.Distinct() || fn.Filter() || fn.ExportState() ||
                                 (fn.OrderBy() && !fn.OrderBy()->orders.empty());
                // An explicit AGGREGATE has its own lowering path in ON.
                auto reason = inside_measure ? nested :
                    (decorated && !simple_operand(value) ? compound :
                     unsupported == join_input ? nullptr : unsupported);
                ParsedExpressionIterator::EnumerateChildren(expr, [&](const ParsedExpression &child) {
                    bool operand = &child == &value;
                    visit(child, operand ? reason : bare, operand);
                });
                return;
            }
            if (IsYardstickAggregate(fn)) {
                ParsedExpressionIterator::EnumerateChildren(expr, [&](const ParsedExpression &child) {
                    visit(child, bare, inside_measure);
                });
                return;
            }
        }
        ParsedExpressionIterator::EnumerateChildren(expr, [&](const ParsedExpression &child) {
            visit(child, unsupported, inside_measure);
        });
    };
    // ON runs before there is a grouped measure context. Do not let a
    // virtual input bind to the view's physical NULL placeholder.
    std::function<void(TableRef &)> check_join = [&](TableRef &input) {
        if (auto *projection = ImplicitJoinProjection(input)) {
            check_join(*projection->from_table);
            return;
        }
        if (input.type != TableReferenceType::JOIN) return;
        auto &join = input.Cast<JoinRef>();
        check_join(*join.left);
        check_join(*join.right);
        if (!join.condition && join.using_columns.empty() && join.ref_type != JoinRefType::NATURAL) return;
        // NATURAL chooses only names exposed by both inputs. Other measure
        // columns in the projection remain valid outputs of the join.
        auto keys = join.using_columns;
        if (join.ref_type == JoinRefType::NATURAL) {
            auto left = JoinInputLayout(*join.left, select);
            auto right = JoinInputLayout(*join.right, select);
            for (auto &name : left.names) {
                if (std::find(right.names.begin(), right.names.end(), name) != right.names.end()) keys.push_back(name);
            }
        }
        // ON sees the original inputs even if SEMI/ANTI or an alias
        // hides those bindings from the projection.
        std::vector<YardstickTableRef> inputs;
        if (&input != select.from_table.get() || join.type == JoinType::SEMI || join.type == JoinType::ANTI) {
            CollectTablesFromTableRef(join.left.get(), inputs, &cte_names);
            CollectTablesFromTableRef(join.right.get(), inputs, &cte_names);
            visible_sources = &inputs;
        }
        if (join.condition) visit(*join.condition, join_input, false);
        for (auto &key : keys) {
            for (auto &source : *visible_sources) {
                if (!source.is_subquery && source.table_name && yardstick_is_measure_column(source.table_name, YsName(key).c_str())) {
                    error = "A measure cannot be used as a USING or NATURAL join key. Evaluate it in a separate SELECT first.";
                    break;
                }
            }
        }
        visible_sources = &sources;
        for (auto &input : inputs) {
            free(const_cast<char *>(input.table_name));
            free(const_cast<char *>(input.alias));
        }
    };
    if (select.from_table) check_join(*select.from_table);
    for (auto &expr : select.select_list) {
        visit(*expr, nullptr, false);
        if (!expr->HasAlias()) continue;
        // Ordinary scalar aliases stay in DuckDB's own alias namespace.
        // Only expressions containing a lowered subquery can be copied.
        bool inlined = expr->HasSubquery() || ExpressionContainsMeasureRef(expr.get());
        ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(*expr, [&](const ColumnRefExpression &column) {
            if (inlined) return;
            auto name = StringUtil::Lower(YsName(column.GetColumnName()));
            if (!column.IsQualified() && aliases.count(name) && inlined_aliases.count(aliases.at(name))) {
                inlined = true;
                return;
            }
            for (auto &source : sources) {
                if (source.is_subquery || !source.table_name) continue;
                auto qualifier = source.alias ? source.alias : source.table_name;
                if (column.IsQualified() && !StringUtil::CIEquals(YsTableQualifier(column), qualifier)) continue;
                if (yardstick_is_measure_column(source.table_name, name.c_str())) inlined = true;
            }
        });
        if (inlined) inlined_aliases.insert(expr.get());
        auto name = StringUtil::Lower(YsName(expr->GetAlias()));
        if (!input_columns.count(name)) aliases[name] = expr.get();
    }
    for (auto &expr : select.groups.group_expressions) {
        auto key = ResolveGroupingDimension(select, *expr, input_columns);
        visit(*key, group, false);
    }
    if (select.where_clause) visit(*select.where_clause, nullptr, false);
    for (auto &expr : select.select_list) {
        if (expr->HasAlias()) clause_aliases[StringUtil::Lower(YsName(expr->GetAlias()))] = expr.get();
    }
    if (select.having) visit(*select.having, nullptr, false);
    if (select.qualify) visit(*select.qualify, nullptr, false);
    ParsedExpressionIterator::EnumerateQueryNodeModifiers(select,
        [&](unique_ptr<ParsedExpression> &expr) { visit(*expr, nullptr, false); });
    return error;
}

// Distribute a compound context over the measure leaves of its expression.
// A suffix belongs to the AST operand, not to adjacent operators or siblings.
// Keep edits conditional on column resolution in the caller's lexical scope.
struct MeasureExpressionEdits {
    const string &sql;
    vector<YardstickMeasureReference> &edits;
    const MeasureInputBindings &bindings;
    const std::unordered_set<string> &input_columns;
    bool in_where = false;
    bool aggregate_argument = false;
    bool clause_keys = false;
    std::unordered_set<string> grouping_inputs;
    std::unordered_set<string> aliases;
    SelectNode *outer = nullptr;
    std::unordered_map<string, ParsedExpression *> projections;
    std::unordered_set<string> lambda_parameters;
    QueryLocation lambda_call;
    const vector<unique_ptr<ParsedExpression>> *modifier_values = nullptr;
    string error;
    const NestedExpressionScope *nested_scope = nullptr;
    std::unordered_map<string, std::unordered_set<string>> shadowed_owners;
    std::unordered_set<string> shadowed_names;
    std::map<idx_t, pair<idx_t, string>> qualifications;

    // Delay an alias substitution until one of its inputs resolves as a
    // measure. The second parse evaluates those inputs in the consuming
    // clause's context, before an enclosing AT or AGGREGATE is distributed.
    void ExpandAlias(ParsedExpression &projection, QueryLocation target) {
        // Child field edits may include opening parentheses and comments
        // omitted from the AST's source range. Use the same origin here.
        auto span = BalancedExpressionSpan(projection, sql, false);
        if (!span.IsValid()) return;
        auto first = edits.size();
        MeasureExpressionEdits inputs {sql, edits, bindings, input_columns};
        inputs.in_where = true;
        inputs.outer = outer;
        inputs.shadowed_names = shadowed_names;
        inputs.shadowed_names.insert(lambda_parameters.begin(), lambda_parameters.end());
        if (nested_scope) {
            inputs.shadowed_names.insert(nested_scope->aliases.begin(), nested_scope->aliases.end());
            inputs.shadowed_names.insert(nested_scope->shadowed.begin(), nested_scope->shadowed.end());
        }
        inputs.modifier_values = modifier_values;
        // SELECT expressions may refer to earlier aliases, but an input
        // column with the same name wins. Earlier spans also prevent cycles.
        for (auto &entry : projections) {
            auto location = entry.second->GetQueryLocation();
            if (!input_columns.count(entry.first) && location.IsValid() && location.End() <= span.Start()) {
                inputs.projections.insert(entry);
            }
        }
        inputs.Visit(projection);
        if (!inputs.error.empty()) error = inputs.error;
        auto body = MeasureExpressionSQL(sql, span);
        auto prefix = body.find(sql.substr(span.Start(), span.length));
        auto nested = std::move(inputs.qualifications);
        for (idx_t i = first; i < edits.size(); ++i) {
            auto &edit = edits[i];
            if (edit.expand_alias) nested.emplace(edit.start_pos, make_pair(edit.end_pos, string(edit.replacement)));
        }
        for (auto it = nested.rbegin(); it != nested.rend(); ++it) {
            body.replace(prefix + it->first - span.Start(), it->second.first - it->first, it->second.second);
        }
        for (idx_t i = first; i < edits.size(); ++i) {
            auto &edit = edits[i];
            free(const_cast<char *>(edit.replacement));
            edit.start_pos = target.Start();
            edit.end_pos = target.End();
            edit.replacement = safe_strdup("(" + body + ")");
            edit.expand_alias = true;
        }
    }

    // A forwarded measure remains a placeholder in the projection. Resolve
    // its clause references against the original input, including bound star
    // slots with no source span and aliases that swap two input names.
    void ExpandForwardedKey(const ParsedExpression &projection, QueryLocation target) {
        if (projection.GetExpressionClass() != ExpressionClass::COLUMN_REF ||
            !target.IsValid() || !target.length || target.End() > sql.size()) return;
        auto &column = projection.Cast<ColumnRefExpression>();
        if (!bindings.CanRewrite(column.ColumnNames())) return;
        auto qualifier = bindings.ColumnQualifier(column);
        auto source = qualifier ? ColumnRefExpression(column.GetColumnName(), *qualifier).ToString() : column.ToString();
        edits.emplace_back();
        auto &edit = edits.back();
        SetStarInput(edit, column);
        edit.start_pos = target.Start();
        edit.end_pos = target.End();
        edit.replacement = safe_strdup(source);
        edit.expand_alias = true;
    }

    void ExpandColumnAlias(const ColumnRefExpression &column, bool direct_only = false) {
        auto location = column.GetQueryLocation();
        if (!location.IsValid() || !location.length || column.IsQualified()) return;
        auto name = StringUtil::Lower(YsName(column.GetColumnName()));
        // Capturing this expression inside another SELECT or lambda does
        // not change a grouped input into a reference to its output alias.
        if (!direct_only && clause_keys && grouping_inputs.count(name)) return;
        // AT shifts the clause expression, including references to output
        // aliases. An explicit AGGREGATE argument prefers an input column.
        if (aggregate_argument && input_columns.count(name)) return;
        auto alias = projections.find(name);
        if (alias == projections.end()) return;
        if (direct_only) ExpandForwardedKey(*alias->second, location);
        else ExpandAlias(*alias->second, location);
    }

    void ExpandOrderKey(ParsedExpression &key) {
        if (key.GetExpressionClass() == ExpressionClass::COLUMN_REF) {
            // A direct ORDER BY alias wins even when a grouped input
            // would take precedence within a larger expression.
            auto &column = key.Cast<ColumnRefExpression>();
            if (grouping_inputs.count(StringUtil::Lower(YsName(column.GetColumnName())))) ExpandColumnAlias(column, true);
            return;
        }
        if (key.GetExpressionClass() != ExpressionClass::CONSTANT || !outer) return;
        auto value = YsConstantValue(key.Cast<ConstantExpression>());
        if (value.IsNull() || !value.type().IsIntegral()) return;
        auto ordinal = value.GetValue<int64_t>();
        if (ordinal <= 0) return;
        auto layout = outer;
        unique_ptr<QueryNode> expanded;
        if (std::any_of(outer->select_list.begin(), outer->select_list.end(), [](const auto &item) {
                return item->GetExpressionClass() == ExpressionClass::STAR;
            })) {
            if (!CurrentNativeYardstickClientContext()) return;
            expanded = outer->Copy();
            layout = &expanded->Cast<SelectNode>();
            ExpandNativeMeasureProjectionStars(*layout);
        }
        if (idx_t(ordinal) > layout->select_list.size()) return;
        ExpandForwardedKey(*layout->select_list[ordinal - 1], key.GetQueryLocation());
    }

    bool IsOuterCapture(const ColumnRefExpression &column) const {
        if (!outer) return false;
        if (!column.IsQualified()) {
            if (!CurrentNativeYardstickClientContext() &&
                outer->from_table->type != TableReferenceType::EMPTY_FROM) return false;
            auto name = StringUtil::Lower(YsName(column.GetColumnName()));
            return !input_columns.count(name) && !projections.count(name);
        }
        std::unordered_set<string> qualifiers;
        NativeRelationQualifiers(*outer->from_table, qualifiers);
        return !qualifiers.count(StringUtil::Lower(YsTableQualifier(column)));
    }

    void Add(const ColumnRefExpression &column, idx_t start, idx_t end, const string *replacement) {
        auto &names = column.ColumnNames();
        if (!bindings.CanRewrite(names) || end > sql.size() || start >= end) return;
        // Bind the alias definition in its original scope before moving it
        // past a lambda parameter or an inner FROM with the same column name.
        if (shadowed_names.count(StringUtil::Lower(YsName(names.front()))) && column.GetQueryLocation().IsValid()) {
            auto location = column.GetQueryLocation();
            auto qualifier = bindings.ColumnQualifier(column);
            if (column.IsQualified() || (qualifier && shadowed_names.count(StringUtil::Lower(YsName(*qualifier))))) {
                error = "Cannot expand a measure alias past a shadowed relation: " + column.ToString();
            } else if (qualifier) {
                auto qualified = ColumnRefExpression(column.GetColumnName(), *qualifier).ToString();
                qualifications.emplace(location.Start(), make_pair(location.End(), std::move(qualified)));
            }
        }
        if (!replacement && names.size() == 1 && aliases.count(StringUtil::Lower(YsName(names.back())))) return;
        YardstickMeasureReference edit {};
        edit.column = safe_strdup(YsName(names.back()));
        if (names.size() > 1) edit.qualifier = safe_strdup(YsName(names[names.size() - 2]));
        edit.start_pos = start;
        edit.end_pos = end;
        edit.replacement = replacement ? safe_strdup(*replacement) : nullptr;
        edit.in_where = in_where;
        edit.outer_capture = IsOuterCapture(column);
        if (nested_scope && !column.IsQualified() && !edit.outer_capture) {
            auto owner = bindings.ColumnQualifier(column);
            if (owner && nested_scope->shadowed.count(StringUtil::Lower(YsName(*owner)))) {
                shadowed_owners[StringUtil::Lower(YsName(*owner))].insert(YsName(column.GetColumnName()));
            }
        }
        if (lambda_call.IsValid()) {
            edit.lambda_start = lambda_call.Start();
            edit.lambda_end = lambda_call.End();
        }
        edits.push_back(edit);
    }

    // DuckDB can also bind a table alias as a struct. A literal field
    // selection has the grain of that column alone. Materializing the whole
    // struct, on the other hand, projects every column of the relation.
    bool ExpandRow(const ParsedExpression &expression, bool projection = false) {
        string field;
        auto reference = NativeRowReference(expression, field, outer ? outer->from_table.get() : nullptr);
        if (!reference) return false;
        auto &column = *reference;
        auto &name = column.GetColumnName();
        auto key = StringUtil::Lower(YsName(name));
        if (input_columns.count(key) || projections.count(key) || lambda_parameters.count(key)) return false;
        auto span = BalancedExpressionSpan(expression, sql, projection && !expression.HasAlias());
        if (!span.IsValid()) return false;
        auto text = field.empty() ? "struct_pack(*columns(" + column.ToString() + ".*))"
                                  : ColumnRefExpression(Identifier(field), name).ToString();
        if (projection && !expression.HasAlias()) text += " AS " + ColumnRefExpression(expression.GetName()).ToString();
        bool matched = false;
        for (auto &input : bindings.qualified) {
            if (input.size() < 2 || input[input.size() - 2] != name) continue;
            // Normalize dimensions as well as measures when this relation
            // supplies a measure, so grouping uses the same qualified keys.
            edits.emplace_back();
            auto &edit = edits.back();
            edit.expand_alias = true;
            edit.column = safe_strdup(YsName(input.back()));
            edit.qualifier = safe_strdup(YsName(name));
            edit.start_pos = span.Start();
            edit.end_pos = span.End();
            edit.replacement = safe_strdup(text);
            matched = true;
        }
        return matched;
    }

    // Star probes, grouping keys and decorated calls have separate lowering
    // paths. Normalize their row references before those paths bind columns.
    void ExpandRowInputs(ParsedExpression &expression) {
        if (ExpandRow(expression)) return;
        if (expression.GetExpressionClass() == ExpressionClass::STAR) {
            for (auto &entry : expression.Cast<StarExpression>().ReplaceListMutable()) {
                ExpandRowInputs(*entry.second);
            }
            return;
        }
        if (expression.GetExpressionClass() == ExpressionClass::LAMBDA) {
            auto &lambda = expression.Cast<LambdaExpression>();
            if (YsIsKeywordLambda(lambda)) {
                auto saved = lambda_parameters;
                string message;
                for (auto &parameter : lambda.ExtractColumnRefExpressions(message)) {
                    auto &column = parameter.get().Cast<ColumnRefExpression>();
                    lambda_parameters.insert(StringUtil::Lower(YsName(column.GetColumnName())));
                }
                ExpandRowInputs(*YsLambdaBody(lambda));
                lambda_parameters = std::move(saved);
                return;
            }
        }
        ParsedExpressionIterator::EnumerateChildren(expression, [&](ParsedExpression &child) {
            ExpandRowInputs(child);
        });
    }

    // Replacing one leaf changes DuckDB's default name for the entire
    // expression. Insert the name before lowering only if a dependency
    // actually resolves to a measure. Ordinary projections stay untouched.
    void PreserveProjectionName(const ParsedExpression &expression, idx_t first) {
        if (expression.HasAlias() || first == edits.size()) return;
        auto span = BalancedExpressionSpan(expression, sql, true);
        if (!span.IsValid()) return;
        auto name = expression.GetName();
        if (YsName(name).find("__yardstick_at") != string::npos) {
            name = Identifier(sql.substr(span.Start(), span.length));
        }
        auto alias = " AS " + ColumnRefExpression(name).ToString();
        auto end = edits.size();
        for (idx_t i = first; i < end; ++i) {
            if (!edits[i].column) continue;
            auto &edit = edits.emplace_back();
            edit.expand_alias = true;
            edit.column = safe_strdup(edits[i].column);
            if (edits[i].qualifier) edit.qualifier = safe_strdup(edits[i].qualifier);
            edit.start_pos = edit.end_pos = span.End();
            edit.replacement = safe_strdup(alias);
        }
    }

    // Keep the complete call, including AT shorthand, opaque while a
    // child SELECT lowers its own measures. The owner will reparse it.
    void RecordCaptureSpan(idx_t first, const ParsedExpression &call) {
        QueryLocation span;
        idx_t start = 0;
        for (idx_t i = first; i < edits.size(); ++i) {
            auto &edit = edits[i];
            if (!edit.outer_capture || edit.expand_alias || !edit.replacement || !*edit.replacement) continue;
            if (!span.IsValid()) {
                span = MeasureExpressionSpan(call, sql.size());
                if (!span.IsValid()) return;
                start = span.Start();
                idx_t missing;
                MeasureExpressionSQL(sql, span, &missing);
                if (missing) {
                    auto tokens = Parser::Tokenize(sql.substr(0, start));
                    for (auto it = tokens.rbegin(); it != tokens.rend() && missing; ++it) {
                        if (it->type == SimplifiedTokenType::SIMPLIFIED_TOKEN_COMMENT) continue;
                        if (sql[it->start] != '(') break;
                        start = it->start;
                        --missing;
                    }
                    if (missing) throw ParserException("Cannot determine the outer measure call's source range");
                }
            }
            edit.start_pos = start;
            edit.end_pos = span.End();
        }
    }

    // DuckDB permits earlier scalar aliases in FILTER and argument ORDER
    // BY. Expand them before the decoration moves to a different FROM.
    unique_ptr<ParsedExpression> DecorationAlias(ParsedExpression &projection) {
        if (projection.HasSubquery() || projection.IsWindow() || ExpressionContainsAggregate(projection) ||
            ExpressionContainsMeasureRef(&projection) ||
            (CurrentNativeYardstickClientContext() && AliasMayHaveSideEffects(projection, *outer, *modifier_values))) {
            error = "AGGREGATE decorations require a non-volatile scalar SELECT alias";
            return nullptr;
        }
        auto value = projection.Copy();
        value->ClearAlias();
        auto before = projection.GetQueryLocation();
        using Names = std::unordered_set<string>;
        std::function<void(unique_ptr<ParsedExpression> &, const Names &)> bind;
        bind = [&](unique_ptr<ParsedExpression> &node, const Names &parameters) {
            if (node->GetExpressionClass() == ExpressionClass::LAMBDA) {
                auto &lambda = node->Cast<LambdaExpression>();
                auto body = parameters;
                if (AddYardstickLambdaBindings(lambda, body)) return bind(lambda.RightMutable(), body);
            }
            if (node->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                auto &column = node->Cast<ColumnRefExpression>();
                auto name = StringUtil::Lower(YsName(column.GetColumnName()));
                if (column.IsQualified() || parameters.count(name)) return;
                if (auto qualifier = bindings.ColumnQualifier(column)) {
                    node = make_uniq<ColumnRefExpression>(column.GetColumnName(), *qualifier);
                } else if (projections.count(name) && before.IsValid()) {
                    auto &earlier = *projections.at(name);
                    auto loc = earlier.GetQueryLocation();
                    if (loc.IsValid() && loc.End() <= before.Start()) {
                        auto expanded = DecorationAlias(earlier);
                        if (expanded) node = std::move(expanded);
                    }
                }
                return;
            }
            ParsedExpressionIterator::EnumerateChildren(*node, [&](unique_ptr<ParsedExpression> &child) {
                bind(child, parameters);
            });
        };
        bind(value, {});
        return value;
    }

    // A correlated call still runs inside the child SELECT. Qualify its
    // local FILTER, ORDER BY and AT operands before recomputation introduces
    // a nearer FROM containing the same names.
    void BindDecorationInputs(FunctionExpression &function, bool at) {
        if (!outer || (!nested_scope && (at || projections.empty()))) return;
        auto *operand = &function.GetArguments()[0].GetExpression();
        while (operand->GetExpressionClass() == ExpressionClass::FUNCTION) {
            auto &fn = operand->Cast<FunctionExpression>();
            if (fn.GetArguments().size() != 1 ||
                (YsFuncName(fn) != "__yardstick_at" && !StringUtil::CIEquals(YsFuncName(fn), "aggregate"))) return;
            operand = &fn.GetArguments()[0].GetExpression();
        }
        if (operand->GetExpressionClass() != ExpressionClass::COLUMN_REF) return;
        auto &measure = operand->Cast<ColumnRefExpression>();
        std::unordered_set<string> parameters;
        std::function<void(const ParsedExpression &)> qualify = [&](const ParsedExpression &expr) {
            if (expr.GetExpressionClass() == ExpressionClass::SUBQUERY) {
                auto nested = expr.Copy();
                NativeSubqueryDimensions(*nested, *outer, {}, true, true,
                    [&](const ParsedExpression &capture, bool) { qualify(capture); });
            }
            if (expr.GetExpressionClass() == ExpressionClass::LAMBDA) {
                auto &lambda = expr.Cast<LambdaExpression>();
                auto saved = parameters;
                if (AddYardstickLambdaBindings(lambda, parameters)) {
                    qualify(lambda.Right());
                    parameters = std::move(saved);
                    return;
                }
            }
            if (expr.GetExpressionClass() == ExpressionClass::FUNCTION &&
                StringUtil::CIEquals(YsFuncName(expr.Cast<FunctionExpression>()), "current")) return;
            if (expr.GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                auto &column = expr.Cast<ColumnRefExpression>();
                auto location = column.GetQueryLocation();
                if (column.IsQualified() || !location.IsValid() || !location.length || location.End() > sql.size()) return;
                auto name = StringUtil::Lower(YsName(column.GetColumnName()));
                if (parameters.count(name)) return;
                string replacement;
                if (nested_scope && nested_scope->local_inputs.count(name)) {
                    auto &qualifier = nested_scope->local_inputs.at(name);
                    replacement = ColumnRefExpression(column.GetColumnName(), qualifier).ToString();
                } else if (!at && !input_columns.count(name) && projections.count(name)) {
                    auto value = DecorationAlias(*projections.at(name));
                    if (!value) return;
                    replacement = "(" + value->ToString() + ")";
                } else {
                    return;
                }
                auto &edit = edits.emplace_back();
                SetStarInput(edit, measure);
                edit.start_pos = location.Start();
                edit.end_pos = location.End();
                edit.replacement = safe_strdup(replacement);
                edit.expand_alias = true;
                return;
            }
            ParsedExpressionIterator::EnumerateChildren(expr, qualify);
        };
        if (at && modifier_values) {
            auto suffix = function.GetQueryLocation();
            for (auto &value : *modifier_values) {
                auto loc = value->GetQueryLocation();
                if (loc.IsValid() && loc.Start() >= suffix.Start() && loc.End() <= suffix.End()) qualify(*value);
            }
        } else {
            ParsedExpressionIterator::EnumerateChildren(function, [&](const ParsedExpression &expr) {
                if (&expr != operand) qualify(expr);
            });
        }
    }

    void Visit(ParsedExpression &expression, const string &suffix = {}, bool visible = false) {
        if (ExpandRow(expression)) return;
        auto location = expression.GetQueryLocation();
        switch (expression.GetExpressionClass()) {
        case ExpressionClass::COLUMN_REF: {
            if (!location.IsValid() || !location.length || location.End() > sql.size()) return;
            auto &column = expression.Cast<ColumnRefExpression>();
            auto &names = column.ColumnNames();
            if (bindings.IsLambdaParameter(names, lambda_parameters)) return;
            if (nested_scope && (nested_scope->aliases.count(StringUtil::Lower(YsName(names.front()))) ||
                (column.IsQualified() && nested_scope->shadowed.count(StringUtil::Lower(YsTableQualifier(column)))))) {
                return;
            }
            // Also record the underlying input for a second pass through
            // an alias such as m + 1 AS m.
            if (in_where || visible || !suffix.empty() || lambda_call.IsValid() || nested_scope) ExpandColumnAlias(column);
            else if (clause_keys && !grouping_inputs.count(StringUtil::Lower(YsName(names.back())))) {
                ExpandColumnAlias(column, true);
            }
            if (visible || !suffix.empty()) {
                auto replacement = "AGGREGATE(" + sql.substr(location.Start(), location.length) + ")" + suffix;
                Add(column, location.Start(), location.End(), &replacement);
            } else {
                Add(column, location.Start(), location.End(), nullptr);
            }
            return;
        }
        case ExpressionClass::SUBQUERY: {
            if (!lambda_parameters.empty()) {
                error = "Subqueries in lambda expressions are not supported";
                return;
            }
            // The IN/ANY left operand still belongs to this SELECT.
            if (auto *child = YsChild(expression.Cast<SubqueryExpression>())) Visit(*child, suffix, visible);
            if (outer) {
                NativeSubqueryDimensions(expression, *outer, [&](ParsedExpression &operand, const NestedExpressionScope &scope) {
                    auto saved = lambda_call;
                    auto nested = nested_scope;
                    nested_scope = &scope;
                    if (!saved.IsValid()) lambda_call = scope.lambda_call;
                    Visit(operand, suffix, visible);
                    lambda_call = saved;
                    nested_scope = nested;
                }, true, true);
            }
            return;
        }
        case ExpressionClass::WINDOW:
            ExpandRowInputs(expression);
            return;
        case ExpressionClass::LAMBDA: {
            auto &lambda = expression.Cast<LambdaExpression>();
            if (!YsIsKeywordLambda(lambda)) break;
            string error;
            auto parameters = lambda.ExtractColumnRefExpressions(error);
            if (!error.empty()) return;
            auto saved = lambda_parameters;
            for (auto &parameter : parameters) {
                auto &column = parameter.get().Cast<ColumnRefExpression>();
                lambda_parameters.insert(StringUtil::Lower(YsName(column.GetColumnName())));
            }
            Visit(*YsLambdaBody(lambda), suffix, visible);
            lambda_parameters = std::move(saved);
            return;
        }
        case ExpressionClass::FUNCTION: {
            auto &function = expression.Cast<FunctionExpression>();
            auto &name = YsFuncName(function);
            auto args = YsArgs(function);
            if (StringUtil::CIEquals(name, "struct_pack")) {
                // A scalar subquery has no implicit field label. Make it
                // explicit while the original column name is still known.
                for (auto &arg : function.GetArguments()) {
                    auto &value = arg.GetExpression();
                    if (arg.HasName() || value.GetExpressionClass() != ExpressionClass::COLUMN_REF) continue;
                    auto &column = value.Cast<ColumnRefExpression>();
                    auto span = BalancedExpressionSpan(column, sql, true);
                    if (!span.IsValid() || !span.length ||
                        bindings.IsLambdaParameter(column.ColumnNames(), lambda_parameters)) continue;
                    auto label = [&](const ColumnRefExpression &dependency) {
                        auto &edit = edits.emplace_back();
                        SetStarInput(edit, dependency);
                        edit.expand_alias = true;
                        edit.start_pos = span.Start();
                        edit.end_pos = span.End();
                        edit.replacement = safe_strdup(ColumnRefExpression(column.GetName()).ToString() +
                                                       " := " + column.ToString());
                    };
                    auto prior = projections.find(StringUtil::Lower(YsName(column.GetColumnName())));
                    if (!column.IsQualified() && prior != projections.end()) {
                        ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(*prior->second, label);
                    } else {
                        label(column);
                    }
                }
            }
            if (!lambda_call.IsValid() && location.IsValid() && location.length &&
                std::any_of(args.begin(), args.end(), [](const ParsedExpression *arg) {
                    return arg->GetExpressionClass() == ExpressionClass::LAMBDA;
                })) {
                // The capture wrapper encloses the whole call. A measure
                // in the list or seed must also bind outside its lambda.
                lambda_call = location;
                for (auto *arg : args) Visit(*arg, suffix, visible);
                lambda_call = QueryLocation();
                return;
            }
            bool at = name == "__yardstick_at";
            bool aggregate = StringUtil::CIEquals(name, "aggregate");
            if (aggregate && args.size() != 1) break; // DuckDB's list scalar function
            if (!at && !aggregate) {
                if (IsYardstickAggregate(function)) {
                    ExpandRowInputs(expression);
                    return;
                }
                break;
            }
            if (args.size() != 1 || !location.IsValid() || !location.length || location.End() > sql.size()) return;
            BindDecorationInputs(function, at);
            if (!lambda_parameters.empty()) {
                // Lifting a measure is safe only if its result is constant
                // across the elements. AT retains its values outside the AST.
                auto check_parameter = [&](const ColumnRefExpression &column) {
                    if (bindings.IsLambdaParameter(column.ColumnNames(), lambda_parameters)) {
                        error = "A measure call cannot depend on a lambda parameter";
                    }
                };
                ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(function, check_parameter);
                if (at && modifier_values) {
                    for (auto &value : *modifier_values) {
                        auto span = value->GetQueryLocation();
                        if (span.IsValid() && span.Start() >= location.Start() && span.End() <= location.End()) {
                            ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(*value, check_parameter);
                        }
                    }
                }
            }
            auto &operand = *args.front();
            if (aggregate && (function.Distinct() || function.Filter() || function.ExportState() ||
                              (function.OrderBy() && !function.OrderBy()->orders.empty()))) {
                ExpandRowInputs(expression);
            }
            // Leave a native call and its modifier chain intact. Only a
            // context around a larger expression needs distributing.
            if (at && suffix.empty() && !in_where && !lambda_call.IsValid()) {
                auto first = edits.size();
                auto *base = &operand;
                while (base->GetExpressionClass() == ExpressionClass::FUNCTION) {
                    auto &fn = base->Cast<FunctionExpression>();
                    auto children = YsArgs(fn);
                    if (children.size() != 1) break;
                    if (StringUtil::CIEquals(YsFuncName(fn), "aggregate") &&
                        children[0]->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                        Visit(*base);
                        RecordCaptureSpan(first, function);
                        return;
                    }
                    if (YsFuncName(fn) != "__yardstick_at") break;
                    base = children.front();
                }
                if (base->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                    Visit(*base, {}, true);
                    RecordCaptureSpan(first, function);
                    return;
                }
            }
            if (aggregate && operand.GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                auto &column = operand.Cast<ColumnRefExpression>();
                if (!input_columns.count(StringUtil::Lower(YsName(column.GetColumnName())))) ExpandColumnAlias(column);
                if (!suffix.empty() || in_where || lambda_call.IsValid() ||
                    IsOuterCapture(operand.Cast<ColumnRefExpression>())) {
                    auto replacement = sql.substr(location.Start(), location.length) + suffix;
                    Add(operand.Cast<ColumnRefExpression>(), location.Start(), location.End(), &replacement);
                }
                return;
            }
            auto start = location.Start();
            auto end = location.End();
            if (aggregate) {
                // Keep both grouping parentheses around a compound argument.
                if (function.Distinct() || function.Filter() || function.ExportState() ||
                    (function.OrderBy() && !function.OrderBy()->orders.empty())) return;
                end = start + name.size() + (sql[start] == '"' ? 2 : 0);
                auto open = SkipWhitespaceAndComments(sql, end);
                if (open >= sql.size() || sql[open] != '(') return;
            }
            idx_t first = edits.size();
            auto saved_argument = aggregate_argument;
            aggregate_argument |= aggregate;
            Visit(operand, at ? " " + sql.substr(start, end - start) + suffix : suffix, visible || aggregate);
            aggregate_argument = saved_argument;
            // The containing operator is consumed if any of its leaves resolves.
            auto last = edits.size();
            // Keep the original AT boundary until the caller has resolved
            // which of these references are measures. Only those operands
            // would otherwise independently execute the modifier.
            QueryLocation shared;
            if (at && last > first + 1 && outer && modifier_values && CurrentNativeYardstickClientContext()) {
                for (auto &value : *modifier_values) {
                    auto span = value->GetQueryLocation();
                    if (!span.IsValid() || span.Start() < start || span.End() > end) continue;
                    if (!AliasMayHaveSideEffects(*value, *outer, *modifier_values)) continue;
                    shared = MeasureExpressionSpan(operand, sql.size());
                    if (!shared.IsValid() || MeasureExpressionSQL(sql, shared) != sql.substr(shared.Start(), shared.length) ||
                        AliasMayHaveSideEffects(operand, *outer, *modifier_values)) {
                        error = "Cannot safely share a volatile AT across this compound expression";
                    }
                    break;
                }
            }
            for (idx_t i = first; i < last; i++) {
                if (edits[i].expand_alias || (edits[i].replacement && !*edits[i].replacement)) continue;
                if (shared.IsValid()) {
                    edits[i].volatile_start = shared.Start();
                    edits[i].volatile_end = shared.End();
                }
                YardstickMeasureReference remove {};
                remove.column = safe_strdup(edits[i].column);
                if (edits[i].qualifier) remove.qualifier = safe_strdup(edits[i].qualifier);
                remove.start_pos = start;
                remove.end_pos = end;
                remove.replacement = safe_strdup("");
                edits.push_back(remove);
            }
            RecordCaptureSpan(first, function);
            return;
        }
        default:
            break;
        }
        ParsedExpressionIterator::EnumerateChildren(expression, [&](ParsedExpression &child) {
            Visit(child, suffix, visible);
        });
    }
};

// DuckDB represents (a JOIN b ...) AS j as an implicit SELECT *. An alias
// must not restrict a bare measure or AT (ALL) to rows selected by the join.
// Resolve each output slot against the original join and lower that same
// join, retaining source spans for the caller's AGGREGATE and AT syntax.
// A correlated measure may be visible by name while its relation alias is
// hidden by the child's FROM. Give the owning relation a unique name before
// generating qualified group keys. Existing child references stay local.
static string IsolateCapturedOwner(SelectNode &owner, TableRef &ref, const string &sql,
                                   const vector<unique_ptr<ParsedExpression>> &modifier_values,
                                   const vector<unique_ptr<ParsedExpression>> &modifier_dimensions) {
    auto span = ref.query_location;
    if (!span.IsValid() || !span.length || span.End() > sql.size()) return {};
    auto alias = ref.alias.empty() ? YsBaseTableName(ref.Cast<BaseTableRef>()) : YsName(ref.alias);
    string fresh = "__ys_group_owner";
    auto reserved = StringUtil::Lower(sql);
    while (StringUtil::Contains(reserved, fresh)) fresh += "_";
    std::map<idx_t, pair<idx_t, string>> edits;
    if (ref.type == TableReferenceType::SUBQUERY) {
        // DuckDB's subquery span ends at the closing parenthesis, before
        // the optional AS, the alias and any column-name list.
        auto suffix = sql.substr(span.End());
        for (auto &token : Parser::Tokenize(suffix)) {
            if (token.type == SimplifiedTokenType::SIMPLIFIED_TOKEN_COMMENT) continue;
            if (token.type == SimplifiedTokenType::SIMPLIFIED_TOKEN_KEYWORD &&
                StringUtil::CIEquals(suffix.substr(token.start, 2), "as")) continue;
            auto start = span.End() + token.start;
            auto text = sql[start] == '"' ? "\"" + StringUtil::Replace(alias, "\"", "\"\"") + "\"" : alias;
            if (!StringUtil::CIEquals(sql.substr(start, text.size()), text)) return {};
            edits[start] = {start + text.size(), fresh};
            break;
        }
        if (edits.empty()) return {};
    } else {
        auto renamed = ref.Copy();
        renamed->alias = Identifier(fresh);
        edits[span.Start()] = {span.End(), renamed->ToString()};
    }
    auto visit = [&](ParsedExpression &expr) {
        ParsedExpressionIterator::VisitExpression<StarExpression>(expr, [&](const StarExpression &star) {
            auto location = star.GetQueryLocation();
            if (star.RelationName().empty() || !StringUtil::CIEquals(YsName(star.RelationName()), alias) ||
                !location.IsValid() || location.End() > sql.size()) return;
            auto original = sql.substr(location.Start(), location.length);
            for (auto &token : Parser::Tokenize(original)) {
                if (original[token.start] != '.') continue;
                edits[location.Start()] = {location.Start() + token.start, fresh};
                break;
            }
        });
        NativeSubqueryDimensions(expr, owner, [&](ParsedExpression &operand, const NestedExpressionScope &scope) {
            if (scope.shadowed.count(StringUtil::Lower(alias))) return;
            ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(operand, [&](const ColumnRefExpression &column) {
                auto location = column.GetQueryLocation();
                if (!column.IsQualified() || !StringUtil::CIEquals(YsTableQualifier(column), alias) ||
                    !location.IsValid() || location.End() > sql.size()) return;
                auto name = ColumnRefExpression(column.GetColumnName(), Identifier(fresh)).ToString();
                edits[location.Start()] = {location.End(), std::move(name)};
            });
        }, false, true);
    };
    ParsedExpressionIterator::EnumerateQueryNodeChildren(owner,
        [&](unique_ptr<ParsedExpression> &expr) { visit(*expr); });
    for (auto &expr : modifier_values) visit(*expr);
    for (auto &expr : modifier_dimensions) visit(*expr);
    // The private owner is only a binding detail. An enclosing SELECT can
    // refer to the original DuckDB name of a computed projection.
    for (auto &expr : owner.select_list) {
        if (expr->HasAlias() || expr->GetExpressionClass() == ExpressionClass::COLUMN_REF ||
            expr->GetExpressionClass() == ExpressionClass::STAR || FilteredStar(*expr)) continue;
        auto output = NativeProjectionSpan(*expr, sql);
        if (!output.IsValid()) continue;
        auto changed = edits.lower_bound(output.Start());
        if (changed != edits.end() && changed->first < output.End()) {
            edits.emplace(output.End(), std::make_pair(output.End(),
                " AS " + ColumnRefExpression(expr->GetName()).ToString()));
        }
    }
    auto result = sql;
    for (auto it = edits.rbegin(); it != edits.rend(); ++it) {
        result.replace(it->first, it->second.first - it->first, it->second.second);
    }
    return result;
}

static string ExpandWholeJoinAlias(SelectNode &owner, TableRef &ref, const string &sql, const char *source,
                                   const MeasureInputBindings &bindings,
                                   const vector<unique_ptr<ParsedExpression>> &modifier_values,
                                   const vector<unique_ptr<ParsedExpression>> &modifier_dimensions) {
    if (ref.type != TableReferenceType::SUBQUERY || ref.alias.empty() || ref.sample ||
        !ref.query_location.IsValid() || ref.query_location.End() > sql.size()) return {};
    auto *input = ImplicitJoinProjection(ref);
    if (!input) return {};
    auto layout = input->Copy();
    auto &projection = layout->Cast<SelectNode>();
    std::map<string, Identifier> renamed;
    if (&ref != owner.from_table.get()) {
        // Alias boundaries allow the same table name in the joined input
        // and in a sibling. Keep those bindings distinct after flattening.
        TableQualifierSet outer;
        NativeRelationQualifiers(*owner.from_table, outer);
        outer.erase(StringUtil::Lower(YsName(ref.alias)));
        auto reserved = StringUtil::Lower(sql);
        std::function<void(TableRef &)> isolate = [&](TableRef &table) {
            if (table.type == TableReferenceType::JOIN) {
                auto &join = table.Cast<JoinRef>();
                isolate(*join.left);
                isolate(*join.right);
                if (!join.condition || renamed.empty()) return;
                ParsedExpressionIterator::VisitExpressionClassMutable(*join.condition, ExpressionClass::COLUMN_REF,
                    [&](ParsedExpression &expr) {
                        auto &path = expr.Cast<ColumnRefExpression>().ColumnNamesMutable();
                        if (path.size() != 2) return;
                        auto replacement = renamed.find(StringUtil::Lower(YsName(path.front())));
                        if (replacement != renamed.end()) path.front() = replacement->second;
                    });
                return;
            }
            TableQualifierSet qualifiers;
            NativeRelationQualifiers(table, qualifiers);
            if (qualifiers.size() != 1 || !outer.count(*qualifiers.begin())) return;
            auto name = "__ys_join_input_" + std::to_string(renamed.size());
            while (StringUtil::Contains(reserved, name)) name += "_";
            table.alias = Identifier(name);
            renamed.emplace(*qualifiers.begin(), table.alias);
        };
        isolate(*projection.from_table);
    }
    ExpandNativeMeasureProjectionStars(projection, {&owner});
    vector<Identifier> names;
    for (auto &expr : projection.select_list) names.push_back(expr->GetName());
    names = BindContext::AliasColumnNames(ref.alias, names, ref.column_name_alias);
    std::map<idx_t, pair<idx_t, string>> edits;
    bool eligible = true, used = false;
    auto visit = [&](ParsedExpression &expr, bool output) {
        auto resolve = [&](const ColumnRefExpression &column, const NestedExpressionScope *scope) {
            auto &path = column.ColumnNames();
            if (&ref != owner.from_table.get()) {
                // Only rewrite the slots owned by this alias. Other inputs
                // remain visible to the surrounding SELECT and JOIN ON.
                auto qualifier = column.IsQualified() ? &path.front() : bindings.ColumnQualifier(column);
                if (!qualifier || *qualifier != ref.alias) return;
            }
            auto span = column.GetQueryLocation();
            if (!span.IsValid() || !span.length || span.End() > sql.size() ||
                (column.IsQualified() && (path.size() != 2 || path.front() != ref.alias))) {
                eligible = false;
                return;
            }
            auto pos = std::find(names.begin(), names.end(), path.back());
            if (pos == names.end()) {
                if (column.IsQualified() || path.front() == ref.alias) eligible = false;
                return;
            }
            auto &slot = projection.select_list[pos - names.begin()];
            if (scope) {
                // A nested alias must not capture the original relation name.
                ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(*slot, [&](const ColumnRefExpression &part) {
                    auto qualifier = StringUtil::Lower(YsTableQualifier(part));
                    if (scope->shadowed.count(qualifier) || scope->aliases.count(qualifier)) eligible = false;
                });
            }
            auto replacement = slot->ToString();
            if (output && &expr == &column && !expr.HasAlias() &&
                (slot->GetExpressionClass() != ExpressionClass::COLUMN_REF || slot->GetName() != *pos)) {
                replacement += " AS " + ColumnRefExpression(*pos).ToString();
            }
            used |= yardstick_is_measure_column(source, YsName(*pos).c_str());
            edits[span.Start()] = {span.End(), std::move(replacement)};
        };
        std::unordered_set<string> parameters;
        std::function<void(ParsedExpression &)> direct = [&](ParsedExpression &node) {
            if (node.GetExpressionClass() == ExpressionClass::STAR) {
                // Expand the star in the projected scope before substituting slots.
                eligible = false;
                return;
            }
            if (node.GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                auto &column = node.Cast<ColumnRefExpression>();
                if (!parameters.count(StringUtil::Lower(YsName(column.ColumnNames().front())))) resolve(column, nullptr);
                return;
            }
            if (node.GetExpressionClass() == ExpressionClass::LAMBDA && YsIsKeywordLambda(node.Cast<LambdaExpression>())) {
                auto &lambda = node.Cast<LambdaExpression>();
                auto saved = parameters;
                string message;
                for (auto &parameter : lambda.ExtractColumnRefExpressions(message)) {
                    parameters.insert(StringUtil::Lower(YsName(parameter.get().Cast<ColumnRefExpression>().GetColumnName())));
                }
                direct(*YsLambdaBody(lambda));
                parameters = std::move(saved);
                return;
            }
            ParsedExpressionIterator::EnumerateChildren(node, direct);
        };
        direct(expr);
        if (expr.HasSubquery()) {
            NativeSubqueryDimensions(expr, owner, [&](ParsedExpression &capture, const NestedExpressionScope &scope) {
                ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(capture,
                    [&](const ColumnRefExpression &column) { resolve(column, &scope); });
            }, true, true);
        }
    };
    for (auto &item : owner.select_list) visit(*item, true);
    for (auto &key : owner.groups.group_expressions) visit(*key, false);
    for (auto &expr : modifier_values) visit(*expr, false);
    for (auto &expr : modifier_dimensions) visit(*expr, false);
    for (auto *clause : {owner.where_clause.get(), owner.having.get(), owner.qualify.get()}) {
        if (clause) visit(*clause, false);
    }
    std::function<void(TableRef &)> visit_joins = [&](TableRef &table) {
        if (table.type != TableReferenceType::JOIN) return;
        auto &join = table.Cast<JoinRef>();
        if (join.condition) visit(*join.condition, false);
        visit_joins(*join.left);
        visit_joins(*join.right);
    };
    visit_joins(*owner.from_table);
    ParsedExpressionIterator::EnumerateQueryNodeModifiers(owner,
        [&](unique_ptr<ParsedExpression> &expr) { visit(*expr, false); });
    if (!eligible || !used) return {};
    // Serializing the tree turns a nested joined alias into an explicit
    // SELECT *, losing the distinction between an alias and a derived table.
    // Remove only the outer alias when the input needed no renaming.
    auto body = sql.substr(ref.query_location.Start(), ref.query_location.length);
    if (renamed.empty() && !body.empty() && body.front() == '(') {
        idx_t depth = 0;
        for (auto &token : Parser::Tokenize(body)) {
            if (body[token.start] == '(') ++depth;
            if (body[token.start] == ')' && --depth == 0) {
                body.resize(token.start + 1);
                break;
            }
        }
        if (body.size() == ref.query_location.length) return {};
    } else {
        body = projection.from_table->ToString();
    }
    edits[ref.query_location.Start()] = {ref.query_location.End(), std::move(body)};
    auto expanded = sql;
    for (auto it = edits.rbegin(); it != edits.rend(); ++it) {
        expanded.replace(it->first, it->second.first - it->first, it->second.second);
    }
    return expanded;
}
#endif

#if YARDSTICK_GRAMMAR_EXTENSION
static bool ReplayPlanIsVolatile(const LogicalOperator &plan);
#endif

static YardstickSelectInfo* ParseYardstickSelect(const char* sql, bool fact_projection) {
    auto* result = new YardstickSelectInfo();
    result->items = nullptr;
    result->item_count = 0;
    result->tables = nullptr;
    result->table_count = 0;
    result->primary_table = nullptr;
    result->group_by_cols = nullptr;
    result->group_by_count = 0;
    result->has_group_by = false;
    result->group_by_all = false;
    result->has_aggregate = false;
    result->where_clause = nullptr;
    result->error = nullptr;
    result->native_parsed = false;
    result->at_references = nullptr;
    result->at_reference_count = 0;
    result->measure_binding_error = nullptr;

    if (!sql) {
        result->error = safe_strdup("NULL SQL input");
        return result;
    }

    try {
        Parser parser(YardstickParserOptions());
#if YARDSTICK_GRAMMAR_EXTENSION
        vector<unique_ptr<ParsedExpression>> modifier_values, modifier_dimensions;
        result->native_parsed = ParseNativeYardstickQuery(sql, parser, &modifier_values, &modifier_dimensions);
#endif
        if (!result->native_parsed) {
            parser.ParseQuery(sql);
        }

        if (parser.statements.empty()) {
            result->error = safe_strdup("No statements parsed");
            return result;
        }

        auto& stmt = parser.statements[0];
        SelectStatement *select_stmt = nullptr;
        std::unordered_set<std::string> enclosing_cte_names;
        if (stmt->type == StatementType::SELECT_STATEMENT) {
            select_stmt = static_cast<SelectStatement*>(stmt.get());
        }
#if YARDSTICK_GRAMMAR_EXTENSION
        if (result->native_parsed && stmt->type == StatementType::INSERT_STATEMENT) {
            auto &insert = stmt->Cast<InsertStatement>();
            if (insert.node) {
                select_stmt = insert.node->select_statement.get();
                for (auto &cte : insert.node->cte_map.map) {
                    enclosing_cte_names.insert(StringUtil::Lower(YsName(cte.first)));
                }
            }
        }
#else
        if (stmt->type == StatementType::INSERT_STATEMENT) {
            select_stmt = stmt->Cast<InsertStatement>().select_statement.get();
        } else if (stmt->type == StatementType::CREATE_STATEMENT) {
            auto &create = *stmt->Cast<CreateStatement>().info;
            if (create.type == CatalogType::TABLE_ENTRY) select_stmt = create.Cast<CreateTableInfo>().query.get();
        }
#endif
        if (!select_stmt) {
            if (result->native_parsed) {
                return result; // No root SELECT references to lower.
            }
            result->error = safe_strdup("Not a SELECT statement");
            return result;
        }

        if (!select_stmt->node || select_stmt->node->type != QueryNodeType::SELECT_NODE) {
            if (result->native_parsed) {
                return result; // Set operations have separate SELECT scopes.
            }
            result->error = safe_strdup("Not a simple SELECT node");
            return result;
        }

        auto* select_node = static_cast<SelectNode*>(select_stmt->node.get());
        // Process FROM clause
        std::vector<YardstickTableRef> tables;
        auto cte_names = std::move(enclosing_cte_names);
#if YARDSTICK_GRAMMAR_EXTENSION
        if (result->native_parsed) {
            for (auto &cte : select_node->cte_map.map) {
                cte_names.insert(StringUtil::Lower(YsName(cte.first)));
            }
        }
#endif
        if (select_node->from_table) {
            result->has_join = select_node->from_table->type == TableReferenceType::JOIN;
            result->has_sample = select_node->sample || select_node->from_table->sample;
            CollectTablesFromTableRef(select_node->from_table.get(), tables,
                                      result->native_parsed ? &cte_names : nullptr);
        }
        if (!tables.empty()) {
            result->table_count = tables.size();
            result->tables = new YardstickTableRef[result->table_count];
            std::copy(tables.begin(), tables.end(), result->tables);
            result->primary_table = safe_strdup(tables[0].table_name);
        }

        std::unordered_set<string> input_columns;
        vector<YardstickMeasureReference> references;
        string source_sql(sql);
#if YARDSTICK_GRAMMAR_EXTENSION
        MeasureInputBindings bindings;
        std::unordered_set<string> grouped_inputs;
        if (result->native_parsed && CurrentNativeYardstickClientContext()) {
            input_columns = SelectInputColumns(*select_node, &bindings);
            // Expand one alias per pass. The next pass rebinds the rewritten
            // FROM before descending through any remaining joined aliases.
            std::function<void(TableRef &)> expand_join = [&](TableRef &ref) {
                if (result->join_alias_sql) return;
                if (ref.type == TableReferenceType::JOIN) {
                    auto &join = ref.Cast<JoinRef>();
                    expand_join(*join.left);
                    expand_join(*join.right);
                    return;
                }
                if (!ImplicitJoinProjection(ref)) return;
                for (auto &table : tables) {
                    if (table.is_subquery || !table.table_name || !table.alias || !YsSameName(ref.alias, table.alias)) continue;
                    auto expanded = ExpandWholeJoinAlias(*select_node, ref, source_sql, table.table_name, bindings,
                                                         modifier_values, modifier_dimensions);
                    if (!expanded.empty()) result->join_alias_sql = safe_strdup(expanded);
                    return;
                }
            };
            if (select_node->from_table) expand_join(*select_node->from_table);
        }
        if (result->native_parsed) {
            MeasureExpressionEdits visitor {source_sql, references, bindings, input_columns};
            visitor.outer = select_node;
            visitor.modifier_values = &modifier_values;
            for (auto &expression : select_node->select_list) {
                // Direct references retain their input name in the existing
                // projection rewrite. Stars need a schema probe below.
                if (!visitor.ExpandRow(*expression, true) &&
                    expression->GetExpressionClass() != ExpressionClass::COLUMN_REF) {
                    if (expression->GetExpressionClass() == ExpressionClass::STAR ||
                        FilteredStar(*expression) || HasProjectionColumns(*expression)) {
                        visitor.ExpandRowInputs(*expression);
                    } else {
                        auto first = references.size();
                        visitor.Visit(*expression);
                        visitor.PreserveProjectionName(*expression, first);
                    }
                }
                // Only earlier SELECT aliases are visible to a projection.
                // As in WHERE, a same-named input takes precedence.
                if (!expression->HasAlias()) continue;
                auto alias = StringUtil::Lower(YsName(expression->GetAlias()));
                if (!input_columns.count(alias)) {
                    visitor.projections[alias] = expression.get();
                    visitor.aliases.insert(alias);
                }
            }
            auto expand_clause = [&](ParsedExpression &expr, StarClause clause, const OrderByNode *order = nullptr) {
                bool raw_star = clause != StarClause::WHERE && expr.GetExpressionClass() == ExpressionClass::STAR;
                if (!CurrentNativeYardstickClientContext() ||
                    (!raw_star && !FilteredStar(expr) && !HasProjectionColumns(expr))) return false;
                visitor.ExpandRowInputs(expr);
                ParsedExpressionIterator::VisitExpression<FunctionExpression>(expr, [&](const FunctionExpression &fn) {
                    if (!result->measure_binding_error && YsFuncName(fn) == "__yardstick_at") {
                        result->measure_binding_error = safe_strdup(
                            "Use explicit measure columns when combining AT and COLUMNS in a scalar expression");
                    }
                });
                ExpandClauseColumns(*select_node, expr, source_sql, references, clause, order);
                return true;
            };
            if (select_node->where_clause) {
                visitor.in_where = true;
                // DuckDB binds top-level conjuncts independently, so they
                // may contain different COLUMNS patterns.
                std::function<void(ParsedExpression &)> predicate = [&](ParsedExpression &term) {
                    if (term.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
                        ParsedExpressionIterator::EnumerateChildren(term, predicate);
                    } else if (!expand_clause(term, StarClause::WHERE)) {
                        visitor.Visit(term);
                    }
                };
                predicate(*select_node->where_clause);
                visitor.in_where = false;
            }
            for (auto &projection : select_node->select_list) {
                if (!projection->HasAlias()) continue;
                auto alias = StringUtil::Lower(YsName(projection->GetAlias()));
                // A redundant alias does not change the measure's binding.
                if (projection->GetExpressionClass() == ExpressionClass::COLUMN_REF &&
                    !projection->Cast<ColumnRefExpression>().IsQualified() &&
                    projection->Cast<ColumnRefExpression>().GetColumnName() == projection->GetAlias()) continue;
                visitor.aliases.insert(alias);
                // AGGREGATE(m) AS m must not turn a later AGGREGATE(m)
                // into a nested call. Bind explicit contexts to the input.
                if (!input_columns.count(alias) || !ExpressionContainsMeasureRef(projection.get())) {
                    visitor.projections[alias] = projection.get();
                }
            }
            // A clause can introduce grouping even without GROUP BY. HAVING
            // still prefers a grouped input over an identically named alias.
            visitor.clause_keys = true;
            auto add_dimension = [&](const ParsedExpression &key) {
                if (key.GetExpressionClass() != ExpressionClass::COLUMN_REF) return;
                auto &column = key.Cast<ColumnRefExpression>();
                auto name = StringUtil::Lower(YsName(column.GetColumnName()));
                if (!visitor.aliases.count(name)) return;
                for (auto &table : tables) {
                    if (table.is_subquery || !table.table_name) continue;
                    auto alias = table.alias ? table.alias : table.table_name;
                    if (column.IsQualified() && !StringUtil::CIEquals(YsTableQualifier(column), alias)) continue;
                    if (yardstick_is_measure_column(table.table_name, name.c_str())) return;
                }
                visitor.grouping_inputs.insert(name);
            };
            if (select_node->groups.grouping_sets.empty()) {
                for (auto &projection : select_node->select_list) add_dimension(*projection);
            } else {
                for (auto &key : select_node->groups.group_expressions) {
                    visitor.ExpandRowInputs(*key);
                    add_dimension(*ResolveGroupingDimension(*select_node, *key, input_columns));
                }
            }
            if (select_node->having) visitor.Visit(*select_node->having);
            if (select_node->qualify) visitor.Visit(*select_node->qualify);
            std::unordered_set<const ParsedExpression *> expanded_keys;
            for (auto &modifier : select_node->modifiers) {
                if (modifier->type == ResultModifierType::DISTINCT_MODIFIER) {
                    for (auto &key : modifier->Cast<DistinctModifier>().distinct_on_targets) {
                        if (expand_clause(*key, StarClause::DISTINCT_ON)) expanded_keys.insert(key.get());
                    }
                }
                if (modifier->type != ResultModifierType::ORDER_MODIFIER) continue;
                for (auto &order : modifier->Cast<OrderModifier>().orders) {
                    if (expand_clause(*order.expression, StarClause::ORDER, &order)) expanded_keys.insert(order.expression.get());
                    else visitor.ExpandOrderKey(*order.expression);
                }
            }
            ParsedExpressionIterator::EnumerateQueryNodeModifiers(*select_node,
                [&](unique_ptr<ParsedExpression> &expression) {
                    if (!expanded_keys.count(expression.get())) visitor.Visit(*expression);
                });
            if (!visitor.error.empty() && !result->measure_binding_error) {
                result->measure_binding_error = safe_strdup(visitor.error);
            }
            if (!visitor.shadowed_owners.empty() && !result->join_alias_sql) {
                std::function<void(TableRef &)> isolate = [&](TableRef &ref) {
                    if (result->join_alias_sql) return;
                    if (ref.type == TableReferenceType::JOIN) {
                        auto &join = ref.Cast<JoinRef>();
                        isolate(*join.left);
                        isolate(*join.right);
                    }
                    if (ref.type != TableReferenceType::BASE_TABLE &&
                        (ref.type != TableReferenceType::SUBQUERY || ref.alias.empty())) return;
                    auto alias = ref.alias.empty() ? YsBaseTableName(ref.Cast<BaseTableRef>()) : YsName(ref.alias);
                    auto captured = visitor.shadowed_owners.find(StringUtil::Lower(alias));
                    if (captured == visitor.shadowed_owners.end()) return;
                    bool measure = false;
                    for (auto &table : tables) {
                        if (table.is_subquery || !table.table_name ||
                            !StringUtil::CIEquals(alias, table.alias ? table.alias : table.table_name)) continue;
                        for (auto &column : captured->second) {
                            measure |= yardstick_is_measure_column(table.table_name, column.c_str());
                        }
                    }
                    if (!measure) return;
                    auto expanded = IsolateCapturedOwner(*select_node, ref, source_sql, modifier_values, modifier_dimensions);
                    if (!expanded.empty()) result->join_alias_sql = safe_strdup(expanded);
                };
                isolate(*select_node->from_table);
            }
            grouped_inputs = std::move(visitor.grouping_inputs);
        }
#else
        // The compatibility AST only supplies the start offset. Match the
        // rendered column before using it as a span in the original query.
        auto can_rewrite = [&](const vector<string> &names) {
            if (names.size() <= 2) return !names.empty();
            auto &source = select_node->from_table;
            return source && source->type == TableReferenceType::BASE_TABLE &&
                   LegacyMeasureQualifierMatches(source->Cast<BaseTableRef>(), names);
        };
        if (select_node->cte_map.map.empty() && select_node->from_table &&
            select_node->from_table->type == TableReferenceType::BASE_TABLE) {
            std::function<void(const ParsedExpression &)> visit = [&](const ParsedExpression &expr) {
                auto kind = expr.GetExpressionClass();
                if (kind == ExpressionClass::SUBQUERY || kind == ExpressionClass::WINDOW ||
                    kind == ExpressionClass::LAMBDA || kind == ExpressionClass::STAR) return;
                if (kind == ExpressionClass::FUNCTION) {
                    auto &name = YsFuncName(expr.Cast<FunctionExpression>());
                    if (IsStandardAggregate(name) || StringUtil::CIEquals(name, "aggregate")) return;
                }
                if (kind != ExpressionClass::COLUMN_REF) {
                    ParsedExpressionIterator::EnumerateChildren(expr, visit);
                    return;
                }
                auto &names = expr.Cast<ColumnRefExpression>().column_names;
                auto location = expr.GetQueryLocation();
                auto column = expr.ToString();
                if (!can_rewrite(names) || !location.IsValid() ||
                    location.GetIndex() >= source_sql.size() ||
                    source_sql.compare(location.GetIndex(), column.size(), column) != 0) return;
                YardstickMeasureReference edit {};
                edit.column = safe_strdup(names.back());
                if (names.size() > 1) edit.qualifier = safe_strdup(names[names.size() - 2]);
                edit.start_pos = location.GetIndex();
                edit.end_pos = edit.start_pos + column.size();
                references.push_back(edit);
            };
            for (auto &expr : select_node->select_list) {
                if (expr->GetExpressionClass() != ExpressionClass::COLUMN_REF) visit(*expr);
            }
        }
#endif
        size_t from_pos = FindTopLevelFrom(sql);
        if (from_pos == std::string::npos) {
            from_pos = std::strlen(sql);
        }

        // Process SELECT list
        std::vector<YardstickSelectItem> items;
        std::unordered_map<string, string> joined;
        vector<unique_ptr<ParsedExpression>> join_group_keys;
        std::unordered_set<std::string> measure_aliases;
#if YARDSTICK_GRAMMAR_EXTENSION
        // Earlier SELECT aliases already contribute their dimensions. Lambda
        // parameters are local, even when an input has the same name. Neither
        // belongs in a generated correlation against the fact subquery.
        std::unordered_set<string> projected_aliases;
        auto depends_on_locals_only = [&](const ParsedExpression &expression) {
            if (expression.HasSubquery()) return false;
            using Names = std::unordered_set<string>;
            bool input = false;
            std::function<void(const ParsedExpression &, const Names &)> visit;
            visit = [&](const ParsedExpression &node, const Names &parameters) {
                if (input) return;
                if (node.GetExpressionClass() == ExpressionClass::LAMBDA) {
                    auto &lambda = node.Cast<LambdaExpression>();
                    auto body = parameters;
                    if (AddYardstickLambdaBindings(lambda, body)) {
                        return visit(lambda.Right(), body);
                    }
                }
                if (node.GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                    auto &ref = node.Cast<ColumnRefExpression>();
                    auto name = StringUtil::Lower(YsName(ref.ColumnNames().front()));
                    if (parameters.count(name)) return;
                    if (ref.IsQualified() || input_columns.count(name) || !projected_aliases.count(name)) input = true;
                    return;
                }
                ParsedExpressionIterator::EnumerateChildren(node, [&](const ParsedExpression &child) {
                    visit(child, parameters);
                });
            };
            visit(expression, {});
            // A scalar without a free input belongs to the result group.
            // Grouping by it would replay volatile calls for each fact and
            // suppress the global group on empty input.
            return !input;
        };
#endif
        std::function<bool(const ParsedExpression &)> references_measure_alias =
            [&](const ParsedExpression &expression) {
                // Nested queries own their aliases and column references.
                if (expression.GetExpressionClass() == ExpressionClass::SUBQUERY) {
                    return false;
                }
                if (expression.GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                    auto &column = expression.Cast<ColumnRefExpression>();
                    return YsColumnNameCount(column) == 1 &&
                           !input_columns.count(StringUtil::Lower(YsName(column.GetColumnName()))) &&
                           measure_aliases.count(StringUtil::Lower(YsName(column.GetColumnName())));
                }
                bool found = false;
                ParsedExpressionIterator::EnumerateChildren(expression, [&](const ParsedExpression &child) {
                    found |= references_measure_alias(child);
                });
                return found;
            };
        for (auto& expr : select_node->select_list) {
#if YARDSTICK_GRAMMAR_EXTENSION
            // A projection star supplies grouping dimensions that only the FROM
            // schema can name. With a bind context, replace it by one star item
            // per column; without one the star stays and its columns are unknown.
            auto star = expr->GetExpressionClass() == ExpressionClass::STAR ? &expr->Cast<StarExpression>() : nullptr;
            bool filtered_star = FilteredStar(*expr) != nullptr;
            if (result->native_parsed && (star || filtered_star || HasProjectionColumns(*expr)) &&
                CurrentNativeYardstickClientContext() && MeasureExpressionSpan(*expr, source_sql.size()).IsValid() &&
                select_node->from_table && select_node->from_table->type != TableReferenceType::EMPTY_FROM) {
                vector<YardstickSelectItem> columns;
                try {
                    auto probe = select_node->Copy();
                    auto &layout = probe->Cast<SelectNode>();
                    layout.select_list.clear();
                    layout.select_list.push_back(expr->Copy());
                    // Only bind the layout. A REPLACE expression can contain
                    // an AT marker or AGGREGATE that DuckDB cannot bind until
                    // Yardstick lowers the expanded SELECT.
                    if (star) {
                        for (auto &entry : layout.select_list[0]->Cast<StarExpression>().ReplaceListMutable()) {
                            // COLUMNS can supply a different output alias. Carry
                            // the REPLACE target in the probe value itself.
                            // A bare reference to an earlier SELECT alias
                            // cannot bind in a one-item layout probe either.
                            if (entry.second->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                                auto &ref = entry.second->Cast<ColumnRefExpression>();
                                if (ref.IsQualified() || input_columns.count(StringUtil::Lower(YsName(ref.GetColumnName())))) {
                                    continue;
                                }
                            }
                            entry.second = ConstantExpression::String(YsName(entry.first));
                        }
                    }
                    layout.groups = GroupByNode();
                    layout.where_clause.reset();
                    layout.having.reset();
                    layout.qualify.reset();
                    layout.modifiers.clear();
                    layout.aggregate_handling = AggregateHandling::STANDARD_HANDLING;
                    if (star || filtered_star) {
                        ExpandNativeMeasureProjectionStars(layout);
                    } else {
                        // The temporary AT marker has no modifier in ToString().
                        // Never discard it while copying a scalar expression.
                        ParsedExpressionIterator::VisitExpression<FunctionExpression>(*expr, [&](const FunctionExpression &fn) {
                            if (!result->measure_binding_error && YsFuncName(fn) == "__yardstick_at") {
                                result->measure_binding_error = safe_strdup(
                                    "Use explicit measure columns when combining AT and COLUMNS in a scalar expression");
                            }
                        });
                        ExpandComputedColumns(layout, *select_node, *expr);
                    }
                    std::vector<YardstickTableRef> sources;
                    CollectTablesFromTableRef(select_node->from_table.get(), sources, nullptr);
                    auto location = BalancedExpressionSpan(*expr, source_sql, true);
                    auto append_slot = [&]() -> YardstickMeasureReference & {
                        references.emplace_back();
                        auto &slot = references.back();
                        slot.star = true;
                        slot.start_pos = location.Start();
                        slot.end_pos = location.End();
                        return slot;
                    };
                    for (auto &projection : layout.select_list) {
                        auto name = projection->GetName();
                        auto &column = name.GetIdentifierName();
                        ParsedExpression *replacement = nullptr;
                        if (star && projection->GetExpressionClass() == ExpressionClass::CONSTANT) {
                            auto target = Identifier(YsStringLiteral(projection->Cast<ConstantExpression>()));
                            auto found = star->ReplaceList().find(target);
                            if (found != star->ReplaceList().end()) replacement = found->second.get();
                        }
                        auto &input = replacement ? *replacement : *projection;
                        auto rendered = input.ToString();
                        if (replacement) {
                            // AT nodes retain only the suffix location. Include
                            // their operands and copy the original modifier SQL.
                            auto span = MeasureExpressionSpan(input, source_sql.size());
                            if (span.IsValid()) rendered = MeasureExpressionSQL(source_sql, span);
                        }
                        if (projection->HasAlias()) rendered += " AS " + ColumnRefExpression(name).ToString();
                        append_slot().replacement = safe_strdup(rendered);
                        bool measure_column = false;
                        // A direct column owns its rendered slot. Track each
                        // REPLACE dependency separately so nested projections
                        // can evaluate it while preserving other bare columns.
                        auto add_input = [&](const ColumnRefExpression &column_ref) {
                            auto &slot = &column_ref == projection.get() ? references.back() : append_slot();
                            SetStarInput(slot, column_ref);
                            for (auto &source : sources) {
                                auto alias = source.alias ? source.alias : source.table_name;
                                if (slot.qualifier && !StringUtil::CIEquals(slot.qualifier, alias)) continue;
                                measure_column |= yardstick_is_measure_column(source.table_name, slot.column);
                            }
                        };
                        ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(input, add_input);
                        // A REPLACE expression can depend on an earlier
                        // measure through its SELECT alias. Include the alias's
                        // dependencies so the next parse handles the expanded
                        // expression exactly like a regular SELECT item.
                        std::unordered_set<string> dependencies;
                        auto collect_alias = [&](const ColumnRefExpression &ref) {
                            auto name = StringUtil::Lower(YsName(ref.GetColumnName()));
                            if (!ref.IsQualified() && !input_columns.count(name)) dependencies.insert(name);
                        };
                        ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(input, collect_alias);
                        auto &list = select_node->select_list;
                        auto prior = std::find(list.begin(), list.end(), expr);
                        while (!dependencies.empty() && prior != list.begin()) {
                            auto &alias = **--prior;
                            if (!alias.HasAlias() || !dependencies.erase(StringUtil::Lower(YsName(alias.GetAlias())))) continue;
                            ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(alias, add_input);
                            ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(alias, collect_alias);
                        }
                        if (measure_column) continue;
                        // Still a star item, now naming one of its columns.
                        // Only callers that ask for star columns read it.
                        YardstickSelectItem column_item {};
                        // The name belongs to the output. A grouping key must
                        // retain the bound input, including its qualifier.
                        column_item.expression_sql = safe_strdup(input.ToString());
                        column_item.parameter_scalar = depends_on_locals_only(input);
                        column_item.reference_column = safe_strdup(column);
                        column_item.is_star = true;
                        columns.push_back(column_item);
                    }
                    for (auto &source : sources) {
                        free(const_cast<char *>(source.table_name));
                        free(const_cast<char *>(source.alias));
                    }
                    items.insert(items.end(), columns.begin(), columns.end());
                    continue;
                } catch (const std::exception &error) {
                    // Letting DuckDB bind an unexpanded selector against a
                    // measure source would expose its NULL placeholders.
                    if (!result->measure_binding_error) result->measure_binding_error = safe_strdup(error.what());
                }
            }
#endif
            YardstickSelectItem item {};
            item.expression_sql = safe_strdup(expr->ToString());
            item.alias = expr->HasAlias() ? safe_strdup(YsName(expr->GetAlias())) : nullptr;
#if !YARDSTICK_GRAMMAR_EXTENSION
            if (expr->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                auto &names = expr->Cast<ColumnRefExpression>().column_names;
                if (can_rewrite(names)) {
                    item.reference_column = safe_strdup(names.back());
                    if (names.size() > 1) item.reference_qualifier = safe_strdup(names[names.size() - 2]);
                }
            }
#endif

            optional_idx query_location = expr->GetQueryLocation();
            if (query_location.IsValid()) {
                item.start_pos = static_cast<uint32_t>(query_location.GetIndex());
            } else {
                item.start_pos = 0;
            }
            size_t end_pos = FindSelectItemEnd(sql, item.start_pos, from_pos);
            item.end_pos = static_cast<uint32_t>(end_pos);
#if YARDSTICK_GRAMMAR_EXTENSION
            if (result->native_parsed) {
                auto expression_location = BalancedExpressionSpan(*expr, source_sql, !expr->HasAlias());
                item.start_pos = expression_location.IsValid() ? expression_location.Start() : 0;
                item.end_pos = expression_location.IsValid() ? expression_location.End() : 0;
                ParsedExpressionIterator::VisitExpressionClass(*expr, ExpressionClass::SUBQUERY,
                    [&](const ParsedExpression &) { item.contains_subquery = true; });
                if (item.contains_subquery) {
                    // Mixed projections already collect their non-aggregate
                    // column leaves. Add only the nested correlations here.
                    auto dimensions = NativeSubqueryDimensions(*expr, *select_node, {},
                                                               ExpressionContainsMeasureRef(expr.get()), true);
                    item.subquery_dimension_count = dimensions.size();
                    if (!dimensions.empty()) {
                        item.subquery_dimensions = new const char *[dimensions.size()] {};
                        for (idx_t i = 0; i < dimensions.size(); i++) {
                            item.subquery_dimensions[i] = safe_strdup(dimensions[i]);
                        }
                    }
                }
                if (expr->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                    auto &names = expr->Cast<ColumnRefExpression>().ColumnNames();
                    if (bindings.CanRewrite(names)) {
                        item.reference_column = safe_strdup(YsName(names.back()));
                        if (names.size() > 1) {
                            item.reference_qualifier = safe_strdup(YsName(names[names.size() - 2]));
                        }
                    }
                }
            }
#endif

            auto aggregate = ExpressionContainsAggregate(*expr);
            item.contains_window = expr->IsWindow();
#if YARDSTICK_GRAMMAR_EXTENSION
            if (!fact_projection && result->native_parsed && !aggregate && !item.contains_window) {
                InspectMeasureMacro(*select_node, expr, aggregate, item.contains_window);
            }
#endif
            result->has_aggregate |= aggregate;
            item.is_aggregate = aggregate || item.contains_window;
            item.is_star = expr->GetExpressionClass() == ExpressionClass::STAR;
            item.is_measure_ref = ExpressionContainsMeasureRef(expr.get()) || references_measure_alias(*expr);
            item.parameter_scalar = expr->HasParameter() && expr->IsScalar();
#if YARDSTICK_GRAMMAR_EXTENSION
            if (result->native_parsed && CurrentNativeYardstickClientContext() && !item.is_star) {
                if (!item.is_measure_ref && !item.is_aggregate) item.parameter_scalar |= depends_on_locals_only(*expr);
                if (expr->HasAlias()) projected_aliases.insert(StringUtil::Lower(YsName(expr->GetAlias())));
            }
            // The implicit GROUP BY path uses the original projection span.
            // Preserve the binding of every operand, including computed keys.
            if (!bindings.join_columns.empty() && !item.is_measure_ref && !item.is_aggregate &&
                !item.is_star && !item.contains_subquery && item.end_pos > item.start_pos) {
                auto key = expr->Copy();
                YsClearAlias(*key);
                bindings.BindJoinDimension(key);
                joined.emplace(source_sql.substr(item.start_pos, item.end_pos - item.start_pos), key->ToString());
                join_group_keys.push_back(std::move(key));
            }
#endif
            if (expr->HasAlias() && (item.is_measure_ref || item.is_aggregate)) {
                measure_aliases.insert(StringUtil::Lower(YsName(expr->GetAlias())));
            }

            items.push_back(item);
        }

        if (!references.empty()) {
            result->at_reference_count = references.size();
            result->at_references = new YardstickMeasureReference[references.size()];
            std::copy(references.begin(), references.end(), result->at_references);
        }
        if (!items.empty()) {
            result->item_count = items.size();
            result->items = new YardstickSelectItem[result->item_count];
            for (size_t i = 0; i < items.size(); i++) {
                result->items[i] = items[i];
            }
        }

        if (result->has_join) {
            if (joined.empty() && tables.size() == 2) {
                // Compatibility parser: a two-input USING key has an explicit
                // primary binding except on FULL joins, which coalesce both.
                auto &join = select_node->from_table->Cast<JoinRef>();
                auto column = [&](idx_t index, const YsIdent &name) {
                    auto &input = tables[index];
                    return ColumnRefExpression(name, YsIdent(input.alias ? input.alias : input.table_name)).ToString();
                };
                for (auto &name : join.using_columns) {
                    auto key = join.type == JoinType::OUTER ? "coalesce(" + column(0, name) + ", " + column(1, name) + ")"
                        : column(join.type == JoinType::RIGHT ? 1 : 0, name);
                    joined.emplace(StringUtil::Lower(YsName(name)), key);
                }
            }
            result->join_names = new const char*[joined.size()];
            result->join_expressions = new const char*[joined.size()];
            for (auto &entry : joined) {
                result->join_names[result->join_name_count] = safe_strdup(entry.first);
                result->join_expressions[result->join_name_count++] = safe_strdup(entry.second);
            }
        }

#if YARDSTICK_GRAMMAR_EXTENSION
        if (!tables.empty() && result->native_parsed && !result->measure_binding_error &&
            CurrentNativeYardstickClientContext()) {
            auto message = UnsupportedMeasureContext(*select_node, tables, bindings, input_columns,
                                                     grouped_inputs, cte_names, modifier_values);
            if (!message.empty()) result->measure_binding_error = safe_strdup(message);
        }
#endif

        // ORDER BY, HAVING and QUALIFY can introduce an ordinary aggregate
        // even when all projected expressions are constants or windows.
        for (auto &modifier : select_node->modifiers) {
            if (modifier->type != ResultModifierType::ORDER_MODIFIER) continue;
            for (auto &order : modifier->Cast<OrderModifier>().orders) {
                result->has_aggregate |= ExpressionContainsAggregate(*order.expression);
#if YARDSTICK_GRAMMAR_EXTENSION
                if (!fact_projection && result->native_parsed && !result->has_aggregate) {
                    bool window = false;
                    InspectMeasureMacro(*select_node, order.expression, result->has_aggregate, window);
                }
#endif
            }
        }
        if (select_node->having) result->has_aggregate |= ExpressionContainsAggregate(*select_node->having);
        if (select_node->qualify) result->has_aggregate |= ExpressionContainsAggregate(*select_node->qualify);
        // GROUP BY () and GROUPING SETS (()) have no key expressions.
        result->has_group_by = !select_node->groups.grouping_sets.empty();
        if (!select_node->groups.group_expressions.empty()) {
            result->has_group_by = true;
            result->group_by_count = select_node->groups.group_expressions.size();
            result->group_by_cols = new const char*[result->group_by_count];

            for (size_t i = 0; i < select_node->groups.group_expressions.size(); i++) {
#if YARDSTICK_GRAMMAR_EXTENSION
                if (result->native_parsed) {
                    auto key = ResolveGroupingDimension(*select_node, *select_node->groups.group_expressions[i], input_columns);
                    bindings.BindJoinDimension(key);
                    result->group_by_cols[i] = safe_strdup(key->ToString());
                    if (result->has_join) join_group_keys.push_back(std::move(key));
                    continue;
                }
#endif
                result->group_by_cols[i] = safe_strdup(
                    select_node->groups.group_expressions[i]->ToString()
                );
            }
        }

#if YARDSTICK_GRAMMAR_EXTENSION
        if (result->has_join && !join_group_keys.empty() && CurrentNativeYardstickClientContext()) {
            JoinEqualities keys;
            keys.types = bindings.column_types;
            keys.Visit(*select_node->from_table, *select_node, bindings);
            if (select_node->where_clause) keys.BoundPredicate(*select_node->where_clause, bindings);
            vector<YardstickJoinEquality> mappings;
            for (auto &key : join_group_keys) keys.Map(*key, mappings);
            if (!mappings.empty()) {
                result->join_equalities = new YardstickJoinEquality[mappings.size()];
                result->join_equality_count = mappings.size();
                std::copy(mappings.begin(), mappings.end(), result->join_equalities);
            }
        }
#endif
        // Check for GROUP BY ALL via aggregate_handling
        if (select_node->aggregate_handling == AggregateHandling::FORCE_AGGREGATES) {
            result->group_by_all = true;
            result->has_group_by = true;
        }

        // Process WHERE clause
        if (select_node->where_clause) {
            result->where_clause = safe_strdup(select_node->where_clause->ToString());
        }
#if YARDSTICK_GRAMMAR_EXTENSION
        if (fact_projection && result->native_parsed && CurrentNativeYardstickClientContext()) {
            try {
                auto bound = BindNativeYardstickProbe(*select_node->Copy());
                result->volatile_projection = ReplayPlanIsVolatile(*bound.plan);
                auto expanded = PrepareMeasureReplay(*select_node, *bound.plan, result->expands_rows,
                                                     result->has_aggregate, result->needs_projection);
                if (!expanded.empty()) result->expanded_group_sql = safe_strdup(expanded);
            } catch (const ParameterNotResolvedException &) {
                // PREPARE can defer overload selection (e.g. ? % 3). Let the
                // enclosing binder request a rebind at EXECUTE. Propagating
                // this through the string FFI would make it a permanent error.
                return result;
            }
            // Retaining the complete input struct can bring unreferenced
            // columns back into scope beside the generated payload fields.
            for (auto &name : input_columns) {
                if (!StringUtil::StartsWith(name, "__yardstick_")) continue;
                if (!result->replay_reserved_names) {
                    result->replay_reserved_names = new const char*[input_columns.size()];
                }
                result->replay_reserved_names[result->replay_reserved_count++] = safe_strdup(name);
            }
            // Requalifying a definition by its final column name would
            // drop struct roots or capture a subquery or lambda binding.
            // Keep these values in the projection's original scope.
            for (auto &item : select_node->select_list) {
                result->needs_projection |= item->HasSubquery();
                ParsedExpressionIterator::VisitExpression<LambdaExpression>(*item,
                    [&](const LambdaExpression &) { result->needs_projection = true; });
                ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(*item,
                    [&](const ColumnRefExpression &column) {
                        auto &names = column.ColumnNames();
                        result->needs_projection |= names.size() > 1 && !bindings.IsQualifiedInput(names);
                    });
                if (result->needs_projection) break;
            }
            // Use DuckDB's canonical SELECT order for FROM-first syntax and
            // its rendered expressions for nested sort keys and aliases.
            result->replay_query_sql = safe_strdup(select_node->ToString());
        }
#endif

    } catch (const std::exception& e) {
        result->error = safe_strdup(e.what());
    }

    return result;
}

extern "C" YardstickSelectInfo* yardstick_parse_select(const char* sql) {
    return ParseYardstickSelect(sql, false);
}

extern "C" YardstickSelectInfo* yardstick_parse_select_with_ctes(
    const char* sql, const char* const* binding_ctes, size_t binding_cte_count, bool fact_projection) {
    if (binding_cte_count == 0) return ParseYardstickSelect(sql, fact_projection);
#if YARDSTICK_GRAMMAR_EXTENSION
    try {
        vector<string> queries;
        for (size_t i = 0; i < binding_cte_count; i++) queries.emplace_back(binding_ctes[i]);
        NativeYardstickCteBindScope scope(queries, YardstickParserOptions());
        return ParseYardstickSelect(sql, fact_projection);
    } catch (const std::exception &error) {
        auto *result = new YardstickSelectInfo {};
        result->error = safe_strdup(error.what());
        return result;
    }
#else
    return yardstick_parse_select(sql);
#endif
}

//=============================================================================
// FFI Implementation: yardstick_free_select_info
//=============================================================================

extern "C" void yardstick_free_select_info(YardstickSelectInfo* info) {
    if (!info) return;
    free(const_cast<char*>(info->replay_query_sql));
    free(const_cast<char*>(info->join_alias_sql));
    for (size_t i = 0; i < info->replay_reserved_count; ++i) {
        free(const_cast<char*>(info->replay_reserved_names[i]));
    }
    delete[] info->replay_reserved_names;
    free(const_cast<char*>(info->expanded_group_sql));

    for (size_t i = 0; i < info->at_reference_count; i++) {
        free(const_cast<char*>(info->at_references[i].column));
        free(const_cast<char*>(info->at_references[i].qualifier));
        free(const_cast<char*>(info->at_references[i].replacement));
    }
    delete[] info->at_references;

    for (size_t i = 0; i < info->item_count; i++) {
        free(const_cast<char*>(info->items[i].expression_sql));
        free(const_cast<char*>(info->items[i].alias));
        free(const_cast<char*>(info->items[i].reference_column));
        free(const_cast<char*>(info->items[i].reference_qualifier));
        for (size_t j = 0; j < info->items[i].subquery_dimension_count; j++) {
            free(const_cast<char*>(info->items[i].subquery_dimensions[j]));
        }
        delete[] info->items[i].subquery_dimensions;
    }
    delete[] info->items;

    for (size_t i = 0; i < info->table_count; i++) {
        free(const_cast<char*>(info->tables[i].table_name));
        free(const_cast<char*>(info->tables[i].alias));
    }
    delete[] info->tables;
    for (idx_t i = 0; i < info->join_name_count; i++) {
        free(const_cast<char*>(info->join_names[i]));
        free(const_cast<char*>(info->join_expressions[i]));
    }
    delete[] info->join_names;
    delete[] info->join_expressions;
    for (idx_t i = 0; i < info->join_equality_count; ++i) {
        free(const_cast<char*>(info->join_equalities[i].source));
        free(const_cast<char*>(info->join_equalities[i].outer_key));
        free(const_cast<char*>(info->join_equalities[i].inner_key));
    }
    delete[] info->join_equalities;
    free(const_cast<char*>(info->primary_table));

    for (size_t i = 0; i < info->group_by_count; i++) {
        free(const_cast<char*>(info->group_by_cols[i]));
    }
    delete[] info->group_by_cols;

    free(const_cast<char*>(info->where_clause));
    free(const_cast<char*>(info->measure_binding_error));
    free(const_cast<char*>(info->error));

    delete info;
}

struct SelectAliasEntry {
    ParsedExpression* expression;
    bool has_subquery;
};

using SelectAliasMap = std::unordered_map<std::string, SelectAliasEntry>;

static void AddTableQualifier(TableQualifierSet &qualifiers, const std::string &name) {
    if (!name.empty()) {
        qualifiers.insert(NormalizeAliasName(name));
    }
}

static void CollectTableQualifiers(const TableRef *ref, TableQualifierSet &qualifiers) {
    if (!ref) {
        return;
    }

    AddTableQualifier(qualifiers, YsName(ref->alias));

    switch (ref->type) {
        case TableReferenceType::BASE_TABLE: {
            auto *base = static_cast<const BaseTableRef*>(ref);
            if (ref->alias.empty()) {
                AddTableQualifier(qualifiers, YsBaseTableName(*base));
            }
            break;
        }

        case TableReferenceType::JOIN: {
            auto *join = static_cast<const JoinRef*>(ref);
            CollectTableQualifiers(join->left.get(), qualifiers);
            CollectTableQualifiers(join->right.get(), qualifiers);
            break;
        }

        default:
            break;
    }
}

static bool FindSelectAliasRef(const ParsedExpression &expr, const SelectAliasMap &aliases,
                               const TableQualifierSet &from_qualifiers,
                               SelectAliasMap::const_iterator &alias_entry) {
    if (expr.GetExpressionClass() != ExpressionClass::COLUMN_REF) {
        return false;
    }

    std::string alias_name;
    auto &colref = expr.Cast<ColumnRefExpression>();
    if (!IsPotentialOrderAliasRef(colref, from_qualifiers, alias_name)) {
        return false;
    }

    alias_entry = aliases.find(NormalizeAliasName(alias_name));
    return alias_entry != aliases.end();
}

static bool IsSimpleSelectAliasOrder(
    const ParsedExpression &expr,
    const SelectAliasMap &aliases,
    const TableQualifierSet &from_qualifiers
) {
    SelectAliasMap::const_iterator alias_entry;
    return FindSelectAliasRef(expr, aliases, from_qualifiers, alias_entry);
}

static void EnumerateOrderAliasScopeChildren(
    const ParsedExpression &expr,
    const std::function<void(const ParsedExpression &child)> &callback
) {
    if (expr.GetExpressionClass() == ExpressionClass::SUBQUERY) {
        auto &subquery_expr = expr.Cast<SubqueryExpression>();
        if (auto* child = YsChild(subquery_expr)) {
            callback(*child);
        }
        return;
    }

    ParsedExpressionIterator::EnumerateChildren(expr, callback);
}

static void EnumerateOrderAliasScopeChildren(
    ParsedExpression &expr,
    const std::function<void(unique_ptr<ParsedExpression> &child)> &callback
) {
    if (expr.GetExpressionClass() == ExpressionClass::SUBQUERY) {
        auto &subquery_expr = expr.Cast<SubqueryExpression>();
        auto &child = YsChildRef(subquery_expr);
        if (child) {
            callback(child);
        }
        return;
    }

    ParsedExpressionIterator::EnumerateChildren(expr, callback);
}

static bool ReferencesSubqueryAlias(
    const ParsedExpression &expr,
    const SelectAliasMap &aliases,
    const TableQualifierSet &from_qualifiers
) {
    SelectAliasMap::const_iterator alias_entry;
    if (FindSelectAliasRef(expr, aliases, from_qualifiers, alias_entry) && alias_entry->second.has_subquery) {
        return true;
    }

    bool found = false;
    EnumerateOrderAliasScopeChildren(expr, [&](const ParsedExpression &child) {
        if (!found && ReferencesSubqueryAlias(child, aliases, from_qualifiers)) {
            found = true;
        }
    });
    return found;
}

static bool InlineSelectAliases(
    unique_ptr<ParsedExpression> &expr,
    const SelectAliasMap &aliases,
    const TableQualifierSet &from_qualifiers,
    const std::unordered_set<string> *input_columns = nullptr
) {
    if (!expr) {
        return false;
    }

    if (expr->GetExpressionClass() == ExpressionClass::LAMBDA) {
        auto &lambda = expr->Cast<LambdaExpression>();
        if (YsIsKeywordLambda(lambda)) {
            auto visible = aliases;
            string error;
            for (auto &parameter : lambda.ExtractColumnRefExpressions(error)) {
                auto &column = parameter.get().Cast<ColumnRefExpression>();
                visible.erase(NormalizeAliasName(YsName(column.GetColumnName())));
            }
            return InlineSelectAliases(YsLambdaBody(lambda), visible, from_qualifiers, input_columns);
        }
    }

    SelectAliasMap::const_iterator alias_entry;
    if (FindSelectAliasRef(*expr, aliases, from_qualifiers, alias_entry)) {
        if (input_columns && !expr->Cast<ColumnRefExpression>().IsQualified() &&
            input_columns->count(alias_entry->first)) return false;
        if (!alias_entry->second.has_subquery) {
            return false;
        }
        auto replacement = alias_entry->second.expression->Copy();
        replacement->ClearAlias();
        expr = std::move(replacement);
        return true;
    }

    bool changed = false;
    EnumerateOrderAliasScopeChildren(*expr, [&](unique_ptr<ParsedExpression> &child) {
        if (InlineSelectAliases(child, aliases, from_qualifiers, input_columns)) {
            changed = true;
        }
    });
    return changed;
}

extern "C" bool yardstick_requires_select_alias_binding(const char* sql) {
#if YARDSTICK_GRAMMAR_EXTENSION
    try {
        Parser parser(YardstickParserOptions());
        if (!ParseNativeYardstickQuery(sql, parser)) return false;
        if (parser.statements.size() != 1 ||
            parser.statements[0]->type != StatementType::SELECT_STATEMENT) return false;
        auto &statement = parser.statements[0]->Cast<SelectStatement>();
        if (statement.node->type != QueryNodeType::SELECT_NODE) return false;
        auto &select = statement.node->Cast<SelectNode>();
        TableQualifierSet qualifiers;
        CollectTableQualifiers(select.from_table.get(), qualifiers);
        // A projection star names its columns only through the FROM schema.
        for (auto &expression : select.select_list) {
            if (expression->GetExpressionClass() == ExpressionClass::STAR &&
                !expression->Cast<StarExpression>().IsColumns()) return true;
        }
        SelectAliasMap aliases;
        std::function<bool(const ParsedExpression &)> references_alias = [&](const ParsedExpression &expression) {
            SelectAliasMap::const_iterator entry;
            if (FindSelectAliasRef(expression, aliases, qualifiers, entry)) return true;
            bool found = false;
            EnumerateOrderAliasScopeChildren(expression, [&](const ParsedExpression &child) {
                found |= references_alias(child);
            });
            return found;
        };
        for (auto &expression : select.select_list) {
            if (references_alias(*expression)) return true;
            if (expression->HasAlias()) {
                aliases[NormalizeAliasName(YsName(expression->GetAlias()))] = {expression.get(), false};
            }
        }
        for (auto &expression : select.groups.group_expressions) {
            if (references_alias(*expression)) return true;
        }
        return (select.having && references_alias(*select.having)) ||
               (select.qualify && references_alias(*select.qualify));
    } catch (const std::exception &) {
        return false;
    }
#endif
    return false;
}

//=============================================================================
// FFI Implementation: yardstick_inline_order_by_subquery_aliases
//=============================================================================

static unique_ptr<ParsedExpression> GroupingContextExpression(const ParsedExpression &expression,
                                                             const ParsedExpression *group_key = nullptr) {
    auto result = expression.Copy();
    if (result->GetExpressionClass() == ExpressionClass::FUNCTION) {
        auto &function = result->Cast<FunctionExpression>();
        if (StringUtil::CIEquals(YsFuncName(function), "any_value") && YsArgs(function).size() == 1) {
            result = YsArgs(function)[0]->Copy();
        }
    }
    // The correlation adds the caller's alias to each unqualified input.
    // Undo only that prefix. For detail.m the field path is part of the
    // grouping expression and must survive matching against v.detail.m.
    if (group_key) {
        vector<const ColumnRefExpression *> inputs;
        ParsedExpressionIterator::VisitExpressionClass(*group_key, ExpressionClass::COLUMN_REF,
            [&](const ParsedExpression &node) { inputs.push_back(&node.Cast<ColumnRefExpression>()); });
        idx_t index = 0;
        ParsedExpressionIterator::VisitExpressionClassMutable(*result, ExpressionClass::COLUMN_REF,
            [&](ParsedExpression &node) {
                if (index >= inputs.size()) return;
                auto &original = YsColumnNames(*inputs[index++]);
                auto &names = YsColumnNames(node.Cast<ColumnRefExpression>());
                if (names.size() == original.size() + 1) names.erase(names.begin());
            });
    }
    result->ClearAlias();
    return result;
}

// Correlation markers identify only predicates generated for grouping context.
// SET predicates and user-authored subqueries must retain their own semantics.
static bool RewriteGroupingCorrelations(unique_ptr<ParsedExpression> &expression,
                                        const vector<unique_ptr<ParsedExpression>> &dimensions,
                                        const GroupingSet *grouping_set) {
    if (!expression) return false;
    if (expression->GetExpressionClass() == ExpressionClass::FUNCTION) {
        auto &function = expression->Cast<FunctionExpression>();
        bool capture = YsFuncName(function) == "__yardstick_grouping_value";
        if ((capture || YsFuncName(function) == "__yardstick_grouping_correlation") && YsArgs(function).size() == 1) {
            auto condition = YsArgs(function)[0]->Copy();
            bool removed = false;
            if (grouping_set && (capture || condition->GetExpressionClass() == ExpressionClass::COMPARISON)) {
                auto &key = capture ? *condition : *YsRight(condition->Cast<ComparisonExpression>());
                for (idx_t i = 0; i < dimensions.size(); i++) {
                    auto outer_dimension = GroupingContextExpression(key, dimensions[i].get());
                    if (!grouping_set->count(YsGroupIndex(i)) && outer_dimension->Equals(*dimensions[i])) {
                        removed = true;
                        break;
                    }
                }
            }
            if (removed && capture) {
                // ANY_VALUE transports a grouped expression across a subquery
                // boundary. At a subtotal it only supplies the NULL's type.
                auto missing = make_uniq<CaseExpression>();
                YsCaseChecks(*missing).push_back({YsConstant(Value::BOOLEAN(false)), std::move(condition)});
                YsCaseElse(*missing) = YsConstant(Value());
                expression = std::move(missing);
            } else {
                expression = removed ? YsConstant(Value::BOOLEAN(true)) : std::move(condition);
            }
            return removed;
        }
    }
    if (expression->GetExpressionClass() == ExpressionClass::SUBQUERY) {
        auto &subquery = expression->Cast<SubqueryExpression>();
        // The grouping owner is unchanged by intermediate SELECTs used to
        // deduplicate facts or assemble separately exported aggregate states.
        bool removed = RewriteGroupingCorrelations(YsChildRef(subquery), dimensions, grouping_set);
        if (YsSubquery(subquery)) {
            ParsedExpressionIterator::EnumerateQueryNodeChildren(*YsSubquery(subquery)->node,
                [&](unique_ptr<ParsedExpression> &child) {
                    removed |= RewriteGroupingCorrelations(child, dimensions, grouping_set);
                });
        }
        return removed;
    }
    bool removed = false;
    ParsedExpressionIterator::EnumerateChildren(*expression, [&](unique_ptr<ParsedExpression> &child) {
        removed |= RewriteGroupingCorrelations(child, dimensions, grouping_set);
    });
    return removed;
}

#if YARDSTICK_GRAMMAR_EXTENSION
// DuckDB's state functions copy their arguments during binding. A bound
// scalar subquery cannot be copied. Bind each complete operand (including
// CASE and COALESCE) in the caller's scope before introducing private names.
// Only synthesized column references can then see the generated projection.
static bool ProjectMeasureStates(unique_ptr<ParsedExpression> &expression) {
    auto &function = expression->Cast<FunctionExpression>();
    auto name = YsFuncName(function);
    if (!StringUtil::CIEquals(name, "yardstick_finalize") && !StringUtil::CIEquals(name, "yardstick_combine")) {
        return false;
    }
    bool generated = false;
    std::function<void(const ParsedExpression &)> inspect = [&](const ParsedExpression &node) {
        if (generated) return;
        if (node.GetExpressionClass() == ExpressionClass::FUNCTION &&
            YsFuncName(node.Cast<FunctionExpression>()) == "__yardstick_grouping_context") {
            generated = true;
            return;
        }
        ParsedExpressionIterator::EnumerateChildren(node, inspect);
    };
    inspect(function);
    if (!generated) return false;
    auto inputs = make_uniq<SelectNode>();
    vector<Identifier> names;
    std::function<void(FunctionExpression &)> visit = [&](FunctionExpression &call) {
        for (auto &arg : call.GetArgumentsMutable()) {
            auto &value = arg.GetExpressionMutable();
            // Leave literal NULL untyped so the state binder can infer its type.
            if (value->GetExpressionClass() == ExpressionClass::CONSTANT) continue;
            if (value->GetExpressionClass() == ExpressionClass::FUNCTION &&
                StringUtil::CIEquals(YsFuncName(value->Cast<FunctionExpression>()), "yardstick_combine")) {
                visit(value->Cast<FunctionExpression>());
                continue;
            }
            Identifier column("__yardstick_state_" + std::to_string(inputs->select_list.size()));
            // A SELECT alias can itself be captured by the next operand.
            // Name the columns only at the derived table boundary.
            names.push_back(column);
            inputs->select_list.push_back(std::move(value));
            value = make_uniq<ColumnRefExpression>(column, Identifier("__yardstick_states"));
        }
    };
    visit(function);
    if (inputs->select_list.empty()) return false;
    inputs->from_table = make_uniq<EmptyTableRef>();
    auto rows = make_uniq<SelectStatement>();
    rows->node = std::move(inputs);
    auto projection = make_uniq<SelectNode>();
    projection->from_table = make_uniq<SubqueryRef>(std::move(rows), Identifier("__yardstick_states"));
    projection->from_table->column_name_alias = std::move(names);
    auto result = make_uniq<SubqueryExpression>();
    result->GetSubqueryTypeMutable() = SubqueryType::SCALAR;
    result->SubqueryMutable() = make_uniq<SelectStatement>();
    result->SetAlias(expression->GetAlias());
    expression->ClearAlias();
    projection->select_list.push_back(std::move(expression));
    result->SubqueryMutable()->node = std::move(projection);
    expression = std::move(result);
    return true;
}
#endif

static bool RewriteGroupingSetContexts(SelectNode &select) {
    vector<unique_ptr<ParsedExpression>> dimensions;
    // Without a bind context the FROM schema is unknown and SELECT aliases
    // cannot be told apart from input columns.
    std::unordered_set<string> input_columns;
#if YARDSTICK_GRAMMAR_EXTENSION
    MeasureInputBindings grouping_bindings;
    input_columns = SelectInputColumns(select, &grouping_bindings);
#endif
    for (auto &dimension : select.groups.group_expressions) {
        auto resolved = ResolveGroupingDimension(select, *dimension, input_columns);
#if YARDSTICK_GRAMMAR_EXTENSION
        grouping_bindings.BindJoinDimension(resolved);
#endif
        dimensions.push_back(GroupingContextExpression(*resolved));
    }
    bool changed = false;
    std::function<void(unique_ptr<ParsedExpression> &, bool)> rewrite =
        [&](unique_ptr<ParsedExpression> &expression, bool grouped_context) {
        if (!expression) return;
        if (expression->GetExpressionClass() == ExpressionClass::SUBQUERY) {
            auto &subquery = expression->Cast<SubqueryExpression>();
            rewrite(YsChildRef(subquery), grouped_context);
#if YARDSTICK_GRAMMAR_EXTENSION
            // The nested SELECT already consumed its own grouping markers.
            // Captured measures are lowered later in the enclosing SELECT.
            ParsedExpressionIterator::EnumerateQueryNodeChildren(*YsSubquery(subquery)->node,
                [&](unique_ptr<ParsedExpression> &child) { rewrite(child, grouped_context); });
#endif
            return;
        }
        if (expression->GetExpressionClass() == ExpressionClass::FUNCTION) {
            auto &function = expression->Cast<FunctionExpression>();
#if YARDSTICK_GRAMMAR_EXTENSION
            if (ProjectMeasureStates(expression)) {
                rewrite(expression, grouped_context);
                return;
            }
#endif
            if (YsFuncName(function) == "__yardstick_grouping_context" && YsArgs(function).size() == 1) {
                auto original = YsArgs(function)[0]->Copy();
                auto alias = expression->GetAlias();
                auto result = make_uniq<CaseExpression>();
                if (grouped_context && select.groups.grouping_sets.size() > 1) {
                    for (auto &grouping_set : select.groups.grouping_sets) {
                        auto value = original->Copy();
                        if (!RewriteGroupingCorrelations(value, dimensions, &grouping_set)) continue;
                        vector<unique_ptr<ParsedExpression>> conditions;
                        for (idx_t i = 0; i < dimensions.size(); i++) {
                            vector<unique_ptr<ParsedExpression>> arguments;
                            arguments.push_back(dimensions[i]->Copy());
                            auto grouping = make_uniq<OperatorExpression>(ExpressionType::GROUPING_FUNCTION,
                                                                          std::move(arguments));
                            conditions.push_back(make_uniq<ComparisonExpression>(ExpressionType::COMPARE_EQUAL,
                                std::move(grouping), YsConstant(
                                    Value::BIGINT(grouping_set.count(YsGroupIndex(i)) ? 0 : 1))));
                        }
                        auto condition = make_uniq<ConjunctionExpression>(ExpressionType::CONJUNCTION_AND,
                                                                          std::move(conditions));
                        YsCaseChecks(*result).push_back({std::move(condition), std::move(value)});
                    }
                }
                RewriteGroupingCorrelations(original, dimensions, nullptr);
                if (YsCaseChecks(*result).empty()) {
                    expression = std::move(original);
                } else {
                    // GROUPING executes in the outer grouped query. Moving it
                    // into a correlated subquery is rejected by DuckDB, and
                    // checking NULL would confuse real NULLs with subtotals.
                    YsCaseElse(*result) = std::move(original);
                    expression = std::move(result);
                }
                expression->SetAlias(alias);
                changed = true;
                return;
            }
        }
        ParsedExpressionIterator::EnumerateChildren(*expression, [&](unique_ptr<ParsedExpression> &child) {
            rewrite(child, grouped_context);
        });
    };
    for (auto &expression : select.select_list) rewrite(expression, true);
    rewrite(select.having, true);
    rewrite(select.qualify, true);
    // WHERE runs before grouping. Its measure contexts use individual rows,
    // even when the enclosing SELECT also produces grouping-set subtotals.
    rewrite(select.where_clause, false);
    std::function<void(TableRef &)> rewrite_row_predicates = [&](TableRef &table) {
        switch (table.type) {
        case TableReferenceType::JOIN: {
            auto &join = table.Cast<JoinRef>();
            rewrite_row_predicates(*join.left);
            rewrite_row_predicates(*join.right);
            rewrite(join.condition, false);
            break;
        }
        case TableReferenceType::TABLE_FUNCTION:
            rewrite(table.Cast<TableFunctionRef>().function, false);
            break;
        case TableReferenceType::EXPRESSION_LIST:
            for (auto &row : table.Cast<ExpressionListRef>().values) {
                for (auto &expression : row) rewrite(expression, false);
            }
            break;
        default:
            // Derived tables own their grouping context and are lowered as
            // separate native query scopes.
            break;
        }
    };
    if (select.from_table) rewrite_row_predicates(*select.from_table);
    ParsedExpressionIterator::EnumerateQueryNodeModifiers(select,
        [&](unique_ptr<ParsedExpression> &expression) { rewrite(expression, true); });
    return changed;
}

#if YARDSTICK_GRAMMAR_EXTENSION
// DuckDB expands aliases inside compound sort keys and disallows expansion
// of a volatile expression. When the sort depends only on projected slots,
// consume those slots after grouping, keeping LIMIT with the sort.
static bool SortProjectedSlots(SelectNode &select, const SelectAliasMap &aliases,
                               const std::unordered_set<string> &grouped) {
    if (!CurrentNativeYardstickClientContext()) return false;
    std::unordered_set<string> outputs;
    for (auto &item : select.select_list) {
        if (item->GetExpressionClass() == ExpressionClass::STAR ||
            !outputs.insert(StringUtil::Lower(YsName(item->GetName()))).second) return false;
    }
    bool needed = false;
    for (auto &modifier : select.modifiers) {
        if (modifier->type == ResultModifierType::LIMIT_MODIFIER) continue;
        if (modifier->type != ResultModifierType::ORDER_MODIFIER) return false;
        for (auto &order : modifier->Cast<OrderModifier>().orders) {
            auto &key = *order.expression;
            if (key.HasSubquery() || key.IsAggregate() || key.IsWindow()) return false;
            bool projected = true;
            ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(key, [&](const ColumnRefExpression &column) {
                auto name = StringUtil::Lower(YsName(column.GetColumnName()));
                if (column.IsQualified() || !outputs.count(name)) projected = false;
                if (&column == &key) return;
                auto found = aliases.find(name);
                if (found == aliases.end()) return;
                if (grouped.count(name)) projected = false;
                if (!found->second.has_subquery && AliasMayHaveSideEffects(*found->second.expression, select, {})) {
                    needed = true;
                }
            });
            if (!projected) return false;
        }
    }
    return needed;
}
#endif

extern "C" char* yardstick_inline_order_by_subquery_aliases(const char* sql) {
    if (!sql) {
        return nullptr;
    }

    try {
        Parser parser(YardstickParserOptions());
        parser.ParseQuery(sql);
        if (parser.statements.empty()) {
            return nullptr;
        }

        auto& stmt = parser.statements[0];
        if (stmt->type != StatementType::SELECT_STATEMENT) {
            return nullptr;
        }

        auto* select_stmt = static_cast<SelectStatement*>(stmt.get());
        if (!select_stmt->node || select_stmt->node->type != QueryNodeType::SELECT_NODE) {
            return nullptr;
        }

        auto* select_node = static_cast<SelectNode*>(select_stmt->node.get());
        bool changed = false;
        changed = RewriteGroupingSetContexts(*select_node);
        TableQualifierSet from_qualifiers;
        CollectTableQualifiers(select_node->from_table.get(), from_qualifiers);
        std::unordered_set<string> input_columns;
        bool bind_select_aliases = true;
#if YARDSTICK_GRAMMAR_EXTENSION
        input_columns = SelectInputColumns(*select_node);
        bind_select_aliases = CurrentNativeYardstickClientContext() != nullptr;
#endif

        SelectAliasMap aliases;
        bool has_subquery_alias = false;
        for (auto& expr : select_node->select_list) {
            // DuckDB cannot reuse a scalar-subquery alias in another SELECT
            // expression. Expand references in declaration order so dependent
            // aliases already contain their fully lowered definitions.
            if (bind_select_aliases && ReferencesSubqueryAlias(*expr, aliases, from_qualifiers)) {
                auto alias = expr->GetAlias();
                changed = InlineSelectAliases(expr, aliases, from_qualifiers, &input_columns) || changed;
                expr->SetAlias(alias);
            }
            if (!expr->HasAlias()) {
                continue;
            }
            bool has_subquery = expr->HasSubquery();
            aliases[NormalizeAliasName(YsName(expr->GetAlias()))] = SelectAliasEntry { expr.get(), has_subquery };
            has_subquery_alias = has_subquery_alias || has_subquery;
        }

        if (!has_subquery_alias || aliases.empty()) {
            return changed ? safe_strdup(stmt->ToString()) : nullptr;
        }

        // Preserve the same grouped-input precedence as the first pass,
        // including inside a lambda body or a compound ORDER BY key.
        std::unordered_set<string> grouped;
        for (auto &expr : select_node->groups.group_expressions) {
            auto key = ResolveGroupingDimension(*select_node, *expr, input_columns);
            if (key->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                grouped.insert(StringUtil::Lower(YsName(key->Cast<ColumnRefExpression>().GetColumnName())));
            }
        }
        if (bind_select_aliases && select_node->having &&
            ReferencesSubqueryAlias(*select_node->having, aliases, from_qualifiers)) {
            changed = InlineSelectAliases(select_node->having, aliases, from_qualifiers, &grouped) || changed;
        }
#if YARDSTICK_GRAMMAR_EXTENSION
        if (bind_select_aliases && select_node->qualify &&
            ReferencesSubqueryAlias(*select_node->qualify, aliases, from_qualifiers)) {
            changed = InlineSelectAliases(select_node->qualify, aliases, from_qualifiers, &grouped) || changed;
        }
#endif
#if YARDSTICK_GRAMMAR_EXTENSION
        if (SortProjectedSlots(*select_node, aliases, grouped)) {
            SelectNode sorted;
            sorted.modifiers = std::move(select_node->modifiers);
            sorted.select_list.push_back(make_uniq<StarExpression>());
            auto input = make_uniq<SelectStatement>();
            input->node = std::move(select_stmt->node);
            sorted.from_table = make_uniq<SubqueryRef>(std::move(input), Identifier("__ys_sort"));
            return safe_strdup(sorted.ToString());
        }
#endif
        for (auto& modifier : select_node->modifiers) {
            if (modifier->type != ResultModifierType::ORDER_MODIFIER) {
                continue;
            }

            auto& order_modifier = modifier->Cast<OrderModifier>();
            for (auto& order : order_modifier.orders) {
                if (!order.expression) {
                    continue;
                }
                if (IsSimpleSelectAliasOrder(*order.expression, aliases, from_qualifiers)) {
                    continue;
                }
                if (!ReferencesSubqueryAlias(*order.expression, aliases, from_qualifiers)) {
                    continue;
                }
                changed = InlineSelectAliases(order.expression, aliases, from_qualifiers, &grouped) || changed;
            }
        }

        if (!changed) {
            return nullptr;
        }
        return safe_strdup(stmt->ToString());
    } catch (...) {
        return nullptr;
    }
}

extern "C" char* yardstick_inline_order_by_subquery_aliases_with_ctes(
    const char* sql, const char* const* binding_ctes, size_t binding_cte_count) {
    if (binding_cte_count == 0) return yardstick_inline_order_by_subquery_aliases(sql);
#if YARDSTICK_GRAMMAR_EXTENSION
    try {
        vector<string> queries;
        for (size_t i = 0; i < binding_cte_count; i++) queries.emplace_back(binding_ctes[i]);
        NativeYardstickCteBindScope scope(queries, YardstickParserOptions());
        return yardstick_inline_order_by_subquery_aliases(sql);
    } catch (const std::exception &) {
        return nullptr;
    }
#else
    return yardstick_inline_order_by_subquery_aliases(sql);
#endif
}

//=============================================================================
// FFI Implementation: yardstick_parse_expression
//=============================================================================

bool duckdb::IsYardstickStandardAggregate(const string &name) {
    return IsStandardAggregate(name);
}

extern "C" YardstickExpressionInfo* yardstick_parse_expression(const char* expr_str) {
    auto* result = new YardstickExpressionInfo();
    result->sql = nullptr;
    result->aggregate_func = nullptr;
    result->inner_expr = nullptr;
    result->is_aggregate = false;
    result->is_identifier = false;
    result->is_scalar = false;
    result->error = nullptr;

    if (!expr_str) {
        result->error = safe_strdup("NULL expression input");
        return result;
    }

    try {
        auto expressions = YardstickParseExpressionList(expr_str, YardstickParserOptions());

        if (expressions.empty()) {
            result->error = safe_strdup("No expressions parsed");
            return result;
        }

        auto& expr = expressions[0];

        result->sql = safe_strdup(expr->ToString());
        result->is_identifier = expr->GetExpressionClass() == ExpressionClass::COLUMN_REF;
        result->is_scalar = expr->IsScalar();
        result->is_aggregate = expr->IsWindow() || ExpressionContainsAggregate(*expr);

        // If it's a simple aggregate function, extract the function name and inner expr
        if (expr->GetExpressionClass() == ExpressionClass::FUNCTION) {
            auto* func = static_cast<FunctionExpression*>(expr.get());
            result->argument_count = YsArgs(*func).size();
            if (IsYardstickAggregate(*func)) {
                result->aggregate_func = safe_strdup(StringUtil::Upper(YsFuncName(*func)));
                auto args = YsArgs(*func);
                if (!args.empty()) {
                    result->inner_expr = safe_strdup(args[0]->ToString());
                }
            }
        }

    } catch (const std::exception& e) {
        result->error = safe_strdup(e.what());
    }

    return result;
}

extern "C" int32_t yardstick_expressions_equal(const char* left, const char* right) {
    if (!left || !right) {
        return 0;
    }
    try {
        auto options = YardstickParserOptions();
        auto left_expressions = YardstickParseExpressionList(left, options);
        auto right_expressions = YardstickParseExpressionList(right, options);
        if (left_expressions.size() != 1 || right_expressions.size() != 1) {
            return 0;
        }
        return ParsedExpression::Equals(left_expressions[0], right_expressions[0]) ? 1 : 0;
    } catch (const std::exception &) {
        return 0;
    }
}

#if YARDSTICK_GRAMMAR_EXTENSION
// Sampling is an operator, so a plan can redraw its input even when every
// expression is deterministic. Check nested sources and expanded views too.
static bool ContainsReplaySample(const LogicalOperator &op) {
    if (op.type == LogicalOperatorType::LOGICAL_SAMPLE) return true;
    for (auto &child : op.children) {
        if (child && ContainsReplaySample(*child)) return true;
    }
    return false;
}

static bool ReplayPlanIsVolatile(const LogicalOperator &plan) {
    return plan.HasVolatileExpressions() || plan.HasSideEffects() || ContainsReplaySample(plan);
}

bool duckdb::NativeReplayIsVolatile(QueryNode &query, const vector<QueryNode *> &local_scopes) {
    auto probe = query.Copy();
    auto bound = BindNativeYardstickProbe(*probe, local_scopes);
    return ReplayPlanIsVolatile(*bound.plan);
}
#else
// DuckDB 1.5 has no LogicalOperator::HasVolatileExpressions. Use its
// expression visitor to check the bound overloads on each plan node.
static bool LegacyReplayIsVolatile(LogicalOperator &op) {
    bool found = false;
    LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expression) {
        found |= (*expression)->IsVolatile();
    });
    for (auto &child : op.children) {
        if (child && LegacyReplayIsVolatile(*child)) return true;
    }
    return found;
}
#endif

// A positional join pairs individual rows. An ASOF join can select just
// one row among tied matches on the right. Comparing projected dimensions
// cannot recover that occurrence, even with a null-safe equality.
static bool CheckJoinOccurrences(const TableRef &table, const string &source) {
    if (table.sample) {
        throw ParserException("VISIBLE cannot replay a sampled join input");
    }
    if (table.type != TableReferenceType::JOIN) {
        TableQualifierSet qualifiers;
        CollectTableQualifiers(&table, qualifiers);
        return qualifiers.count(source) != 0;
    }
    auto &join = table.Cast<JoinRef>();
    bool left = CheckJoinOccurrences(*join.left, source);
    bool right = CheckJoinOccurrences(*join.right, source);
    if ((left || right) && join.ref_type == JoinRefType::POSITIONAL) {
        throw ParserException("VISIBLE cannot identify individual source rows in a POSITIONAL join");
    }
    if (right && join.ref_type == JoinRefType::ASOF) {
        throw ParserException("VISIBLE cannot identify individual source rows on the right of an ASOF join");
    }
    return left || right;
}

// A foreign key partitions a measure only when it participates in a
// predicate connecting it to that source. Other columns of the joined
// relation (e.g. the product sold to a customer) remain unrelated.
static bool IsJoinedGroupingKey(SelectNode &select, ParsedExpression &key, const string &source) {
    vector<const ColumnRefExpression *> columns;
    ParsedExpressionIterator::VisitExpressionClass(key, ExpressionClass::COLUMN_REF,
        [&](const ParsedExpression &column) { columns.push_back(&column.Cast<ColumnRefExpression>()); });
    auto owned_by_source = [&](const ColumnRefExpression &column) {
        auto &names = YsColumnNames(column);
        if (names.size() > 1) return YsSameName(names[names.size() - 2], source);
        // A legal unqualified ON reference has a unique owner. Check it
        // against the source projection, never against another table's key.
        for (auto &input : select.select_list) {
            if (input->GetExpressionClass() != ExpressionClass::COLUMN_REF) continue;
            auto &path = YsColumnNames(input->Cast<ColumnRefExpression>());
            if (path.size() == 2 && YsSameName(path[0], source) && path.back() == names.back()) return true;
        }
        return false;
    };
    for (auto column : columns) {
        if (owned_by_source(*column)) return true;
    }
    std::function<bool(ParsedExpression &)> depends = [&](ParsedExpression &predicate) {
        if (predicate.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
            for (auto child : YsChildren(predicate.Cast<ConjunctionExpression>())) {
                if (depends(*child)) return true;
            }
            return false;
        }
        bool local = false, grouped = false;
        ParsedExpressionIterator::VisitExpressionClass(predicate, ExpressionClass::COLUMN_REF,
            [&](const ParsedExpression &ref) {
                auto &column = ref.Cast<ColumnRefExpression>();
                local |= owned_by_source(column);
                auto &path = YsColumnNames(column);
                for (auto key_column : columns) {
                    auto &key_path = YsColumnNames(*key_column);
                    if (key_path.back() != path.back()) continue;
                    grouped |= path.size() == 1 || key_path.size() == 1 ||
                        key_path[key_path.size() - 2] == path[path.size() - 2];
                }
            });
        return local && grouped;
    };
    std::function<bool(TableRef &)> visit = [&](TableRef &table) {
        if (table.type != TableReferenceType::JOIN) return false;
        auto &join = table.Cast<JoinRef>();
        if (join.condition && depends(*join.condition)) return true;
        TableQualifierSet left, right;
        if (!join.using_columns.empty()) {
            CollectTableQualifiers(join.left.get(), left);
            CollectTableQualifiers(join.right.get(), right);
        }
        for (auto &name : join.using_columns) {
            for (auto column : columns) {
                auto &path = YsColumnNames(*column);
                if (path.size() < 2 || path.back() != name) continue;
                auto peer = NormalizeAliasName(YsName(path[path.size() - 2]));
                auto owner = NormalizeAliasName(source);
                if ((left.count(owner) && right.count(peer)) || (left.count(peer) && right.count(owner))) return true;
            }
        }
        return visit(*join.left) || visit(*join.right);
    };
    return (select.from_table && visit(*select.from_table)) || (select.where_clause && depends(*select.where_clause));
}

#if YARDSTICK_GRAMMAR_EXTENSION
static unique_ptr<LogicalOperator> BindJoinReplay(SelectNode &select, const ParserOptions &options,
                                                  const char *const *outer_queries, size_t outer_count) {
    auto probe = select.Copy();
    size_t wrappers = 0;
    for (size_t depth = 0; ; depth++) {
        // Most nested joins are self-contained. Attach only as many outer
        // FROM scopes as the binder needs, nearest first. None of their
        // projections or filters should be part of the replay check.
        try {
            auto plan = BindNativeYardstickProbe(*probe->Copy()).plan;
            // The binder plans each generated SELECT EXISTS as a projection
            // over a dependent join. Its left input only supplies bindings.
            // If the plan shape changes, inspect the remaining tree in full.
            for (size_t i = 0; i < wrappers; i++) {
                if (plan->type != LogicalOperatorType::LOGICAL_PROJECTION || plan->children.size() != 1) break;
                auto &join = *plan->children[0];
                if (join.type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN || join.children.size() != 2) break;
                auto inner = std::move(join.children[1]);
                plan = std::move(inner);
            }
            return plan;
        } catch (const std::exception &error) {
            if (depth >= outer_count || ErrorData(error).Type() != ExceptionType::BINDER) throw;
        }
        Parser parser(options);
        parser.ParseQuery(outer_queries[depth]);
        auto &parent = *parser.statements.at(0)->Cast<SelectStatement>().node;
        if (parent.type != QueryNodeType::SELECT_NODE) continue;
        auto subquery = make_uniq<SubqueryExpression>();
        subquery->GetSubqueryTypeMutable() = SubqueryType::EXISTS;
        subquery->SubqueryMutable() = make_uniq<SelectStatement>();
        subquery->SubqueryMutable()->node = std::move(probe);
        auto wrapper = make_uniq<SelectNode>();
        wrapper->select_list.push_back(std::move(subquery));
        wrapper->from_table = std::move(parent.Cast<SelectNode>().from_table);
        probe = std::move(wrapper);
        wrappers++;
    }
}
#endif

static void RejectSampledReplay(const LogicalOperator &op) {
    if (op.type == LogicalOperatorType::LOGICAL_SAMPLE) {
        throw ParserException("VISIBLE cannot replay a sampled join input");
    }
    for (auto &child : op.children) RejectSampledReplay(*child);
}

static void ValidateReplayedJoin(SelectNode &select, const string &source, const ParserOptions &options,
                                 const char *const *binding_ctes, size_t binding_count,
                                 const char *const *outer_queries, size_t outer_count) {
    if (select.from_table) CheckJoinOccurrences(*select.from_table, NormalizeAliasName(source));
    // Bind the caller's input without the generated membership correlations.
    // Bound expressions distinguish e.g. a macro called median from the
    // aggregate function and include nested catalog views and table macros.
#if YARDSTICK_GRAMMAR_EXTENSION
    if (!CurrentNativeYardstickClientContext()) return;
    unique_ptr<NativeYardstickCteBindScope> replay_scope;
    if (binding_count) {
        vector<string> bindings(binding_ctes, binding_ctes + binding_count);
        replay_scope = make_uniq<NativeYardstickCteBindScope>(bindings, options);
    }
    auto plan = BindJoinReplay(select, options, outer_queries, outer_count);
    bool unsafe = plan->HasVolatileExpressions() || plan->HasSideEffects();
#else
    auto context = LegacyYardstickBindingContext();
    if (!context) return;
    auto probe = select.Copy();
    // In the legacy frontend all WITH declarations belong to the same
    // SELECT. Restore them on the probe only, never on the emitted EXISTS.
    for (size_t i = 0; i < binding_count; ++i) {
        Parser parser(options);
        parser.ParseQuery(binding_ctes[i]);
        auto &scope = *parser.statements.at(0)->Cast<SelectStatement>().node;
        for (auto &entry : scope.cte_map.map) {
            probe->cte_map.map.insert(entry.first, entry.second->Copy());
        }
    }
    auto plan = Binder::CreateBinder(*context)->Bind(*probe).plan;
    bool unsafe = LegacyReplayIsVolatile(*plan);
#endif
    RejectSampledReplay(*plan);
    if (unsafe) {
        throw ParserException("VISIBLE cannot replay a volatile or unproven join predicate");
    }
}

static bool LegacyJoinFunctionCanRepeat(const ParsedExpression &call);

namespace {
struct VisibleFilterScope {
    bool qualify_outer = false;
    bool check_legacy_replay = false;
    bool unqualified_is_local = true;
    bool alias_is_local = true;
    bool inner_alias_shadowed = false;
    TableQualifierSet aliases;
    TableQualifierSet lambda_parameters;
};

class VisibleFilterRewriter {
public:
    VisibleFilterRewriter(string local_alias, const ParserOptions &options)
        : local_alias(std::move(local_alias)), options(options) {
    }

    std::unordered_map<string, unique_ptr<ParsedExpression>> dimensions;

    void Expression(unique_ptr<ParsedExpression> &expression, VisibleFilterScope scope, bool table_function = false) {
        if (!expression) {
            return;
        }
        // The scope walk includes derived tables and scalar subqueries in
        // ON and WHERE. A top-level predicate walk would miss their calls.
        if (scope.check_legacy_replay && !table_function && expression->GetExpressionClass() == ExpressionClass::FUNCTION &&
            !LegacyJoinFunctionCanRepeat(*expression)) {
            throw ParserException("VISIBLE cannot replay a volatile or unproven join predicate");
        }
        if (expression->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
            auto &names = YsColumnNames(expression->Cast<ColumnRefExpression>());
            if (scope.lambda_parameters.count(StringUtil::Lower(YsName(names[0])))) {
                return;
            }
            // Bind the projected column first. In v.detail.m the final
            // identifier is a field, even when m is itself a measure.
#if YARDSTICK_GRAMMAR_EXTENSION
            // During CREATE MACRO, arguments are still lexical values.
            // Only the invocation has concrete expressions to substitute.
            if (names.size() == 1 && NativeYardstickParseScope::IsMacroParameter(names.front())) return;
#endif
            idx_t root = 0;
            if (scope.alias_is_local && !local_alias.empty()) {
                for (idx_t i = 0; i + 1 < names.size(); i++) {
                    if (YsSameName(names[i], local_alias)) {
                        root = i + 1;
                        break;
                    }
                }
            }
            auto key = StringUtil::Lower(YsName(names[root]));
            auto entry = dimensions.find(key);
            bool local = root || (scope.unqualified_is_local && !scope.aliases.count(key) &&
                                  (names.size() == 1 || entry != dimensions.end()));
            if (local) {
                if (scope.qualify_outer) {
                    if (!root) YsPrependQualifier(expression->Cast<ColumnRefExpression>(), local_alias);
                    return;
                }
                if (scope.inner_alias_shadowed) {
                    throw ParserException("Conflicting recomputation alias in visible filter");
                }
                auto alias = expression->GetAlias();
                unique_ptr<ParsedExpression> replacement;
                if (entry == dimensions.end()) {
                    replacement = make_uniq<ColumnRefExpression>(names[root], YsIdent("_inner"));
                } else {
                    replacement = entry->second->Copy();
                }
                for (idx_t i = root + 1; i < names.size(); i++) {
                    replacement = make_uniq<OperatorExpression>(ExpressionType::STRUCT_EXTRACT,
                        std::move(replacement), YsConstant(Value(YsName(names[i]))));
                }
                expression = std::move(replacement);
                expression->SetAlias(std::move(alias));
            }
            return;
        }
        if (expression->GetExpressionClass() == ExpressionClass::LAMBDA) {
            auto &lambda = expression->Cast<LambdaExpression>();
            if (YsIsKeywordLambda(lambda)) {
                string error;
                auto parameters = lambda.ExtractColumnRefExpressions(error);
                if (!error.empty()) throw ParserException(error);
                for (auto &parameter : parameters) {
                    auto &names = YsColumnNames(parameter.get().Cast<ColumnRefExpression>());
                    if (names.size() != 1) throw ParserException("Invalid lambda parameter in visible filter");
                    scope.lambda_parameters.insert(StringUtil::Lower(YsName(names[0])));
                }
                Expression(YsLambdaBody(lambda), scope);
                return;
            }
            // Arrow expressions also represent JSON access. Only explicit
            // lambda syntax establishes parameter bindings before binding.
        }
        if (expression->GetExpressionClass() == ExpressionClass::SUBQUERY) {
            auto &subquery = expression->Cast<SubqueryExpression>();
            // IN/ANY's left operand belongs to the containing expression scope.
            Expression(YsChildRef(subquery), scope);
            Query(*YsSubquery(subquery)->node, scope);
            return;
        }
        ParsedExpressionIterator::EnumerateChildren(*expression,
            [&](unique_ptr<ParsedExpression> &child) { Expression(child, scope); });
    }

    void AddDimension(const char *name, const char *sql) {
        auto expressions = YardstickParseExpressionList(sql, options);
        if (expressions.size() != 1 || expressions[0]->HasSubquery()) {
            throw ParserException("Unsupported dimension in visible filter");
        }
        ParsedExpressionIterator::VisitExpressionClassMutable(*expressions[0], ExpressionClass::COLUMN_REF,
            [](ParsedExpression &expression) {
                auto &names = YsColumnNames(expression.Cast<ColumnRefExpression>());
                auto column = names.back();
                names = {YsIdent("_inner"), std::move(column)};
            });
        dimensions.emplace(StringUtil::Lower(name), std::move(expressions[0]));
    }

private:
    string local_alias;
    const ParserOptions &options;

    void Qualifiers(const TableRef &table, TableQualifierSet &qualifiers) {
        CollectTableQualifiers(&table, qualifiers);
        if (table.type == TableReferenceType::JOIN) {
            auto &join = table.Cast<JoinRef>();
            Qualifiers(*join.left, qualifiers);
            Qualifiers(*join.right, qualifiers);
        } else if (table.type == TableReferenceType::TABLE_FUNCTION && table.alias.empty()) {
            auto &function = table.Cast<TableFunctionRef>();
            if (function.function->GetExpressionClass() == ExpressionClass::FUNCTION) {
                AddTableQualifier(qualifiers, YsFuncName(function.function->Cast<FunctionExpression>()));
            }
        }
    }

    VisibleFilterScope WithBindings(const TableRef &table, VisibleFilterScope scope) {
        if (table.type == TableReferenceType::EMPTY_FROM) return scope;
        scope.unqualified_is_local = false;
        TableQualifierSet qualifiers;
        Qualifiers(table, qualifiers);
        scope.alias_is_local = scope.alias_is_local &&
            !qualifiers.count(NormalizeAliasName(local_alias));
        scope.inner_alias_shadowed = scope.inner_alias_shadowed || qualifiers.count("_inner");
        return scope;
    }

    void Query(QueryNode &query, VisibleFilterScope outer) {
        // CTE bodies cannot see the containing SELECT's FROM bindings.
        for (auto &entry : query.cte_map.map) {
            if (!YsCteNode(*entry.second)) {
                throw ParserException("Unsupported CTE in visible filter");
            }
            Query(*YsCteNode(*entry.second), outer);
        }
        auto scope = outer;
        switch (query.type) {
        case QueryNodeType::SELECT_NODE: {
            auto &select = query.Cast<SelectNode>();
            if (select.from_table && select.from_table->type != TableReferenceType::EMPTY_FROM) {
                scope = WithBindings(*select.from_table, outer);
                // A derived table's own alias is not visible inside its body.
                Table(*select.from_table, outer);
            }
            for (auto &item : select.select_list) {
                Expression(item, scope);
                if (item->HasAlias()) {
                    scope.aliases.insert(StringUtil::Lower(YsName(item->GetAlias())));
                }
            }
            for (auto &group : select.groups.group_expressions) Expression(group, scope);
            Expression(select.where_clause, scope);
            Expression(select.having, scope);
            Expression(select.qualify, scope);
            break;
        }
        case QueryNodeType::SET_OPERATION_NODE:
            for (auto &child : query.Cast<SetOperationNode>().children) Query(*child, outer);
            // Set result modifiers reference output columns, not base rows.
            scope.unqualified_is_local = false;
            break;
        case QueryNodeType::RECURSIVE_CTE_NODE: {
            auto &cte = query.Cast<RecursiveCTENode>();
            Query(*cte.left, outer);
            Query(*cte.right, outer);
            scope.unqualified_is_local = false;
            for (auto &key : cte.key_targets) Expression(key, scope);
            break;
        }
        default:
            throw ParserException("Unsupported query in visible filter");
        }
        ParsedExpressionIterator::EnumerateQueryNodeModifiers(query,
            [&](unique_ptr<ParsedExpression> &expression) { Expression(expression, scope); });
    }

    void Table(TableRef &table, VisibleFilterScope scope) {
        switch (table.type) {
        case TableReferenceType::JOIN: {
            auto &join = table.Cast<JoinRef>();
            Table(*join.left, scope);
            Table(*join.right, WithBindings(*join.left, scope));
            Expression(join.condition, WithBindings(table, scope));
            break;
        }
        case TableReferenceType::SUBQUERY:
            Query(*table.Cast<SubqueryRef>().subquery->node, scope);
            break;
        case TableReferenceType::EXPRESSION_LIST:
            for (auto &row : table.Cast<ExpressionListRef>().values)
                for (auto &expression : row) Expression(expression, scope);
            break;
        case TableReferenceType::TABLE_FUNCTION: {
            auto &function = table.Cast<TableFunctionRef>();
            Expression(function.function, scope, true);
            if (function.subquery) Query(*function.subquery->node, scope);
            break;
        }
        case TableReferenceType::BASE_TABLE:
        case TableReferenceType::EMPTY_FROM:
            break;
        default:
            throw ParserException("Unsupported table in visible filter");
        }
    }
};
} // namespace

// De Morgan, distributivity, idempotence, and absorption hold for SQL's
// three-valued AND/OR/NOT. Normalize before separating dimension predicates so
// equivalent NOT and factorable OR forms retain the same independent filters.
static unique_ptr<ParsedExpression> ContextNegationNormalForm(const ParsedExpression &expression, bool negate = false) {
    auto type = expression.GetExpressionType();
    if (type == ExpressionType::OPERATOR_NOT) {
        auto &children = YsConstChildren(expression.Cast<OperatorExpression>());
        if (children.size() == 1) return ContextNegationNormalForm(*children[0], !negate);
    }
    if (type == ExpressionType::CONJUNCTION_AND || type == ExpressionType::CONJUNCTION_OR) {
        if (negate) type = type == ExpressionType::CONJUNCTION_AND
            ? ExpressionType::CONJUNCTION_OR : ExpressionType::CONJUNCTION_AND;
        vector<unique_ptr<ParsedExpression>> children;
        for (auto &child : YsConstChildren(expression.Cast<ConjunctionExpression>())) {
            children.push_back(ContextNegationNormalForm(*child, negate));
        }
        return make_uniq<ConjunctionExpression>(type, std::move(children));
    }
    auto result = expression.Copy();
    if (!negate) return result;
    return make_uniq<OperatorExpression>(ExpressionType::OPERATOR_NOT, std::move(result));
}

using ContextClause = vector<unique_ptr<ParsedExpression>>;
using ContextConjunction = vector<ContextClause>;

static bool ContextFunctionCanRepeat(const FunctionExpression &function) {
#if YARDSTICK_GRAMMAR_EXTENSION
    auto *context = CurrentNativeYardstickClientContext();
    if (!context) return false;
    try {
        auto entry = Catalog::GetEntry<ScalarFunctionCatalogEntry>(
            *context, function.GetQualifiedName(), OnEntryNotFound::RETURN_NULL);
        if (!entry || entry->functions.functions.empty()) return false;
        for (auto &overload : entry->functions.functions) {
            if (overload->GetStability() == FunctionStability::VOLATILE) return false;
        }
        return true;
    } catch (const std::exception &) {
        return false; // No catalog proof permits no evaluation-changing rewrite.
    }
#else
    return false; // No bind context, so no catalog proof that the call is stable.
#endif
}

bool duckdb::ContextExpressionCanRepeat(const ParsedExpression &expression) {
    if (expression.GetExpressionClass() == ExpressionClass::SUBQUERY) return false;
    if (expression.GetExpressionClass() == ExpressionClass::FUNCTION &&
        !ContextFunctionCanRepeat(expression.Cast<FunctionExpression>())) return false;
    bool repeatable = true;
    ParsedExpressionIterator::EnumerateChildren(expression, [&](const ParsedExpression &child) {
        repeatable &= ContextExpressionCanRepeat(child);
    });
    return repeatable;
}

// Membership replays the caller's join for each measure. Volatile filters
// could otherwise select different facts for COUNT(*) and AGGREGATE(count).
static bool LegacyJoinFunctionCanRepeat(const ParsedExpression &call) {
    auto &function = call.Cast<FunctionExpression>();
    auto name = StringUtil::Lower(YsFuncName(function));
    // Parser-only callbacks have no binding context to inspect overloads.
    return name != "nextval" && name != "random" && name != "uuid" &&
           name != "gen_random_uuid" && name != "uuidv4" && name != "uuidv7";
}

static ContextConjunction ContextConjunctiveNormalForm(const ParsedExpression &expression) {
    constexpr idx_t MAX_CONTEXT_CLAUSES = 128;
    auto type = expression.GetExpressionType();
    if (type != ExpressionType::CONJUNCTION_AND && type != ExpressionType::CONJUNCTION_OR) {
        ContextClause clause;
        clause.push_back(expression.Copy());
        ContextConjunction result;
        result.push_back(std::move(clause));
        return result;
    }
    ContextConjunction result;
    for (auto &child : YsConstChildren(expression.Cast<ConjunctionExpression>())) {
        auto next = ContextConjunctiveNormalForm(*child);
        if (result.empty()) {
            result = std::move(next);
        } else if (type == ExpressionType::CONJUNCTION_AND) {
            for (auto &clause : next) result.push_back(std::move(clause));
        } else {
            if (next.size() > MAX_CONTEXT_CLAUSES / result.size()) {
                throw ParserException("AT dimension replacement requires a simpler predicate; use an explicit AT WHERE predicate");
            }
            ContextConjunction product;
            for (auto &left : result) {
                for (auto &right : next) {
                    ContextClause clause;
                    for (auto &atom : left) clause.push_back(atom->Copy());
                    for (auto &atom : right) clause.push_back(atom->Copy());
                    product.push_back(std::move(clause));
                }
            }
            result = std::move(product);
        }
        if (result.size() > MAX_CONTEXT_CLAUSES) {
            throw ParserException("AT dimension replacement requires a simpler predicate; use an explicit AT WHERE predicate");
        }
    }
    return result;
}

// Walk only free operands. Lambda parameters own their field paths, and
// scalar subqueries require an independent check before entering their scope.
static void WalkContextInputs(unique_ptr<ParsedExpression> &node,
                              const std::function<bool(unique_ptr<ParsedExpression> &)> &visit,
                              const std::unordered_set<string> &locals = {}) {
    if (node->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
        auto &names = YsColumnNames(node->Cast<ColumnRefExpression>());
        if (locals.count(StringUtil::Lower(YsName(names.front())))) return;
    }
    if (!visit(node) || node->GetExpressionClass() == ExpressionClass::SUBQUERY) return;
    if (node->GetExpressionClass() == ExpressionClass::LAMBDA) {
        auto &lambda = node->Cast<LambdaExpression>();
        if (YsIsKeywordLambda(lambda)) {
            auto body = locals;
            string error;
            for (auto &parameter : lambda.ExtractColumnRefExpressions(error)) {
                auto &names = YsColumnNames(parameter.get().Cast<ColumnRefExpression>());
                body.insert(StringUtil::Lower(YsName(names.front())));
            }
            if (!error.empty()) throw ParserException(error);
            WalkContextInputs(YsLambdaBody(lambda), visit, body);
            return;
        }
    }
    ParsedExpressionIterator::EnumerateChildren(*node, [&](unique_ptr<ParsedExpression> &child) {
        WalkContextInputs(child, visit, locals);
    });
}

static unique_ptr<ParsedExpression> ContextDimensionReference(const ParsedExpression &expression,
                                                             const string &source_alias) {
    auto result = expression.Copy();
    WalkContextInputs(result, [&](unique_ptr<ParsedExpression> &column) {
        if (column->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
            auto &names = YsColumnNames(column->Cast<ColumnRefExpression>());
            if (names.size() > 2 && YsSameName(names[0], source_alias)) {
                names.erase(names.begin());
            } else if (names.size() == 1 || (names.size() == 2 && YsSameName(names[0], source_alias))) {
                auto name = names.back();
                names = {YsIdent("_inner"), std::move(name)};
            }
        }
        return true;
    });
    return result;
}

#if YARDSTICK_GRAMMAR_EXTENSION
namespace {
struct CurrentDomainData final : FunctionData {
    explicit CurrentDomainData(LogicalType comparison_p) : comparison(std::move(comparison_p)) {}
    LogicalType comparison;

    unique_ptr<FunctionData> Copy() const override { return make_uniq<CurrentDomainData>(comparison); }
    bool Equals(const FunctionData &other) const override {
        return comparison == other.Cast<CurrentDomainData>().comparison;
    }
};

unique_ptr<FunctionData> BindCurrentDomain(BindScalarFunctionInput &input) {
    auto &arguments = input.GetArguments();
    auto &dimension = arguments[0]->GetReturnType();
    auto &choices = arguments[1]->GetReturnType();
    if (!StructType::IsStruct(choices)) throw BinderException("Expected a row of CURRENT choices");
    // Use the same left-to-right comparison binding as DuckDB's IN operator.
    // A heterogeneous row keeps each original type until this step.
    auto comparison = dimension;
    for (auto &field : StructType::GetChildTypes(choices)) {
        comparison = BoundComparisonExpression::BindComparison(input.GetClientContext(), comparison, field.second,
                                                                 ExpressionType::COMPARE_IN);
    }
    input.GetBoundFunction().SetReturnType(LogicalType::LIST(LogicalType::STRUCT({{"v", dimension}})));
    return make_uniq<CurrentDomainData>(std::move(comparison));
}

// Monotone numeric casts are injective at this value iff neither adjacent
// representable key maps to the same comparison value. For DECIMAL advance
// the unscaled integer by one, not the displayed value by one.
bool HasMatchingNeighbor(const Value &key, const Value &comparison_value) {
    const auto &type = key.type();
    if (!comparison_value.type().IsFloating() || (!type.IsIntegral() && type.id() != LogicalTypeId::DECIMAL)) {
        return false;
    }
    for (bool next : {false, true}) {
        if (key == (next ? Value::MaximumValue(type) : Value::MinimumValue(type))) continue;
        Value neighbor;
        if (type.id() == LogicalTypeId::DECIMAL) {
            auto raw = IntegralValue::Get(key) + (next ? 1 : -1);
            auto width = DecimalType::GetWidth(type);
            auto scale = DecimalType::GetScale(type);
            neighbor = type.InternalType() == PhysicalType::INT128 ? Value::DECIMAL(raw, width, scale)
                : Value::DECIMAL(static_cast<int64_t>(raw), width, scale);
        } else if (type.id() == LogicalTypeId::UHUGEINT) {
            auto raw = key.GetValue<uhugeint_t>();
            neighbor = Value::UHUGEINT(next ? raw + 1 : raw - 1);
        } else {
            neighbor = Value::Numeric(type, key.GetValue<hugeint_t>() + (next ? 1 : -1));
        }
        if (neighbor.DefaultCastAs(comparison_value.type()) == comparison_value) return true;
    }
    return false;
}

void CurrentDomainFunction(DataChunk &input, ExpressionState &state, Vector &result) {
    auto &context = state.GetContext();
    auto &comparison = state.expr.Cast<BoundFunctionExpression>().BindInfo()->Cast<CurrentDomainData>().comparison;
    auto &dimension = input.data[0].GetType();
    auto &entry = ListType::GetChildType(result.GetType());
    for (idx_t row = 0; row < input.size(); row++) {
        auto operands = input.data[1].GetValue(row);
        auto null_safe = input.data[2].GetValue(row);
        vector<Value> candidates;
        bool unknown = operands.IsNull();
        if (!unknown) {
            for (auto &operand : StructValue::GetChildren(operands)) {
                if (operand.IsNull()) {
                    if (!null_safe.IsNull() && null_safe.GetValue<bool>()) {
                        candidates.push_back(Value::STRUCT(entry, {Value(dimension)}));
                    }
                    continue;
                }
                auto compared = operand.CastAs(context, comparison);
                auto key = compared.TryCastAs(context, dimension);
                if (!key || key->CastAs(context, comparison) != compared) continue;
                if ((dimension.id() == LogicalTypeId::VARCHAR && comparison.id() != LogicalTypeId::VARCHAR) ||
                    HasMatchingNeighbor(*key, compared)) {
                    unknown = true;
                    break;
                }
                candidates.push_back(Value::STRUCT(entry, {std::move(*key)}));
            }
        }
        result.SetValue(row, unknown ? Value(result.GetType()) : Value::LIST(entry, std::move(candidates)));
    }
}
} // namespace

void duckdb::RegisterYardstickCurrentDomain(ExtensionLoader &loader) {
    ScalarFunction function("__yardstick_current_domain", {LogicalType::ANY, LogicalType::ANY, LogicalType::BOOLEAN},
                            LogicalType::ANY, CurrentDomainFunction, BindCurrentDomain);
    function.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
    function.SetFallible();
    loader.RegisterFunction(std::move(function));
}
#endif

// CURRENT observes the finite choices allowed by the predicate, even when
// the outer scan is empty. An unconstrained disjunct makes the union unknown.
// For a conjunction, intersect every available constraint before testing size.
string duckdb::CurrentDomainSQL(const string &values, const string &type_reference, bool null_safe) {
#if YARDSTICK_GRAMMAR_EXTENSION
    return "system.main.__yardstick_current_domain(cast_to_type(NULL, " + type_reference +
           "), system.main.\"row\"(" + values + "), " + (null_safe ? "true" : "false") + ")";
#else
    // Keep the comparison in DuckDB's common type. A failed or lossy cast
    // cannot prove a dimension value. In particular, numeric equality on a
    // string key may match both '1' and '01', so it cannot prove uniqueness.
    // The type reference can contain ANY_VALUE, which DuckDB 1.5 rejects
    // inside TRY. Bind a typed NULL alongside the operands before entering
    // the lambda so TRY only sees scalar arguments, even on an empty scan.
    auto domain = "struct_pack(choices := [" + values + "], key := cast_to_type(NULL, " + type_reference + "))";
    string typed = "TRY(cast_to_type(__ys_value, __ys_domain.key))";
    string comparison = null_safe ? " IS NOT DISTINCT FROM " : " = ";
    // Check both adjacent integers in the comparison type. Above 2^24
    // a FLOAT can still be unique when both halfway values round away.
    auto neighbor = [](const string &offset) {
        auto integer = "CAST(__ys_value AS HUGEINT)" + offset;
        return "try_cast(__ys_value AS DOUBLE) = CASE typeof(__ys_value) WHEN 'FLOAT' THEN TRY(CAST(" +
            integer + " AS FLOAT)) WHEN 'DOUBLE' THEN TRY(CAST(" + integer + " AS DOUBLE)) END";
    };
    auto ambiguous = "(typeof(__ys_domain.key) = 'VARCHAR' AND typeof(__ys_value) <> 'VARCHAR') OR "
        "(typeof(__ys_domain.key) IN ('INTEGER','UINTEGER','BIGINT','UBIGINT','HUGEINT','UHUGEINT') AND "
        "typeof(__ys_value) IN ('FLOAT','DOUBLE') AND " + typed + " IS NOT NULL AND "
        "(try_cast(__ys_value AS HUGEINT) IS NULL OR " + neighbor(" - 1") + " OR " + neighbor(" + 1") + "))";
    return "list_transform([" + domain + "], lambda __ys_domain: list_transform(__ys_domain.choices, "
           "lambda __ys_value: CASE WHEN __ys_value IS NOT NULL AND (" + ambiguous +
           ") THEN struct_pack(v := __ys_domain.key) WHEN __ys_value" + comparison + typed +
           " THEN struct_pack(v := " + typed + ") END))[1]";
#endif
}

string duckdb::CurrentIntersectionSQL(const string &left, const string &right) {
    std::unique_ptr<char, decltype(&yardstick_free)> result(
        yardstick_current_intersection(left.c_str(), right.c_str()), yardstick_free);
    if (!result) throw ParserException("Invalid text in CURRENT intersection");
    return result.get();
}

string duckdb::CurrentSingletonSQL(const string &domain) {
    std::unique_ptr<char, decltype(&yardstick_free)> result(yardstick_current_singleton(domain.c_str()), yardstick_free);
    if (!result) throw ParserException("Invalid text in CURRENT choices");
    return result.get();
}

extern "C" char* yardstick_current_domain(const char* values, const char* type_reference, bool null_safe) {
    return safe_strdup(CurrentDomainSQL(values, type_reference, null_safe));
}

static bool FrozenWindowChoice(const ParsedExpression &value) {
    if (value.GetExpressionClass() != ExpressionClass::COLUMN_REF) return false;
    auto &names = YsColumnNames(value.Cast<ColumnRefExpression>());
    return names.size() == 2 && YsSameName(names[0], "__ys_window_stage") &&
        StringUtil::StartsWith(YsName(names[1]), "__ys_choice_");
}

static const ParsedExpression *CurrentCandidateExpression(ParsedExpression &value) {
    if (value.GetExpressionClass() == ExpressionClass::SUBQUERY) {
        auto &subquery = value.Cast<SubqueryExpression>();
#if YARDSTICK_NEW_EXPR_API
        if (subquery.GetSubqueryType() != SubqueryType::SCALAR) return {};
#else
        if (subquery.subquery_type != SubqueryType::SCALAR) return {};
#endif
        if (!YsSubquery(subquery) || YsSubquery(subquery)->node->type != QueryNodeType::SELECT_NODE) return {};
        auto &select = YsSubquery(subquery)->node->Cast<SelectNode>();
        if (select.select_list.size() != 1 || select.where_clause || select.having || select.qualify ||
            !select.groups.group_expressions.empty() || !select.modifiers.empty() ||
            (select.from_table && select.from_table->type != TableReferenceType::EMPTY_FROM)) return {};
        return CurrentCandidateExpression(*select.select_list[0]);
    }
    // A probe must not replay a volatile call or capture another row's column.
    if (!ContextExpressionCanRepeat(value)) return {};
    if (!value.IsScalar()) {
        bool constant = true;
        auto probe = value.Copy();
        WalkContextInputs(probe, [&](unique_ptr<ParsedExpression> &node) {
            if (node->GetExpressionClass() == ExpressionClass::COLUMN_REF) constant &= FrozenWindowChoice(*node);
            return constant;
        });
        if (!constant) return {};
    }
    return &value;
}

static string CurrentCandidate(ParsedExpression &value) {
    auto candidate = CurrentCandidateExpression(value);
    return candidate ? candidate->ToString() : string();
}

// A range alone may not prove a singleton, but it can still reject a value
// supplied by an equality or IN. Only evaluate predicates depending exclusively
// on this dimension and safe to repeat.
static string CurrentChoiceFilter(ParsedExpression &predicate, const ParsedExpression &dimension,
                                  const string &qualifier) {
    auto filter = predicate.Copy();
    bool other_column = false;
    WalkContextInputs(filter, [&](unique_ptr<ParsedExpression> &expr) {
        if (expr->GetExpressionClass() == ExpressionClass::SUBQUERY) {
            // An uncorrelated, repeatable SELECT without FROM has the same
            // scalar value as its projection. Never replay a relation here.
            auto value = CurrentCandidateExpression(*expr);
            if (!value) other_column = true;
            else expr = value->Copy();
            return false;
        }
        if (ContextDimensionReference(*expr, qualifier)->Equals(dimension)) {
            expr = make_uniq<ColumnRefExpression>(YsIdent("v"), YsIdent("__ys_current_item"));
            return false;
        }
        if (expr->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
            other_column |= !FrozenWindowChoice(*expr);
        }
        return true;
    });
    // Constants such as FALSE or NULL can invalidate every candidate.
    return !other_column && ContextExpressionCanRepeat(*filter) ? filter->ToString() : string();
}

static string CurrentChoices(ParsedExpression &predicate, const ParsedExpression &dimension,
                             const string &qualifier, const string &type_reference, vector<string> *residual = nullptr) {
    auto type = predicate.GetExpressionType();
    if (type == ExpressionType::CONJUNCTION_AND || type == ExpressionType::CONJUNCTION_OR) {
        bool intersect = type == ExpressionType::CONJUNCTION_AND;
        string choices;
        vector<string> filters;
        for (auto *child : YsChildren(predicate.Cast<ConjunctionExpression>())) {
            auto term = CurrentChoices(*child, dimension, qualifier, type_reference, intersect ? &filters : nullptr);
            if (term.empty() && !intersect) {
                auto constant = CurrentCandidate(*child);
                if (constant.empty()) return {};
                // FALSE and UNKNOWN contribute no values to a disjunction.
                // TRUE makes the entire union unconstrained.
                term = "CASE WHEN (" + constant + ") THEN NULL ELSE "
                       "[struct_pack(v := cast_to_type(NULL, " + type_reference + "))][1:0] END";
            }
            if (term.empty()) {
                auto filter = CurrentChoiceFilter(*child, dimension, qualifier);
                if (!filter.empty()) filters.push_back("(" + filter + ")");
                continue;
            }
            if (choices.empty()) choices = std::move(term);
            else choices = intersect ? CurrentIntersectionSQL(choices, term) : "(" + choices + " || " + term + ")";
        }
        if (residual && !intersect) {
            // A BETWEEN arm may turn out to be a range at execution. Apply
            // the whole disjunction to choices supplied by another term.
            auto filter = CurrentChoiceFilter(predicate, dimension, qualifier);
            if (!filter.empty()) residual->push_back("(" + filter + ")");
        } else if (residual) {
            residual->insert(residual->end(), filters.begin(), filters.end());
        }
        if (choices.empty() || filters.empty()) return choices;
        return "list_filter(" + choices + ", lambda __ys_current_item: " + StringUtil::Join(filters, " AND ") + ")";
    }
    auto matches = [&](ParsedExpression &expression) {
        return ContextDimensionReference(expression, qualifier)->Equals(dimension);
    };
    std::vector<ParsedExpression *> values;
    if (type == ExpressionType::COMPARE_EQUAL || type == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
        auto &comparison = predicate.Cast<ComparisonExpression>();
        if (matches(*YsLeft(comparison))) values.push_back(YsRight(comparison));
        else if (matches(*YsRight(comparison))) values.push_back(YsLeft(comparison));
    } else if (type == ExpressionType::COMPARE_IN && predicate.GetExpressionClass() == ExpressionClass::OPERATOR) {
        values = YsChildren(predicate.Cast<OperatorExpression>());
        if (values.empty() || !matches(*values.front())) return {};
        values.erase(values.begin());
    } else if (predicate.GetExpressionClass() == ExpressionClass::BETWEEN) {
        auto &between = predicate.Cast<BetweenExpression>();
        if (!matches(*YsInput(between))) return {};
        auto lower = CurrentCandidate(*YsLower(between));
        auto upper = CurrentCandidate(*YsUpper(between));
        if (lower.empty() || upper.empty()) return {};
        auto domain = CurrentDomainSQL(lower, type_reference, false);
        if (YsLower(between)->Equals(*YsUpper(between))) return domain;
        // Two frozen CURRENT references have different parameter names.
        // Test their values and retain a genuine range as a residual filter
        // on choices supplied by a separate constraint.
        if (residual) {
            auto filter = CurrentChoiceFilter(predicate, dimension, qualifier);
            if (!filter.empty()) residual->push_back("(" + filter + ")");
        }
        return "CASE WHEN (" + lower + ") = (" + upper + ") THEN " + domain + " END";
    }
    if (values.empty()) return {};
    vector<string> choices;
    for (auto *value : values) {
        auto candidate = CurrentCandidate(*value);
        if (candidate.empty()) return {};
        choices.push_back(std::move(candidate));
    }
    // Even if a lossy comparison cannot enumerate its own domain, it
    // can still reject finite choices supplied by another conjunct.
    if (residual) {
        auto filter = CurrentChoiceFilter(predicate, dimension, qualifier);
        if (!filter.empty()) residual->push_back("(" + filter + ")");
    }
    return CurrentDomainSQL(StringUtil::Join(choices, ", "), type_reference,
                            type == ExpressionType::COMPARE_NOT_DISTINCT_FROM);
}

extern "C" char* yardstick_current_choices(const char *predicate, const char *dimension,
                                           const char *qualifier, const char *type_reference, char **residual) {
    if (residual) *residual = nullptr;
    try {
        auto options = YardstickParserOptions();
        auto predicates = YardstickParseExpressionList(predicate, options);
        auto dimensions = YardstickParseExpressionList(dimension, options);
        if (predicates.size() != 1 || dimensions.size() != 1) return nullptr;
        auto target = ContextDimensionReference(*dimensions[0], qualifier);
        vector<string> filters;
        auto choices = CurrentChoices(*predicates[0], *target, qualifier, type_reference, &filters);
        if (residual && (choices.empty() || !filters.empty())) {
            auto filter = filters.empty() ? CurrentChoiceFilter(*predicates[0], *target, qualifier)
                                          : StringUtil::Join(filters, " AND ");
            if (!filter.empty()) *residual = safe_strdup(("(" + filter + ")").c_str());
        }
        return choices.empty() ? nullptr : safe_strdup(choices);
    } catch (const std::exception &) {
        return nullptr;
    }
}

static bool ContextReferencesDimension(unique_ptr<ParsedExpression> &expression,
                                       const vector<unique_ptr<ParsedExpression>> &dimensions,
                                       const string &source_alias) {
    bool found = false;
    WalkContextInputs(expression, [&](unique_ptr<ParsedExpression> &child) {
        auto canonical = ContextDimensionReference(*child, source_alias);
        for (auto &dimension : dimensions) found |= canonical->Equals(*dimension);
        return !found;
    });
    return found;
}

static void DropContextDimensions(unique_ptr<ParsedExpression> &expression,
                                  const vector<unique_ptr<ParsedExpression>> &excluded,
                                  const string &source_alias = string(), bool preserve_join_edges = false) {
    if (!expression || excluded.empty()) return;
    // Unrelated subtrees are already valid context terms. Keep their original
    // shape and repeated evaluations, including separate volatile OR calls.
    if (!ContextReferencesDimension(expression, excluded, source_alias)) return;
    if (!ContextExpressionCanRepeat(*expression)) {
        if (expression->GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
            ParsedExpressionIterator::EnumerateChildren(*expression, [&](unique_ptr<ParsedExpression> &child) {
                DropContextDimensions(child, excluded, source_alias, preserve_join_edges);
            });
            return;
        }
        bool boolean_reassociation = false;
        ParsedExpressionIterator::VisitExpressionClass(*expression, ExpressionClass::CONJUNCTION,
            [&](const ParsedExpression &) { boolean_reassociation = true; });
        if (boolean_reassociation) {
            throw ParserException("AT dimension replacement cannot safely normalize a volatile or unproven predicate; "
                                  "use an explicit AT WHERE predicate");
        }
    }
    auto normalized = ContextNegationNormalForm(*expression);
    auto clauses = ContextConjunctiveNormalForm(*normalized);
    // Deduplicate disjuncts, then absorb clauses containing a smaller clause.
    // For example (year=A AND region=N) OR (year=B AND region=N)
    // reduces to (year=A OR year=B) AND region=N before removing year.
    for (auto &clause : clauses) {
        for (idx_t i = 0; i < clause.size(); i++) {
            for (idx_t j = i + 1; j < clause.size();) {
                if (clause[i]->Equals(*clause[j])) clause.erase(clause.begin() + j);
                else j++;
            }
        }
    }
    vector<bool> absorbed(clauses.size(), false);
    for (idx_t i = 0; i < clauses.size(); i++) {
        for (idx_t j = 0; j < clauses.size(); j++) {
            if (i == j || clauses[i].size() > clauses[j].size() ||
                (clauses[i].size() == clauses[j].size() && i > j)) continue;
            bool subset = true;
            for (auto &atom : clauses[i]) {
                bool present = false;
                for (auto &candidate : clauses[j]) present |= atom->Equals(*candidate);
                subset &= present;
            }
            if (subset) absorbed[j] = true;
        }
    }
    vector<unique_ptr<ParsedExpression>> remaining;
    for (idx_t i = 0; i < clauses.size(); i++) {
        if (absorbed[i]) continue;
        bool overridden = false, other = false;
        for (auto &atom : clauses[i]) {
            bool atom_overridden = false, atom_other = false, foreign_dimension = false;
            WalkContextInputs(atom, [&](unique_ptr<ParsedExpression> &term) {
                if (FrozenWindowChoice(*term)) return false;
                if (preserve_join_edges && term->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                    auto &names = YsColumnNames(term->Cast<ColumnRefExpression>());
                    foreign_dimension |= names.size() > 1 && !YsSameName(names[0], source_alias);
                }
                auto canonical = ContextDimensionReference(*term, source_alias);
                for (auto &dimension : excluded) {
                    if (canonical->Equals(*dimension)) {
                        atom_overridden = true;
                        return false;
                    }
                }
                atom_other |= term->GetExpressionClass() == ExpressionClass::COLUMN_REF ||
                              term->GetExpressionClass() == ExpressionClass::SUBQUERY;
                return true;
            });
            // WHERE can supply the same join edge as ON. A call-level
            // foreign FILTER still needs that edge after SET or ALL.
            if (foreign_dimension) {
                atom_overridden = false;
                atom_other = true;
            } else if (atom_overridden && atom_other && atom->GetExpressionClass() == ExpressionClass::COMPARISON) {
                // A join equality such as source.year = allowed.year constrains
                // the source year using an external value. It is a year term;
                // the external operand is not another source dimension.
                bool other_source_dimension = false;
                WalkContextInputs(atom, [&](unique_ptr<ParsedExpression> &column) {
                        if (column->GetExpressionClass() != ExpressionClass::COLUMN_REF) return true;
                        auto canonical = ContextDimensionReference(*column, source_alias);
                        bool removed = false;
                        for (auto &dimension : excluded) removed |= canonical->Equals(*dimension);
                        if (removed) return false;
                        auto &names = YsColumnNames(column->Cast<ColumnRefExpression>());
                        other_source_dimension |= names.size() == 1 ||
                            (names.size() == 2 && (YsSameName(names[0], source_alias) || YsSameName(names[0], "_inner")));
                        return false;
                    });
                if (!other_source_dimension) atom_other = false;
            }
            overridden |= atom_overridden;
            other |= atom_other;
        }
        if (overridden && other) {
            throw ParserException("AT dimension replacement cannot separate a mixed VISIBLE predicate; "
                                  "use an explicit AT WHERE predicate");
        }
        if (overridden) continue;
        if (clauses[i].size() == 1) remaining.push_back(std::move(clauses[i][0]));
        else remaining.push_back(make_uniq<ConjunctionExpression>(ExpressionType::CONJUNCTION_OR, std::move(clauses[i])));
    }
    if (remaining.empty()) expression = YsConstant(Value::BOOLEAN(true));
    else if (remaining.size() == 1) expression = std::move(remaining[0]);
    else expression = make_uniq<ConjunctionExpression>(ExpressionType::CONJUNCTION_AND, std::move(remaining));
}

#if YARDSTICK_GRAMMAR_EXTENSION
void duckdb::RemoveNativeContextDimensions(unique_ptr<ParsedExpression> &expression,
                                           const vector<unique_ptr<ParsedExpression>> &dimensions,
                                           const string &source_alias) {
    vector<unique_ptr<ParsedExpression>> canonical;
    for (auto &dimension : dimensions) {
        canonical.push_back(ContextDimensionReference(*dimension, source_alias));
    }
    DropContextDimensions(expression, canonical, source_alias);
}
#endif

extern "C" char* yardstick_rewrite_visible_filter(const char* expression, const char* local_alias,
                                                  const char* const* dimension_names,
                                                  const char* const* dimension_expressions,
                                                  size_t dimension_count,
                                                  const char* const* excluded_dimensions,
                                                  size_t excluded_count, const char* const* binding_ctes,
                                                  size_t binding_count, const char* const* outer_queries,
                                                  size_t outer_count, char** outer_expression, char** error) {
    if (error) *error = nullptr;
    if (outer_expression) *outer_expression = nullptr;
    if (!expression) return nullptr;
#if YARDSTICK_GRAMMAR_EXTENSION
    auto *native_options = CurrentNativeYardstickParserOptions();
    if (!native_options) return nullptr;
    auto parser_options = *native_options;
#else
    auto parser_options = YardstickParserOptions();
#endif
    auto *options = &parser_options;
    try {
        auto expressions = YardstickParseExpressionList(expression, *options);
        if (expressions.size() != 1) throw ParserException("Expected one expression in visible filter");
        string visible_source;
        string inner_alias = "_inner";
        unique_ptr<ParsedExpression> star_correlation;
        vector<unique_ptr<ParsedExpression>> join_keys;
        bool joined_visibility = false;
        if (expressions[0]->GetExpressionClass() == ExpressionClass::FUNCTION) {
            auto &function = expressions[0]->Cast<FunctionExpression>();
            auto arguments = YsArgs(function);
            if (YsFuncName(function) == "__yardstick_visible_join" && arguments.size() >= 4 &&
                arguments[0]->GetExpressionClass() == ExpressionClass::CONSTANT &&
                arguments[1]->GetExpressionClass() == ExpressionClass::CONSTANT) {
                visible_source = YsStringLiteral(arguments[0]->Cast<ConstantExpression>());
                inner_alias = YsStringLiteral(arguments[1]->Cast<ConstantExpression>());
                if (arguments[3]->GetExpressionClass() == ExpressionClass::COMPARISON) {
                    star_correlation = arguments[3]->Copy();
                }
                for (idx_t i = 4; i < arguments.size(); i++) join_keys.push_back(arguments[i]->Copy());
                expressions[0] = arguments[2]->Copy();
                joined_visibility = true;
            }
        }
        VisibleFilterRewriter rewriter(local_alias ? local_alias : "", *options);
        for (size_t i = 0; i < dimension_count; i++) rewriter.AddDimension(dimension_names[i], dimension_expressions[i]);
        if (outer_expression && local_alias && *local_alias) {
            auto outer = expressions[0]->Copy();
            VisibleFilterScope outer_scope;
            outer_scope.qualify_outer = true;
            rewriter.Expression(outer, outer_scope);
            *outer_expression = safe_strdup(outer->ToString());
        }
        VisibleFilterScope scope;
#if YARDSTICK_GRAMMAR_EXTENSION
        scope.check_legacy_replay = joined_visibility && !CurrentNativeYardstickClientContext();
#else
        scope.check_legacy_replay = joined_visibility && !LegacyYardstickBindingContext();
#endif
        rewriter.Expression(expressions[0], scope);
        vector<unique_ptr<ParsedExpression>> excluded;
        for (size_t i = 0; i < excluded_count; i++) {
            auto dimensions = YardstickParseExpressionList(excluded_dimensions[i], *options);
            if (dimensions.size() != 1) throw ParserException("Expected one context dimension");
            excluded.push_back(ContextDimensionReference(*dimensions[0], local_alias ? local_alias : ""));
            rewriter.Expression(dimensions[0], {});
            excluded.push_back(std::move(dimensions[0]));
        }
        if (joined_visibility) {
            if (expressions[0]->GetExpressionClass() != ExpressionClass::SUBQUERY ||
                YsSubquery(expressions[0]->Cast<SubqueryExpression>())->node->type != QueryNodeType::SELECT_NODE) {
                throw ParserException("Invalid joined visibility context");
            }
            auto &select = YsSubquery(expressions[0]->Cast<SubqueryExpression>())->node->Cast<SelectNode>();
            const auto dimension_end = select.select_list.size();
            for (auto &key : join_keys) {
                if (key->GetExpressionClass() == ExpressionClass::FUNCTION) {
                    auto &call = key->Cast<FunctionExpression>();
                    if (YsFuncName(call) == "__yardstick_join_group_key" && YsArgs(call).size() == 1) {
                        select.select_list.push_back(YsArgs(call)[0]->Copy());
                        continue;
                    }
                }
                if (IsJoinedGroupingKey(select, *key, visible_source)) {
                    select.select_list.push_back(std::move(key));
                }
            }
            ValidateReplayedJoin(select, visible_source, *options, binding_ctes, binding_count,
                                 outer_queries, outer_count);
            if (star_correlation) {
                if (!excluded.empty()) {
                    throw ParserException("AT (VISIBLE SET ...) across a join needs the measure view to list its columns "
                                          "instead of SELECT *");
                }
                select.where_clause = make_uniq<ConjunctionExpression>(ExpressionType::CONJUNCTION_AND,
                    std::move(select.where_clause), std::move(star_correlation));
            }
            // EXISTS checks membership without weighting by match count.
            // A null-extended row is never a source row, even if a real row
            // has NULL in every dimension. Omit only the unmatched rows on
            // the opposite side of each outer join on the path to the source.
            auto source_qualifier = NormalizeAliasName(visible_source);
            std::function<bool(TableRef &)> require_source = [&](TableRef &table) {
                if (table.type != TableReferenceType::JOIN) {
                    TableQualifierSet qualifiers;
                    CollectTableQualifiers(&table, qualifiers);
                    return qualifiers.count(source_qualifier) > 0;
                }
                auto &join = table.Cast<JoinRef>();
                bool in_left = require_source(*join.left);
                if (!in_left && !require_source(*join.right)) return false;
                if (join.type == JoinType::OUTER) {
                    join.type = in_left ? JoinType::LEFT : JoinType::RIGHT;
                } else if (join.type == (in_left ? JoinType::RIGHT : JoinType::LEFT)) {
                    join.type = JoinType::INNER;
                }
                return true;
            };
            if (select.from_table) require_source(*select.from_table);
            // The first projection is the call-level FILTER. It is checked
            // for replay safety above but does not belong to the outer WHERE,
            // so replacing a context dimension must leave it intact.
            auto &filter = select.select_list[0];
            auto qualify_inner = [&](ParsedExpression &expr) {
                if (inner_alias == "_inner") return;
                ParsedExpressionIterator::VisitExpressionClassMutable(expr, ExpressionClass::COLUMN_REF,
                    [&](ParsedExpression &column) {
                        auto &names = YsColumnNames(column.Cast<ColumnRefExpression>());
                        if (names.size() == 2 && YsSameName(names[0], "_inner")) names[0] = YsIdent(inner_alias);
                    });
            };
            // A fact-only FILTER tests the recomputed fact even when SET
            // moves it outside the original join. Foreign predicates test
            // the joined occurrence, preserving ON and WHERE join edges.
            bool filter_needs_join = filter->HasSubquery();
            bool has_column = false;
#if YARDSTICK_GRAMMAR_EXTENSION
            if (!excluded.empty() && CurrentNativeYardstickClientContext()) {
                bool needs_binding = false;
                for (auto *predicate : {filter.get(), select.where_clause.get()}) {
                    if (!predicate || predicate->HasSubquery()) continue;
                    ParsedExpressionIterator::VisitExpression<ColumnRefExpression>(*predicate, [&](const ColumnRefExpression &column) {
                        needs_binding |= !column.IsQualified();
                    });
                }
                if (needs_binding) {
                    unique_ptr<NativeYardstickCteBindScope> replay_scope;
                    if (binding_count) {
                        vector<string> queries(binding_ctes, binding_ctes + binding_count);
                        replay_scope = make_uniq<NativeYardstickCteBindScope>(queries, *options);
                    }
                    MeasureInputBindings bindings;
                    SelectInputColumns(select, &bindings);
                    bindings.BindJoinDimension(filter);
                    if (select.where_clause) bindings.BindJoinDimension(select.where_clause);
                }
            }
#endif
            ParsedExpressionIterator::VisitExpressionClass(*filter, ExpressionClass::COLUMN_REF,
                [&](const ParsedExpression &column) {
                    auto &names = YsColumnNames(column.Cast<ColumnRefExpression>());
                    has_column = true;
                    filter_needs_join |= names.size() != 2 || !YsSameName(names[0], visible_source);
                });
            DropContextDimensions(select.where_clause, excluded, visible_source, filter_needs_join);
            string fact_filter;
            if (!excluded.empty() && has_column && !filter_needs_join) {
                rewriter.Expression(filter, {});
                qualify_inner(*filter);
                fact_filter = "(" + filter->ToString() + ") AND ";
            } else {
                select.where_clause = make_uniq<ConjunctionExpression>(ExpressionType::CONJUNCTION_AND,
                    std::move(select.where_clause), std::move(filter));
            }
            filter = YsConstant(Value::BOOLEAN(true));
            std::function<void(TableRef &)> prune_joins = [&](TableRef &table) {
                if (table.type != TableReferenceType::JOIN) return;
                auto &join = table.Cast<JoinRef>();
                DropContextDimensions(join.condition, excluded, visible_source);
                bool removed_using_dimension = false;
                for (idx_t i = 0; i < join.using_columns.size();) {
                    auto column = make_uniq<ColumnRefExpression>(join.using_columns[i]);
                    auto canonical = ContextDimensionReference(*column, visible_source);
                    bool removed = false;
                    for (auto &dimension : excluded) removed |= canonical->Equals(*dimension);
                    if (removed) {
                        join.using_columns.erase(join.using_columns.begin() + i);
                        removed_using_dimension = true;
                    } else i++;
                }
                if (removed_using_dimension && join.using_columns.empty() && !join.condition) {
                    join.condition = YsConstant(Value::BOOLEAN(true));
                }
                prune_joins(*join.left);
                prune_joins(*join.right);
            };
            if (select.from_table && !filter_needs_join) prune_joins(*select.from_table);
            // Compare *outside* the copied FROM. No user relation in that
            // scope can capture the recomputation alias or an outer key.
            if (select.select_list.size() > 1) {
                string joined_alias = "__yardstick_matches";
                while (StringUtil::Contains(StringUtil::Lower(select.ToString()), joined_alias)) joined_alias += "_";
                vector<string> matches;
                for (idx_t i = 1; i < select.select_list.size(); i++) {
                    auto &key = select.select_list[i];
                    auto name = "group_key_" + std::to_string(i);
                    if (i < dimension_end) {
                        auto inner = key->Copy();
                        rewriter.Expression(inner, {});
                        key->SetAlias(YsIdent(name));
                        bool removed = false;
                        for (auto &dimension : excluded) removed |= inner->Equals(*dimension);
                        if (!removed || filter_needs_join) {
                            qualify_inner(*inner);
                            matches.push_back(joined_alias + "." + name + " IS NOT DISTINCT FROM " + inner->ToString());
                        }
                        continue;
                    }
                    // A correlated expression crosses the grouping boundary
                    // as one value, not as its individual input columns.
                    auto outer = key->GetExpressionClass() == ExpressionClass::COLUMN_REF
                        ? key->ToString() : "any_value(" + key->ToString() + ")";
                    auto match = joined_alias + "." + name + " IS NOT DISTINCT FROM " + outer;
                    key->SetAlias(YsIdent(name));
#if YARDSTICK_GRAMMAR_EXTENSION
                    match = "__yardstick_grouping_correlation(" + match + ")";
#endif
                    matches.push_back(std::move(match));
                }
                if (!matches.empty()) {
                    return safe_strdup(fact_filter + "EXISTS (SELECT 1 FROM (" + select.ToString() + ") " + joined_alias +
                                       " WHERE " + StringUtil::Join(matches, " AND ") + ")");
                }
            }
            return safe_strdup(fact_filter + expressions[0]->ToString());
        } else {
            DropContextDimensions(expressions[0], excluded);
        }
        return safe_strdup(expressions[0]->ToString());
    } catch (const std::exception &exception) {
        if (error) *error = safe_strdup(exception.what());
        return nullptr;
    }
    return nullptr;
}

//=============================================================================
// FFI Implementation: yardstick_free_expression_info
//=============================================================================

extern "C" void yardstick_free_expression_info(YardstickExpressionInfo* info) {
    if (!info) return;

    free(const_cast<char*>(info->sql));
    free(const_cast<char*>(info->aggregate_func));
    free(const_cast<char*>(info->inner_expr));
    free(const_cast<char*>(info->error));

    delete info;
}

//=============================================================================
// FFI Implementation: yardstick_parse_create_view
//=============================================================================

extern "C" YardstickCreateViewInfo* yardstick_parse_create_view(const char* sql) {
#if YARDSTICK_GRAMMAR_EXTENSION
    if (auto *native = FindNativeYardstickMeasures(sql)) {
        return native;
    }
#endif
    auto* result = new YardstickCreateViewInfo();
    result->native_parsed = false;
    result->metadata_query_sql = nullptr;
    result->inherited_query_sql = nullptr;
    result->inherited_fact_id = nullptr;
    result->requires_binding = false;
    result->is_measure_view = false;
    result->view_name = nullptr;
    result->clean_sql = nullptr;
    result->measures = nullptr;
    result->measure_count = 0;
    result->error = nullptr;

    if (!sql) {
        result->error = safe_strdup("NULL SQL input");
        return result;
    }

    try {
        // Parse the CREATE VIEW statement
        Parser parser(YardstickParserOptions());
        parser.ParseQuery(sql);

        if (parser.statements.empty()) {
            result->error = safe_strdup("No statements parsed");
            return result;
        }

        // For now, we just check if it's a CREATE VIEW
        // The AS MEASURE detection will need custom logic since DuckDB
        // doesn't natively support this syntax
        auto& stmt = parser.statements[0];

        // Check if statement type is CREATE_VIEW
        if (stmt->type == StatementType::CREATE_STATEMENT) {
            // This is a basic implementation - the full AS MEASURE parsing
            // would need to be done by preprocessing the SQL string
            // or using a custom parser extension

            // For now, signal that this might need preprocessing
            result->is_measure_view = false;
            result->clean_sql = safe_strdup(sql);
        } else {
            result->error = safe_strdup("Not a CREATE VIEW statement");
        }

    } catch (const std::exception& e) {
        result->error = safe_strdup(e.what());
    }

    return result;
}

//=============================================================================
// FFI Implementation: yardstick_free_create_view_info
//=============================================================================

extern "C" void yardstick_free_create_view_info(YardstickCreateViewInfo* info) {
    if (!info) return;

    free(const_cast<char*>(info->view_name));
    free(const_cast<char*>(info->metadata_query_sql));
    free(const_cast<char*>(info->inherited_query_sql));
    free(const_cast<char*>(info->inherited_fact_id));
    free(const_cast<char*>(info->clean_sql));

    for (size_t i = 0; i < info->measure_count; i++) {
        free(const_cast<char*>(info->measures[i].column_name));
        free(const_cast<char*>(info->measures[i].alias_sql));
        free(const_cast<char*>(info->measures[i].expression));
        free(const_cast<char*>(info->measures[i].aggregate_func));
    }
    delete[] info->measures;

    free(const_cast<char*>(info->error));

    delete info;
}

//=============================================================================
// FFI Implementation: yardstick_apply_replacements
//=============================================================================

extern "C" char* yardstick_apply_replacements(
    const char* sql,
    const YardstickReplacement* replacements,
    size_t count
) {
    if (!sql) return nullptr;
    if (count == 0 || !replacements) return safe_strdup(sql);

    std::string result(sql);

    // Sort replacements by start position (descending) to apply from end to start
    std::vector<const YardstickReplacement*> sorted;
    for (size_t i = 0; i < count; i++) {
        sorted.push_back(&replacements[i]);
    }
    std::sort(sorted.begin(), sorted.end(),
        [](const YardstickReplacement* a, const YardstickReplacement* b) {
            // Apply an operand replacement before inserting a wrapper at
            // that same offset, otherwise the replacement eats the wrapper.
            if (a->start_pos == b->start_pos) return a->end_pos > b->end_pos;
            return a->start_pos > b->start_pos;
        });

    // Apply replacements from end to start (so positions don't shift)
    for (auto* rep : sorted) {
        if (rep->start_pos <= result.size() && rep->end_pos <= result.size() &&
            rep->start_pos <= rep->end_pos) {
            result.replace(rep->start_pos, rep->end_pos - rep->start_pos,
                           rep->replacement ? rep->replacement : "");
        }
    }

    return safe_strdup(result);
}

//=============================================================================
// FFI Implementation: yardstick_replace_range
//=============================================================================

extern "C" char* yardstick_replace_range(
    const char* sql,
    uint32_t start,
    uint32_t end,
    const char* replacement
) {
    if (!sql) return nullptr;

    std::string result(sql);

    if (start <= result.size() && end <= result.size() && start <= end) {
        result.replace(start, end - start, replacement ? replacement : "");
    }

    return safe_strdup(result);
}

extern "C" char* yardstick_qualify_expression(const char* expr_str, const char* qualifier,
                                             const char* dimension) {
    if (!expr_str || !qualifier) return nullptr;

    try {
        if (dimension) {
#if YARDSTICK_GRAMMAR_EXTENSION
            if (!CurrentNativeYardstickParserOptions()) return nullptr;
            auto options = YardstickParserOptions();
            auto dimensions = YardstickParseExpressionList(dimension, options);
            if (dimensions.size() != 1 || dimensions[0]->GetExpressionClass() != ExpressionClass::COLUMN_REF) {
                return nullptr;
            }
            auto &path = dimensions[0]->Cast<ColumnRefExpression>().ColumnNames();
            auto qualified = YardstickParseExpressionList(string(qualifier) + "." + dimension, options);
            if (qualified.size() != 1 || qualified[0]->GetExpressionClass() != ExpressionClass::COLUMN_REF) {
                return nullptr;
            }
            auto qualified_names = qualified[0]->Cast<ColumnRefExpression>().ColumnNames();
            Parser parser(options);
            parser.ParseQuery(string("SELECT ") + expr_str + " FROM " + qualifier);
            if (parser.statements.size() != 1 || parser.statements[0]->type != StatementType::SELECT_STATEMENT) {
                return nullptr;
            }
            auto &query = parser.statements[0]->Cast<SelectStatement>().node;
            if (query->type != QueryNodeType::SELECT_NODE) return nullptr;
            auto &select = query->Cast<SelectNode>();
            if (select.select_list.size() != 1) return nullptr;
            NativeSubqueryDimensions(*select.select_list[0], select, [&](ParsedExpression &expr, const NestedExpressionScope &) {
                auto &reference = expr.Cast<ColumnRefExpression>();
                if (reference.ColumnNames() == path) {
                    reference.ColumnNamesMutable() = qualified_names;
                }
            });
            return safe_strdup(select.select_list[0]->ToString());
#else
            return nullptr;
#endif
        }
        auto expressions = YardstickParseExpressionList(expr_str, YardstickParserOptions());
        if (expressions.empty()) {
            return safe_strdup(expr_str);
        }

        for (auto& expr : expressions) {
            QualifyColumnRefs(expr.get(), qualifier);
        }

        if (expressions.size() == 1) {
            return safe_strdup(expressions[0]->ToString());
        }

        std::string result;
        for (size_t i = 0; i < expressions.size(); i++) {
            if (i > 0) result += ", ";
            result += expressions[i]->ToString();
        }
        return safe_strdup(result);
    } catch (const std::exception&) {
        return nullptr;
    }
}

//=============================================================================
// FFI Implementation: yardstick_free_string
//=============================================================================

extern "C" void yardstick_free_string(char* ptr) {
    free(ptr);
}

//=============================================================================
// FFI Implementation: yardstick_expand_aggregate_call
//=============================================================================

extern "C" char* yardstick_expand_aggregate_call(
    const char* measure_name,
    const char* agg_func,
    const YardstickAtModifier* modifiers,
    size_t modifier_count,
    const char* table_name,
    const char* outer_alias,
    const char* outer_where,
    const char* const* group_by_cols,
    size_t group_by_count
) {
    if (!measure_name || !agg_func || !table_name) {
        return nullptr;
    }

    std::string result;

    // Build the subquery for the aggregate
    // Basic form: (SELECT AGG_FUNC(measure) FROM table WHERE ...)

    result = "(SELECT ";
    result += agg_func;
    result += "(";
    result += measure_name;
    result += ") FROM ";
    result += table_name;

    // Apply AT modifiers to build WHERE clause
    std::vector<std::string> where_conditions;

    for (size_t i = 0; i < modifier_count; i++) {
        const auto& mod = modifiers[i];

        switch (mod.type) {
            case YARDSTICK_AT_SET_IN:
                if (mod.dimension && mod.value) {
                    where_conditions.push_back(std::string(mod.dimension) + " IN " + mod.value);
                }
                break;
            case YARDSTICK_AT_SET:
                if (mod.dimension && mod.value) {
                    where_conditions.push_back(
                        std::string(mod.dimension) + " = " + std::string(mod.value)
                    );
                }
                break;

            case YARDSTICK_AT_WHERE:
                if (mod.value) {
                    where_conditions.push_back(std::string(mod.value));
                }
                break;

            case YARDSTICK_AT_ALL_GLOBAL:
                // No additional filter for global total
                break;

            case YARDSTICK_AT_ALL_DIM:
                // Remove this dimension from grouping
                // This affects the outer GROUP BY, not the WHERE clause
                break;

            case YARDSTICK_AT_VISIBLE:
                // Apply same filters as outer query
                if (outer_where) {
                    where_conditions.push_back(std::string(outer_where));
                }
                break;

            case YARDSTICK_AT_NONE:
            default:
                break;
        }
    }

    // Add correlation with outer query if we have group by columns
    for (size_t i = 0; i < group_by_count; i++) {
        if (group_by_cols[i]) {
            std::string col = group_by_cols[i];
            std::string correlation;

            if (outer_alias) {
                correlation = std::string(table_name) + "." + col + " IS NOT DISTINCT FROM " +
                              std::string(outer_alias) + "." + col;
            } else {
                // Use the column directly for correlation
                correlation = std::string(table_name) + "." + col + " IS NOT DISTINCT FROM " + col;
            }

            where_conditions.push_back(correlation);
        }
    }

    if (!where_conditions.empty()) {
        result += " WHERE ";
        for (size_t i = 0; i < where_conditions.size(); i++) {
            if (i > 0) result += " AND ";
            result += where_conditions[i];
        }
    }

    result += ")";

    return safe_strdup(result);
}
