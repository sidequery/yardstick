#include "frontend_peg.hpp"
#include "definition_store.hpp"
#include "yardstick_parser_compat.hpp"
#include "measure_windows.hpp"
#include <set>

#if YARDSTICK_GRAMMAR_EXTENSION
#include "aggregate_decorations.hpp"
#include "native_statement_traversal.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/client_config.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/main/settings.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/entry_lookup_info.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "duckdb/parser/expression/lambda_expression.hpp"
#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/expression/operator_expression.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/expression/subquery_expression.hpp"
#include "duckdb/parser/expression/window_expression.hpp"
#include "duckdb/parser/expression/star_expression.hpp"
#include "duckdb/parser/parsed_expression_iterator.hpp"
#include "duckdb/parser/grammar_extension.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/parsed_data/create_view_info.hpp"
#include "duckdb/parser/parsed_data/create_macro_info.hpp"
#include "duckdb/parser/parsed_data/create_type_info.hpp"
#include "duckdb/parser/query_node/select_node.hpp"
#include "duckdb/parser/query_node/set_operation_node.hpp"
#include "duckdb/parser/statement/create_statement.hpp"
#include "duckdb/parser/peg/compiled_grammar.hpp"
#include "duckdb/parser/peg/transformer/peg_transformer.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/parser/tableref/emptytableref.hpp"
#include "duckdb/planner/bound_parameter_map.hpp"
#include "duckdb/planner/table_binding.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/parser/tableref/basetableref.hpp"
#include "duckdb/parser/tableref/pivotref.hpp"
#include "duckdb/parser/tableref/subqueryref.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <unordered_set>

namespace duckdb {
namespace {

struct SyntaxSpan {
    idx_t start;
    idx_t end;
    bool measure;
};

struct NativeModifier {
    YardstickAtType type;
    string dimension;
    string value;
};

struct NativeAtClause {
    idx_t start;
    idx_t end;
    vector<NativeModifier> modifiers;
    const ParsedExpression *marker;
};

struct SyntaxCapture {
    struct CurrentReference {
        string dimension;
        idx_t start;
        idx_t end;
    };
    vector<CurrentReference> current_references;
    vector<SyntaxSpan> spans;
    bool has_measure = false;
    const string *source = nullptr;
    vector<NativeAtClause> clauses;
    vector<unique_ptr<ParsedExpression>> modifier_expressions;
    std::unordered_set<const ParsedExpression *> modifier_targets;
    vector<unique_ptr<ParsedExpression>> *modifier_dimensions = nullptr;
    bool capture_dimensions = false;
    bool inspect_sources = false;
    vector<pair<Identifier, Identifier>> dimension_aliases;
    struct Measure {
        string expression;
        string name;
        string alias;
        idx_t start;
        idx_t end;
        const ParsedExpression *marker;
    };
    vector<Measure> measures;
    string input_source;
    const SelectNode *projection = nullptr;
    TableRef *input_table = nullptr;
    mutable DeclarationInput input;
};

// Grammar callbacks have no per-parse extension state. This scope captures only
// source syntax, never catalog state, and restores nested parses on exit.
thread_local SyntaxCapture *active_capture = nullptr;
thread_local const NativeYardstickParseScope *active_parse_scope = nullptr;
thread_local ClientContext *active_bind_context = nullptr;
thread_local BoundParameterMap *active_parameters = nullptr;
thread_local std::unordered_map<string, string> *active_projections = nullptr;

// DuckDB 2.0.1 moved the token buffer into TokenizerBehavior.
template <class Behavior = TokenizerBehavior>
vector<MatcherToken> TokenizeNativeSql(const CompiledGrammar &grammar, const string &sql) {
    if constexpr (std::is_constructible_v<Behavior, const string &>) {
        Behavior behavior(sql);
        grammar.GetTokenizer().TokenizeInput(behavior);
        return std::move(behavior.tokens);
    } else {
        vector<MatcherToken> tokens;
        Behavior behavior(sql, tokens);
        grammar.GetTokenizer().TokenizeInput(behavior);
        return tokens;
    }
}

// CURRENT is an expression only inside an AT SET value or WHERE predicate.
// Work from native tokens so literals, quoted names and comments cannot open
// a scope, and a nested SELECT starts a separate SQL expression namespace.
class CurrentKeywordMatcher final : public AtomicMatcher {
public:
    CurrentKeywordMatcher() : AtomicMatcher(MatcherType::CUSTOM) {}

    MatcherResult MatchAtomic(MatchState &state) const override {
        auto token = state.token_iterator.Current();
        if (!token) {
            return MatcherResult::Failure();
        }
        bool keyword = StringUtil::CIEquals(token->text, "CURRENT");
        if (!keyword && StringUtil::CIEquals(token->text, "\"CURRENT\"")) {
            auto next = state.token_iterator.Position() + 1;
            while (next < state.token_iterator.Size() &&
                   state.token_iterator.GetToken(next).type == TokenType::COMMENT) {
                next++;
            }
            // DuckDB quotes the canonical function name when rendering it.
            // A quoted column named current must still retain alias syntax.
            keyword = next < state.token_iterator.Size() && state.token_iterator.GetToken(next).text == "(";
        }
        if (!keyword) {
            return MatcherResult::Failure();
        }
        struct Frame {
            bool at = false;
            bool value = false;
            bool set = false;
            bool query = false;
            bool started = false;
        };
        vector<Frame> frames(1);
        const MatcherToken *previous = nullptr;
        for (idx_t i = 0; i < state.token_iterator.Position(); i++) {
            auto &item = state.token_iterator.GetToken(i);
            if (item.type == TokenType::COMMENT) {
                continue;
            }
            if (item.text == "(") {
                Frame frame;
                frame.at = previous && StringUtil::CIEquals(previous->text, "AT");
                frames.back().started = true;
                frames.push_back(frame);
            } else if (item.text == ")") {
                if (frames.size() > 1) {
                    frames.pop_back();
                }
            } else if (StringUtil::CIEquals(item.text, "SELECT") ||
                       (!frames.back().started &&
                        (StringUtil::CIEquals(item.text, "VALUES") || StringUtil::CIEquals(item.text, "FROM") ||
                         StringUtil::CIEquals(item.text, "WITH") || StringUtil::CIEquals(item.text, "TABLE") ||
                         StringUtil::CIEquals(item.text, "PIVOT") || StringUtil::CIEquals(item.text, "UNPIVOT")))) {
                frames.back().query = true;
                frames.back().started = true;
            } else if (frames.back().at) {
                if (StringUtil::CIEquals(item.text, "SET")) {
                    frames.back().set = true;
                    frames.back().value = false;
                } else if (StringUtil::CIEquals(item.text, "WHERE")) {
                    frames.back().set = false;
                    frames.back().value = true;
                } else if (frames.back().set && (item.text == "=" || StringUtil::CIEquals(item.text, "IN"))) {
                    frames.back().value = true;
                } else if (StringUtil::CIEquals(item.text, "ALL") ||
                           StringUtil::CIEquals(item.text, "VISIBLE")) {
                    frames.back().set = false;
                    frames.back().value = false;
                }
                frames.back().started = true;
            } else {
                frames.back().started = true;
            }
            previous = &item;
        }
        bool allowed = false;
        for (auto frame = frames.rbegin(); frame != frames.rend(); ++frame) {
            if (frame->query) {
                break;
            }
            if (frame->at) {
                allowed = frame->value;
                break;
            }
        }
        if (!allowed) {
            return MatcherResult::Failure();
        }
        auto result = state.AllocateParseResult<KeywordParseResult>(token->text, token->offset, token->length);
        state.token_iterator.Advance();
        state.UpdateMaxTokenIndex();
        return result;
    }

    SuggestionType AddSuggestionInternal(MatchState &) const override {
        return SuggestionType::OPTIONAL;
    }
    string ToString() const override { return "CURRENT in AT expression"; }
};

struct CaptureScope {
    explicit CaptureScope(SyntaxCapture &capture) : previous(active_capture) {
        active_capture = &capture;
    }
    ~CaptureScope() { active_capture = previous; }
    SyntaxCapture *previous;
};

void CaptureSpan(ParseResult &first, ParseResult &last, bool measure = false) {
    if (!active_capture) {
        throw ParserException("Yardstick syntax must be processed by the Yardstick parser override");
    }
    active_capture->spans.push_back({first.GetLocation().Start(), last.GetLocation().End(), measure});
}

ParseResult &UnwrapModifier(ParseResult &result) {
    auto *current = &result;
    while (true) {
        if (current->type == ParseResultType::CHOICE) {
            current = &current->Cast<ChoiceParseResult>().GetResult();
        } else if (current->type == ParseResultType::LIST &&
                   current->Cast<ListParseResult>().GetChildren().size() == 1) {
            // Named rules wrap non-sequence bodies in a singleton list.
            current = &current->Cast<ListParseResult>().GetChild(0);
        } else {
            return *current;
        }
    }
}

string RenderExpression(PEGTransformer &transformer, ParseResult &result) {
    // Resolve syntax supplied by every active grammar before shared lowering.
    auto expression = transformer.Transform<unique_ptr<ParsedExpression>>(result);
    auto sql = expression->ToString();
    // AT markers retain only their operand in the main AST. Keep modifier
    // expressions alive for validation before rendering loses their structure.
    active_capture->modifier_expressions.push_back(std::move(expression));
    return sql;
}

string DimensionSource(ParseResult &result) {
    // Dimension matching shares the outer query's spelling. Keep its source
    // expression, with boundaries supplied by PEG rather than a text scanner.
    auto &sql = *active_capture->source;
    auto location = result.GetLocation();
    auto start = location.Start();
    auto length = location.length;
    if (start > sql.size() || length > sql.size() - start) {
        throw ParserException("Yardstick dimension source location is out of range");
    }
    return sql.substr(start, length);
}

string ModifierDimension(PEGTransformer &transformer, ParseResult &result) {
    if (active_capture->modifier_dimensions) {
        active_capture->modifier_dimensions->push_back(transformer.Transform<unique_ptr<ParsedExpression>>(result));
    } else if (active_capture->capture_dimensions) {
        active_capture->modifier_expressions.push_back(transformer.Transform<unique_ptr<ParsedExpression>>(result));
        active_capture->modifier_targets.insert(active_capture->modifier_expressions.back().get());
    }
    return DimensionSource(result);
}

string ModifierKeyword(ParseResult &result) {
    auto &unwrapped = UnwrapModifier(result);
    ParseResult *keyword = &unwrapped;
    if (unwrapped.type == ParseResultType::LIST) {
        auto &list = unwrapped.Cast<ListParseResult>();
        if (list.GetChildren().empty()) {
            return string();
        }
        keyword = &UnwrapModifier(list.GetChild(0));
    }
    if (keyword->type != ParseResultType::KEYWORD) {
        return string();
    }
    return StringUtil::Upper(keyword->Cast<KeywordParseResult>().keyword);
}

void ReadModifier(PEGTransformer &transformer, ParseResult &result, vector<NativeModifier> &modifiers);

void ReadAllDimensions(PEGTransformer &transformer, ParseResult &result, vector<NativeModifier> &modifiers) {
    auto &all = UnwrapModifier(result).Cast<ListParseResult>();
    auto &optional_tail = all.Child<OptionalParseResult>(1);
    if (!optional_tail.HasResult()) {
        modifiers.push_back({YARDSTICK_AT_ALL_GLOBAL, string(), string()});
        return;
    }
    auto *tail = &optional_tail.GetResult();
    bool has_dimension = false;
    while (tail) {
        auto &node = UnwrapModifier(*tail);
        auto keyword = ModifierKeyword(node);
        if (keyword == "ALL" || keyword == "SET" || keyword == "WHERE" || keyword == "VISIBLE") {
            if (!has_dimension) {
                modifiers.push_back({YARDSTICK_AT_ALL_GLOBAL, string(), string()});
            }
            ReadModifier(transformer, node, modifiers);
            return;
        }
        auto &dimension_tail = node.Cast<ListParseResult>();
        modifiers.push_back({YARDSTICK_AT_ALL_DIM, ModifierDimension(transformer, dimension_tail.GetChild(0)), string()});
        has_dimension = true;
        auto &next = dimension_tail.Child<OptionalParseResult>(1);
        tail = next.HasResult() ? &next.GetResult() : nullptr;
    }
}

void ReadModifier(PEGTransformer &transformer, ParseResult &result, vector<NativeModifier> &modifiers) {
    auto &node = UnwrapModifier(result);
    auto keyword = ModifierKeyword(node);
    if (keyword == "VISIBLE") {
        modifiers.push_back({YARDSTICK_AT_VISIBLE, string(), string()});
    } else if (keyword == "ALL") {
        ReadAllDimensions(transformer, node, modifiers);
    } else if (keyword == "SET") {
        auto &list = node.Cast<ListParseResult>();
        auto dimension = ModifierDimension(transformer, list.GetChild(1));
        if (ModifierKeyword(list.GetChild(2)) == "IN") {
            string values = "(" + RenderExpression(transformer, list.GetChild(4));
            auto &rest = list.Child<OptionalParseResult>(5);
            if (rest.HasResult()) {
                for (auto &tail : rest.GetResult().Cast<RepeatParseResult>().GetChildren()) {
                    values += ", " + RenderExpression(transformer, tail.get().Cast<ListParseResult>().GetChild(1));
                }
            }
            modifiers.push_back({YARDSTICK_AT_SET_IN, dimension, values + ")"});
        } else {
            modifiers.push_back({YARDSTICK_AT_SET, dimension, RenderExpression(transformer, list.GetChild(3))});
        }
    } else if (keyword == "WHERE") {
        auto &list = node.Cast<ListParseResult>();
        modifiers.push_back({YARDSTICK_AT_WHERE, string(), RenderExpression(transformer, list.GetChild(1))});
    } else {
        throw ParserException("Unsupported Yardstick modifier parse result");
    }
}

arena_ptr<TransformResultValue> TransformAt(PEGTransformer &transformer, ParseResult &result) {
    CaptureSpan(result, result);
    // BaseExpression inserts the left operand into this marker. Keep its
    // identity so aggregate traversal associates suffixes through AST parents.
    unique_ptr<ParsedExpression> expression =
        make_uniq<FunctionExpression>("__yardstick_at", vector<unique_ptr<ParsedExpression>> {});
    if (active_capture->source) {
        NativeAtClause clause {result.GetLocation().Start(), result.GetLocation().End(), {},
                               expression.get()};
        auto &values = active_capture->modifier_expressions;
        auto first = values.size();
        auto &list = result.Cast<ListParseResult>();
        for (auto &child : list.Child<RepeatParseResult>(2).GetChildren()) {
            ReadModifier(transformer, child.get(), clause.modifiers);
        }
        if (active_capture->inspect_sources) {
            auto &arguments = expression->Cast<FunctionExpression>().GetArgumentsMutable();
            for (idx_t i = first; i < values.size(); i++) arguments.emplace_back(std::move(values[i]));
            values.resize(first);
        }
        active_capture->clauses.push_back(std::move(clause));
    }
    return transformer.MakeResult<unique_ptr<ParsedExpression>>(std::move(expression));
}

arena_ptr<TransformResultValue> TransformMeasure(PEGTransformer &transformer, ParseResult &result) {
    auto &list = result.Cast<ListParseResult>();
    vector<unique_ptr<ParsedExpression>> children;
    children.push_back(transformer.Transform<unique_ptr<ParsedExpression>>(list.GetChild(0)));
    unique_ptr<ParsedExpression> expression = make_uniq<FunctionExpression>("__yardstick_measure", std::move(children));
    expression->SetAlias(transformer.Transform<Identifier>(list.GetChild(3)));
    CaptureSpan(list.GetChild(1), list.GetChild(3), true);
    if (active_capture) {
        active_capture->has_measure = true;
        if (active_capture->source) {
            auto &source_expression = list.GetChild(0);
            auto &source_alias = list.GetChild(3);
            active_capture->measures.push_back({DimensionSource(source_expression),
                                               expression->GetAlias().GetIdentifierName(), DimensionSource(source_alias),
                                               source_expression.GetLocation().Start(), source_alias.GetLocation().End(),
                                               expression.get()});
        }
    }
    return transformer.MakeResult<unique_ptr<ParsedExpression>>(std::move(expression));
}

arena_ptr<TransformProcess> StartAt(PEGTransformer &transformer, ParseResult &result) {
    return transformer.MakeProcess<FinalizeTransformProcess>(transformer, result, TransformAt);
}

arena_ptr<TransformResultValue> TransformCurrentDimension(PEGTransformer &transformer, ParseResult &result,
                                                         idx_t dimension_index) {
    auto &list = result.Cast<ListParseResult>();
    vector<unique_ptr<ParsedExpression>> children;
    children.push_back(transformer.Transform<unique_ptr<ParsedExpression>>(list.GetChild(dimension_index)));
    if (active_capture) {
        active_capture->current_references.push_back({children[0]->ToString(), result.GetLocation().Start(),
                                                      result.GetLocation().End()});
    }
    unique_ptr<ParsedExpression> expression = make_uniq<FunctionExpression>("current", std::move(children));
    return transformer.MakeResult<unique_ptr<ParsedExpression>>(std::move(expression));
}

arena_ptr<TransformProcess> StartCurrentReference(PEGTransformer &transformer, ParseResult &result) {
    return transformer.MakeProcess<FinalizeTransformProcess>(transformer, result,
        [](PEGTransformer &transformer, ParseResult &result) {
            return TransformCurrentDimension(transformer, result, 1);
        });
}

arena_ptr<TransformProcess> StartCurrentCall(PEGTransformer &transformer, ParseResult &result) {
    return transformer.MakeProcess<FinalizeTransformProcess>(transformer, result,
        [](PEGTransformer &transformer, ParseResult &result) {
            return TransformCurrentDimension(transformer, result, 2);
        });
}

arena_ptr<TransformProcess> StartMeasure(PEGTransformer &transformer, ParseResult &result) {
    return transformer.MakeProcess<FinalizeTransformProcess>(transformer, result, TransformMeasure);
}

// Header aliases also rename the grouping dimensions a modifier sees at
// evaluation time. Leave names in aggregate arguments and subqueries alone.
static string DeclarationClause(const SyntaxCapture &capture, const NativeAtClause &clause) {
    auto suffix = capture.source->substr(clause.start, clause.end - clause.start);
    bool has_ctes = capture.projection && !capture.projection->cte_map.map.empty();
    if (capture.dimension_aliases.empty() && !has_ctes) return suffix;
    vector<pair<QueryLocation, string>> edits;
    std::function<void(const ParsedExpression &)> visit = [&](const ParsedExpression &expr) {
        if (expr.GetExpressionClass() == ExpressionClass::SUBQUERY) {
            auto loc = expr.GetQueryLocation();
            if (!has_ctes || !loc.IsValid() || loc.Start() < clause.start || loc.End() > clause.end) return;
            // The modifier runs outside the view's base relation. Keep its
            // lexical WITH bindings around the nested query, including when
            // that query has its own shadowing WITH.
            auto &query = *expr.Cast<SubqueryExpression>().Subquery();
            auto sql = capture.source->substr(loc.Start(), loc.length);
            for (auto &token : Parser::Tokenize(sql)) {
                if (sql[token.start] != '(') continue;
                auto body = capture.projection->cte_map.ToString() + " SELECT * FROM (" + query.ToString() + ")";
                edits.emplace_back(loc, sql.substr(0, token.start + 1) + body + ")");
                break;
            }
            return;
        }
        if (expr.GetExpressionClass() == ExpressionClass::COLUMN_REF) {
            auto loc = expr.GetQueryLocation();
            auto &names = expr.Cast<ColumnRefExpression>().ColumnNames();
            if (names.size() != 1 || !loc.IsValid() || loc.Start() < clause.start || loc.End() > clause.end) return;
            for (auto &rename : capture.dimension_aliases) {
                if (names[0] == rename.first) {
                    edits.emplace_back(loc, ColumnRefExpression(rename.second).ToString());
                    break;
                }
            }
        }
        ParsedExpressionIterator::EnumerateChildren(expr, visit);
    };
    for (auto &expression : capture.modifier_expressions) visit(*expression);
    std::sort(edits.begin(), edits.end(), [](const auto &a, const auto &b) { return a.first.Start() > b.first.Start(); });
    for (auto &edit : edits) {
        suffix.replace(edit.first.Start() - clause.start, edit.first.length, edit.second);
    }
    return suffix;
}

struct DeclarationExpansion {
    vector<idx_t> active;
    vector<const FunctionExpression *> decorations;
    idx_t aggregate_count = 0;
};

// DuckDB's operator nodes need not have a source range, and an AT
// marker's location covers the suffix alone. Recover the single argument
// from the native tokens of the AST-identified call.
static pair<idx_t, idx_t> DeclarationArgument(const string &sql, QueryLocation call) {
    if (!call.IsValid() || !call.length || call.End() > sql.size()) {
        throw ParserException("Missing AGGREGATE source in AS MEASURE declaration");
    }
    auto &grammar = *active_parse_scope->ParserConfig().compiled_grammar;
    idx_t start = 0, depth = 0;
    for (auto &token : TokenizeNativeSql(grammar, sql.substr(call.Start(), call.length))) {
        if (token.type == TokenType::COMMENT) continue;
        if (!depth) {
            if (token.text == "(") depth++;
            continue;
        }
        if (!start) {
            if (StringUtil::CIEquals(token.text, "distinct") || StringUtil::CIEquals(token.text, "all")) continue;
            start = call.Start() + token.offset;
        }
        if (depth == 1 && (token.text == ")" || StringUtil::CIEquals(token.text, "order"))) {
            return {start, call.Start() + token.offset};
        }
        if (token.text == "(") depth++;
        if (token.text == ")") depth--;
    }
    throw ParserException("Invalid AGGREGATE argument in AS MEASURE declaration");
}

// Recomputed aggregates see (SELECT * FROM <join>) under one alias. Bind
// their inputs beside that same star, then translate each qualified column
// to its ordinal's actual subquery name, including duplicate-name suffixes.
static bool BindJoinedDeclarationAggregate(unique_ptr<ParsedExpression> &aggregate, TableRef &input, bool qualify) {
    auto probe = make_uniq<SelectNode>();
    probe->from_table = input.Copy();
    probe->select_list.push_back(make_uniq<StarExpression>());
    vector<ColumnRefExpression *> columns;
    VisitDeclarationCaptures(aggregate, &input, [&](ParsedExpression &reference) {
        if (reference.GetExpressionClass() != ExpressionClass::COLUMN_REF) return;
        auto &column = reference.Cast<ColumnRefExpression>();
        // A nested decoration already bound this dimension against the
        // original join, outside any shadowing subquery or lambda.
        if (!column.GetQueryLocation().IsValid() && column.ColumnNames().front() == "_inner") return;
        columns.push_back(&column);
        probe->select_list.push_back(reference.Copy());
    });
    if (columns.empty()) return false;
    auto bound = BindNativeYardstickProbe(*probe);
    auto &expressions = bound.extra_info.original_expressions;
    if (expressions.size() != bound.names.size() || expressions.size() <= columns.size()) {
        throw BinderException("Unable to resolve joined AS MEASURE inputs");
    }
    auto width = expressions.size() - columns.size();
    auto exposed = BindContext::AliasColumnNames(Identifier("_inner"), bound.names, {});
    for (idx_t i = 0; i < columns.size(); i++) {
        auto slot = std::find_if(expressions.begin(), expressions.begin() + width, [&](const auto &candidate) {
            return candidate->Equals(*expressions[width + i]);
        });
        if (slot == expressions.begin() + width) {
            throw BinderException("Joined AS MEASURE input %s is not exposed by SELECT *", columns[i]->ToString());
        }
        auto &names = columns[i]->ColumnNamesMutable();
        names = {exposed[slot - expressions.begin()]};
        if (qualify) {
            names.insert(names.begin(), Identifier("_inner"));
            columns[i]->SetQueryLocation(QueryLocation());
        }
    }
    return true;
}

static bool ContainsDeclarationStar(const ParsedExpression &expression) {
    if (expression.GetExpressionClass() == ExpressionClass::STAR) return true;
    if (expression.GetExpressionClass() == ExpressionClass::SUBQUERY) return false;
    bool found = false;
    ParsedExpressionIterator::EnumerateChildren(expression, [&](const ParsedExpression &child) {
        found |= ContainsDeclarationStar(child);
    });
    return found;
}

// COLUMNS must expand against the original input before either checking for
// virtual measures or changing the available columns in a UNION payload.
static bool ExpandDeclarationInput(unique_ptr<ParsedExpression> &expression, TableRef &input) {
    if (!ContainsDeclarationStar(*expression)) return false;
    SelectNode probe;
    probe.from_table = input.Copy();
    probe.select_list.push_back(expression->Copy());
    auto bound = BindNativeYardstickProbe(probe);
    auto &expanded = bound.extra_info.original_expressions;
    if (expanded.size() != 1) {
        throw BinderException("An AS MEASURE input must expand to exactly one expression");
    }
    expression = std::move(expanded[0]);
    return true;
}

// Resolve an entire row subscript as one column. A real struct column
// named like the relation still takes precedence over the row alias.
static unique_ptr<ColumnRefExpression> DeclarationField(const ParsedExpression &expr, TableRef &input) {
    string field;
    auto row = NativeRowReference(expr, field, &input);
    if (!row || field.empty()) return nullptr;
    auto owner = input.alias;
    if (owner.empty() && input.type == TableReferenceType::BASE_TABLE) owner = input.Cast<BaseTableRef>().Table();
    if (owner != row->GetColumnName()) return nullptr;
    SelectNode probe;
    probe.from_table = input.Copy();
    probe.select_list.push_back(make_uniq<StarExpression>());
    auto bound = BindNativeYardstickProbe(probe);
    if (std::find(bound.names.begin(), bound.names.end(), owner) != bound.names.end()) return nullptr;
    return make_uniq<ColumnRefExpression>(Identifier(field), owner);
}

// Resolve sibling references in the declaration namespace before a view
// header can rename them. Preserve scalar SQL around the references. A
// formula that shifts context must evaluate each aggregate independently,
// so emit AGGREGATE(<base expression>) AT (...) for its leaves. Ordinary
// formulas retain one aggregate query, including FILTER and ORDER BY.
static string ExpandDeclarationReferences(const SyntaxCapture &capture, idx_t index, DeclarationExpansion &state,
                                          const string &suffix, bool &shifted, bool wrap_aggregates) {
    auto &active = state.active;
    if (std::find(active.begin(), active.end(), index) != active.end()) {
        throw ParserException("Cyclic AS MEASURE declaration reference");
    }
    active.push_back(index);
    auto &declaration = capture.measures[index];
    struct Replacement {
        idx_t start;
        idx_t end;
        string sql;
    };
    vector<Replacement> edits;
    auto replace = [&](const ParsedExpression &expr, string sql) {
        // DuckDB's indirection location can cover only the subscript.
        auto loc = expr.GetExpressionClass() == ExpressionClass::OPERATOR
            ? NativeExpressionSpan(expr, *capture.source) : expr.GetQueryLocation();
        if (!loc.IsValid() || !loc.length) {
            throw ParserException("Missing AS MEASURE expression source");
        }
        edits.push_back({loc.Start(), loc.End(), std::move(sql)});
    };
    bool in_call = false;
    std::unordered_set<string> parameters;
    auto check_parameters = [&](const ParsedExpression &value, const NativeAtClause *clause = nullptr) {
        if (parameters.empty()) return;
        auto copy = value.Copy();
        VisitDeclarationCaptures(copy, capture.input_table, [&](ParsedExpression &ref) {
            auto loc = ref.GetQueryLocation();
            if (clause && (!loc.IsValid() || loc.Start() < clause->start || loc.End() > clause->end)) return;
            auto &name = ref.Cast<ColumnRefExpression>().ColumnNames().front();
            if (parameters.count(StringUtil::Lower(name.GetIdentifierName()))) {
                throw ParserException("A measure call cannot depend on a lambda parameter");
            }
        }, false);
    };
    string capture_name;
    vector<string> captures;
    auto replace_measure = [&](const ParsedExpression &expr, string formula) {
        if (!parameters.empty() && !capture_name.empty()) {
            captures.push_back(std::move(formula));
            formula = capture_name + "[" + std::to_string(captures.size()) + "]";
        }
        replace(expr, "(" + formula + ")");
    };
    std::function<void(const ParsedExpression &, const string &)> visit;
    visit = [&](const ParsedExpression &expr, const string &context) {
        if (expr.GetExpressionClass() == ExpressionClass::LAMBDA) {
            auto &lambda = expr.Cast<LambdaExpression>();
            auto outer = parameters;
            if (AddYardstickLambdaBindings(lambda, parameters)) {
                visit(lambda.Right(), context);
                parameters = std::move(outer);
                return;
            }
        }
        if (expr.GetExpressionClass() == ExpressionClass::SUBQUERY) {
            if (!active_bind_context) return;
            // Compute captured siblings at the outer grain. An aggregate
            // pasted directly into a nested SELECT might instead count its
            // rows, or bind an argument to a shadowing inner column.
            auto before = edits.size();
            auto subquery = expr.Copy();
            VisitDeclarationCaptures(subquery, capture.input_table,
                                     [&](const ParsedExpression &ref) { visit(ref, context); });
            if (edits.size() != before) shifted = true;
            return;
        }
        if (expr.GetExpressionClass() == ExpressionClass::WINDOW &&
            StringUtil::CIEquals(expr.Cast<WindowExpression>().FunctionName().GetIdentifierName(), "aggregate")) {
            throw ParserException("AGGREGATE OVER is unsupported inside AS MEASURE declarations");
        }
        if (expr.GetExpressionClass() == ExpressionClass::WINDOW) {
            // The executable window keeps its original qualifier and frame.
            // Validate all row inputs before DuckDB can see a virtual slot.
            if (capture.input_table) {
                auto window = expr.Copy();
                ExpandDeclarationInput(window, *capture.input_table);
                BindLocalDeclarationAggregate(window, *capture.projection, capture.input_source, "", false,
                                              declaration.marker);
            }
            return;
        }
        auto *reference = &expr;
        auto field = capture.input_table && !capture.input_source.empty()
            ? DeclarationField(expr, *capture.input_table) : nullptr;
        if (field) reference = field.get();
        if (expr.GetExpressionClass() == ExpressionClass::FUNCTION) {
            auto &function = expr.Cast<FunctionExpression>();
            auto name = function.FunctionName().GetIdentifierName();
            if (name == "__yardstick_at") {
                for (auto &clause : capture.clauses) {
                    // A captured expression is copied when traversing nested
                    // scopes. Its suffix span still identifies the same AT.
                    auto location = expr.GetQueryLocation();
                    if (clause.marker != &expr &&
                        (!location.IsValid() || location.Start() != clause.start || location.End() != clause.end)) continue;
                    shifted = true;
                    edits.push_back({clause.start, clause.end, ""});
                    for (auto &value : capture.modifier_expressions) {
                        if (!capture.modifier_targets.count(value.get())) check_parameters(*value, &clause);
                    }
                    auto inner = DeclarationClause(capture, clause);
                    auto before = state.aggregate_count;
                    visit(function.GetArguments()[0].GetExpression(), " " + inner + context);
                    if (active_bind_context && state.aggregate_count == before) {
                        throw ParserException("AT in AS MEASURE requires a measure containing an aggregate");
                    }
                    return;
                }
            }
            if (StringUtil::CIEquals(name, "aggregate") && function.GetArguments().size() == 1) {
                check_parameters(function);
                if (in_call) {
                    throw ParserException("Nested AGGREGATE is unsupported inside AS MEASURE declarations");
                }
                if (function.ExportState()) {
                    throw ParserException("AGGREGATE EXPORT_STATE is unsupported inside AS MEASURE declarations");
                }
                // Strip only the call wrapper. Keep the operand parenthesized
                // and resolve its references without visiting FILTER/ORDER BY
                // expressions, which belong to the aggregate's input rows.
                auto &argument = function.GetArguments()[0].GetExpression();
                auto call = expr.GetQueryLocation();
                auto operand = DeclarationArgument(*capture.source, call);
                edits.push_back({call.Start(), operand.first, "("});
                edits.push_back({operand.second, call.End(), ")"});
                auto decorated = function.Distinct() || function.Filter() ||
                                 (function.OrderBy() && !function.OrderBy()->orders.empty());
                unique_ptr<ParsedExpression> bound_call;
                if (decorated) {
                    bound_call = function.Copy();
                    auto &decoration = bound_call->Cast<FunctionExpression>();
                    if (capture.projection) shifted |= BindDeclarationDecorations(decoration, *capture.projection);
                    state.decorations.push_back(&decoration);
                }
                auto before = state.aggregate_count;
                in_call = true;
                visit(argument, context);
                in_call = false;
                if (decorated) state.decorations.pop_back();
                if (active_bind_context && state.aggregate_count == before) {
                    throw ParserException("AGGREGATE in AS MEASURE requires a measure containing an aggregate");
                }
                return;
            }
            if (IsYardstickAggregate(function)) {
                // Arguments belong to the base row even if a measure shares the name.
                state.aggregate_count++;
                capture.input.local_aggregate = true;
                auto aggregate = expr.Copy();
                for (auto it = state.decorations.rbegin(); it != state.decorations.rend(); ++it) {
                    if ((*it)->Distinct() && function.GetArguments().empty()) {
                        throw ParserException("DISTINCT in AS MEASURE requires an aggregate with arguments");
                    }
                    ApplyYardstickAggregateDecorations(aggregate->Cast<FunctionExpression>(), **it);
                }
                bool rebound = false;
                if (capture.input_table) {
                    rebound = ExpandDeclarationInput(aggregate, *capture.input_table);
                    rebound |= BindLocalDeclarationAggregate(aggregate, *capture.projection, capture.input_source,
                                                              capture.input.prefix, false, declaration.marker, &shifted);
                }
                if (capture.input_table && capture.input_table->type == TableReferenceType::JOIN) {
                    rebound |= BindJoinedDeclarationAggregate(aggregate, *capture.input_table, false);
                }
                if (!rebound && !wrap_aggregates && state.decorations.empty()) return;
                auto local = aggregate->ToString();
                replace(expr, wrap_aggregates ? "AGGREGATE(" + local + ")" + context : local);
                return;
            }
            if (capture_name.empty() && std::any_of(function.GetArguments().begin(), function.GetArguments().end(),
                    [](const FunctionArgument &argument) {
                        auto &child = argument.GetExpression();
                        return child.GetExpressionClass() == ExpressionClass::LAMBDA &&
                               child.Cast<LambdaExpression>().GetLambdaSyntaxType() == LambdaSyntaxType::LAMBDA_KEYWORD;
                    })) {
                // Evaluate captured measures outside the outermost lambda.
                // Its parameters could shadow raw aggregate arguments, and
                // DuckDB does not allow shifted subqueries in lambda bodies.
                capture_name = "__yardstick_captured";
                auto source = StringUtil::Lower(*capture.source);
                while (StringUtil::Contains(source, capture_name)) capture_name += "_";
                ParsedExpressionIterator::EnumerateChildren(expr, [&](const ParsedExpression &child) {
                    visit(child, context);
                });
                if (!captures.empty()) {
                    auto loc = expr.GetQueryLocation();
                    if (!loc.IsValid() || !loc.length) throw ParserException("Missing AS MEASURE lambda source");
                    edits.push_back({loc.Start(), loc.Start(), "list_transform([row(" +
                                     StringUtil::Join(captures, ", ") + ")], lambda " + capture_name + ": "});
                    edits.push_back({loc.End(), loc.End(), ")[1]"});
                    captures.clear();
                }
                capture_name.clear();
                return;
            }
        }
        if (reference->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
            auto &names = reference->Cast<ColumnRefExpression>().ColumnNames();
            if (!names.empty() && parameters.count(StringUtil::Lower(names.front().GetIdentifierName()))) return;
            for (idx_t i = 0; names.size() == 1 && i < capture.measures.size(); i++) {
                if (names[0] != capture.measures[i].marker->GetAlias()) continue;
                auto nested = ExpandDeclarationReferences(capture, i, state, context, shifted, wrap_aggregates);
                replace_measure(expr, std::move(nested));
                return;
            }
            if (!capture.input_source.empty() && !names.empty()) {
                auto column = names.back().GetIdentifierName();
                std::unique_ptr<char, decltype(&yardstick_free)> inherited(
                    yardstick_measure_formula(capture.input_source.c_str(), column.c_str()), yardstick_free);
                if (inherited) {
                    if (!state.decorations.empty()) {
                        throw ParserException("Decorated AGGREGATE over inherited AS MEASURE formulas is unsupported");
                    }
                    state.aggregate_count++;
                    if (names.size() > 1) {
                        // A struct field such as details.m can bind successfully
                        // without referring to the input measure m.
                        auto owner = capture.input_table->alias;
                        if (owner.empty() && capture.input_table->type == TableReferenceType::BASE_TABLE) {
                            owner = capture.input_table->Cast<BaseTableRef>().Table();
                        }
                        if (names[names.size() - 2] != owner) {
                            throw ParserException("Invalid inherited measure reference %s", reference->ToString());
                        }
                        // Let DuckDB check all remaining qualifiers against the
                        // actual catalog, schema and local aliases.
                        auto probe = make_uniq<SelectNode>();
                        probe->from_table = capture.input_table->Copy();
                        probe->select_list.push_back(reference->Copy());
                        try {
                            BindNativeYardstickProbe(*probe);
                        } catch (const std::exception &error) {
                            throw ParserException("Invalid inherited measure reference %s: %s",
                                                  reference->ToString(), error.what());
                        }
                    }
                    capture.input.inherits_formula = true;
                    auto formula = RemapMeasureDimensions(inherited.get(), capture.input.renames);
                    formula = FilterProjectedFacts(formula, capture.input.fact_present);
                    // A literal or comment may contain the marker spelling.
                    // Only actual calls own an inner evaluation context.
                    const string prefix = "SELECT ";
                    std::unique_ptr<YardstickAggregateCallList, decltype(&yardstick_free_aggregate_list)> leaves(
                        StringUtil::Contains(formula, "AGGREGATE(")
                            ? FindNativeYardstickAggregates((prefix + formula).c_str()) : nullptr,
                        yardstick_free_aggregate_list);
                    if (leaves && leaves->error) throw ParserException(leaves->error);
                    if (leaves && leaves->count) {
                        if (!context.empty()) {
                            // Caller modifiers execute first. As with siblings,
                            // append the caller's suffix to each inner leaf.
                            for (idx_t i = leaves->count; i > 0; i--) {
                                formula.insert(leaves->calls[i - 1].end_pos - prefix.size(), context);
                            }
                        }
                        shifted = true;
                    } else if (wrap_aggregates) {
                        formula = "AGGREGATE(" + formula + ")" + context;
                    }
                    replace_measure(expr, std::move(formula));
                    return;
                }
            }
        }
        ParsedExpressionIterator::EnumerateChildren(expr, [&](const ParsedExpression &child) { visit(child, context); });
    };
    visit(declaration.marker->Cast<FunctionExpression>().GetArguments()[0].GetExpression(), suffix);
    active.pop_back();
    std::sort(edits.begin(), edits.end(), [](const Replacement &a, const Replacement &b) {
        return a.start == b.start ? a.end > b.end : a.start > b.start;
    });
    auto result = declaration.expression;
    auto end = declaration.start + result.size();
    for (auto &edit : edits) {
        if (edit.start < declaration.start || edit.end > end || edit.start > edit.end) {
            throw ParserException("Invalid AS MEASURE expression source");
        }
        result.replace(edit.start - declaration.start, edit.end - edit.start, edit.sql);
        end = edit.start;
    }
    return result;
}

class YardstickGrammar final : public GrammarExtension {
public:
    YardstickGrammar() : GrammarExtension("yardstick", "Yardstick measure aliases and context modifiers") {}

    vector<GrammarChange> GetChanges() const override {
        return {
            GrammarChange::AddRule("YardstickCurrentKeyword <- 'CURRENT'"),
            GrammarChange::AddTerminalRuleOverride("YardstickCurrentKeyword", [](const PEGKeywordHelper &) {
                return make_uniq<CurrentKeywordMatcher>();
            }),
            GrammarChange::AddRule("YardstickCurrentReference <- YardstickCurrentKeyword SingleExpression", StartCurrentReference),
            GrammarChange::AddRule("YardstickCurrentCall <- YardstickCurrentKeyword '(' Expression ')'", StartCurrentCall),
            GrammarChange::PrependChoice("SingleExpression", "YardstickCurrentReference"),
            GrammarChange::PrependChoice("SingleExpression", "YardstickCurrentCall"),
            GrammarChange::AddRule("YardstickAtModifier <- 'AT' '(' YardstickAtClause+ ')'", StartAt),
            GrammarChange::AddRule("YardstickAtClause <- YardstickAtAll / YardstickAtSet / YardstickAtSetIn / YardstickAtWhere / 'VISIBLE'"),
            GrammarChange::AddRule("YardstickAtAll <- 'ALL' YardstickAtAllTail?"),
            // Match arithmetic/concatenation but stop before SET's comparison operator.
            GrammarChange::AddRule("YardstickAtAllTail <- YardstickAtClause / OtherOperatorExpression YardstickAtAllTail?"),
            GrammarChange::AddRule("YardstickAtSet <- 'SET' OtherOperatorExpression '=' Expression"),
            GrammarChange::AddRule("YardstickAtSetIn <- 'SET' OtherOperatorExpression 'IN' '(' Expression (',' Expression)* ')'"),
            GrammarChange::AddRule("YardstickAtWhere <- 'WHERE' Expression"),
            GrammarChange::PrependChoice("Indirection", "YardstickAtModifier"),
            // A column-name alias cannot consume FROM in an ordinary AS measure
            // projection. Reserved labels can still use the legacy frontend.
            GrammarChange::AddRule("YardstickMeasureAlias <- Expression 'AS' 'MEASURE' ColIdOrString", StartMeasure),
            GrammarChange::PrependChoice("AliasedExpression", "YardstickMeasureAlias"),
        };
    }
};

struct YardstickGrammarInfo final : ParserExtensionInfo {
    shared_ptr<CompiledGrammar> grammar;
    shared_ptr<CompiledGrammar> base_grammar;
};

shared_ptr<CompiledGrammar> SelectGrammar(ParserExtensionInfo *info, const ParserOptions &options) {
    if (options.compiled_grammar && options.compiled_grammar->GetRule("YardstickAtModifier")) {
        return options.compiled_grammar;
    }
    if (!info) {
        return nullptr;
    }
    auto &yardstick = info->Cast<YardstickGrammarInfo>();
    // Only replace the database's default grammar. A different active grammar
    // or dialect that lacks Yardstick rules must retain its own parser.
    if (options.compiled_grammar && options.compiled_grammar != yardstick.base_grammar) {
        if (options.context) {
            auto &config = ClientConfig::GetConfig(*options.context);
            // DuckDB's CLI enables its built-in shell grammar on every
            // connection. Preserve its bare-expression/table statements while
            // enabling Yardstick's adapter after LOAD, just as for base SQL.
            if (!config.current_dialect && !config.connected_grammar &&
                config.active_grammar_extensions.size() == 1 &&
                StringUtil::CIEquals(config.active_grammar_extensions[0], "shell") &&
                options.compiled_grammar == config.cached_grammar) {
                return CompiledGrammar::Create(*options.context, {"shell", "yardstick"});
            }
        }
        return nullptr;
    }
    return yardstick.grammar;
}

} // namespace

void BindDeclarationDimension(unique_ptr<ParsedExpression> &expression, const SelectNode &projection) {
    BindLocalDeclarationAggregate(expression, projection, "", "");
    if (projection.from_table->type == TableReferenceType::JOIN) {
        BindJoinedDeclarationAggregate(expression, *projection.from_table, true);
        return;
    }
    VisitDeclarationCaptures(expression, projection.from_table.get(), [&](ParsedExpression &reference) {
        auto &names = reference.Cast<ColumnRefExpression>().ColumnNamesMutable();
        names.insert(names.begin(), Identifier("_inner"));
        reference.SetQueryLocation(QueryLocation());
    }, false);
}

shared_ptr<ParserExtensionInfo> RegisterYardstickGrammar(DatabaseInstance &db) {
    GrammarExtension::Register(db, make_shared_ptr<YardstickGrammar>());
    auto info = make_shared_ptr<YardstickGrammarInfo>();
    info->base_grammar = db.GetParserCache().GetMatcher();
    ClientContext context(db.shared_from_this());
    // Compile without changing any connection's active_grammar_extensions.
    info->grammar = CompiledGrammar::Create(context, {"yardstick"});
    return info;
}

NativeYardstickParseScope::NativeYardstickParseScope(ParserExtensionInfo *info, const ParserOptions &options_p)
    : options(options_p), previous(active_parse_scope), available(false) {
    auto grammar = SelectGrammar(info, options);
    if (grammar) {
        options.compiled_grammar = std::move(grammar);
        available = true;
    }
    // Parser callbacks are the caller of this adapter, not part of its inner
    // parses. Clearing them prevents re-entering semantic lowering recursively.
    options.extensions = nullptr;
    active_parse_scope = this;
}

NativeYardstickParseScope::~NativeYardstickParseScope() {
    active_parse_scope = previous;
}

void NativeYardstickParseScope::CaptureMacroParameters(const SQLStatement &statement) {
    if (statement.type != StatementType::CREATE_STATEMENT) return;
    auto &info = *statement.Cast<CreateStatement>().info;
    if (info.type != CatalogType::MACRO_ENTRY && info.type != CatalogType::TABLE_MACRO_ENTRY) return;
    auto &macros = info.Cast<CreateMacroInfo>().macros;
    if (macros.size() != 1) return;
    for (auto &parameter : macros[0]->parameters) {
        macro_parameters.push_back(parameter->Cast<ColumnRefExpression>().GetColumnName());
    }
}

bool NativeYardstickParseScope::IsMacroParameter(const Identifier &name) {
    if (!active_parse_scope) return false;
    auto &names = active_parse_scope->macro_parameters;
    return std::find(names.begin(), names.end(), name) != names.end();
}

ParserOptions YardstickContextParserOptions(ClientContext &context) {
#if YARDSTICK_PARSER_INSTANCE_API
    // GetParserOptions is private in 2.0. Snapshot the same public settings for
    // deferred binding; NativeYardstickParseScope disables override recursion.
    auto options = ParserOptions::Builtin();
    options.identifier_case_mode = Settings::Get<PreserveIdentifierCaseSetting>(context);
    options.integer_division = Settings::Get<IntegerDivisionSetting>(context);
    options.regex_match_operator_semantics = Settings::Get<RegexMatchOperatorSemanticsSetting>(context);
    options.max_expression_depth = Settings::Get<MaxExpressionDepthSetting>(context);
    options.parser_override_setting = Settings::Get<AllowParserOverrideExtensionSetting>(context);
    options.compiled_grammar = CompiledGrammar::Get(context);
    options.context = context;
    return options;
#else
    return context.GetParserOptions();
#endif
}

const ParserOptions *CurrentNativeYardstickParserOptions() {
    return active_parse_scope ? &active_parse_scope->ParserConfig() : nullptr;
}

NativeYardstickBindScope::NativeYardstickBindScope(ClientContext &context, Binder *binder)
    : previous(active_bind_context), previous_parameters(active_parameters), previous_projections(active_projections) {
    if (binder || previous != &context) active_parameters = binder ? binder->GetParameters().get() : nullptr;
    active_bind_context = &context;
    active_projections = &projections;
}

NativeYardstickBindScope::~NativeYardstickBindScope() {
    active_bind_context = previous;
    active_parameters = previous_parameters;
    active_projections = previous_projections;
}

std::unordered_map<string, string> *NativeMeasureProjections() {
    return active_projections;
}

// Both TEMP preflight and semantic expansion must distinguish a whole
// relation reference from a literal field selection on that relation.
const ColumnRefExpression *NativeRowReference(const ParsedExpression &expression, string &field, TableRef *input) {
    const ParsedExpression *row = &expression;
    const ParsedExpression *index = nullptr;
    bool positional = false;
    if (expression.GetExpressionType() == ExpressionType::STRUCT_EXTRACT ||
        expression.GetExpressionType() == ExpressionType::ARRAY_EXTRACT) {
        auto &children = expression.Cast<OperatorExpression>().GetChildren();
        if (children.size() != 2) return nullptr;
        row = children[0].get();
        index = children[1].get();
    } else if (expression.GetExpressionClass() == ExpressionClass::FUNCTION) {
        auto &fn = expression.Cast<FunctionExpression>();
        positional = fn.FunctionName() == "struct_extract_at";
        if ((!positional && fn.FunctionName() != "struct_extract") || fn.GetArguments().size() != 2) return nullptr;
        row = &fn.GetArguments()[0].GetExpression();
        index = &fn.GetArguments()[1].GetExpression();
    }
    if (row->GetExpressionClass() != ExpressionClass::COLUMN_REF) return nullptr;
    auto &column = row->Cast<ColumnRefExpression>();
    if (column.IsQualified()) return nullptr;
    if (!index) return &column;
    Value key;
    try {
        if (index->GetExpressionClass() == ExpressionClass::CONSTANT) {
            key = index->Cast<ConstantExpression>().GetLiteral().ToValue();
        } else {
            // Bind without FROM so a selector cannot capture row values.
            auto context = CurrentNativeYardstickClientContext();
            if (!context || index->HasSubquery() || index->HasParameter()) return nullptr;
            SelectNode probe;
            probe.from_table = make_uniq<EmptyTableRef>();
            probe.select_list.push_back(index->Copy());
            auto bound = BindNativeYardstickProbe(probe);
            if (bound.plan->type != LogicalOperatorType::LOGICAL_PROJECTION ||
                bound.plan->expressions.size() != 1) return nullptr;
            auto &value = *bound.plan->expressions[0];
            if (!value.IsFoldable() || value.IsVolatile() ||
                !ExpressionExecutor::TryEvaluateScalar(*context, value, key)) return nullptr;
        }
        if (key.IsNull()) return nullptr;
        if (positional) {
            if (!input || !key.type().IsIntegral()) return nullptr;
            auto ordinal = key.GetValue<int64_t>();
            SelectNode probe;
            probe.from_table = input->Copy();
            probe.select_list.push_back(make_uniq<StarExpression>(column.GetColumnName()));
            auto bound = BindNativeYardstickProbe(probe);
            if (ordinal < 1 || idx_t(ordinal) > bound.names.size()) return nullptr;
            field = bound.names[ordinal - 1].GetIdentifierName();
        } else {
            if (key.type().id() != LogicalTypeId::VARCHAR) return nullptr;
            field = key.GetValue<string>();
        }
    } catch (const std::exception &) {
        // A same-named struct column or a nested scope may own this access.
        return nullptr;
    }
    if (field.empty()) return nullptr;
    return &column;
}

// DuckDB parses * LIKE, ILIKE, GLOB and SIMILAR TO as a function
// applied to an ordinary star. Bind the entire filter as a projection.
const FunctionExpression *FilteredStar(const ParsedExpression &expression) {
    // NOT GLOB and NOT SIMILAR TO wrap the function. NOT LIKE and
    // NOT ILIKE instead have their own negated operator names.
    if (expression.GetExpressionType() == ExpressionType::OPERATOR_NOT) {
        auto &children = expression.Cast<OperatorExpression>().GetChildren();
        return children.size() == 1 ? FilteredStar(*children.front()) : nullptr;
    }
    if (expression.GetExpressionClass() != ExpressionClass::FUNCTION) return nullptr;
    auto &fn = expression.Cast<FunctionExpression>();
    auto &args = fn.GetArguments();
    if (args.size() != 2 || args[0].GetExpression().GetExpressionClass() != ExpressionClass::STAR ||
        args[0].GetExpression().Cast<StarExpression>().IsColumns()) return nullptr;
    auto name = StringUtil::Lower(fn.FunctionName().GetIdentifierName());
    if (name == "~~" || name == "~~*" || name == "!~~" || name == "!~~*" ||
        name == "~~~" || name == "regexp_full_match") return &fn;
    return nullptr;
}

ClientContext *CurrentNativeYardstickClientContext() {
    return active_bind_context;
}

namespace {
thread_local const vector<unique_ptr<QueryNode>> *active_binding_ctes = nullptr;
}

const vector<unique_ptr<QueryNode>> *CurrentNativeYardstickCteBindings() {
    return active_binding_ctes;
}

NativeYardstickCteBindScope::NativeYardstickCteBindScope(const vector<unique_ptr<QueryNode>> *context)
    : previous(active_binding_ctes) {
    active_binding_ctes = context;
}

NativeYardstickCteBindScope::NativeYardstickCteBindScope(const vector<string> &queries,
                                                     const ParserOptions &options)
    : previous(active_binding_ctes) {
    for (auto &sql : queries) {
        Parser parser(options);
        parser.ParseQuery(sql);
        if (parser.statements.size() != 1 || parser.statements[0]->type != StatementType::SELECT_STATEMENT) {
            throw ParserException("Expected a SELECT carrying native CTE definitions");
        }
        definitions.push_back(parser.statements[0]->Cast<SelectStatement>().node->Copy());
    }
    active_binding_ctes = &definitions;
}

NativeYardstickCteBindScope::~NativeYardstickCteBindScope() {
    active_binding_ctes = previous;
}

BoundStatement BindNativeYardstickProbe(QueryNode &probe, const vector<QueryNode *> &local_scopes) {
    auto context = CurrentNativeYardstickClientContext();
    if (!context) {
        throw BinderException("Native query binding requires the originating bind context");
    }
    // DuckDB folds table function parameters during binding. Check before
    // even an input-only star probe can evaluate one.
    ValidateNativeProbeInputs(probe);
    // Mirror DuckDB's lazy CTE binder chain. Each definition retains its own
    // lexical parent, so an inner name cannot change an earlier CTE's meaning.
    // These plans are used only for schema inspection and are never executed.
    vector<unique_ptr<CommonTableExpressionInfo>> definitions;
    // The copy can still contain parameters in a nested FROM or WITH body.
    // Infer types locally without registering probe-only uses with PREPARE.
    identifier_map_t<BoundParameterData> parameter_data;
    if (active_parameters) parameter_data = active_parameters->GetParameterData();
    BoundParameterMap parameters(parameter_data);
    vector<shared_ptr<Binder>> binders {Binder::CreateBinder(*context)};
    binders.front()->SetParameters(parameters);
    auto add_scope = [&](QueryNode &scope) {
        for (auto &entry : scope.cte_map.map) {
            // Binding consumes parts of the AST; every probe needs its own copy.
            definitions.push_back(entry.second->Copy());
            auto &definition = *definitions.back();
            ValidateNativeProbeInputs(*definition.query_node);
            auto &parent = *binders.back();
            auto state = make_shared_ptr<CTEBindState>(parent, *definition.query_node, definition.aliases);
            auto child = Binder::CreateBinder(*context, parent);
            child->bind_context.AddCTEBinding(
                make_uniq<CTEBinding>(BindingAlias(entry.first), state, parent.GenerateTableIndex()));
            binders.push_back(std::move(child));
        }
    };
    if (active_binding_ctes) {
        for (auto &scope : *active_binding_ctes) {
            add_scope(*scope);
        }
    }
    for (auto *scope : local_scopes) {
        add_scope(*scope);
    }
    return binders.back()->Bind(probe);
}

bool ParseNativeDefinitionSources(const string &sql, Parser &parser) {
    if (!active_parse_scope || !active_parse_scope->available || Parser::NormalizeSQLString(sql) != sql) return false;
    SyntaxCapture capture;
    capture.source = &sql;
    capture.capture_dimensions = true;
    capture.inspect_sources = true;
    CaptureScope capture_scope(capture);
    parser.ParseQuery(sql);
    return true;
}

// Bind the candidate as a consumer would, without publishing a catalog
// entry or executing the query. This uses the already resolved formulas,
// including inherited payloads and each leaf's own AT and FILTER scope.
void ValidateStoredMeasureFormulas(const CreateViewInfo &view, const string &key) {
    auto names = BindNativeYardstickProbe(*view.query->node->Copy()).names;
    names = BindContext::AliasColumnNames(Identifier(key), names, view.aliases);
    // A volatile projection can feed a single-pass window, even when the
    // scalar replay guard prevents a second scan of its input.
    auto window = NativeReplayIsVolatile(*view.query->node);
    vector<string> projections;
    bool found = false;
    for (auto &name : names) {
        auto column = key + "." + SQLIdentifier::ToString(name);
        if (yardstick_is_measure_column(key.c_str(), name.GetIdentifierName().c_str())) {
            found = true;
            column = "AGGREGATE(" + column + ")";
            if (window) column += " OVER ()";
        }
        projections.push_back(std::move(column));
    }
    if (!found) throw BinderException("Stored measure declaration has no registered measure columns");
    // Give the physical projection the private identity RegisterDefinition
    // assigned to this candidate. The old view remains visible until commit.
    auto body = make_uniq<SelectStatement>();
    body->node = view.query->node->Copy();
    auto input = make_uniq<SubqueryRef>(std::move(body));
    input->alias = Identifier(key);
    input->column_name_alias = view.aliases;
    auto query = "SELECT " + StringUtil::Join(projections, ", ") + " FROM " + input->ToString();
    auto cache = NativeMeasureProjections();
    if (!cache || !cache->emplace("inline:" + key, key).second) {
        throw BinderException("Could not isolate stored measure validation");
    }
    auto expanded = yardstick_expand_aggregate(query.c_str());
    cache->erase("inline:" + key);
    string error = expanded.error ? expanded.error : "";
    string sql = expanded.expanded_sql ? expanded.expanded_sql : "";
    yardstick_free_aggregate_result(expanded);
    if (!error.empty()) throw BinderException(error);
    Parser parser(*CurrentNativeYardstickParserOptions());
    parser.ParseQuery(sql);
    try {
        BindNativeYardstickProbe(*parser.statements[0]->Cast<SelectStatement>().node);
    } catch (const std::exception &error) {
        ErrorData failure(error);
        failure.AddErrorLocation(sql);
        failure.Throw("Invalid stored measure formula: ");
    }
}

bool ParseNativeYardstickQuery(const string &sql, Parser &parser, vector<unique_ptr<ParsedExpression>> *modifier_values,
                              vector<unique_ptr<ParsedExpression>> *modifier_dimensions) {
    if (!active_parse_scope || !active_parse_scope->available || Parser::NormalizeSQLString(sql) != sql) {
        return false;
    }
    SyntaxCapture capture;
    capture.source = &sql;
    // A SET target names a dimension of the measure. The value can
    // instead refer to a nearer SELECT or lambda binding.
    capture.modifier_dimensions = modifier_dimensions;
    CaptureScope capture_scope(capture);
    parser.ParseQuery(sql);
    if (modifier_values) *modifier_values = std::move(capture.modifier_expressions);
    return true;
}

string RemapMeasureDimensions(const string &expression, const vector<pair<Identifier, Identifier>> &aliases) {
    if (aliases.empty() || !StringUtil::Contains(expression, "AGGREGATE(")) return expression;
    const string prefix = "SELECT ";
    auto sql = prefix + expression;
    SyntaxCapture capture;
    capture.source = &sql;
    capture.capture_dimensions = true;
    capture.dimension_aliases = aliases;
    CaptureScope capture_scope(capture);
    Parser parser(*CurrentNativeYardstickParserOptions());
    parser.ParseQuery(sql);
    // Apply the same binding as a view header. An aggregate argument named
    // like a projected dimension still belongs to the original fact table.
    auto result = expression;
    std::sort(capture.clauses.begin(), capture.clauses.end(),
              [](const auto &a, const auto &b) { return a.start > b.start; });
    for (auto &clause : capture.clauses) {
        result.replace(clause.start - prefix.size(), clause.end - clause.start, DeclarationClause(capture, clause));
    }
    return result;
}

YardstickCreateViewInfo *FindNativeYardstickMeasures(const char *sql_p) {
    if (!sql_p || !active_parse_scope || !active_parse_scope->available) {
        return nullptr;
    }
    try {
        string sql(sql_p);
        if (sql.size() > std::numeric_limits<uint32_t>::max() || Parser::NormalizeSQLString(sql) != sql) {
            return nullptr; // Byte offsets must refer to the exact input.
        }
        SyntaxCapture capture;
        capture.source = &sql;
        capture.capture_dimensions = true;
        CaptureScope capture_scope(capture);
        Parser parser(active_parse_scope->ParserConfig());
        parser.ParseQuery(sql);
        // The extension splits statements before semantic lowering. A direct
        // multi-statement FFI call retains the legacy contract.
        if (parser.statements.size() != 1) {
            return nullptr;
        }
        auto &statement = *parser.statements[0];
        if (statement.type != StatementType::CREATE_STATEMENT) {
            return nullptr;
        }
        auto &create = statement.Cast<CreateStatement>();
        if (!create.info || create.info->type != CatalogType::VIEW_ENTRY) {
            return nullptr;
        }
        auto &view = create.info->Cast<CreateViewInfo>();
        std::sort(capture.measures.begin(), capture.measures.end(), [](const SyntaxCapture::Measure &left,
                                                                    const SyntaxCapture::Measure &right) {
            return left.start < right.start;
        });
        auto duplicate = [](const string &value) {
            auto *copy = static_cast<char *>(std::malloc(value.size() + 1));
            if (!copy) {
                throw std::bad_alloc();
            }
            std::memcpy(copy, value.c_str(), value.size() + 1);
            return copy;
        };
        std::unique_ptr<YardstickCreateViewInfo, decltype(&yardstick_free_create_view_info)> result(
            new YardstickCreateViewInfo {}, yardstick_free_create_view_info);
        result->clean_sql = duplicate(sql);
        // The shared catalog resolves the final unquoted identifier.
        result->view_name = duplicate(view.GetViewName().GetIdentifierName());
        result->native_parsed = true;
        result->is_measure_view = !capture.measures.empty();
        for (auto &measure : capture.measures) {
            bool top_level = false;
            if (view.query && view.query->node && view.query->node->type == QueryNodeType::SELECT_NODE) {
                auto &select = view.query->node->Cast<SelectNode>();
                for (auto &projection : select.select_list) {
                    top_level |= projection.get() == measure.marker;
                }
            }
            if (!top_level) {
                result->error = duplicate("AS MEASURE declarations must be in the top-level CREATE VIEW projection");
                return result.release();
            }
        }
        // A view header controls the lifetime of a TEMP declaration. Star
        // expansion and alias binding affect metadata only, independently
        // of whether the caller supplied a header.
        result->requires_binding = !capture.measures.empty() && !view.aliases.empty();
        bool expanded_dimensions = false;
        if (!capture.measures.empty() && active_bind_context) {
            try {
                auto &select = view.query->node->Cast<SelectNode>();
                expanded_dimensions = ExpandDeclarationDimensions(select);
                // DuckDB deduplicates view output names by position after
                // applying the header. Keep declaration references in their
                // original namespace, but publish those same physical slots.
                vector<Identifier> names;
                for (auto &item : select.select_list) names.push_back(item->GetName());
                if (view.aliases.size() <= names.size()) {
                    auto exposed = BindContext::AliasColumnNames(view.GetViewName(), names, view.aliases);
                    for (idx_t i = 0; i < names.size(); i++) {
                        if (exposed[i] == (i < view.aliases.size() ? view.aliases[i] : names[i])) continue;
                        view.aliases = std::move(exposed);
                        expanded_dimensions = true;
                        break;
                    }
                }
            } catch (const std::exception &error) {
                result->error = duplicate(error.what());
                return result.release();
            }
        }
        bool joined = !capture.measures.empty() && active_bind_context &&
                      view.query->node->Cast<SelectNode>().from_table &&
                      view.query->node->Cast<SelectNode>().from_table->type == TableReferenceType::JOIN;
        if (result->requires_binding || expanded_dimensions || joined) {
            auto &select = view.query->node->Cast<SelectNode>();
            if (view.aliases.size() > select.select_list.size()) {
                result->error = duplicate("More VIEW aliases than columns in query result");
                return result.release();
            }
            auto metadata_statement = view.query->Copy();
            auto &metadata = metadata_statement->Cast<SelectStatement>().node->Cast<SelectNode>();
            for (idx_t i = 0; i < select.select_list.size(); i++) {
                auto &projection = select.select_list[i];
                auto declaration = std::find_if(capture.measures.begin(), capture.measures.end(),
                                                [&](const SyntaxCapture::Measure &measure) {
                    return measure.marker == projection.get();
                });
                if (declaration != capture.measures.end()) {
                    // Metadata binds dimensions alone. A formula can contain
                    // syntax valid only inside its declaration, including
                    // captured sibling calls and lambda-bound decorations.
                    metadata.select_list[i] = ConstantExpression::FromValue(Value());
                    metadata.select_list[i]->SetAlias(projection->GetAlias());
                } else if (joined) {
                    // A query-time decoration on this dimension sees the
                    // same flattened join as a sibling decoration.
                    try {
                        if (BindJoinedDeclarationAggregate(metadata.select_list[i], *select.from_table, false)) {
                            metadata.select_list[i]->SetAlias(projection->GetName());
                        }
                    } catch (const std::exception &error) {
                        result->error = duplicate(error.what());
                        return result.release();
                    }
                }
                // Only metadata receives the new SELECT aliases. Executable SQL
                // keeps the header and original aliases used by GROUP BY/HAVING.
                // A star probe qualifies columns with catalog.schema.table.
                // Recomputed dimensions read the same input under an inner alias.
                if (expanded_dimensions && select.from_table->type == TableReferenceType::BASE_TABLE &&
                    projection->GetExpressionClass() == ExpressionClass::COLUMN_REF &&
                    projection->Cast<ColumnRefExpression>().ColumnNames().size() == 2 &&
                    projection->Cast<ColumnRefExpression>().ColumnNames()[0] ==
                        select.from_table->Cast<BaseTableRef>().Table()) {
                    metadata.select_list[i] =
                        make_uniq<ColumnRefExpression>(projection->Cast<ColumnRefExpression>().GetColumnName());
                    metadata.select_list[i]->SetAlias(projection->GetAlias());
                }
                if (i >= view.aliases.size()) continue;
                auto &alias = view.aliases[i];
                metadata.select_list[i]->SetAlias(alias);
                if (declaration != capture.measures.end()) {
                    declaration->name = alias.GetIdentifierName();
                } else if (!capture.clauses.empty() && projection->GetName() != alias) {
                    capture.dimension_aliases.emplace_back(projection->GetName(), alias);
                }
                for (auto &group : metadata.groups.group_expressions) {
                    auto group_sql = group->ToString();
                    bool matches_alias = projection->HasAlias() &&
                        group->GetExpressionClass() == ExpressionClass::COLUMN_REF &&
                        group->Cast<ColumnRefExpression>().ColumnNames().size() == 1 &&
                        group->Cast<ColumnRefExpression>().ColumnNames()[0] == projection->GetAlias();
                    auto original = projection->Copy();
                    original->ClearAlias();
                    if (matches_alias || group_sql == original->ToString()) {
                        group = make_uniq<ColumnRefExpression>(alias);
                    }
                }
            }
            result->metadata_query_sql = duplicate(metadata_statement->ToString());
        }
        // A stored definition can carry WITH entries of its own in addition
        // to those already visible to an inline SELECT.
        vector<unique_ptr<QueryNode>> local_ctes;
        auto bindings = CurrentNativeYardstickCteBindings();
        if (!view.query->node->cte_map.map.empty()) {
            if (bindings) {
                for (auto &scope : *bindings) local_ctes.push_back(scope->Copy());
            }
            local_ctes.push_back(view.query->node->Copy());
            bindings = &local_ctes;
        }
        NativeYardstickCteBindScope cte_scope(bindings);
        if (active_bind_context && !capture.measures.empty()) {
            auto &select = view.query->node->Cast<SelectNode>();
            capture.projection = &select;
            if (select.from_table) {
                capture.input_table = select.from_table.get();
                capture.input_source = DeclarationMeasureSource(*select.from_table);
            }
        }
        vector<string> formulas;
        auto &projected = capture.input.projected;
        auto expand = [&]() {
            formulas.clear();
            for (idx_t i = 0; i < capture.measures.size(); i++) {
                DeclarationExpansion state;
                bool shifted = false;
                auto formula = ExpandDeclarationReferences(capture, i, state, "", shifted, false);
                if (shifted) formula = ExpandDeclarationReferences(capture, i, state, "", shifted, true);
                formulas.push_back(std::move(formula));
            }
        };
        try {
            expand();
            if (!capture.input_source.empty()) {
                auto &select = view.query->node->Cast<SelectNode>();
                auto rows = InheritedMeasureRows(select, view.aliases, capture.input_source, capture.input);
                if (!rows.empty()) {
                    result->inherited_query_sql = duplicate(rows);
                    if (!capture.input.fact_id.empty()) {
                        result->inherited_fact_id = duplicate(capture.input.fact_id);
                    }
                    auto &renames = capture.input.renames;
                    if (capture.input.local_aggregate || !renames.empty() || !capture.input.fact_present.empty()) {
                        capture.dimension_aliases.insert(capture.dimension_aliases.end(), renames.begin(), renames.end());
                        expand();
                    }
                }
            }
        } catch (const std::exception &error) {
            result->error = duplicate(error.what());
            return result.release();
        }
        result->measure_count = capture.measures.size() + projected.size();
        if (result->measure_count) {
            result->measures = new YardstickMeasureDef[result->measure_count] {};
        }
        // Projected measures have metadata but no AS MEASURE span to replace.
        for (idx_t i = 0; i < projected.size(); i++) {
            auto &measure = result->measures[capture.measures.size() + i];
            measure.column_name = duplicate(projected[i].first);
            measure.expression = duplicate(projected[i].second);
            measure.is_derived = true;
        }
        for (idx_t i = 0; i < capture.measures.size(); i++) {
            auto &source = capture.measures[i];
            auto &measure = result->measures[i];
            measure.column_name = duplicate(source.name);
            measure.alias_sql = duplicate(source.alias);
            measure.expression = duplicate(formulas[i]);
            measure.expr_start = static_cast<uint32_t>(source.start);
            measure.name_end = static_cast<uint32_t>(source.end);
        }
        return result.release();
    } catch (const std::exception &) {
        return nullptr;
    }
}

namespace {
vector<reference<ParseResult>> QuerySyntaxChildren(ParseResult &result) {
    switch (result.type) {
    case ParseResultType::LIST: {
        vector<reference<ParseResult>> children;
        for (auto &child : result.Cast<ListParseResult>().GetChildren()) {
            children.push_back(child);
        }
        return children;
    }
    case ParseResultType::REPEAT: {
        vector<reference<ParseResult>> children;
        for (auto &child : result.Cast<RepeatParseResult>().GetChildren()) {
            children.push_back(child);
        }
        return children;
    }
    case ParseResultType::CHOICE:
        return {result.Cast<ChoiceParseResult>().GetResult()};
    case ParseResultType::OPTIONAL:
        if (result.Cast<OptionalParseResult>().HasResult()) {
            return {result.Cast<OptionalParseResult>().GetResult()};
        }
        return {};
    default:
        return {};
    }
}

// DuckDB turns the last arm of a top-level UNION into the recursive
// term. The seed (including earlier UNION arms) still sees outer names.
ParseResult *RecursiveTerm(ListParseResult &declaration) {
    auto &body = declaration.Child<ChoiceParseResult>(5).GetResult();
    if (body.Name() != "CTESelectBody") return nullptr;
    vector<ParseResult *> pending {&body};
    while (!pending.empty()) {
        auto &node = *pending.back();
        pending.pop_back();
        if (node.type == ParseResultType::LIST && node.Name() == "SelectStatementInternal") {
            auto &chain = node.Cast<ListParseResult>().Child<ListParseResult>(1);
            auto &rest = chain.Child<OptionalParseResult>(1);
            if (rest.HasResult()) {
                auto tails = rest.GetResult().Cast<RepeatParseResult>().GetChildren();
                auto &last = tails[tails.size() - 1].get().Cast<ListParseResult>();
                auto &op = last.Child<ListParseResult>(0);
                if (ModifierKeyword(op.GetChild(0)) == "UNION" && !op.Child<OptionalParseResult>(2).HasResult()) {
                    return &last.GetChild(1);
                }
                return nullptr;
            }
            // Only a parenthesized query can still supply the outer UNION.
            auto &first = chain.Child<ListParseResult>(0);
            if (first.Child<OptionalParseResult>(1).HasResult()) return nullptr;
            auto &atom = first.Child<ChoiceParseResult>(0).GetResult();
            if (atom.Name() != "SelectParens") return nullptr;
            pending.push_back(&atom);
            continue;
        }
        for (auto &child : QuerySyntaxChildren(node)) pending.push_back(&child.get());
    }
    return nullptr;
}

struct NativeQueryScope {
    idx_t start;
    idx_t end;
    vector<string> visible_ctes;
    vector<YardstickCteDefinition> cte_definitions;
    bool relation_input;
};

// QueryNode does not retain a complete source location. The native parse tree
// owns query boundaries, while subsequent AST parsing owns expression semantics.
// Walk the tree without changing core grammar rules or rendering caller SQL.
bool CollectNativeQueryScopes(ParseResult &root, PEGTransformer &transformer,
                              vector<NativeQueryScope> &scopes, bool shorthand) {
    struct Work {
        ParseResult *node;
        vector<string> visible_ctes;
        vector<YardstickCteDefinition> cte_definitions;
        QueryLocation main_query;
        idx_t modifier_end = 0;
        bool relation_input = false;
        bool dml_source = false;
    };
    vector<Work> pending {{&root, {}, {}, {}, 0}};
    std::unordered_map<ParseResult *, pair<string, YardstickCteDefinition>> recursive_terms;
    while (!pending.empty()) {
        auto work = std::move(pending.back());
        pending.pop_back();
        auto &node = *work.node;
        auto term = recursive_terms.find(&node);
        if (term != recursive_terms.end()) {
            work.visible_ctes.push_back(term->second.first);
            work.cte_definitions.push_back(term->second.second);
        }
        // A relation-form summary has an implicit SELECT * with no source
        // span. Report this syntax only to the shorthand normalization pass.
        if (shorthand && node.type == ParseResultType::LIST && node.Name() == "DescribeByName" &&
            node.Cast<ListParseResult>().Child<OptionalParseResult>(1).HasResult()) {
            auto location = node.GetLocation();
            scopes.push_back({location.Start(), location.End(), {}, {}, false});
        }
        if (node.Name() == "UpdateStatement" || node.Name() == "DeleteStatement" || node.Name() == "MergeIntoStatement") {
            work.dml_source = true;
        }
        // A DML source has no enclosing SELECT to evaluate forwarded slots.
        // CTE bodies and nested projections still forward to their consumers.
        if (node.Name() == "TableSubquery") {
            work.relation_input = !work.dml_source;
        } else if (node.Name() == "WithStatement" || node.Name() == "CreateViewStmt") {
            work.relation_input = true;
        }
        // A metadata query consumes its input even inside a derived table.
        if (node.Name() == "DescribeSelect" || node.Name() == "ShowDeprecatedSelect") {
            work.relation_input = false;
        }
        // Ordinary set operands have independent evaluation contexts. A set
        // cannot forward one branch's measure definition for the other rows.
        if (node.type == ParseResultType::LIST &&
            (node.Name() == "SelectSetOpChain" || node.Name() == "IntersectChain") &&
            node.Cast<ListParseResult>().Child<OptionalParseResult>(1).HasResult()) {
            work.relation_input = false;
        }
        if (node.Name() == "YardstickMeasureAlias") continue;
        auto children = QuerySyntaxChildren(node);
        if (node.type == ParseResultType::LIST && (node.Name() == "SimpleSelect" || node.Name() == "TableStatement")) {
            auto location = node.GetLocation();
            if (!location.IsValid() || location.Start() == location.End()) {
                return false;
            }
            idx_t end = location.End();
            if (work.main_query.IsValid() && location.Start() == work.main_query.Start() &&
                end == work.main_query.End()) {
                end = MaxValue(end, work.modifier_end);
            }
            scopes.push_back({location.Start(), end, work.visible_ctes, work.cte_definitions, work.relation_input});
            work.relation_input = false; // Scalar subqueries have their own evaluation context.
            work.dml_source = false;
        }
        // WITH is the first optional child of SELECT/INSERT/UPDATE/DELETE.
        // Bodies see earlier declarations. Only a recursive term sees itself.
        idx_t first_child = 0;
        if (node.type == ParseResultType::LIST && !children.empty() &&
            children[0].get().type == ParseResultType::OPTIONAL) {
            auto &optional_with = children[0].get().Cast<OptionalParseResult>();
            if (optional_with.HasResult() && optional_with.GetResult().Name() == "WithClause") {
                auto &with = optional_with.GetResult().Cast<ListParseResult>();
                bool recursive = with.Child<OptionalParseResult>(1).HasResult();
                vector<ParseResult *> declarations;
                vector<ParseResult *> search {&with.GetChild(2)};
                while (!search.empty()) {
                    auto *candidate = search.back();
                    search.pop_back();
                    if (candidate->type == ParseResultType::LIST && candidate->Name() == "WithStatement") {
                        declarations.push_back(candidate);
                        continue;
                    }
                    auto descendants = QuerySyntaxChildren(*candidate);
                    for (auto child = descendants.rbegin(); child != descendants.rend(); ++child) {
                        search.push_back(&child->get());
                    }
                }
                for (auto *declaration : declarations) {
                    auto &list = declaration->Cast<ListParseResult>();
                    auto name = transformer.Transform<Identifier>(list.GetChild(0)).GetIdentifierName();
                    auto location = declaration->GetLocation();
                    YardstickCteDefinition definition {static_cast<uint32_t>(location.Start()),
                                                      static_cast<uint32_t>(location.End()), recursive};
                    if (recursive) {
                        if (auto *arm = RecursiveTerm(list)) recursive_terms.emplace(arm, make_pair(name, definition));
                    }
                    // Visiting the declaration also finds CTE bodies nested in
                    // DML; it never infers a query from parentheses or text.
                    pending.push_back({declaration, work.visible_ctes, work.cte_definitions, {}, 0});
                    work.visible_ctes.push_back(std::move(name));
                    work.cte_definitions.push_back(definition);
                }
                first_child = 1;
            }
        }
        if (node.type == ParseResultType::LIST && node.Name() == "SelectStatementInternal") {
            work.main_query = node.Cast<ListParseResult>().GetChild(1).GetLocation();
            work.modifier_end = node.GetLocation().End();
        }
        for (idx_t i = first_child; i < children.size(); i++) {
            pending.push_back({&children[i].get(), work.visible_ctes, work.cte_definitions,
                               work.main_query, work.modifier_end, work.relation_input, work.dml_source});
        }
    }
    return true;
}

bool ContainsPivotMeasure(const ParsedExpression &expression) {
    if (expression.GetExpressionClass() == ExpressionClass::SUBQUERY) return false;
    if (expression.GetExpressionClass() == ExpressionClass::FUNCTION) {
        auto &function = expression.Cast<FunctionExpression>();
        if (StringUtil::CIEquals(function.FunctionName().GetIdentifierName(), "aggregate") &&
            function.GetArguments().size() == 1) {
            return true;
        }
    }
    bool found = false;
    ParsedExpressionIterator::EnumerateChildren(expression, [&](const ParsedExpression &child) {
        found |= ContainsPivotMeasure(child);
    });
    return found;
}

// AT's native AST marker intentionally stores only its operand. Restore its
// source suffix while rendering a staged expression, including nested ATs.
string PivotMeasureExpression(const ParsedExpression &expression, const string &sql,
                              const SyntaxCapture &capture, const string &prefix,
                              const std::function<void(FunctionExpression &)> &qualify_measure = {},
                              const string &window_clause = string()) {
    auto copy = expression.Copy();
    copy->ClearAlias();
    vector<pair<string, string>> replacements;
    std::function<void(unique_ptr<ParsedExpression> &)> restore = [&](unique_ptr<ParsedExpression> &node) {
        if (node->GetExpressionClass() == ExpressionClass::SUBQUERY) return;
        if (node->GetExpressionClass() == ExpressionClass::FUNCTION) {
            auto &function = node->Cast<FunctionExpression>();
            if (qualify_measure) qualify_measure(function);
            if (function.FunctionName() == "__yardstick_at" && function.GetArguments().size() == 1) {
                auto location = node->GetQueryLocation();
                auto clause = std::find_if(capture.clauses.begin(), capture.clauses.end(),
                    [&](const NativeAtClause &candidate) {
                        return location.IsValid() && candidate.start == location.Start();
                    });
                if (clause == capture.clauses.end()) {
                    throw ParserException("Unable to retain the AT context of a PIVOT measure");
                }
                auto operand = PivotMeasureExpression(function.GetArguments()[0].GetExpression(), sql,
                                                       capture, prefix + "_", qualify_measure, window_clause);
                auto name = prefix + std::to_string(replacements.size()) + "__end";
                auto reference = make_uniq<ColumnRefExpression>(Identifier(name));
                replacements.emplace_back(reference->ToString(),
                    "(" + operand + " " + sql.substr(clause->start, clause->end - clause->start) + ")");
                node = std::move(reference);
                return;
            }
            if (!window_clause.empty()) {
                bool aggregate = StringUtil::CIEquals(function.FunctionName().GetIdentifierName(), "aggregate") &&
                                 function.GetArguments().size() == 1;
                if (!aggregate) {
                    auto context = CurrentNativeYardstickClientContext();
                    EntryLookupInfo lookup(CatalogType::AGGREGATE_FUNCTION_ENTRY, function.GetQualifiedName());
                    auto entry = Catalog::GetEntry(*context, lookup, OnEntryNotFound::RETURN_NULL);
                    aggregate = entry && entry->type == CatalogType::AGGREGATE_FUNCTION_ENTRY;
                }
                if (aggregate) {
                    auto windows = YardstickParseExpressionList(function.ToString() + window_clause,
                                                               *CurrentNativeYardstickParserOptions());
                    node = std::move(windows[0]);
                    return;
                }
            }
        }
        ParsedExpressionIterator::EnumerateChildren(*node, restore);
    };
    restore(copy);
    auto rendered = copy->ToString();
    for (auto &replacement : replacements) {
        rendered = StringUtil::Replace(rendered, replacement.first, replacement.second);
    }
    return rendered;
}

struct PivotMeasureOrigin {
    Identifier view;
    Identifier column;
    bool inherited = false;
    // A CTE or derived table on the path removed rows before its consumer.
    bool removes_rows = false;
};

bool PivotSourceColumnIsMeasure(const TableRef &source, const Identifier &column,
                                const vector<QueryNode *> &scopes, idx_t scope_limit,
                                PivotMeasureOrigin *origin = nullptr) {
    auto from_projection = [&](QueryNode &query, const vector<Identifier> &column_aliases,
                               idx_t visible_scope_limit) {
        if (query.type != QueryNodeType::SELECT_NODE) return false;
        auto copy = query.Copy();
        auto &select = copy->Cast<SelectNode>();
        if (!select.from_table) return false;
        bool removes_rows = select.where_clause || select.having || select.qualify || select.sample ||
                            !select.groups.group_expressions.empty() || !select.groups.grouping_sets.empty();
        for (auto &modifier : select.modifiers) {
            removes_rows |= modifier->type != ResultModifierType::ORDER_MODIFIER;
        }
        vector<QueryNode *> visible(scopes.begin(), scopes.begin() + visible_scope_limit);
        visible.push_back(&query);
        if (column_aliases.empty() && select.select_list.size() == 1 &&
            select.select_list[0]->GetExpressionClass() == ExpressionClass::STAR) {
            auto &star = select.select_list[0]->Cast<StarExpression>();
            if (!star.IsColumns() && !star.Expression() && star.ExcludeList().empty() &&
                star.ReplaceList().empty() && star.RenameList().empty()) {
                bool found_measure = PivotSourceColumnIsMeasure(*select.from_table, column,
                                                                visible, visible.size(), origin);
                if (found_measure && origin) {
                    origin->inherited = true;
                    origin->removes_rows |= removes_rows;
                }
                return found_measure;
            }
        }
        ExpandNativeMeasureProjectionStars(select, visible);
        for (idx_t i = 0; i < select.select_list.size(); i++) {
            auto &projection = select.select_list[i];
            auto name = i < column_aliases.size() ? column_aliases[i] : projection->GetName();
            if (name != column || projection->GetExpressionClass() != ExpressionClass::COLUMN_REF) continue;
            auto &reference = projection->Cast<ColumnRefExpression>();
            bool found_measure = PivotSourceColumnIsMeasure(*select.from_table, reference.GetColumnName(),
                                                            visible, visible.size(), origin);
            if (found_measure && origin) {
                origin->inherited = true;
                origin->removes_rows |= removes_rows;
            }
            return found_measure;
        }
        return false;
    };
    if (source.type == TableReferenceType::SUBQUERY) {
        return from_projection(*source.Cast<SubqueryRef>().subquery->node, source.column_name_alias, scope_limit);
    }
    if (source.type != TableReferenceType::BASE_TABLE) return false;
    auto &base = source.Cast<BaseTableRef>();
    if (base.GetQualifiedName().Schema().empty()) {
        for (idx_t i = scope_limit; i > 0; i--) {
            auto found = scopes[i - 1]->cte_map.map.find(base.Table());
            if (found == scopes[i - 1]->cte_map.map.end()) continue;
            return from_projection(*found->second->query_node, found->second->aliases, i - 1);
        }
    }
    auto name = YardstickStoredRelationName(base);
    if (name.empty()) name = base.Table().GetIdentifierName();
    auto column_name = column.GetIdentifierName();
    bool found_measure = yardstick_is_measure_column(name.c_str(), column_name.c_str());
    if (found_measure && origin) {
        origin->view = base.Table();
        origin->column = column;
    }
    return found_measure;
}

string StagePivotMeasures(PivotRef &pivot, const string &sql, const SyntaxCapture &capture,
                         const vector<QueryNode *> &scopes,
                         const vector<unique_ptr<CreatePivotEntry>> &generated_pivots) {
    if (!CurrentNativeYardstickClientContext()) {
        throw BinderException("Measure PIVOT requires the originating bind context");
    }
    auto probe = make_uniq<SelectNode>();
    probe->from_table = pivot.source->Copy();
    probe->select_list.push_back(make_uniq<StarExpression>());
    auto bound = BindNativeYardstickProbe(*probe, scopes);
    string prefix = "__yardstick_pivot_";
    while (sql.find(prefix) != string::npos) prefix += "_";
    for (auto &name : bound.names) {
        while (StringUtil::StartsWith(name.GetIdentifierName(), prefix)) prefix += "_";
    }

    std::unordered_set<string> consumed;
    auto consume_columns = [&](const ParsedExpression &expression) {
        ParsedExpressionIterator::VisitExpressionClass(expression, ExpressionClass::COLUMN_REF,
            [&](const ParsedExpression &child) {
                consumed.insert(StringUtil::Lower(child.Cast<ColumnRefExpression>().GetColumnName().GetIdentifierName()));
            });
    };
    for (auto &column : pivot.pivots) {
        for (auto &expression : column.pivot_expressions) consume_columns(*expression);
    }
    for (auto &expression : pivot.aggregates) consume_columns(*expression);

    vector<Identifier> groups = pivot.groups;
    if (groups.empty()) {
        for (auto &name : bound.names) {
            auto column = name.GetIdentifierName();
            if (!consumed.count(StringUtil::Lower(column)) &&
                !PivotSourceColumnIsMeasure(*pivot.source, name, scopes, scopes.size())) {
                groups.push_back(name);
            }
        }
    }

    vector<string> projections;
    vector<string> grouping;
    for (auto &group : groups) {
        auto reference = make_uniq<ColumnRefExpression>(group);
        projections.push_back(reference->ToString());
        grouping.push_back(reference->ToString());
    }
    vector<string> pivot_columns;
    idx_t key_index = 0;
    for (auto &column : pivot.pivots) {
        auto staged_column = column.Copy();
        staged_column.pivot_expressions.clear();
        vector<string> keys;
        for (auto &expression : column.pivot_expressions) {
            auto key = Identifier(prefix + "key_" + std::to_string(key_index++));
            auto key_sql = make_uniq<ColumnRefExpression>(key)->ToString();
            auto original = PivotMeasureExpression(*expression, sql, capture, prefix + "expression_");
            projections.push_back(original + " AS " + key_sql);
            grouping.push_back(original);
            keys.push_back(key_sql);
            staged_column.pivot_expressions.push_back(make_uniq<ColumnRefExpression>(key));
        }
        auto generated = std::find_if(generated_pivots.begin(), generated_pivots.end(),
            [&](const unique_ptr<CreatePivotEntry> &entry) {
                return entry && column.pivot_enum == entry->enum_name;
            });
        if (!column.entries.empty() || (!column.pivot_enum.empty() && generated == generated_pivots.end())) {
            pivot_columns.push_back(staged_column.ToString());
        } else {
            auto key = keys.size() == 1 ? keys[0] : "(" + StringUtil::Join(keys, ", ") + ")";
            if (generated != generated_pivots.end() && (*generated)->subquery) {
                key += " IN (" + (*generated)->subquery->ToString() + ")";
            }
            pivot_columns.push_back(std::move(key));
        }
    }
    vector<string> aggregates;
    auto window_clause = grouping.empty() ? " OVER ()" :
        " OVER (PARTITION BY " + StringUtil::Join(grouping, ", ") + ")";
    auto qualify_inherited_measure = [&](FunctionExpression &function) {
        if (!StringUtil::CIEquals(function.FunctionName().GetIdentifierName(), "aggregate") ||
            function.GetArguments().size() != 1) return;
        auto &argument = function.GetArgumentsMutable()[0].GetExpressionMutable();
        if (argument->GetExpressionClass() != ExpressionClass::COLUMN_REF) return;
        PivotMeasureOrigin origin;
        if (PivotSourceColumnIsMeasure(*pivot.source, argument->Cast<ColumnRefExpression>().GetColumnName(),
                                      scopes, scopes.size(), &origin) && origin.inherited) {
            // This qualifier addresses the registered measure definition;
            // the staged FROM still names the physical CTE and keeps its
            // filtering and the caller's relation namespace intact.
            argument = make_uniq<ColumnRefExpression>(origin.column, origin.view);
        }
    };
    for (idx_t i = 0; i < pivot.aggregates.size(); i++) {
        auto &expression = *pivot.aggregates[i];
        auto value = Identifier(prefix + "value_" + std::to_string(i));
        auto value_sql = make_uniq<ColumnRefExpression>(value)->ToString();
        auto original = PivotMeasureExpression(expression, sql, capture, prefix + "expression_",
                                              qualify_inherited_measure, window_clause);
        projections.push_back("__yardstick_pivot_cell(" + original + ") AS " + value_sql);
        string aggregate = "FIRST(" + value_sql + ")";
        if (expression.HasAlias() || pivot.aggregates.size() > 1) {
            auto alias = expression.HasAlias() ? expression.GetAlias() : Identifier(
                PivotMeasureExpression(expression, sql, capture, prefix + "expression_"));
            aggregate += " AS " + SQLIdentifier(alias);
        }
        aggregates.push_back(std::move(aggregate));
    }
    auto source_location = pivot.source->query_location;
    auto source_sql = pivot.source->type != TableReferenceType::BASE_TABLE &&
                      source_location.IsValid() && source_location.length && source_location.End() <= sql.size()
        ? sql.substr(source_location.Start(), source_location.length) : pivot.source->ToString();
    if (pivot.source->type == TableReferenceType::SUBQUERY) {
        Parser source_parser(*CurrentNativeYardstickParserOptions());
        ParseNativeYardstickQuery("SELECT * FROM " + source_sql, source_parser);
        auto &source = source_parser.statements[0]->Cast<SelectStatement>().node->Cast<SelectNode>().from_table;
        if (source->alias.empty()) {
            auto alias = pivot.source->alias.empty() ? Identifier(prefix + "input") : pivot.source->alias;
            source_sql += " AS " + SQLIdentifier(alias);
        }
        if (source->column_name_alias.empty() && !pivot.source->column_name_alias.empty()) {
            vector<string> aliases;
            for (auto &alias : pivot.source->column_name_alias) aliases.push_back(SQLIdentifier::ToString(alias));
            source_sql += "(" + StringUtil::Join(aliases, ", ") + ")";
        }
    }
    auto stage = "SELECT DISTINCT " + StringUtil::Join(projections, ", ") + " FROM " + source_sql;
    string result = "PIVOT (" + stage + ") ON " + StringUtil::Join(pivot_columns, ", ") +
                    " USING " + StringUtil::Join(aggregates, ", ");
    if (!groups.empty()) {
        vector<string> group_names;
        for (auto &group : groups) group_names.push_back(SQLIdentifier::ToString(group));
        result += " GROUP BY " + StringUtil::Join(group_names, ", ");
    }
    return result;
}

struct PivotSourceReplacement {
    idx_t start;
    idx_t end;
    string sql;
};

void PreparePivotDomains(PivotRef &pivot, PEGTransformer &transformer, ParseResult &syntax,
                        const string &sql, const SyntaxCapture &capture,
                        const vector<QueryNode *> &scopes, NativeMeasurePivotBinding &binding,
                        vector<PivotSourceReplacement> &domains) {
    auto add_ctes = [&](QueryNode &query) {
        auto local_ctes = query.cte_map.Copy();
        query.cte_map = CommonTableExpressionMap();
        auto add_scope = [&](QueryNode &scope) {
            for (auto &entry : scope.cte_map.map) {
                auto found = query.cte_map.map.find(entry.first);
                if (found == query.cte_map.map.end()) {
                    query.cte_map.map.insert(entry.first, entry.second->Copy());
                } else {
                    found->second = entry.second->Copy();
                }
            }
        };
        if (auto inherited = CurrentNativeYardstickCteBindings()) {
            for (auto &scope : *inherited) add_scope(*scope);
        }
        for (auto *scope : scopes) add_scope(*scope);
        // A domain subquery's own WITH declarations shadow enclosing names.
        for (auto &entry : local_ctes.map) {
            auto found = query.cte_map.map.find(entry.first);
            if (found == query.cte_map.map.end()) {
                query.cte_map.map.insert(entry.first, std::move(entry.second));
            } else {
                found->second = std::move(entry.second);
            }
        }
    };
    for (auto &column : pivot.pivots) {
        auto generated = std::find_if(transformer.pivot_entries.begin(), transformer.pivot_entries.end(),
            [&](const unique_ptr<CreatePivotEntry> &entry) {
                return entry && column.pivot_enum == entry->enum_name;
            });
        if (generated == transformer.pivot_entries.end()) continue;
        auto &entry = **generated;
        if (entry.has_parameters) {
            throw ParserException("Dynamic measure PIVOT requires an explicit IN domain when its source has parameters");
        }
        auto location = column.pivot_expressions[0]->GetQueryLocation();
        if (!location.IsValid() || !location.length) {
            throw ParserException("Unable to retain the dynamic domain of a PIVOT measure");
        }
        idx_t domain_end = location.End();
        if (entry.subquery) {
            vector<ParseResult *> pending {&syntax};
            while (!pending.empty()) {
                auto *node = pending.back();
                pending.pop_back();
                if (node->type == ParseResultType::LIST && node->Name() == "PivotColumnSubquery") {
                    auto key = node->Cast<ListParseResult>().GetChild(0).GetLocation();
                    if (key.Start() == location.Start()) {
                        domain_end = node->GetLocation().End();
                        break;
                    }
                }
                for (auto child : QuerySyntaxChildren(*node)) pending.push_back(&child.get());
            }
            if (domain_end == location.End()) {
                throw ParserException("Unable to retain the explicit PIVOT domain subquery");
            }
            add_ctes(*entry.subquery);
        }
        add_ctes(*entry.base);
        domains.push_back({location.End(), domain_end,
                           " IN " + SQLIdentifier(Identifier(entry.enum_name))});
        auto preparation = transformer.GenerateCreateEnumStmt(std::move(*generated));
        string prefix = "__yardstick_pivot_domain_expression_";
        while (sql.find(prefix) != string::npos) prefix += "_";
        vector<pair<string, string>> source_expressions;
        std::function<void(QueryNode &)> restore_query;
        std::function<void(unique_ptr<ParsedExpression> &)> restore_expression;
        restore_expression = [&](unique_ptr<ParsedExpression> &expression) {
            if (expression->GetExpressionClass() == ExpressionClass::FUNCTION &&
                expression->Cast<FunctionExpression>().FunctionName() == "__yardstick_at") {
                auto original = PivotMeasureExpression(*expression, sql, capture, prefix + "at_");
                auto name = Identifier(prefix + std::to_string(source_expressions.size()) + "__end");
                auto reference = make_uniq<ColumnRefExpression>(name);
                source_expressions.emplace_back(reference->ToString(), std::move(original));
                reference->SetAlias(expression->GetAlias());
                expression = std::move(reference);
                return;
            }
            if (expression->GetExpressionClass() == ExpressionClass::SUBQUERY) {
                restore_query(*expression->Cast<SubqueryExpression>().SubqueryMutable()->node);
            }
            ParsedExpressionIterator::EnumerateChildren(*expression, restore_expression);
        };
        restore_query = [&](QueryNode &query) {
            for (auto &cte : query.cte_map.map) restore_query(*cte.second->query_node);
            ParsedExpressionIterator::EnumerateQueryNodeChildren(query, restore_expression);
            ParsedExpressionIterator::EnumerateQueryNodeModifiers(query, restore_expression);
        };
        auto &type_info = preparation->Cast<CreateStatement>().info->Cast<CreateTypeInfo>();
        restore_query(*type_info.query->Cast<SelectStatement>().node);
        auto rendered = preparation->ToString();
        for (auto &expression : source_expressions) {
            rendered = StringUtil::Replace(rendered, expression.first, expression.second);
        }
        preparation->query = std::move(rendered);
        binding.preparations.push_back(std::move(preparation));
    }
}

vector<PivotSourceReplacement> NativeMeasurePivotReplacements(
    const string &sql, bool stage, NativeMeasurePivotBinding *binding = nullptr,
    vector<PivotSourceReplacement> *domains = nullptr) {
    vector<PivotSourceReplacement> replacements;
    if (!StringUtil::Contains(StringUtil::Upper(sql), "PIVOT")) return replacements;
    auto *options = CurrentNativeYardstickParserOptions();
    if (!options || !options->compiled_grammar) return replacements;
    auto parser_options = *options;
    auto &grammar = *options->compiled_grammar;
    auto tokens = TokenizeNativeSql(grammar, sql);
    TokenIterator iterator(tokens);
    while (iterator.HasMoreStatements()) {
        vector<MatcherSuggestion> suggestions;
        ParseResultAllocator results;
        idx_t max_token = iterator.Position();
        ArenaAllocator process_allocator(Allocator::DefaultAllocator());
        ArenaAllocator packrat_allocator(Allocator::DefaultAllocator());
        ParserPackratCache packrat(packrat_allocator);
        MatchContext context(suggestions, results, process_allocator, max_token, MatchMode::BUILD_PARSE_RESULT,
                             options->identifier_case_mode, &packrat);
        MatchState state(iterator, context);
        auto match = grammar.TopLevelStatementMatcher().MatchParseResult(state);
        if (!match.IsSuccess() || !match.HasParseResult() || state.token_iterator.Position() <= iterator.Position()) {
            return {};
        }
        iterator.SetPosition(state.token_iterator);
        ArenaAllocator transform_allocator(Allocator::DefaultAllocator());
        PEGTransformer transformer(transform_allocator, iterator, parser_options, grammar);
        struct Work {
            ParseResult *node;
            vector<QueryNode *> scopes;
        };
        vector<unique_ptr<SelectNode>> cte_scopes;
        vector<Work> pending {{match.GetParseResult().get(), {}}};
        while (!pending.empty()) {
            auto work = std::move(pending.back());
            pending.pop_back();
            auto *node = work.node;
            bool rewritten = false;
            if (node->type == ParseResultType::LIST && node->Name() == "PivotStatement") {
                if (!node->GetRule()) node->SetRule(transformer.GetRule("PivotStatement"));
                SyntaxCapture capture;
                capture.source = &sql;
                CaptureScope capture_scope(capture);
                auto statement = transformer.Transform<unique_ptr<SelectStatement>>(*node);
                auto &select = statement->node->Cast<SelectNode>();
                if (select.from_table && select.from_table->type == TableReferenceType::PIVOT) {
                    auto &pivot = select.from_table->Cast<PivotRef>();
                    bool has_measure = false;
                    for (auto &expression : pivot.aggregates) has_measure |= ContainsPivotMeasure(*expression);
                    if (binding) PreparePivotDomains(pivot, transformer, *node, sql, capture, work.scopes,
                                                     *binding, *domains);
                    if (has_measure) {
                        auto location = node->GetLocation();
                        replacements.push_back({location.Start(), location.End(),
                            stage ? StagePivotMeasures(pivot, sql, capture, work.scopes, transformer.pivot_entries)
                                  : string()});
                        rewritten = true;
                    }
                }
            }
            if (node->type == ParseResultType::LIST && node->Name() == "TableRef") {
                if (!node->GetRule()) node->SetRule(transformer.GetRule("TableRef"));
                SyntaxCapture capture;
                capture.source = &sql;
                CaptureScope capture_scope(capture);
                auto table = transformer.Transform<unique_ptr<TableRef>>(*node);
                if (table->type == TableReferenceType::PIVOT) {
                    auto &pivot = table->Cast<PivotRef>();
                    bool has_measure = false;
                    for (auto &expression : pivot.aggregates) has_measure |= ContainsPivotMeasure(*expression);
                    if (binding) PreparePivotDomains(pivot, transformer, *node, sql, capture, work.scopes,
                                                     *binding, *domains);
                    if (has_measure) {
                        auto location = node->GetLocation();
                        string replacement;
                        if (stage) {
                            replacement = "(" + StagePivotMeasures(pivot, sql, capture, work.scopes,
                                                                    transformer.pivot_entries) + ")";
                            if (!pivot.alias.empty()) replacement += " AS " + SQLIdentifier(pivot.alias);
                            if (!pivot.column_name_alias.empty()) {
                                vector<string> names;
                                for (auto &name : pivot.column_name_alias) names.push_back(SQLIdentifier::ToString(name));
                                replacement += "(" + StringUtil::Join(names, ", ") + ")";
                            }
                        }
                        replacements.push_back({location.Start(), location.End(), std::move(replacement)});
                        rewritten = true;
                    }
                }
            }
            if (!rewritten) {
                auto children = QuerySyntaxChildren(*node);
                idx_t first_child = 0;
                if (node->type == ParseResultType::LIST && !children.empty() &&
                    children[0].get().type == ParseResultType::OPTIONAL) {
                    auto &optional_with = children[0].get().Cast<OptionalParseResult>();
                    if (optional_with.HasResult() && optional_with.GetResult().Name() == "WithClause") {
                        auto &with = optional_with.GetResult().Cast<ListParseResult>();
                        bool recursive = with.Child<OptionalParseResult>(1).HasResult();
                        vector<ParseResult *> declarations;
                        vector<ParseResult *> search {&with.GetChild(2)};
                        while (!search.empty()) {
                            auto *candidate = search.back();
                            search.pop_back();
                            if (candidate->type == ParseResultType::LIST && candidate->Name() == "WithStatement") {
                                declarations.push_back(candidate);
                                continue;
                            }
                            auto descendants = QuerySyntaxChildren(*candidate);
                            for (auto child = descendants.rbegin(); child != descendants.rend(); ++child) {
                                search.push_back(&child->get());
                            }
                        }
                        for (auto *declaration : declarations) {
                            if (!declaration->GetRule()) declaration->SetRule(transformer.GetRule("WithStatement"));
                            SyntaxCapture capture;
                            capture.source = &sql;
                            CaptureScope capture_scope(capture);
                            auto entry = transformer.Transform<pair<Identifier, unique_ptr<CommonTableExpressionInfo>>>(
                                *declaration);
                            auto scope = make_uniq<SelectNode>();
                            scope->cte_map.map.insert(entry.first, std::move(entry.second));
                            auto *binding_scope = scope.get();
                            cte_scopes.push_back(std::move(scope));
                            auto visible = work.scopes;
                            if (recursive) visible.push_back(binding_scope);
                            pending.push_back({declaration, std::move(visible)});
                            work.scopes.push_back(binding_scope);
                        }
                        first_child = 1;
                    }
                }
                for (idx_t i = first_child; i < children.size(); i++) {
                    pending.push_back({&children[i].get(), work.scopes});
                }
            }
        }
    }
    return replacements;
}
} // namespace

bool RequiresNativeMeasurePivotBinding(const string &sql) {
    return !NativeMeasurePivotReplacements(sql, false).empty();
}

string RewriteNativeMeasurePivots(const string &sql) {
    auto replacements = NativeMeasurePivotReplacements(sql, true);
    std::sort(replacements.begin(), replacements.end(), [](const PivotSourceReplacement &left,
                                                          const PivotSourceReplacement &right) {
        return left.start > right.start;
    });
    string rewritten = sql;
    for (auto &replacement : replacements) {
        rewritten.replace(replacement.start, replacement.end - replacement.start, replacement.sql);
    }
    return rewritten;
}

NativeMeasurePivotBinding PrepareNativeMeasurePivotBinding(const string &sql) {
    NativeMeasurePivotBinding binding;
    binding.sql = sql;
    vector<PivotSourceReplacement> domains;
    NativeMeasurePivotReplacements(sql, false, &binding, &domains);
    std::sort(domains.begin(), domains.end(), [](const PivotSourceReplacement &left,
                                               const PivotSourceReplacement &right) {
        return left.start > right.start;
    });
    for (auto &domain : domains) {
        binding.sql.replace(domain.start, domain.end - domain.start, domain.sql);
    }
    return binding;
}

extern "C" char *yardstick_resolve_measure_reference(const char *relation, const char *column,
    const char *const *binding_ctes, size_t binding_cte_count, char **error) {
    if (error) *error = nullptr;
    auto *options = CurrentNativeYardstickParserOptions();
    if (!options || !relation || !column) return nullptr;
    try {
        vector<string> declarations;
        for (size_t i = 0; i < binding_cte_count; i++) declarations.emplace_back(binding_ctes[i]);
        NativeYardstickCteBindScope binding_scope(declarations, *options);
        vector<QueryNode *> scopes;
        if (auto bindings = CurrentNativeYardstickCteBindings()) {
            for (auto &scope : *bindings) scopes.push_back(scope.get());
        }
        auto source = make_uniq<BaseTableRef>();
        source->SetTable(Identifier(relation));
        PivotMeasureOrigin origin;
        if (!PivotSourceColumnIsMeasure(*source, Identifier(column), scopes, scopes.size(), &origin)) {
            for (auto *scope : scopes) {
                if (scope->cte_map.map.find(Identifier(relation)) != scope->cte_map.map.end()) {
                    throw BinderException("Measure %s is not exposed by CTE %s", column, relation);
                }
            }
            return nullptr;
        }
        auto reference = make_uniq<ColumnRefExpression>(origin.column, origin.view)->ToString();
        if (origin.removes_rows && error) {
            // Returned together with the origin: window and PIVOT lowering carry
            // row lineage and honor the removal, while grouped lowering
            // recomputes from the defining view and must refuse instead.
            *error = strdup(StringUtil::Format(
                "Measure %s is read through %s, which filters, groups, or limits its rows. "
                "Apply that filter in the querying SELECT's WHERE instead", column, relation).c_str());
        }
        return strdup(reference.c_str());
    } catch (const std::exception &exception) {
        if (error) *error = strdup(exception.what());
        return nullptr;
    }
}

YardstickQueryScopeList *FindNativeYardstickQueryScopes(const char *sql_p, bool shorthand) {
    if (!sql_p || !active_parse_scope || !active_parse_scope->available) {
        return nullptr;
    }
    try {
        string sql(sql_p);
        if (sql.size() > std::numeric_limits<uint32_t>::max() || Parser::NormalizeSQLString(sql) != sql) {
            return nullptr;
        }
        auto options = active_parse_scope->ParserConfig();
        auto &grammar = *options.compiled_grammar;
        auto tokens = TokenizeNativeSql(grammar, sql);
        TokenIterator iterator(tokens);
        vector<NativeQueryScope> scopes;
        while (iterator.HasMoreStatements()) {
            vector<MatcherSuggestion> suggestions;
            ParseResultAllocator results;
            idx_t max_token = iterator.Position();
            ArenaAllocator process_allocator(Allocator::DefaultAllocator());
            // Match processes rewind their arena. Cached parse results must
            // outlive those frames, as in DuckDB's own top-level matcher.
            ArenaAllocator packrat_allocator(Allocator::DefaultAllocator());
            ParserPackratCache packrat(packrat_allocator);
            MatchContext context(suggestions, results, process_allocator, max_token, MatchMode::BUILD_PARSE_RESULT,
                                 options.identifier_case_mode, &packrat);
            MatchState state(iterator, context);
            auto match = grammar.TopLevelStatementMatcher().MatchParseResult(state);
            if (!match.IsSuccess() || !match.HasParseResult() || state.token_iterator.Position() <= iterator.Position()) {
                return nullptr;
            }
            iterator.SetPosition(state.token_iterator);
            ArenaAllocator transform_allocator(Allocator::DefaultAllocator());
            PEGTransformer transformer(transform_allocator, iterator, options, grammar);
            if (!CollectNativeQueryScopes(*match.GetParseResult(), transformer, scopes, shorthand)) {
                return nullptr;
            }
        }
        std::sort(scopes.begin(), scopes.end(), [](const NativeQueryScope &left, const NativeQueryScope &right) {
            return left.start != right.start ? left.start < right.start : left.end > right.end;
        });
        scopes.erase(std::unique(scopes.begin(), scopes.end(), [](const NativeQueryScope &left,
                                                                const NativeQueryScope &right) {
            return left.start == right.start && left.end == right.end;
        }), scopes.end());
        std::unique_ptr<YardstickQueryScopeList, decltype(&yardstick_free_query_scopes)> output(
            new YardstickQueryScopeList {}, yardstick_free_query_scopes);
        if (!scopes.empty()) {
            output->scopes = new YardstickQueryScope[scopes.size()] {};
            output->count = scopes.size();
        }
        for (idx_t i = 0; i < scopes.size(); i++) {
            auto &source = scopes[i];
            auto &scope = output->scopes[i];
            // An empty optional clause can end at the following token.
            // Keep the separator before RETURNING or ON CONFLICT outside
            // the replacement even when the lowered SELECT is trimmed.
            if (source.end > sql.size()) return nullptr;
            while (source.end > source.start && StringUtil::CharacterIsSpace(sql[source.end - 1])) {
                source.end--;
            }
            scope.start_pos = static_cast<uint32_t>(source.start);
            scope.end_pos = static_cast<uint32_t>(source.end);
            scope.relation_input = source.relation_input;
            if (!source.visible_ctes.empty()) {
                scope.visible_ctes = new const char *[source.visible_ctes.size()] {};
                scope.cte_definitions = new YardstickCteDefinition[source.cte_definitions.size()] {};
                scope.visible_cte_count = source.visible_ctes.size();
                for (idx_t j = 0; j < source.visible_ctes.size(); j++) {
                    scope.visible_ctes[j] = strdup(source.visible_ctes[j].c_str());
                    scope.cte_definitions[j] = source.cte_definitions[j];
                    if (!scope.visible_ctes[j]) {
                        throw std::bad_alloc();
                    }
                }
            }
        }
        return output.release();
    } catch (const std::exception &) {
        return nullptr;
    }
}

// Use DuckDB's canonical expression rendering, including the separate parsed
// modifier values omitted by AT markers. Compare identifiers case-insensitively
// while preserving literal spelling, token boundaries and clause order.
static vector<string> UnionFormulaKey(const SyntaxCapture &capture, const SyntaxCapture::Measure &measure,
                                      const ParsedExpression &expression) {
    auto &grammar = *CurrentNativeYardstickParserOptions()->compiled_grammar;
    vector<string> key {StringUtil::Lower(measure.name)};
    auto append = [&](const string &sql) {
        for (auto &token : TokenizeNativeSql(grammar, sql)) {
            if (token.type == TokenType::COMMENT) continue;
            if (token.type == TokenType::IDENTIFIER || token.type == TokenType::KEYWORD) {
                key.push_back(StringUtil::Lower(token.text));
            } else {
                key.push_back(std::move(token.text));
            }
        }
        key.emplace_back(); // No SQL token has an empty spelling.
    };
    append(expression.ToString());
    for (auto &clause : capture.clauses) {
        if (clause.start < measure.start || clause.end > measure.end) continue;
        key.emplace_back();
        for (auto &modifier : clause.modifiers) {
            key.push_back(std::to_string(modifier.type));
            append(modifier.dimension);
            append(modifier.value);
        }
    }
    return key;
}

// Project formula inputs separately from the visible columns. A star can put
// x in a different ordinal on each arm, but SUM(t.x) still needs each arm's
// local x. Leave sibling references and AT dimensions in the outer namespace.
static string UnionMeasureExpression(const SyntaxCapture &capture, const SyntaxCapture::Measure &measure,
                                     const SelectNode &branch, const string &source,
                                     SelectNode &aggregates, vector<unique_ptr<ParsedExpression>> &inputs,
                                     const string &prefix, vector<string> &key) {
    auto expression = measure.marker->Cast<FunctionExpression>().GetArguments()[0].GetExpression().Copy();
    auto validate = [&](const ParsedExpression &input) {
        auto probe = input.Copy();
        BindLocalDeclarationAggregate(probe, branch, source, "");
    };
    enum class Scope { FORMULA, INPUT, DECORATION };
    std::unordered_set<string> lambda_parameters;
    std::function<void(unique_ptr<ParsedExpression> &, Scope)> visit;
    visit = [&](unique_ptr<ParsedExpression> &node, Scope scope) {
        if (scope == Scope::DECORATION) {
            auto column = DeclarationField(*node, *branch.from_table);
            if (column && !lambda_parameters.count(StringUtil::Lower(
                    column->ColumnNames().front().GetIdentifierName()))) node = std::move(column);
        }
        if (node->GetExpressionClass() == ExpressionClass::SUBQUERY ||
            node->GetExpressionClass() == ExpressionClass::WINDOW) {
            throw BinderException("Measure UNION formulas cannot contain subqueries or windows");
        }
        if (node->GetExpressionClass() == ExpressionClass::LAMBDA) {
            auto &lambda = node->Cast<LambdaExpression>();
            auto outer = lambda_parameters;
            if (AddYardstickLambdaBindings(lambda, lambda_parameters)) {
                visit(lambda.RightMutable(), scope);
                lambda_parameters = std::move(outer);
                return;
            }
        }
        if (scope == Scope::FORMULA && node->GetExpressionClass() == ExpressionClass::FUNCTION) {
            auto &function = node->Cast<FunctionExpression>();
            if (StringUtil::CIEquals(function.FunctionName().GetIdentifierName(), "aggregate") &&
                function.GetArguments().size() == 1) {
                auto &operand = function.GetArguments()[0].GetExpression();
                ParsedExpressionIterator::EnumerateChildren(*node, [&](unique_ptr<ParsedExpression> &child) {
                    if (child.get() == &operand) {
                        visit(child, Scope::FORMULA);
                    } else {
                        ExpandDeclarationInput(child, *branch.from_table);
                        visit(child, Scope::DECORATION);
                    }
                });
                return;
            }
            if (IsYardstickAggregate(function)) {
                ExpandDeclarationInput(node, *branch.from_table);
                validate(*node);
                aggregates.select_list.push_back(node->Copy());
                scope = Scope::INPUT;
            }
        }
        if (node->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
            auto &column = node->Cast<ColumnRefExpression>();
            if (lambda_parameters.count(StringUtil::Lower(column.ColumnNames().front().GetIdentifierName()))) return;
            if (scope == Scope::FORMULA) {
                for (auto &sibling : capture.measures) {
                    if (column.ColumnNames().size() == 1 && column.GetColumnName() == Identifier(sibling.name)) return;
                }
                throw BinderException("Measure UNION formula references undeclared measure %s", column.ToString());
            }
            if (scope == Scope::DECORATION) {
                // Read the projected value once. Each arm may compute that
                // value differently while exposing the same dimension slot.
                idx_t ordinal = 0;
                for (auto &item : branch.select_list) {
                    if (item->GetExpressionClass() == ExpressionClass::FUNCTION &&
                        item->Cast<FunctionExpression>().FunctionName() == "__yardstick_measure") continue;
                    if (!column.IsQualified() && column.GetColumnName() == item->GetName()) {
                        validate(*item);
                        node = make_uniq<ColumnRefExpression>(Identifier(prefix + "dim_" + std::to_string(ordinal)));
                        return;
                    }
                    ordinal++;
                }
                validate(column);
            }
            auto name = prefix + std::to_string(inputs.size()) + "_" + column.GetColumnName().GetIdentifierName();
            inputs.push_back(std::move(node));
            inputs.back()->SetAlias(Identifier(name));
            node = make_uniq<ColumnRefExpression>(Identifier(name));
            return;
        }
        ParsedExpressionIterator::EnumerateChildren(*node, [&](unique_ptr<ParsedExpression> &child) {
            visit(child, scope);
        });
    };
    visit(expression, Scope::FORMULA);
    // AT syntax is retained outside the expression tree. Carry its hidden
    // row columns by name so the restored suffix can bind after the UNION.
    for (auto &value : capture.modifier_expressions) {
        auto copy = value->Copy();
        VisitDeclarationCaptures(copy, branch.from_table.get(), [&](ParsedExpression &ref) {
            auto loc = ref.GetQueryLocation();
            if (!loc.IsValid() || loc.Start() < measure.start || loc.End() > measure.end) return;
            auto &column = ref.Cast<ColumnRefExpression>();
            if (column.IsQualified()) throw BinderException("Use unqualified dimensions in measure UNION modifiers");
            auto name = column.GetColumnName();
            for (auto &item : branch.select_list) if (item->GetName() == name) return;
            for (auto &item : inputs) if (item->GetAlias() == name) return;
            validate(column);
            auto input = column.Copy();
            input->SetAlias(name);
            inputs.push_back(std::move(input));
        }, false);
    }
    key = UnionFormulaKey(capture, measure, *expression);
    return PivotMeasureExpression(*expression, *capture.source, capture, prefix + "at_") +
           " AS MEASURE " + measure.alias;
}

// Register an inline SELECT in the statement's private measure namespace.
// The wrapper marks the exact relation that owns the declarations. A consumer
// may alias it, shadow a catalog view, or read it via a CTE without creating
// any DuckDB catalog object.
string LowerInlineMeasureDeclarations(const string &sql) {
    auto cache = NativeMeasureProjections();
    if (!cache || !active_parse_scope || !active_parse_scope->available ||
        !StringUtil::Contains(StringUtil::Lower(sql), "measure")) return sql;
    SyntaxCapture capture;
    capture.capture_dimensions = true;
    capture.source = &sql;
    CaptureScope capture_scope(capture);
    Parser parser(*CurrentNativeYardstickParserOptions());
    parser.ParseQuery(sql);
    if (capture.measures.empty() || parser.statements.size() != 1) return sql;
    auto &statement = *parser.statements[0];
    SelectNode *root = nullptr;
    SetOperationNode *set = nullptr;
    if (statement.type == StatementType::CREATE_STATEMENT) {
        auto &info = statement.Cast<CreateStatement>().info;
        if (info->type == CatalogType::VIEW_ENTRY) {
            auto &view = info->Cast<CreateViewInfo>();
            if (view.query->node->type == QueryNodeType::SELECT_NODE) root = &view.query->node->Cast<SelectNode>();
            if (view.query->node->type == QueryNodeType::SET_OPERATION_NODE) {
                set = &view.query->node->Cast<SetOperationNode>();
            }
        }
    }
    std::unique_ptr<YardstickQueryScopeList, decltype(&yardstick_free_query_scopes)> scopes(
        FindNativeYardstickQueryScopes(sql.c_str()), yardstick_free_query_scopes);
    if (!scopes) return sql;
    if (set) {
        // A UNION view defines a single formula over the combined inputs.
        // Deduplicate the exposed rows only for UNION DISTINCT. DISTINCT on
        // the hidden arguments would silently discard contributing facts.
        if (set->setop_type != SetOperationType::UNION || !set->modifiers.empty() ||
            set->children.size() != scopes->count || !set->cte_map.map.empty()) {
            throw BinderException("Measure set operations require simple UNION or UNION ALL branches");
        }
        string prefix = "__yardstick_union_";
        while (StringUtil::Contains(StringUtil::Lower(sql), prefix)) prefix += "_";
        vector<string> fields, inputs, aliases;
        vector<vector<string>> formulas;
        for (auto &child : set->children) {
            if (child->type != QueryNodeType::SELECT_NODE) throw BinderException("Expected a SELECT in measure UNION");
            auto &branch = child->Cast<SelectNode>();
            if (!branch.from_table || branch.having || branch.qualify || !branch.modifiers.empty() ||
                !branch.groups.grouping_sets.empty() || !branch.groups.group_expressions.empty() ||
                branch.aggregate_handling == AggregateHandling::FORCE_AGGREGATES ||
                branch.sample || !branch.cte_map.map.empty()) {
                throw BinderException("Measure UNION branches must be projections with optional WHERE filters");
            }
            ExpandDeclarationDimensions(branch);
            auto source = DeclarationMeasureSource(*branch.from_table);
            SelectNode aggregates;
            aggregates.from_table = branch.from_table->Copy();
            // Keep the marker objects in the parsed tree until all arms have
            // been matched by identity, even as later stars are expanded.
            SelectNode rows;
            rows.where_clause = std::move(branch.where_clause);
            // UNION payloads carry raw inputs, not inherited fact identities.
            // Never turn a projected measure or a predicate on it into NULL.
            auto validate_row = [&](const ParsedExpression &expression) {
                auto probe = expression.Copy();
                BindLocalDeclarationAggregate(probe, branch, source, "", true);
            };
            if (rows.where_clause) validate_row(*rows.where_clause);
            rows.aggregate_handling = AggregateHandling::NO_AGGREGATES_ALLOWED;
            vector<unique_ptr<ParsedExpression>> payload;
            vector<string> columns;
            vector<vector<string>> keys;
            for (auto &item : branch.select_list) {
                keys.emplace_back();
                auto declaration = std::find_if(capture.measures.begin(), capture.measures.end(),
                    [&](const SyntaxCapture::Measure &measure) { return measure.marker == item.get(); });
                if (declaration != capture.measures.end()) {
                    columns.push_back(UnionMeasureExpression(capture, *declaration, branch, source,
                                                             aggregates, payload, prefix,
                                                             keys.back()));
                } else {
                    columns.emplace_back();
                    validate_row(*item);
                    rows.select_list.push_back(item->Copy());
                }
            }
            rows.from_table = std::move(branch.from_table);
            // Validate the actual aggregate calls before UNION can coerce
            // their argument types or resolve a name against a SELECT alias.
            if (!aggregates.select_list.empty()) BindNativeYardstickProbe(aggregates);
            for (auto &input : payload) rows.select_list.push_back(std::move(input));
            // A measure-only COUNT(*) still needs one input row per fact.
            if (rows.select_list.empty()) rows.select_list.push_back(ConstantExpression::FromValue(Value(1)));
            inputs.push_back(rows.ToString());
            auto bound = BindNativeYardstickProbe(rows);
            if (!fields.empty() && formulas != keys) {
                throw BinderException("Measure UNION branches must declare identical dimensions and formulas");
            }
            if (fields.empty()) {
                formulas = std::move(keys);
                idx_t ordinal = 0;
                for (auto &column : columns) {
                    if (column.empty()) {
                        auto name = prefix + "dim_" + std::to_string(ordinal);
                        aliases.push_back(name);
                        fields.push_back(name + " AS " + SQLIdentifier(bound.names[ordinal]));
                        ordinal++;
                    } else {
                        fields.push_back(column);
                    }
                }
                for (idx_t i = ordinal; i < bound.names.size(); i++) {
                    aliases.push_back(SQLIdentifier::ToString(bound.names[i]));
                }
            }
        }
        // A parenthesized arm's opening parenthesis precedes its SELECT.
        // Keep only the view header when replacing the whole set operation.
        auto &grammar = *CurrentNativeYardstickParserOptions()->compiled_grammar;
        for (auto &token : TokenizeNativeSql(grammar, sql)) {
            if (token.offset >= scopes->scopes[0].start_pos) break;
            if (!StringUtil::CIEquals(token.text, "AS")) continue;
            return sql.substr(0, token.offset + token.length) + (set->setop_all ? " SELECT " : " SELECT DISTINCT ") +
                   StringUtil::Join(fields, ", ") + " FROM (" + StringUtil::Join(inputs, " UNION ALL ") +
                   ") AS " + prefix + "rows(" + StringUtil::Join(aliases, ", ") + ")";
        }
        throw BinderException("Unable to locate the measure UNION view header");
    }
    std::set<idx_t> owners;
    idx_t view_owner = scopes->count;
    for (auto &measure : capture.measures) {
        bool view_measure = root && std::any_of(root->select_list.begin(), root->select_list.end(),
            [&](const unique_ptr<ParsedExpression> &item) { return item.get() == measure.marker; });
        if (view_measure && root->cte_map.map.empty()) continue;
        for (idx_t i = scopes->count; i > 0; i--) {
            auto &scope = scopes->scopes[i - 1];
            if (scope.start_pos <= measure.start && measure.end <= scope.end_pos) {
                if (view_measure) view_owner = i - 1;
                owners.insert(i - 1);
                break;
            }
        }
    }
    // Complete nested definitions before their parents and earlier CTEs
    // before later consumers. PEG offsets always address the original SQL.
    vector<idx_t> order(owners.begin(), owners.end());
    std::sort(order.begin(), order.end(), [&](idx_t a, idx_t b) {
        return scopes->scopes[a].end_pos < scopes->scopes[b].end_pos;
    });
    string result = sql;
    vector<pair<idx_t, int64_t>> edits;
    auto offset = [&](idx_t position) {
        int64_t adjusted = position;
        for (auto &edit : edits) {
            if (edit.first <= position) adjusted += edit.second;
        }
        return idx_t(adjusted);
    };
    for (auto i : order) {
        auto &scope = scopes->scopes[i];
        auto start = offset(scope.start_pos), end = offset(scope.end_pos);
        vector<string> bindings;
        for (idx_t j = 0; j < scope.visible_cte_count; j++) {
            auto &cte = scope.cte_definitions[j];
            if (cte.end_pos > scope.start_pos) continue;
            auto begin = offset(cte.start_pos);
            // Bind siblings together, so GROUP BY can lower forwarded
            // measures before a later declaration probes its input schema.
            // Separate lexical WITH clauses may shadow an earlier name.
            auto finish = offset(cte.end_pos);
            while (j + 1 < scope.visible_cte_count) {
                auto &next = scope.cte_definitions[j + 1];
                if (next.end_pos > scope.start_pos || offset(next.start_pos) < finish) break;
                auto gap = result.substr(finish, offset(next.start_pos) - finish);
                bool sibling = false;
                for (auto &token : TokenizeNativeSql(*active_parse_scope->ParserConfig().compiled_grammar, gap)) {
                    if (token.type == TokenType::COMMENT || token.type == TokenType::END_OF_INPUT) continue;
                    sibling = token.text == ",";
                    break;
                }
                if (!sibling) break;
                finish = offset(next.end_pos);
                j++;
            }
            const string prefix = cte.recursive ? "WITH RECURSIVE " : "WITH ";
            const string suffix = " SELECT 1";
            auto query = prefix + result.substr(begin, finish - begin) + suffix;
            if (StringUtil::Contains(StringUtil::Lower(query), "group")) {
                auto expanded = yardstick_expand_aggregate(query.c_str());
                string error = expanded.error ? expanded.error : "";
                if (expanded.expanded_sql) query = expanded.expanded_sql;
                yardstick_free_aggregate_result(expanded);
                if (!error.empty()) throw BinderException(error);
                if (i == view_owner) {
                    auto body = query.substr(prefix.size(), query.size() - prefix.size() - suffix.size());
                    result.replace(begin, finish - begin, body);
                }
            }
            bindings.push_back(std::move(query));
        }
        if (i == view_owner) continue;
        NativeYardstickCteBindScope ctes(bindings, *CurrentNativeYardstickParserOptions());
        // Nested view rebinding shares this statement's projection cache.
        // The local scope ordinal starts over in every view, so use a fresh
        // identity even if two lowered bodies have identical placeholders.
        auto marker = "__yardstick_inline_" + std::to_string(cache->size());
        while (cache->count("inline:" + marker) || StringUtil::Contains(StringUtil::Lower(sql), marker)) marker += "_";
        (*cache)["inline:" + marker] = marker;
        auto prefix = "CREATE VIEW " + marker + " AS ";
        auto declaration = prefix + result.substr(start, end - start);
        auto lowered = yardstick_process_create_view(declaration.c_str());
        string error = lowered.error ? lowered.error : "";
        string clean = lowered.clean_sql ? lowered.clean_sql : "";
        yardstick_free_create_view_result(lowered);
        if (!error.empty()) throw BinderException(error);
        if (!StringUtil::StartsWith(clean, prefix)) throw BinderException("Invalid inline measure declaration");
        auto source = " FROM (" + clean.substr(prefix.size()) + ") AS " + marker;
        auto replacement = "SELECT *" + source;
        if (!scope.relation_input && !statement.named_param_map.empty()) {
            // Resolve the terminal layout outside the best-effort star parser.
            // A type that needs EXECUTE must defer PREPARE through DuckDB's
            // binder instead of accepting the unevaluated NULL projection.
            Parser layout(*CurrentNativeYardstickParserOptions());
            layout.ParseQuery(replacement);
            auto bound = BindNativeYardstickProbe(*layout.statements[0]->Cast<SelectStatement>().node);
            vector<string> columns;
            for (auto &name : bound.names) columns.push_back(marker + "." + SQLIdentifier::ToString(name));
            replacement = "SELECT " + StringUtil::Join(columns, ", ") + source;
        }
        if (root && !scope.relation_input) {
            auto evaluated = yardstick_expand_aggregate(replacement.c_str());
            error = evaluated.error ? evaluated.error : "";
            if (evaluated.expanded_sql) replacement = evaluated.expanded_sql;
            yardstick_free_aggregate_result(evaluated);
            if (!error.empty()) throw BinderException(error);
        }
        result.replace(start, end - start, replacement);
        edits.emplace_back(scope.end_pos, int64_t(replacement.size()) - int64_t(end - start));
    }
    return result;
}

YardstickCurrentReferenceList *FindNativeYardstickCurrentReferences(const char *expression) {
    if (!expression || !active_parse_scope || !active_parse_scope->available) {
        return nullptr;
    }
    const string prefix = "SELECT AGGREGATE(__yardstick_probe) AT (SET __yardstick_dimension = ";
    string sql = prefix + expression + ")";
    if (sql.size() > std::numeric_limits<uint32_t>::max() || Parser::NormalizeSQLString(sql) != sql) {
        return nullptr;
    }
    std::unique_ptr<YardstickCurrentReferenceList, decltype(&yardstick_free_current_reference_list)> output(
        new YardstickCurrentReferenceList {}, yardstick_free_current_reference_list);
    try {
        SyntaxCapture capture;
        capture.source = &sql;
        CaptureScope capture_scope(capture);
        Parser parser(active_parse_scope->ParserConfig());
        parser.ParseQuery(sql);
        auto &references = capture.current_references;
        std::sort(references.begin(), references.end(), [](const SyntaxCapture::CurrentReference &left,
                                                         const SyntaxCapture::CurrentReference &right) {
            return left.start < right.start;
        });
        if (!references.empty()) {
            output->references = new YardstickCurrentReference[references.size()] {};
            output->count = references.size();
        }
        for (idx_t i = 0; i < references.size(); i++) {
            auto &source = references[i];
            if (source.start < prefix.size() || source.end > sql.size() - 1) {
                throw ParserException("CURRENT reference is outside its modifier expression");
            }
            auto *dimension = static_cast<char *>(std::malloc(source.dimension.size() + 1));
            if (!dimension) {
                throw std::bad_alloc();
            }
            std::memcpy(dimension, source.dimension.c_str(), source.dimension.size() + 1);
            output->references[i] = {dimension, static_cast<uint32_t>(source.start - prefix.size()),
                                    static_cast<uint32_t>(source.end - prefix.size())};
        }
    } catch (const std::exception &error) {
        output->error = strdup(error.what());
    }
    return output.release();
}

YardstickAggregateCallList *FindNativeYardstickAggregates(const char *sql_p) {
    if (!sql_p || !active_parse_scope || !active_parse_scope->available) {
        return nullptr;
    }
    bool found_decorated_call = false;
    try {
        string sql(sql_p);
        if (sql.size() > std::numeric_limits<uint32_t>::max() || Parser::NormalizeSQLString(sql) != sql) {
            // The C ABI reports offsets into the exact caller-owned byte string.
            return nullptr;
        }
        SyntaxCapture capture;
        capture.source = &sql;
        CaptureScope capture_scope(capture);
        Parser parser(active_parse_scope->ParserConfig());
        parser.ParseQuery(sql);
        if (capture.has_measure) {
            return nullptr;
        }

        struct Aggregate {
            string measure;
            idx_t start;
            idx_t end;
            vector<NativeModifier> modifiers;
            string call_sql;
            bool is_window;
            bool has_decorations;
            bool export_state;
            idx_t argument_start;
        };
        vector<Aggregate> aggregates;
        vector<bool> used_clauses(capture.clauses.size(), false);
        auto source_range = [&](const ParsedExpression &expression) {
            auto location = expression.GetQueryLocation();
            if (!location.IsValid() || !location.length || location.offset > sql.size() ||
                location.length > sql.size() - location.offset) {
                throw ParserException("Yardstick aggregate source location is unavailable");
            }
            return location;
        };
        auto source_tokens = TokenizeNativeSql(*active_parse_scope->ParserConfig().compiled_grammar, sql);
        source_tokens.erase(std::remove_if(source_tokens.begin(), source_tokens.end(), [](const MatcherToken &token) {
            return token.type == TokenType::COMMENT || token.type == TokenType::END_OF_INPUT;
        }), source_tokens.end());
        auto extend_operand = [&](idx_t &start, idx_t end, idx_t suffix_start) {
            // The AST erases grouping parentheses. Consume a closing parenthesis
            // before AT only with its immediately enclosing opening parenthesis.
            // Calls and suffix parentage still come exclusively from the AST.
            auto first = std::lower_bound(source_tokens.begin(), source_tokens.end(), start,
                [](const MatcherToken &token, idx_t offset) { return token.offset < offset; });
            auto next = std::lower_bound(source_tokens.begin(), source_tokens.end(), end,
                [](const MatcherToken &token, idx_t offset) { return token.offset < offset; });
            while (next != source_tokens.end() && next->offset < suffix_start) {
                if (next->text != ")" || first == source_tokens.begin() || (first - 1)->text != "(") {
                    return false;
                }
                start = (--first)->offset;
                ++next;
            }
            return next != source_tokens.end() && next->offset == suffix_start;
        };
        std::function<void(unique_ptr<ParsedExpression> &)> visit_expression;
        visit_expression = [&](unique_ptr<ParsedExpression> &expression) {
            auto *base = expression.get();
            vector<idx_t> suffixes;
            while (true) {
                auto clause = std::find_if(capture.clauses.begin(), capture.clauses.end(),
                                          [&](const NativeAtClause &item) { return item.marker == base; });
                if (clause == capture.clauses.end()) {
                    break;
                }
                auto index = static_cast<idx_t>(clause - capture.clauses.begin());
                if (used_clauses[index] || base->GetExpressionClass() != ExpressionClass::FUNCTION) {
                    throw ParserException("Ambiguous Yardstick AT expression");
                }
                auto &arguments = base->Cast<FunctionExpression>().GetArgumentsMutable();
                if (arguments.size() != 1) {
                    throw ParserException("Unsupported Yardstick AT expression");
                }
                used_clauses[index] = true;
                suffixes.push_back(index);
                base = arguments[0].GetExpressionMutable().get();
            }

            const vector<FunctionArgument> *arguments = nullptr;
            bool is_window = false;
            bool has_decorations = false;
            bool export_state = false;
            if (base->GetExpressionClass() == ExpressionClass::FUNCTION) {
                auto &function = base->Cast<FunctionExpression>();
                if (StringUtil::CIEquals(function.FunctionName().GetIdentifierName(), "aggregate")) {
                    arguments = &function.GetArguments();
                    export_state = function.ExportState();
                    has_decorations = function.Distinct() || function.Filter() || export_state ||
                                      (function.OrderBy() && !function.OrderBy()->orders.empty());
                }
            } else if (base->GetExpressionClass() == ExpressionClass::WINDOW) {
                auto &window = base->Cast<WindowExpression>();
                if (StringUtil::CIEquals(window.FunctionName().GetIdentifierName(), "aggregate")) {
                    arguments = &window.GetArguments();
                    is_window = true;
                    has_decorations = true;
                }
            }
            bool is_measure_call = arguments && arguments->size() == 1;
            if (is_measure_call) {
                found_decorated_call |= has_decorations;
                auto call_location = source_range(*base);
                auto &argument = (*arguments)[0];
                auto argument_location = source_range(argument.GetExpression());
                if (argument.HasName() || argument_location.Start() < call_location.Start() ||
                    argument_location.End() > call_location.End()) {
                    throw ParserException("Unsupported Yardstick aggregate argument source");
                }
                Aggregate aggregate {sql.substr(argument_location.Start(), argument_location.length),
                                     call_location.Start(), call_location.End(), {}, base->ToString(),
                                     is_window, has_decorations, export_state, argument_location.Start()};
                // AST parents run from the last suffix back to the first.
                // Modifier application retains the original SQL order.
                for (auto suffix = suffixes.rbegin(); suffix != suffixes.rend(); ++suffix) {
                    auto &clause = capture.clauses[*suffix];
                    if (clause.start < aggregate.end || clause.end > sql.size() ||
                        !extend_operand(aggregate.start, aggregate.end, clause.start)) {
                        throw ParserException("Invalid Yardstick AT source range");
                    }
                    aggregate.modifiers.insert(aggregate.modifiers.begin(), clause.modifiers.begin(),
                                               clause.modifiers.end());
                    aggregate.end = clause.end;
                }
                aggregates.push_back(std::move(aggregate));
            }
            if (!suffixes.empty() && !is_measure_call) {
                // Shorthand AT expressions still use compatibility lowering.
                throw ParserException("Yardstick AT operand is not an aggregate call");
            }
            if (base->GetExpressionClass() == ExpressionClass::SUBQUERY) {
                auto &subquery = base->Cast<SubqueryExpression>();
                ParsedExpressionIterator::EnumerateQueryNodeChildren(*subquery.SubqueryMutable()->node,
                                                                     visit_expression);
            }
            // Includes arguments of DuckDB's multiargument aggregate(list, name)
            // so nested measure calls remain visible without claiming that call.
            ParsedExpressionIterator::EnumerateChildren(*base, visit_expression);
        };
        for (auto &statement : parser.statements) {
            if (!EnumerateNativeStatementExpressions(*statement, visit_expression)) {
                return nullptr;
            }
        }
        std::sort(aggregates.begin(), aggregates.end(), [](const Aggregate &left, const Aggregate &right) {
            return left.start < right.start;
        });
        for (idx_t i = 1; i < aggregates.size(); i++) {
            if (aggregates[i].start < aggregates[i - 1].end) {
                // Overlapping measure replacements require another lowering step.
                return nullptr;
            }
        }
        if (std::find(used_clauses.begin(), used_clauses.end(), false) != used_clauses.end()) {
            // Captured modifier expressions may contain syntax outside the AST
            // marker operand. Never silently omit those references.
            return nullptr;
        }

        auto duplicate = [](const string &value) {
            auto *copy = static_cast<char *>(std::malloc(value.size() + 1));
            if (!copy) {
                throw std::bad_alloc();
            }
            std::memcpy(copy, value.c_str(), value.size() + 1);
            return copy;
        };
        std::unique_ptr<YardstickAggregateCallList, decltype(&yardstick_free_aggregate_list)> result(
            new YardstickAggregateCallList {}, yardstick_free_aggregate_list);
        result->native_parsed = true;
        if (!aggregates.empty()) {
            result->calls = new YardstickAggregateCall[aggregates.size()] {};
            result->count = aggregates.size();
        }
        for (idx_t i = 0; i < aggregates.size(); i++) {
            auto &source = aggregates[i];
            auto &call = result->calls[i];
            call.measure_name = duplicate(source.measure);
            call.call_sql = duplicate(source.call_sql);
            call.is_window = source.is_window;
            call.has_decorations = source.has_decorations;
            call.export_state = source.export_state;
            call.argument_start = static_cast<uint32_t>(source.argument_start);
            call.start_pos = static_cast<uint32_t>(source.start);
            call.end_pos = static_cast<uint32_t>(source.end);
            if (!source.modifiers.empty()) {
                call.modifiers = new YardstickAtModifier[source.modifiers.size()] {};
                call.modifier_count = source.modifiers.size();
            }
            for (idx_t j = 0; j < source.modifiers.size(); j++) {
                auto &modifier = source.modifiers[j];
                auto &output = call.modifiers[j];
                output.type = modifier.type;
                if (modifier.type == YARDSTICK_AT_ALL_DIM || modifier.type == YARDSTICK_AT_SET ||
                    modifier.type == YARDSTICK_AT_SET_IN) {
                    output.dimension = duplicate(modifier.dimension);
                }
                if (modifier.type == YARDSTICK_AT_WHERE || modifier.type == YARDSTICK_AT_SET ||
                    modifier.type == YARDSTICK_AT_SET_IN) {
                    output.value = duplicate(modifier.value);
                }
            }
        }
        return result.release();
    } catch (const std::exception &error) {
        if (found_decorated_call) {
            auto *result = new YardstickAggregateCallList {};
            result->native_parsed = true;
            result->error = strdup(error.what());
            return result;
        }
        return nullptr;
    }
}

bool NormalizeYardstickGrammar(ParserExtensionInfo *info, const ParserOptions &options,
                              string &sql, bool &has_measure) {
    auto grammar = SelectGrammar(info, options);
    if (!grammar) {
        return false;
    }
    auto tokens = TokenizeNativeSql(*grammar, sql);
    bool has_custom_syntax = false;
    for (idx_t i = 1; i < tokens.size(); i++) {
        has_custom_syntax |=
            (StringUtil::CIEquals(tokens[i - 1].text, "AT") && tokens[i].text == "(") ||
            (StringUtil::CIEquals(tokens[i - 1].text, "AS") && StringUtil::CIEquals(tokens[i].text, "MEASURE"));
    }
    if (!has_custom_syntax) {
        has_measure = false;
        return true;
    }
    ParserOptions native_options = options;
    native_options.extensions = nullptr;
    native_options.compiled_grammar = grammar;
    SyntaxCapture capture;
    CaptureScope scope(capture);
    try {
        Parser parser(native_options);
        parser.ParseQuery(sql);
    } catch (const ParserException &) {
        // Retain forms outside this grammar during the frontend migration.
        return false;
    }
    has_measure = capture.has_measure;
    if (capture.spans.empty()) {
        return true;
    }

    // Include trivia between the preceding expression and its postfix/alias.
    // Otherwise a comment before AT would still hide it from the legacy bridge.
    for (auto &span : capture.spans) {
        idx_t previous_end = span.start;
        for (auto &token : tokens) {
            if (token.offset >= span.start) {
                break;
            }
            if (token.type != TokenType::COMMENT) {
                previous_end = token.offset + token.length;
            }
        }
        span.start = previous_end;
    }
    std::sort(capture.spans.begin(), capture.spans.end(), [](const SyntaxSpan &left, const SyntaxSpan &right) {
        return left.start < right.start;
    });
    // Replace only trivia inside native syntax spans. Token bytes (including
    // quotes, dollar strings, and UTF-8) and all surrounding SQL stay intact.
    string normalized;
    idx_t cursor = 0;
    for (auto &span : capture.spans) {
        if (span.start < cursor) {
            continue; // An enclosing AT span already includes this child.
        }
        normalized.append(sql, cursor, span.start - cursor);
        idx_t token_end = span.start;
        bool first_token = true;
        for (auto &token : tokens) {
            if (token.offset < span.start || token.offset >= span.end || token.type == TokenType::COMMENT ||
                token.type == TokenType::END_OF_INPUT) {
                continue;
            }
            if (first_token || span.measure || token.offset > token_end) {
                normalized += !span.measure && token.preceded_by_newline ? '\n' : ' ';
            }
            normalized.append(sql, token.offset, token.length);
            token_end = token.offset + token.length;
            first_token = false;
        }
        cursor = span.end;
    }
    normalized.append(sql, cursor, sql.size() - cursor);
    sql = std::move(normalized);
    return true;
}

} // namespace duckdb
#endif
