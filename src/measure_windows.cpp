#include "measure_windows.hpp"
#include "yardstick_parser_compat.hpp"

#if YARDSTICK_GRAMMAR_EXTENSION
#include "aggregate_decorations.hpp"
#include "frontend_peg.hpp"
#include "definition_store.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/entry_lookup_info.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/expression/comparison_expression.hpp"
#include "duckdb/parser/expression/conjunction_expression.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "duckdb/parser/expression/lambda_expression.hpp"
#include "duckdb/parser/expression/operator_expression.hpp"
#include "duckdb/parser/expression/star_expression.hpp"
#include "duckdb/parser/expression/subquery_expression.hpp"
#include "duckdb/parser/expression/window_expression.hpp"
#include "duckdb/parser/parsed_data/create_view_info.hpp"
#include "duckdb/parser/parsed_expression_iterator.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/query_node/select_node.hpp"
#include "duckdb/parser/query_node/set_operation_node.hpp"
#include "duckdb/parser/query_node/recursive_cte_node.hpp"
#include "duckdb/parser/statement/create_statement.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/parser/tableref/basetableref.hpp"
#include "duckdb/parser/tableref/joinref.hpp"
#include "duckdb/parser/tableref/subqueryref.hpp"
#include "duckdb/parser/tableref/expressionlistref.hpp"
#include "duckdb/parser/tableref/table_function_ref.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"

#include <functional>
#include <unordered_map>
#include <unordered_set>

namespace duckdb {
namespace {

using ExpressionMap = std::unordered_map<string, unique_ptr<ParsedExpression>>;
using Names = std::unordered_set<string>;

string Key(const string &text) {
    return StringUtil::Lower(text);
}

string Quote(const string &text) {
    return "\"" + StringUtil::Replace(text, "\"", "\"\"") + "\"";
}

unique_ptr<ParsedExpression> Expression(const string &sql, const ParserOptions &options) {
    auto expressions = YardstickParseExpressionList(sql, options);
    if (expressions.size() != 1) {
        throw ParserException("Expected one expression while rewriting a measure window");
    }
    return std::move(expressions[0]);
}

unique_ptr<ParsedExpression> ModifierExpression(const string &sql, const ParserOptions &options) {
    auto references = FindNativeYardstickCurrentReferences(sql.c_str());
    if (!references) {
        return Expression(sql, options);
    }
    string normalized = sql;
    string error = references->error ? references->error : "";
    for (idx_t i = references->count; i > 0; i--) {
        auto &reference = references->references[i - 1];
        normalized.replace(reference.start_pos, reference.end_pos - reference.start_pos,
                           "current(" + string(reference.dimension) + ")");
    }
    yardstick_free_current_reference_list(references);
    if (!error.empty()) {
        throw ParserException(error);
    }
    return Expression(normalized, options);
}

unique_ptr<QueryNode> Query(const string &sql, const ParserOptions &options,
                           vector<Identifier> *view_aliases = nullptr) {
    Parser parser(options);
    parser.ParseQuery(sql);
    if (parser.statements.size() != 1) {
        throw ParserException("Expected one query while rewriting a measure window");
    }
    auto &statement = *parser.statements[0];
    if (statement.type == StatementType::CREATE_STATEMENT) {
        auto &info = statement.Cast<CreateStatement>().info->Cast<CreateViewInfo>();
        if (view_aliases) {
            *view_aliases = info.aliases;
        }
        return info.query->node->Copy();
    }
    return statement.Cast<SelectStatement>().node->Copy();
}

void Walk(unique_ptr<ParsedExpression> &expression,
          const std::function<bool(unique_ptr<ParsedExpression> &)> &visit, Names lambda_parameters = {}) {
    if (expression && expression->GetExpressionClass() == ExpressionClass::COLUMN_REF &&
        lambda_parameters.count(Key(expression->Cast<ColumnRefExpression>().ColumnNames()[0].GetIdentifierName()))) {
        return;
    }
    if (!expression || !visit(expression) || expression->GetExpressionClass() == ExpressionClass::SUBQUERY) {
        return;
    }
    if (expression->GetExpressionClass() == ExpressionClass::LAMBDA) {
        auto &lambda = expression->Cast<LambdaExpression>();
        if (lambda.GetLambdaSyntaxType() == LambdaSyntaxType::LAMBDA_KEYWORD) {
            string error;
            auto parameters = lambda.ExtractColumnRefExpressions(error);
            if (!error.empty()) {
                throw ParserException(error);
            }
            for (auto &parameter : parameters) {
                lambda_parameters.insert(Key(parameter.get().Cast<ColumnRefExpression>()
                                                 .GetColumnName().GetIdentifierName()));
            }
            Walk(lambda.RightMutable(), visit, std::move(lambda_parameters));
            return;
        }
    }
    ParsedExpressionIterator::EnumerateChildren(*expression, [&](unique_ptr<ParsedExpression> &child) {
        Walk(child, visit, lambda_parameters);
    });
}

void SelectExpressions(SelectNode &select,
                       const std::function<void(unique_ptr<ParsedExpression> &)> &visit) {
    for (auto &expression : select.select_list) {
        visit(expression);
    }
    for (auto &expression : select.groups.group_expressions) {
        visit(expression);
    }
    if (select.having) {
        visit(select.having);
    }
    if (select.qualify) {
        visit(select.qualify);
    }
    ParsedExpressionIterator::EnumerateQueryNodeModifiers(select, visit);
}

ExpressionMap Aliases(const SelectNode &select) {
    ExpressionMap aliases;
    for (auto &expression : select.select_list) {
        if (expression->HasAlias()) {
            auto copy = expression->Copy();
            copy->ClearAlias();
            aliases.emplace(Key(expression->GetAlias().GetIdentifierName()), std::move(copy));
        }
    }
    return aliases;
}

void ExpandAliases(unique_ptr<ParsedExpression> &expression, const ExpressionMap &aliases,
                   const Names &input_columns = {}, Names expanding = {}, bool prefer_output = false) {
    if (!expression || expression->GetExpressionClass() == ExpressionClass::SUBQUERY) {
        return;
    }
    if (expression->GetExpressionClass() == ExpressionClass::LAMBDA) {
        auto &lambda = expression->Cast<LambdaExpression>();
        if (lambda.GetLambdaSyntaxType() == LambdaSyntaxType::LAMBDA_KEYWORD) {
            auto bindings = input_columns;
            string error;
            auto parameters = lambda.ExtractColumnRefExpressions(error);
            if (!error.empty()) {
                throw ParserException(error);
            }
            for (auto &parameter : parameters) {
                bindings.insert(Key(parameter.get().Cast<ColumnRefExpression>().GetColumnName().GetIdentifierName()));
            }
            ExpandAliases(lambda.RightMutable(), aliases, bindings, expanding);
            return;
        }
    }
    if (expression->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
        auto &column = expression->Cast<ColumnRefExpression>();
        if (!column.IsQualified()) {
            auto key = Key(column.GetColumnName().GetIdentifierName());
            auto match = aliases.find(key);
            if (match != aliases.end() && (prefer_output || !input_columns.count(key)) && !expanding.count(key)) {
                expanding.insert(key);
                auto alias = expression->GetAlias();
                expression = match->second->Copy();
                expression->SetAlias(alias);
                ExpandAliases(expression, aliases, input_columns, std::move(expanding));
                return;
            }
        }
    }
    ParsedExpressionIterator::EnumerateChildren(*expression, [&](unique_ptr<ParsedExpression> &child) {
        ExpandAliases(child, aliases, input_columns, expanding);
    });
}

bool HasAggregate(unique_ptr<ParsedExpression> &expression) {
    bool found = false;
    Walk(expression, [&](unique_ptr<ParsedExpression> &node) {
        // A window can itself consume ordinary group aggregates.
        if (node->GetExpressionClass() == ExpressionClass::FUNCTION) {
            found |= IsYardstickAggregate(node->Cast<FunctionExpression>());
        }
        return !found;
    });
    return found;
}

Names InputColumns(const SelectNode &select, const vector<QueryNode *> &scopes = {}) {
    Names result;
    if (!select.from_table || select.from_table->type == TableReferenceType::EMPTY_FROM) {
        return result;
    }
    auto context = CurrentNativeYardstickClientContext();
    if (!context) {
        throw BinderException("Measure window binding requires the originating bind context");
    }
    auto probe = select.Copy();
    auto &layout = probe->Cast<SelectNode>();
    layout.select_list.clear();
    layout.select_list.push_back(make_uniq<StarExpression>());
    layout.groups = GroupByNode();
    layout.having.reset();
    layout.qualify.reset();
    layout.where_clause.reset();
    layout.modifiers.clear();
    layout.aggregate_handling = AggregateHandling::STANDARD_HANDLING;
    auto bound = BindNativeYardstickProbe(*probe, scopes);
    for (auto &name : bound.names) {
        result.insert(Key(name.GetIdentifierName()));
    }
    return result;
}

// An outer column can take precedence over a nested SELECT alias. Resolve
// predicates while FROM still names the inputs of the original projection.
void ResolveProjectionFilters(SelectNode &select, const Names &inputs) {
    auto aliases = Aliases(select);
    ExpandAliases(select.where_clause, aliases, inputs);
    ExpandAliases(select.qualify, aliases, inputs);
}

void BaseQualifiers(const TableRef &table, Names &names) {
    if (table.type == TableReferenceType::BASE_TABLE && table.alias.empty()) {
        names.insert(Key(table.Cast<BaseTableRef>().Table().GetIdentifierName()));
    } else if (table.type == TableReferenceType::JOIN) {
        auto &join = table.Cast<JoinRef>();
        BaseQualifiers(*join.left, names);
        BaseQualifiers(*join.right, names);
    }
}

bool IsGrouped(SelectNode &select) {
    if (!select.groups.group_expressions.empty() || !select.groups.grouping_sets.empty() ||
        select.aggregate_handling == AggregateHandling::FORCE_AGGREGATES) {
        return true;
    }
    bool grouped = select.having != nullptr;
    SelectExpressions(select, [&](unique_ptr<ParsedExpression> &expression) {
        if (!grouped) grouped = HasAggregate(expression);
    });
    return grouped;
}

bool ExpandStars(SelectNode &select, const vector<QueryNode *> &scopes = {}) {
    auto contains_star = [](unique_ptr<ParsedExpression> &expression) {
        bool found = false;
        Walk(expression, [&](unique_ptr<ParsedExpression> &node) {
            if (node->GetExpressionClass() == ExpressionClass::WINDOW ||
                (node->GetExpressionClass() == ExpressionClass::FUNCTION &&
                 IsYardstickAggregate(node->Cast<FunctionExpression>()))) {
                return false;
            }
            found |= node->GetExpressionClass() == ExpressionClass::STAR;
            return true;
        });
        return found;
    };
    bool has_star = false;
    for (auto &projection : select.select_list) {
        has_star |= contains_star(projection);
    }
    if (!has_star) {
        return false;
    }
    auto context = CurrentNativeYardstickClientContext();
    if (!context) {
        throw BinderException("Measure window star expansion requires the originating bind context");
    }
    auto probe = select.Copy();
    auto &layout = probe->Cast<SelectNode>();
    layout.groups = GroupByNode();
    layout.having.reset();
    layout.qualify.reset();
    layout.where_clause.reset();
    layout.modifiers.clear();
    layout.aggregate_handling = AggregateHandling::STANDARD_HANDLING;
    string prefix = "__ys_star_projection_";
    auto source_sql = select.ToString();
    while (source_sql.find(prefix) != string::npos) {
        prefix += "_";
    }
    std::unordered_map<string, idx_t> placeholders;
    for (idx_t i = 0; i < layout.select_list.size(); i++) {
        if (!contains_star(layout.select_list[i])) {
            auto name = prefix + std::to_string(i);
            auto placeholder = ConstantExpression::FromValue(Value());
            placeholder->SetAlias(Identifier(name));
            layout.select_list[i] = std::move(placeholder);
            placeholders.emplace(name, i);
        }
    }
    auto bound = BindNativeYardstickProbe(*probe, scopes);
    Names base_qualifiers;
    if (select.from_table) {
        BaseQualifiers(*select.from_table, base_qualifiers);
    }
    vector<unique_ptr<ParsedExpression>> expanded;
    for (auto &projection : bound.extra_info.original_expressions) {
        auto found = placeholders.find(projection->GetAlias().GetIdentifierName());
        if (projection->GetExpressionClass() == ExpressionClass::CONSTANT && found != placeholders.end()) {
            expanded.push_back(std::move(select.select_list[found->second]));
        } else {
            Walk(projection, [&](unique_ptr<ParsedExpression> &node) {
                if (node->GetExpressionClass() != ExpressionClass::COLUMN_REF) {
                    return true;
                }
                auto &names = node->Cast<ColumnRefExpression>().ColumnNamesMutable();
                if (names.size() < 2) {
                    return false;
                }
                auto qualifier = names[names.size() - 2].GetIdentifierName();
                string visible_name;
                auto qualifier_key = Key(qualifier);
                for (auto &candidate : base_qualifiers) {
                    if ((qualifier_key == candidate || StringUtil::EndsWith(qualifier_key, "." + candidate)) &&
                        candidate.size() > visible_name.size()) {
                        visible_name = candidate;
                    }
                }
                if (!visible_name.empty()) {
                    auto column = names.back();
                    names = {Identifier(visible_name), std::move(column)};
                }
                return false;
            });
            // A struct star expands to extraction expressions. The field
            // name belongs to the bound output slot, not its rendered SQL.
            auto &name = bound.names.at(expanded.size());
            if (projection->GetName() != name) projection->SetAlias(name);
            expanded.push_back(std::move(projection));
        }
    }
    if (expanded.size() != bound.names.size()) {
        throw BinderException("Unable to expand measure window projection columns");
    }
    select.select_list = std::move(expanded);
    return true;
}

unique_ptr<TableRef> Relation(const string &name) {
    auto relation = make_uniq<BaseTableRef>();
    relation->SetTable(Identifier(name));
    return std::move(relation);
}

unique_ptr<TableRef> Subquery(unique_ptr<QueryNode> query, const string &alias) {
    auto statement = make_uniq<SelectStatement>();
    statement->node = std::move(query);
    return make_uniq<SubqueryRef>(std::move(statement), Identifier(alias));
}

struct SourcePlan {
    const MeasureWindowSource *spec;
    string base_name;
    string lineage_name;
    string id_name;
    string projected_fact_id;
    string column_prefix;
    string projection_name;
    vector<pair<string, unique_ptr<QueryNode>>> inputs;
    bool overlapping = false;
    bool empty_input = false;
    unique_ptr<QueryNode> base;
    unique_ptr<QueryNode> view;
    vector<unique_ptr<ParsedExpression>> columns;
    std::unordered_map<string, idx_t> column_index;
    ExpressionMap dimensions;
    ExpressionMap consumer_dimensions;
    vector<unique_ptr<ParsedExpression>> input_predicates;
    bool input_predicates_complete = true;
    Names qualifiers;
    Names input_columns;
    string input_qualifier;
};

struct ReferenceScope {
    bool unqualified_is_outer = true;
    Names local_qualifiers;
    Names local_columns;
    Names aliases;
    Names lambda_parameters;
    vector<QueryNode *> cte_scopes;
};

void RelationQualifiers(const TableRef &table, Names &names) {
    if (!table.alias.empty()) {
        names.insert(Key(table.alias.GetIdentifierName()));
    } else if (table.type == TableReferenceType::BASE_TABLE) {
        names.insert(Key(table.Cast<BaseTableRef>().Table().GetIdentifierName()));
    } else if (table.type == TableReferenceType::TABLE_FUNCTION) {
        auto &function = table.Cast<TableFunctionRef>().function;
        if (function->GetExpressionClass() == ExpressionClass::FUNCTION) {
            names.insert(Key(function->Cast<FunctionExpression>().FunctionName().GetIdentifierName()));
        }
    }
    if (table.type == TableReferenceType::JOIN) {
        auto &join = table.Cast<JoinRef>();
        RelationQualifiers(*join.left, names);
        RelationQualifiers(*join.right, names);
    }
}

// Only references captured from the surrounding base-row scope are changed.
// Lambda parameters and nested query relations retain their own namespaces.
class CapturedReferences {
public:
    using Visitor = std::function<void(unique_ptr<ParsedExpression> &)>;
    using ScopedVisitor = std::function<void(unique_ptr<ParsedExpression> &, const ReferenceScope &)>;

    CapturedReferences(const Names &qualifiers_p, Visitor visitor_p, bool include_measure_calls_p = false)
        : qualifiers(qualifiers_p),
          visitor([visit = std::move(visitor_p)](unique_ptr<ParsedExpression> &node, const ReferenceScope &) {
              visit(node);
          }), include_measure_calls(include_measure_calls_p) {
    }
    CapturedReferences(const Names &qualifiers_p, ScopedVisitor visitor_p)
        : qualifiers(qualifiers_p), visitor(std::move(visitor_p)), include_measure_calls(false) {
    }

    void Expression(unique_ptr<ParsedExpression> &expression, ReferenceScope scope = {}) {
        if (!expression) {
            return;
        }
        // A declaration must expand the entire AGGREGATE(m) call when
        // m is captured, retaining FILTER and ORDER BY on that call.
        if (include_measure_calls && expression->GetExpressionClass() == ExpressionClass::FUNCTION) {
            auto &function = expression->Cast<FunctionExpression>();
            if ((function.FunctionName() == "aggregate" || function.FunctionName() == "__yardstick_at") &&
                function.GetArguments().size() == 1) {
                // Keep a compound operand, its modifiers and its decorations
                // together. Descending only to its columns would leave an
                // executable AGGREGATE or AT marker in the scalar subquery.
                auto &argument = function.GetArgumentsMutable()[0].GetExpressionMutable();
                bool outer = false, local = false;
                Walk(argument, [&](unique_ptr<ParsedExpression> &child) {
                    if (child->GetExpressionClass() != ExpressionClass::COLUMN_REF) return true;
                    auto &names = child->Cast<ColumnRefExpression>().ColumnNames();
                    if (Captured(names, scope)) outer = true;
                    else local = true;
                    return false;
                });
                if (outer && local) throw BinderException("Use separate calls for local and captured measures");
                if (outer) visitor(expression, scope);
                return;
            }
        }
        if (expression->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
            if (Captured(expression->Cast<ColumnRefExpression>().ColumnNames(), scope)) visitor(expression, scope);
            return;
        }
        if (expression->GetExpressionClass() == ExpressionClass::FUNCTION &&
            StringUtil::CIEquals(expression->Cast<FunctionExpression>().FunctionName().GetIdentifierName(), "current")) {
            return;
        }
        if (expression->GetExpressionClass() == ExpressionClass::LAMBDA) {
            auto &lambda = expression->Cast<LambdaExpression>();
            if (AddYardstickLambdaBindings(lambda, scope.lambda_parameters)) {
                Expression(lambda.RightMutable(), std::move(scope));
                return;
            }
        }
        if (expression->GetExpressionClass() == ExpressionClass::SUBQUERY) {
            auto &subquery = expression->Cast<SubqueryExpression>();
            Expression(subquery.GetChildMutable(), scope);
            Query(*subquery.SubqueryMutable()->node, scope);
            return;
        }
        ParsedExpressionIterator::EnumerateChildren(*expression, [&](unique_ptr<ParsedExpression> &child) {
            Expression(child, scope);
        });
    }

private:
    bool Captured(const vector<Identifier> &names, const ReferenceScope &scope) const {
        auto first = Key(names[0].GetIdentifierName());
        if (scope.lambda_parameters.count(first)) return false;
        return names.size() == 1
            ? scope.unqualified_is_outer && !scope.aliases.count(first) && !scope.local_columns.count(first)
            : (scope.unqualified_is_outer || qualifiers.count(first)) && !scope.local_qualifiers.count(first);
    }

    ReferenceScope WithBindings(TableRef &table, ReferenceScope scope) {
        if (table.type != TableReferenceType::EMPTY_FROM) {
            auto probe = make_uniq<SelectNode>();
            probe->select_list.push_back(make_uniq<StarExpression>());
            probe->from_table = table.Copy();
            auto context = CurrentNativeYardstickClientContext();
            if (!context) {
                throw BinderException("Measure window correlation requires the originating bind context");
            }
            auto bound = BindNativeYardstickProbe(*probe, scope.cte_scopes);
            for (auto &name : bound.names) {
                scope.local_columns.insert(Key(name.GetIdentifierName()));
            }
            RelationQualifiers(table, scope.local_qualifiers);
        }
        return scope;
    }

    void Query(QueryNode &query, ReferenceScope scope) {
        scope.cte_scopes.push_back(&query);
        for (auto &entry : query.cte_map.map) {
            if (entry.second->query_node) {
                Query(*entry.second->query_node, scope);
            }
        }
        if (query.type == QueryNodeType::SELECT_NODE) {
            auto &select = query.Cast<SelectNode>();
            if (select.from_table) {
                Table(*select.from_table, scope);
                scope = WithBindings(*select.from_table, std::move(scope));
            }
            for (auto &projection : select.select_list) {
                Expression(projection, scope);
                if (projection->HasAlias()) {
                    scope.aliases.insert(Key(projection->GetAlias().GetIdentifierName()));
                }
            }
            for (auto &group : select.groups.group_expressions) {
                Expression(group, scope);
            }
            Expression(select.where_clause, scope);
            Expression(select.having, scope);
            Expression(select.qualify, scope);
        } else if (query.type == QueryNodeType::SET_OPERATION_NODE) {
            for (auto &child : query.Cast<SetOperationNode>().children) {
                Query(*child, scope);
            }
            scope.unqualified_is_outer = false;
        } else if (query.type == QueryNodeType::RECURSIVE_CTE_NODE) {
            auto &cte = query.Cast<RecursiveCTENode>();
            Query(*cte.left, scope);
            Query(*cte.right, scope);
            scope.unqualified_is_outer = false;
        }
        ParsedExpressionIterator::EnumerateQueryNodeModifiers(query, [&](unique_ptr<ParsedExpression> &expression) {
            Expression(expression, scope);
        });
    }

    void Table(TableRef &table, ReferenceScope scope) {
        if (table.type == TableReferenceType::JOIN) {
            auto &join = table.Cast<JoinRef>();
            Table(*join.left, scope);
            Table(*join.right, WithBindings(*join.left, scope));
            Expression(join.condition, WithBindings(table, scope));
        } else if (table.type == TableReferenceType::SUBQUERY) {
            Query(*table.Cast<SubqueryRef>().subquery->node, scope);
        } else if (table.type == TableReferenceType::EXPRESSION_LIST) {
            for (auto &row : table.Cast<ExpressionListRef>().values) {
                for (auto &expression : row) {
                    Expression(expression, scope);
                }
            }
        } else if (table.type == TableReferenceType::TABLE_FUNCTION) {
            auto &function = table.Cast<TableFunctionRef>();
            Expression(function.function, scope);
            if (function.subquery) {
                Query(*function.subquery->node, scope);
            }
        }
    }

    const Names &qualifiers;
    ScopedVisitor visitor;
    bool include_measure_calls;
};

unique_ptr<ParsedExpression> BaseColumn(const ParsedExpression &expression, const SourcePlan &plan) {
    auto result = expression.Copy();
    result->ClearAlias();
    auto &names = result->Cast<ColumnRefExpression>().ColumnNamesMutable();
    if (names.size() > 1 && StringUtil::CIEquals(names[0].GetIdentifierName(), "_inner")) {
        names.erase(names.begin());
    } else if (names.size() == 2 &&
               (StringUtil::CIEquals(names[0].GetIdentifierName(), plan.input_qualifier) ||
                StringUtil::CIEquals(names[0].GetIdentifierName(), plan.spec->relation_name) ||
                StringUtil::CIEquals(names[0].GetIdentifierName(), plan.spec->alias))) {
        names.erase(names.begin());
    }
    if (names.size() == 1) {
        auto key = Key(names[0].GetIdentifierName());
        auto dimension = plan.dimensions.find(key);
        if (!plan.input_columns.count(key) && dimension != plan.dimensions.end()) {
            return dimension->second->Copy();
        }
    }
    return result;
}

// A dotted path can begin with a relation qualifier, a struct dimension,
// or both. Only replace the root, leaving all field accesses intact.
unique_ptr<ParsedExpression> MappedDimension(const ColumnRefExpression &column, const ExpressionMap &dimensions,
                                            const string &qualifier = "") {
    auto &names = column.ColumnNames();
    idx_t root = 0;
    auto found = dimensions.end();
    for (idx_t i = 0; i + 1 < names.size(); i++) {
        auto part = Key(names[i].GetIdentifierName());
        found = dimensions.find(part + "." + Key(names[i + 1].GetIdentifierName()));
        if (found != dimensions.end() || (!qualifier.empty() && part == Key(qualifier))) {
            root = i + 1;
            break;
        }
        if (i == 0 && dimensions.count(part)) break;
    }
    if (found == dimensions.end()) found = dimensions.find(Key(names[root].GetIdentifierName()));
    if (found == dimensions.end()) return nullptr;
    auto result = found->second->Copy();
    for (idx_t i = root + 1; i < names.size(); i++) {
        // STRUCT_EXTRACT stores an identifier as a string constant. Preserve
        // identifier equality when comparing the expanded dimension trees.
        result = make_uniq<OperatorExpression>(ExpressionType::STRUCT_EXTRACT, std::move(result),
            ConstantExpression::FromValue(Value(Key(names[i].GetIdentifierName()))));
    }
    return result;
}

void NormalizeModifierReferences(unique_ptr<ParsedExpression> &expression, const SourcePlan &plan) {
    CapturedReferences references(plan.qualifiers, [&](unique_ptr<ParsedExpression> &node) {
        auto &column = node->Cast<ColumnRefExpression>();
        auto qualifier = plan.spec->alias.empty() ? plan.spec->relation_name : plan.spec->alias;
        auto replacement = MappedDimension(column, plan.dimensions, qualifier);
        if (!replacement) replacement = BaseColumn(*node, plan);
        CapturedReferences base_references(plan.qualifiers, [&](unique_ptr<ParsedExpression> &base) {
            auto &names = base->Cast<ColumnRefExpression>().ColumnNamesMutable();
            names.insert(names.begin(), Identifier("_inner"));
        });
        base_references.Expression(replacement);
        node = std::move(replacement);
    });
    references.Expression(expression);
}

bool IsSourceReference(const ParsedExpression &expression, const SourcePlan &plan, bool call_scope = false) {
    auto &names = expression.Cast<ColumnRefExpression>().ColumnNames();
    if (names.size() > 1) {
        auto first = Key(names[0].GetIdentifierName());
        if (call_scope) {
            // Decorated source keys carry _inner. A defining FROM alias can be
            // reused by a different relation in the consumer's namespace.
            return first == "_inner" || first == Key(plan.spec->relation_name) ||
                   first == Key(plan.spec->alias);
        }
        return plan.qualifiers.count(first) || plan.input_columns.count(first) || plan.dimensions.count(first);
    }
    auto name = Key(names[0].GetIdentifierName());
    return plan.input_columns.count(name) || plan.dimensions.count(name);
}

void CollectColumns(unique_ptr<ParsedExpression> &expression, SourcePlan &plan, bool call_scope = false) {
    CapturedReferences references(plan.qualifiers, [&](unique_ptr<ParsedExpression> &node) {
        if (!IsSourceReference(*node, plan, call_scope)) {
            return;
        }
        auto base = BaseColumn(*node, plan);
        auto key = Key(base->ToString());
        if (key == plan.projection_name) return;
        if (!plan.column_index.count(key)) {
            plan.column_index.emplace(key, plan.columns.size());
            plan.columns.push_back(std::move(base));
        }
    });
    references.Expression(expression);
}

void RebindColumns(unique_ptr<ParsedExpression> &expression, const SourcePlan &plan,
                   const string &qualifier = "") {
    CapturedReferences references(plan.qualifiers, [&](unique_ptr<ParsedExpression> &node) {
        auto base = BaseColumn(*node, plan);
        auto match = plan.column_index.find(Key(base->ToString()));
        if (match != plan.column_index.end()) {
            auto alias = node->GetAlias();
            auto name = Identifier(plan.column_prefix + std::to_string(match->second));
            node = qualifier.empty() ? make_uniq<ColumnRefExpression>(name)
                                     : make_uniq<ColumnRefExpression>(name, Identifier(qualifier));
            node->SetAlias(alias);
        }
    });
    references.Expression(expression);
}

// The lineage list must not split equal DISTINCT keys. Project sort keys
// alongside the original expressions, then order the visible groups by the
// first value of each key. This keeps ordinary and window aggregates local.
void ReduceDistinctSource(unique_ptr<QueryNode> &query, const SourcePlan &plan, const ParserOptions &options) {
    auto &view = query->Cast<SelectNode>();
    auto distinct = std::find_if(view.modifiers.begin(), view.modifiers.end(), [](const auto &modifier) {
        return modifier->type == ResultModifierType::DISTINCT_MODIFIER &&
               modifier->template Cast<DistinctModifier>().distinct_on_targets.empty();
    });
    if (distinct == view.modifiers.end()) return;
    view.modifiers.erase(distinct);
    auto output = make_uniq<SelectNode>();
    GroupingSet keys;
    Names outputs;
    vector<Identifier> aliases;
    for (idx_t i = 0; i + 1 < view.select_list.size(); i++) {
        auto &item = view.select_list[i];
        outputs.insert(Key(item->GetName().GetIdentifierName()));
        auto column = Identifier(plan.base_name + "_dim_" + std::to_string(i));
        auto visible = make_uniq<ColumnRefExpression>(column);
        visible->SetAlias(item->GetName());
        output->select_list.push_back(std::move(visible));
        // Keep aliases available to expressions in this SELECT (including
        // hidden ORDER BY keys), renaming only at the subquery boundary.
        aliases.push_back(column);
        output->groups.group_expressions.push_back(make_uniq<ColumnRefExpression>(column));
        keys.insert(ProjectionIndex(i));
    }
    output->groups.grouping_sets.push_back(std::move(keys));
    auto ids = Expression("flatten(list(" + Quote(plan.lineage_name) + "))", options);
    ids->SetAlias(Identifier(plan.lineage_name));
    output->select_list.push_back(std::move(ids));
    output->modifiers = std::move(view.modifiers);
    for (auto &modifier : output->modifiers) {
        if (modifier->type != ResultModifierType::ORDER_MODIFIER) continue;
        for (auto &order : modifier->Cast<OrderModifier>().orders) {
            auto kind = order.expression->GetExpressionClass();
            if (kind == ExpressionClass::CONSTANT || kind == ExpressionClass::STAR) continue;
            if (kind == ExpressionClass::COLUMN_REF) {
                auto &column = order.expression->Cast<ColumnRefExpression>();
                if (!column.IsQualified() && outputs.count(Key(column.GetColumnName().GetIdentifierName()))) {
                    continue;
                }
            }
            auto key = plan.base_name + "_order_" + std::to_string(view.select_list.size());
            order.expression->SetAlias(Identifier(key));
            view.select_list.push_back(std::move(order.expression));
            order.expression = Expression("first(" + Quote(key) + ")", options);
        }
    }
    output->from_table = Subquery(std::move(query), plan.base_name + "_distinct");
    output->from_table->column_name_alias = std::move(aliases);
    query = std::move(output);
}

bool MayHaveEmptyGroup(SelectNode &select);
bool ExpandsRows(SelectNode &select);

struct ProjectionOperators {
    bool expands = false;
    bool expands_before_group = false;
    bool aggregate = false;
    bool window = false;
};

// DuckDB expands macros when binding. Inspect only the operators feeding
// this SELECT's projection, never the operators of its FROM or subqueries.
ProjectionOperators BoundProjectionOperators(const SelectNode &select, const LogicalOperator &root) {
    ProjectionOperators result;
    auto op = &root;
    while (op->type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE) op = op->children.back().get();
    auto modifier = [](LogicalOperatorType type) {
        return type == LogicalOperatorType::LOGICAL_LIMIT || type == LogicalOperatorType::LOGICAL_DISTINCT ||
               type == LogicalOperatorType::LOGICAL_ORDER_BY;
    };
    // An extra projection above the modifiers prunes hidden sort keys.
    if (!select.modifiers.empty() && op->type == LogicalOperatorType::LOGICAL_PROJECTION &&
        modifier(op->children[0]->type)) op = op->children[0].get();
    while (modifier(op->type)) op = op->children[0].get();
    if (op->type != LogicalOperatorType::LOGICAL_PROJECTION) return result;
    while (!op->children.empty()) {
        op = op->children[0].get();
        switch (op->type) {
        case LogicalOperatorType::LOGICAL_UNNEST:
            result.expands = true;
            result.expands_before_group |= result.aggregate;
            break;
        case LogicalOperatorType::LOGICAL_WINDOW: result.window = true; break;
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: result.aggregate = true; break;
        // DuckDB attaches scalar and EXISTS subqueries as cross products,
        // and IN subqueries as MARK joins. Only their left child continues
        // the projection being inspected. The right owns a separate SELECT.
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
            if (op->Cast<LogicalComparisonJoin>().join_type != JoinType::MARK) return result;
            break;
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
        case LogicalOperatorType::LOGICAL_FILTER:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN: break;
        default: return result;
        }
    }
    return result;
}

bool ContainsMacro(unique_ptr<ParsedExpression> &item) {
    auto context = CurrentNativeYardstickClientContext();
    if (!context) return false;
    bool macro = false;
    Walk(item, [&](unique_ptr<ParsedExpression> &node) {
        if (macro) return false;
        if (node->GetExpressionClass() != ExpressionClass::FUNCTION) return true;
        auto &fn = node->Cast<FunctionExpression>();
        EntryLookupInfo lookup(CatalogType::SCALAR_FUNCTION_ENTRY, fn.GetQualifiedName());
        auto entry = Catalog::GetEntry(*context, lookup, OnEntryNotFound::RETURN_NULL);
        macro = entry && entry->type == CatalogType::MACRO_ENTRY;
        return !macro;
    });
    return macro;
}

// Reconstructed sources do not have the declaration's bound plan handy.
// Probe only SELECTs whose syntax can hide a macro-introduced operator.
ProjectionOperators MacroOperators(SelectNode &select, const vector<QueryNode *> &scopes = {}) {
    bool macro = false;
    SelectExpressions(select, [&](unique_ptr<ParsedExpression> &item) {
        if (!macro) macro = ContainsMacro(item);
    });
    if (!macro) return {};
    auto bound = BindNativeYardstickProbe(*select.Copy(), scopes);
    return BoundProjectionOperators(select, *bound.plan);
}

// The base carries original columns alongside the generated payload. Avoid
// DuckDB's automatic suffixes, which would silently rename a user's column.
string PrivatePrefix(string prefix, const Names &names) {
    while (std::any_of(names.begin(), names.end(), [&](const string &name) {
        return StringUtil::StartsWith(name, prefix);
    })) prefix += "_";
    return prefix;
}

// A context change can discard frame membership, but can never undo the
// defining SELECT's row selection. Materialize it once, sharing the result
// between the frame and its candidates. Distinguish occurrences of a fact
// until after applying predicates on the exposed row (e.g. a subtotal).
void RetainWindowSource(SourcePlan &plan, Names &cte_names, const ParserOptions &options) {
    auto reserve = [&](string name) {
        while (!cte_names.insert(Key(name)).second) name += "_";
        return name;
    };
    auto raw = plan.base_name;
    auto visible = reserve(raw + "_visible");
    plan.base_name = reserve(raw + "_retained");
    auto id = Quote(plan.id_name);
    auto lineage = Quote(plan.lineage_name);
    plan.inputs.emplace_back(raw, std::move(plan.base));
    plan.inputs.emplace_back(visible, Query("SELECT *, row_number() OVER () AS " + id +
                                           " FROM (" + plan.view->ToString() + ")", options));
    plan.view = Query("SELECT * EXCLUDE (" + id + ") REPLACE (list_transform(" + lineage +
                      ", lambda fact : struct_pack(visible := " + id + ", fact := fact)) AS " +
                      lineage + ") FROM " + Quote(visible), options);
    auto fields = "struct_pack(visible := retained." + id + ", fact := original." + id + ") AS " + id;
    for (idx_t i = 0; i < plan.columns.size(); i++) {
        fields += ", original." + Quote(plan.column_prefix + std::to_string(i));
    }
    if (!plan.projected_fact_id.empty()) {
        fields += ", original." + Quote(plan.projected_fact_id);
    } else if (plan.overlapping) {
        plan.projected_fact_id = plan.id_name + "_fact";
        fields += ", original." + id + " AS " + Quote(plan.projected_fact_id);
    }
    string projection;
    if (!plan.projection_name.empty()) {
        // Match the scalar retained-fact layout used by struct_extract_at.
        plan.column_index.emplace(plan.projection_name, plan.columns.size());
        auto column = Quote(plan.column_prefix + std::to_string(plan.columns.size()));
        projection = ", struct_pack(*COLUMNS(* EXCLUDE (" + id + ", " + lineage + "))) AS " + column;
        fields += ", retained." + column;
    }
    plan.base = Query("SELECT " + fields + " FROM " + Quote(raw) + " AS original JOIN (SELECT " + id +
                      ", unnest(" + lineage + ") AS " + lineage + projection + " FROM " + Quote(visible) +
                      ") retained ON original." + id + " = retained." + lineage, options);
}

SourcePlan BuildSource(const MeasureWindowSource &source, const vector<MeasureWindowCall> &calls,
                       const std::unordered_map<string, idx_t> &caller_order_counts,
                       idx_t index, Names &cte_names, const ParserOptions &options,
                       const Names &output_names = {}) {
    auto consumer_ctes = CurrentNativeYardstickCteBindings();
    // A stored measure's defining query does not inherit consumer CTEs.
    NativeYardstickCteBindScope defining_scope(nullptr);
    SourcePlan plan;
    plan.spec = &source;
    auto prefix = "__ys_window_source_" + std::to_string(index);
    std::unique_ptr<char, decltype(&yardstick_free)> fact_id(
        yardstick_projected_fact_id(source.relation_name.c_str()), yardstick_free);
    if (fact_id) plan.projected_fact_id = fact_id.get();
    vector<Identifier> view_aliases;
    plan.view = Query(source.clean_select_sql, options, &view_aliases);
    for (auto &entry : plan.view->cte_map.map) {
        cte_names.insert(Key(entry.first.GetIdentifierName()));
    }
    plan.base_name = prefix + "_base";
    idx_t suffix = 0;
    while (!cte_names.insert(Key(plan.base_name)).second) {
        plan.base_name = prefix + "_base_" + std::to_string(++suffix);
    }
    auto &view = plan.view->Cast<SelectNode>();
    if (view.from_table) {
        RelationQualifiers(*view.from_table, plan.qualifiers);
        // In a single-source query y and t.y must map to the same base
        // slot or a GROUP BY y will not bind a later ORDER BY t.y.
        if (view.from_table->type != TableReferenceType::JOIN && plan.qualifiers.size() == 1) {
            plan.input_qualifier = *plan.qualifiers.begin();
        }
    }
    plan.qualifiers.insert("_inner");
    plan.qualifiers.insert(Key(source.relation_name));
    plan.qualifiers.insert(Key(source.alias));
    ExpandStars(view);
    auto input_columns = InputColumns(view);
    plan.input_columns = input_columns;
    auto reserved = input_columns;
    reserved.insert(output_names.begin(), output_names.end());
    for (auto &item : view.select_list) reserved.insert(Key(item->GetName().GetIdentifierName()));
    for (auto &alias : view_aliases) reserved.insert(Key(alias.GetIdentifierName()));
    plan.lineage_name = PrivatePrefix(prefix + "_lineage", reserved);
    plan.id_name = PrivatePrefix(prefix + "_id", reserved);
    plan.column_prefix = PrivatePrefix("__ys_c", reserved);
    auto operators = MacroOperators(view);
    plan.overlapping = view.groups.grouping_sets.size() > 1 || ExpandsRows(view) || operators.expands;
    plan.empty_input = MayHaveEmptyGroup(view) ||
                       (operators.aggregate && view.groups.grouping_sets.empty());
    auto aliases = Aliases(view);
    ExpandAliases(view.where_clause, aliases, input_columns);
    for (auto &dimension : source.dimensions) {
        auto expr = Expression(dimension.second, options);
        if (expr->GetExpressionClass() == ExpressionClass::FUNCTION) {
            auto &fn = expr->Cast<FunctionExpression>();
            if (fn.FunctionName() == "struct_extract_at" && fn.GetArguments().size() == 2) {
                auto &row = fn.GetArguments()[0].GetExpression();
                if (row.GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                    auto name = Key(row.Cast<ColumnRefExpression>().GetColumnName().GetIdentifierName());
                    if (StringUtil::StartsWith(name, "__yardstick_projection") && !input_columns.count(name)) {
                        plan.projection_name = name;
                    }
                }
            }
        }
        plan.dimensions.emplace(Key(dimension.first), std::move(expr));
    }
    // Resolve output aliases before rebinding the defining query to generated
    // base columns. Keep names stable even for originally unaliased dimensions.
    for (auto &expression : view.select_list) {
        auto name = expression->GetName();
        ExpandAliases(expression, aliases, input_columns);
        expression->SetAlias(name);
    }
    for (auto &expression : view.groups.group_expressions) {
        ExpandAliases(expression, aliases, input_columns);
    }
    if (view.having) {
        ExpandAliases(view.having, aliases, input_columns);
    }
    if (view.qualify) {
        ExpandAliases(view.qualify, aliases, input_columns);
    }
    // Only a bare ORDER BY or DISTINCT ON key prefers an output alias.
    // Its defining expression still resolves names against FROM first.
    for (auto &modifier : view.modifiers) {
        if (modifier->type == ResultModifierType::ORDER_MODIFIER) {
            for (auto &order : modifier->Cast<OrderModifier>().orders) {
                ExpandAliases(order.expression, aliases, input_columns, {}, true);
            }
        } else if (modifier->type == ResultModifierType::DISTINCT_MODIFIER) {
            for (auto &expression : modifier->Cast<DistinctModifier>().distinct_on_targets) {
                ExpandAliases(expression, aliases, input_columns, {}, true);
            }
        }
    }
    // Legacy metadata stores only explicitly aliased dimensions. Recover the
    // complete dimension set from the defining projection for AT contexts.
    for (idx_t i = 0; i < view.select_list.size(); i++) {
        auto &projection = view.select_list[i];
        if (HasAggregate(projection)) {
            continue;
        }
        bool window = false;
        Walk(projection, [&](unique_ptr<ParsedExpression> &node) {
            window |= node->GetExpressionClass() == ExpressionClass::WINDOW;
            return !window;
        });
        if (window) {
            continue;
        }
        bool references_base = false;
        CapturedReferences references(plan.qualifiers, [&](unique_ptr<ParsedExpression> &) { references_base = true; });
        references.Expression(projection);
        if (references_base && plan.projection_name.empty()) {
            auto name = i < view_aliases.size() ? view_aliases[i] : projection->GetName();
            auto expression = projection->Copy();
            expression->ClearAlias();
            plan.dimensions[Key(name.GetIdentifierName())] = std::move(expression);
        }
    }
    SelectExpressions(view, [&](unique_ptr<ParsedExpression> &expression) { CollectColumns(expression, plan); });
    for (auto &dimension : plan.dimensions) {
        CollectColumns(dimension.second, plan);
    }
    bool needs_context = false;
    for (auto &call : calls) {
        NativeYardstickCteBindScope consumer_scope(consumer_ctes);
        if (call.source_key != source.key) {
            continue;
        }
        auto expression = Expression(call.expression_sql, options);
        auto order_count = caller_order_counts.at(call.marker_name);
        needs_context |= !call.modifiers.empty() || order_count != 0;
        if (order_count) {
            Walk(expression, [&](unique_ptr<ParsedExpression> &node) {
                if (node->GetExpressionClass() != ExpressionClass::FUNCTION) {
                    return true;
                }
                auto &function = node->Cast<FunctionExpression>();
                if (function.OrderBy() && function.OrderBy()->orders.size() >= order_count) {
                    auto &orders = function.OrderByMutable()->orders;
                    for (idx_t i = 0; i < order_count; i++) {
                        CollectColumns(orders[i].expression, plan, true);
                    }
                    // Only the caller's prefix uses the consumer namespace.
                    // Declaration arguments, filters and order ties retain the
                    // defining FROM namespace, even when aliases are reused.
                    orders.erase(orders.begin(), orders.begin() + order_count);
                }
                return true;
            });
        }
        CollectColumns(expression, plan);
        for (auto &modifier : call.modifiers) {
            if (modifier.type == WindowContextType::WHERE) {
                auto condition = ModifierExpression(modifier.value, options);
                NormalizeModifierReferences(condition, plan);
                CollectColumns(condition, plan);
            }
        }
    }
    auto base = make_uniq<SelectNode>();
    base->from_table = std::move(view.from_table);
    base->where_clause = std::move(view.where_clause);
    base->cte_map = std::move(view.cte_map);
    base->sample = std::move(view.sample);
    auto identity = Expression("row_number() OVER ()", options);
    identity->SetAlias(Identifier(plan.id_name));
    base->select_list.push_back(std::move(identity));
    if (!plan.projected_fact_id.empty() && !calls.empty()) {
        base->select_list.push_back(make_uniq<ColumnRefExpression>(Identifier(plan.projected_fact_id)));
    }
    for (idx_t i = 0; i < plan.columns.size(); i++) {
        auto column = plan.columns[i]->Copy();
        column->SetAlias(Identifier(plan.column_prefix + std::to_string(i)));
        base->select_list.push_back(std::move(column));
    }
    plan.base = std::move(base);
    bool grouped = source.grouped || IsGrouped(view) || operators.aggregate;
    SelectExpressions(view, [&](unique_ptr<ParsedExpression> &expression) { RebindColumns(expression, plan); });
    for (idx_t i = 0; i < view_aliases.size() && i < view.select_list.size(); i++) {
        view.select_list[i]->SetAlias(view_aliases[i]);
    }
    view.from_table = Relation(plan.base_name);
    auto lineage = Expression((grouped ? "list(" : "list_value(") + Quote(plan.id_name) + ")", options);
    lineage->SetAlias(Identifier(plan.lineage_name));
    view.select_list.push_back(std::move(lineage));
    // Plain DISTINCT and ORDER BY keep all facts. LIMIT and DISTINCT ON
    // discard occurrences, so the retained input is needed even for AT ALL.
    bool selects_rows = std::any_of(view.modifiers.begin(), view.modifiers.end(), [](const auto &modifier) {
        if (modifier->type == ResultModifierType::ORDER_MODIFIER) return false;
        return modifier->type != ResultModifierType::DISTINCT_MODIFIER ||
               !modifier->template Cast<DistinctModifier>().distinct_on_targets.empty();
    });
    bool retain = needs_context && (view.having || view.qualify || selects_rows ||
                                    !plan.projection_name.empty() || plan.overlapping);
    ReduceDistinctSource(plan.view, plan, options);
    if (retain) RetainWindowSource(plan, cte_names, options);
    return plan;
}

struct LineageInput {
    unique_ptr<TableRef> table;
    string lineage;
    ExpressionMap dimensions;
    bool found = false;
};

bool MapLineageExpression(unique_ptr<ParsedExpression> &expression, const ExpressionMap &dimensions) {
    bool mapped = true;
    Walk(expression, [&](unique_ptr<ParsedExpression> &node) {
        if (node->GetExpressionClass() == ExpressionClass::SUBQUERY ||
            node->GetExpressionClass() == ExpressionClass::WINDOW) {
            mapped = false;
            return false;
        }
        if (node->GetExpressionClass() != ExpressionClass::COLUMN_REF) return true;
        auto replacement = MappedDimension(node->Cast<ColumnRefExpression>(), dimensions);
        if (replacement) node = std::move(replacement);
        else mapped = false;
        return false;
    });
    return mapped;
}

struct LineageQuery {
    unique_ptr<QueryNode> query;
    vector<Identifier> column_aliases;
    ExpressionMap dimensions;
    bool found = false;
};

// Retain the actual input relation above a measure definition. Its projection,
// predicates, DISTINCT and row selection determine which original identities
// belong to a window frame; substituting the definition itself would lose them.
class SourceLineage {
public:
    SourceLineage(SourcePlan &plan_p, const ParserOptions &options_p, bool compiled_input_p = false)
        : plan(plan_p), options(options_p), compiled_input(compiled_input_p) {
    }

    LineageInput Table(TableRef &table, vector<QueryNode *> scopes) {
        auto alias = table.alias.GetIdentifierName();
        // Projected plans already include the input's filtering and grouping.
        bool projected = !compiled_input && StringUtil::StartsWith(plan.spec->relation_name, "__yardstick_") &&
                         ProjectedMeasureSource(table) == plan.spec->relation_name;
        if (projected && alias.empty()) alias = plan.spec->alias;
        if (projected) return FromDefinition(table, alias);
        if (table.type == TableReferenceType::BASE_TABLE) {
            auto &base = table.Cast<BaseTableRef>();
            if (alias.empty()) alias = base.Table().GetIdentifierName();
            if (base.GetQualifiedName().Schema().empty()) {
                for (idx_t i = scopes.size(); i > 0; i--) {
                    auto found = scopes[i - 1]->cte_map.map.find(base.Table());
                    if (found == scopes[i - 1]->cte_map.map.end()) continue;
                    auto visible = vector<QueryNode *>(scopes.begin(), scopes.begin() + i - 1);
                    auto query = QueryInput(found->second->query_node->Copy(), found->second->aliases, visible);
                    return FromQuery(std::move(query), table, alias);
                }
            }
            // The native binder uses a catalog key for schema-qualified
            // views. Match the same identity here, retaining the SQL alias.
            auto name = YardstickStoredRelationName(base);
            if (name.empty()) name = base.Table().GetIdentifierName();
            if (StringUtil::CIEquals(name, plan.spec->relation_name)) {
                return FromDefinition(table, alias);
            }
        } else if (table.type == TableReferenceType::SUBQUERY) {
            if (alias.empty()) alias = "__ys_window_input";
            auto query = QueryInput(table.Cast<SubqueryRef>().subquery->node->Copy(), table.column_name_alias, scopes);
            return FromQuery(std::move(query), table, alias);
        } else if (table.type == TableReferenceType::JOIN) {
            plan.input_predicates_complete = false;
            auto copy = table.Copy();
            auto &join = copy->Cast<JoinRef>();
            auto left = Table(*join.left, scopes);
            auto right = Table(*join.right, scopes);
            if (left.found && right.found) {
                throw BinderException("A measure window input must identify one contributing relation for its measure");
            }
            join.left = std::move(left.table);
            join.right = std::move(right.table);
            LineageInput input;
            input.table = std::move(copy);
            auto &contributing = left.found ? left : right;
            input.found = contributing.found;
            input.lineage = contributing.lineage;
            input.dimensions = std::move(contributing.dimensions);
            return input;
        }
        LineageInput input;
        input.table = table.Copy();
        return input;
    }

private:
    LineageInput FromDefinition(TableRef &table, const string &alias) {
        LineageInput input;
        input.table = Subquery(plan.view->Copy(), alias);
        input.table->sample = table.sample ? table.sample->Copy() : nullptr;
        input.table->column_name_alias = table.column_name_alias;
        input.lineage = Quote(alias) + "." + Quote(plan.lineage_name);
        for (auto &dimension : plan.dimensions) {
            input.dimensions.emplace(dimension.first, dimension.second->Copy());
            input.dimensions.emplace(Key(alias) + "." + dimension.first, dimension.second->Copy());
        }
        input.found = true;
        return input;
    }

    LineageInput FromQuery(LineageQuery query, TableRef &original, const string &alias) {
        LineageInput input;
        if (!query.found) {
            input.table = original.Copy();
            return input;
        }
        input.table = Subquery(std::move(query.query), alias);
        input.table->column_name_alias = std::move(query.column_aliases);
        input.table->sample = original.sample ? original.sample->Copy() : nullptr;
        input.lineage = Quote(alias) + "." + Quote(plan.lineage_name);
        for (auto &dimension : query.dimensions) {
            input.dimensions.emplace(Key(alias) + "." + dimension.first, dimension.second->Copy());
            input.dimensions.emplace(dimension.first, std::move(dimension.second));
        }
        input.found = true;
        return input;
    }

    LineageQuery QueryInput(unique_ptr<QueryNode> query, const vector<Identifier> &column_aliases,
                            vector<QueryNode *> scopes) {
        LineageQuery result;
        if (query->type != QueryNodeType::SELECT_NODE) {
            throw BinderException("Measure input lineage requires a SELECT projection");
        }
        auto &select = query->Cast<SelectNode>();
        scopes.push_back(query.get());
        ExpandStars(select, scopes);
        auto input = Table(*select.from_table, scopes);
        if (!input.found) {
            result.query = std::move(query);
            return result;
        }
        if (select.where_clause || select.qualify) {
            Names inputs;
            if (compiled_input) {
                // The private source key isn't a catalog table. The compiled
                // definition already exposes its actual output columns.
                for (auto &item : plan.view->Cast<SelectNode>().select_list) {
                    inputs.insert(Key(item->GetName().GetIdentifierName()));
                }
            } else {
                inputs = InputColumns(select, scopes);
            }
            ResolveProjectionFilters(select, inputs);
        }
        if (select.where_clause) {
            auto predicate = select.where_clause->Copy();
            if (MapLineageExpression(predicate, input.dimensions)) {
                plan.input_predicates.push_back(std::move(predicate));
            } else {
                plan.input_predicates_complete = false;
            }
        }
        for (auto &modifier : select.modifiers) {
            if (modifier->type != ResultModifierType::ORDER_MODIFIER &&
                modifier->type != ResultModifierType::DISTINCT_MODIFIER) {
                plan.input_predicates_complete = false;
            }
        }
        for (idx_t i = 0; i < select.select_list.size(); i++) {
            auto &projection = select.select_list[i];
            auto name = i < column_aliases.size() ? column_aliases[i] : projection->GetName();
            auto dimension = projection->Copy();
            dimension->ClearAlias();
            bool mapped = MapLineageExpression(dimension, input.dimensions);
            if (mapped && !HasAggregate(dimension)) {
                result.dimensions.emplace(Key(name.GetIdentifierName()), std::move(dimension));
            }
        }
        // The SELECT still needs its original aliases for GROUP BY,
        // DISTINCT ON and ORDER BY. Rename only at the relation boundary.
        result.column_aliases = column_aliases;
        bool grouped = IsGrouped(select);
        auto lineage_sql = grouped ? "flatten(list(" + input.lineage + "))" : input.lineage;
        auto lineage = Expression(lineage_sql, options);
        lineage->SetAlias(Identifier(plan.lineage_name));
        select.select_list.push_back(std::move(lineage));
        select.from_table = std::move(input.table);
        ReduceDistinctSource(query, plan, options);
        result.query = std::move(query);
        result.found = true;
        return result;
    }

    SourcePlan &plan;
    const ParserOptions &options;
    bool compiled_input;
};

bool ReplaceSource(unique_ptr<TableRef> &relation, SourcePlan &plan,
                    const vector<QueryNode *> &scopes, const ParserOptions &options) {
    if (!relation) {
        return false;
    }
    if (relation->type == TableReferenceType::JOIN) {
        auto &join = relation->Cast<JoinRef>();
        bool left = ReplaceSource(join.left, plan, scopes, options);
        bool right = ReplaceSource(join.right, plan, scopes, options);
        return left || right;
    }
    auto alias = relation->alias.GetIdentifierName();
    if (alias.empty() && relation->type == TableReferenceType::BASE_TABLE) {
        alias = relation->Cast<BaseTableRef>().Table().GetIdentifierName();
    }
    auto expected_alias = plan.spec->alias.empty() ? plan.spec->relation_name : plan.spec->alias;
    if (!StringUtil::CIEquals(alias, expected_alias)) {
        return false;
    }
    SourceLineage lineage(plan, options);
    auto input = lineage.Table(*relation, scopes);
    if (!input.found) return false;
    plan.consumer_dimensions = std::move(input.dimensions);
    relation = std::move(input.table);
    return true;
}

class WindowRewrite {
public:
    WindowRewrite(SelectNode &owner_p, vector<SourcePlan> &sources_p,
                  const vector<MeasureWindowCall> &calls_p, const ParserOptions &options_p,
                  const Names &input_columns_p,
                  const std::unordered_map<string, vector<string>> &cell_partitions_p)
        : owner(owner_p), sources(sources_p), calls(calls_p), options(options_p), grouped(IsGrouped(owner_p)),
          aliases(Aliases(owner_p)), input_columns(input_columns_p), cell_partitions(cell_partitions_p) {
    }

    unique_ptr<QueryNode> Run() {
        auto output = make_uniq<SelectNode>();
        auto projections = std::move(owner.select_list);
        auto qualify = std::move(owner.qualify);
        output->modifiers = std::move(owner.modifiers);

        if (owner.aggregate_handling == AggregateHandling::FORCE_AGGREGATES) {
            // DuckDB's GROUP BY ALL binder cannot infer groups from the new
            // list window. Infer them from the user's original projection.
            owner.aggregate_handling = AggregateHandling::STANDARD_HANDLING;
            owner.groups = GroupByNode();
            GroupingSet grouping;
            for (auto &projection : projections) {
                bool window = false;
                Walk(projection, [&](unique_ptr<ParsedExpression> &node) {
                    window |= node->GetExpressionClass() == ExpressionClass::WINDOW;
                    return !window;
                });
                if (window || HasAggregate(projection)) {
                    continue;
                }
                auto group = projection->Copy();
                group->ClearAlias();
                grouping.insert(ProjectionIndex(owner.groups.group_expressions.size()));
                owner.groups.group_expressions.push_back(std::move(group));
            }
            owner.groups.grouping_sets.push_back(std::move(grouping));
        }

        for (auto &group : owner.groups.group_expressions) {
            // SQL ordinal grouping is relative to the original projection.
            if (group->GetExpressionClass() == ExpressionClass::CONSTANT) {
                auto text = group->ToString();
                if (!text.empty() && text.find_first_not_of("0123456789") == string::npos) {
                    auto ordinal = std::stoull(text);
                    if (ordinal > 0 && ordinal <= projections.size()) {
                        group = projections[ordinal - 1]->Copy();
                        group->ClearAlias();
                    }
                }
            }
            ExpandAliases(group, aliases, input_columns);
        }
        if (owner.having) {
            ExpandAliases(owner.having, aliases, input_columns);
        }
        if (owner.where_clause) {
            ExpandAliases(owner.where_clause, aliases, input_columns);
        }
        for (auto &projection : projections) {
            auto name = projection->GetName();
            projection->ClearAlias();
            ExpandAliases(projection, aliases, input_columns);
            Rewrite(projection);
            projection->SetAlias(name);
            output->select_list.push_back(std::move(projection));
        }
        if (qualify) {
            ExpandAliases(qualify, aliases, input_columns);
            Rewrite(qualify);
            output->where_clause = std::move(qualify);
        }
        for (auto &modifier : output->modifiers) {
            if (modifier->type == ResultModifierType::ORDER_MODIFIER) {
                for (auto &order : modifier->Cast<OrderModifier>().orders) {
                    RewriteModifier(order.expression);
                }
            } else if (modifier->type == ResultModifierType::DISTINCT_MODIFIER) {
                for (auto &target : modifier->Cast<DistinctModifier>().distinct_on_targets) {
                    RewriteModifier(target);
                }
            }
        }
        output->cte_map = std::move(owner.cte_map);
        auto stage = owner.Copy();
        // Bind each SET's operands at the window output grain. Later SETs
        // can read these columns even after replacing the original filter.
        for (auto &choices : choice_layers) {
            auto next = make_uniq<SelectNode>();
            next->from_table = Subquery(std::move(stage), "__ys_window_stage");
            next->select_list.push_back(make_uniq<StarExpression>());
            for (auto &choice : choices) next->select_list.push_back(std::move(choice));
            stage = std::move(next);
        }
        output->from_table = Subquery(std::move(stage), "__ys_window_stage");
        return std::move(output);
    }

private:
    const MeasureWindowCall *Call(const ParsedExpression &expression) const {
        if (expression.GetExpressionClass() != ExpressionClass::WINDOW) {
            return nullptr;
        }
        auto &window = expression.Cast<WindowExpression>();
        for (auto &call : calls) {
            if (StringUtil::CIEquals(window.FunctionName().GetIdentifierName(), call.marker_name)) {
                return &call;
            }
        }
        return nullptr;
    }

    bool ContainsCall(unique_ptr<ParsedExpression> &expression) const {
        bool found = false;
        Walk(expression, [&](unique_ptr<ParsedExpression> &node) {
            found = found || Call(*node);
            return !found;
        });
        return found;
    }

    string Project(unique_ptr<ParsedExpression> expression) {
        auto name = "__ys_window_value_" + std::to_string(owner.select_list.size());
        expression->SetAlias(Identifier(name));
        owner.select_list.push_back(std::move(expression));
        return name;
    }

    void RewriteModifier(unique_ptr<ParsedExpression> &expression) {
        // Output aliases and ordinal references are resolved by the final query.
        if (expression->GetExpressionClass() == ExpressionClass::CONSTANT) {
            return;
        }
        if (expression->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
            auto &column = expression->Cast<ColumnRefExpression>();
            if (!column.IsQualified() && aliases.count(Key(column.GetColumnName().GetIdentifierName()))) {
                return;
            }
        }
        ExpandAliases(expression, aliases, input_columns);
        Rewrite(expression);
    }

    unique_ptr<ParsedExpression> DimensionColumn(const SourcePlan &source, const ColumnRefExpression &column) const {
        auto visible = MappedDimension(column, source.consumer_dimensions);
        if (visible) return visible;
        auto qualifier = source.spec->alias.empty() ? source.spec->relation_name : source.spec->alias;
        return MappedDimension(column, source.dimensions, qualifier);
    }

    unique_ptr<ParsedExpression> DimensionExpression(const SourcePlan &source, const string &dimension) const {
        auto expression = Expression(dimension, options);
        Walk(expression, [&](unique_ptr<ParsedExpression> &node) {
            if (node->GetExpressionClass() != ExpressionClass::COLUMN_REF) return true;
            auto replacement = DimensionColumn(source, node->Cast<ColumnRefExpression>());
            if (replacement) node = std::move(replacement);
            return false;
        });
        return expression;
    }

    string DimensionSQL(const SourcePlan &source, const string &dimension, const string &qualifier) const {
        auto expression = DimensionExpression(source, dimension);
        RebindColumns(expression, source, qualifier);
        return expression->ToString();
    }

    string Context(const SourcePlan &source, const MeasureWindowCall &call, const string &frame,
                   const string &visible_frame, const string &payload_ids = "") {
        auto frame_ids = payload_ids.empty() ? "SELECT unnest(flatten(" + Quote(frame) + "))" : payload_ids;
        struct Predicate {
            unique_ptr<ParsedExpression> expression;
            string dimension;
            string members;
            vector<string> excluded;
            vector<string> choices = {};
        };
        vector<Predicate> predicates;
        predicates.push_back({nullptr, string(), frame_ids, {}});
        for (auto &condition : source.input_predicates) {
            predicates.push_back({condition->Copy(), string(), string(), {}});
        }
        auto same_dimension = [&](const string &left, const string &right) {
            return DimensionExpression(source, left)->Equals(*DimensionExpression(source, right));
        };
        vector<string> context_dimensions;
        auto cell = cell_partitions.find(call.marker_name);
        if (cell != cell_partitions.end()) {
            context_dimensions = cell->second;
        } else {
            for (auto &dimension : source.dimensions) context_dimensions.push_back(dimension.first);
        }
        auto render = [&](const string &candidate) {
            vector<string> conditions;
            idx_t selection_index = 0;
            for (auto &predicate : predicates) {
                if (!predicate.members.empty()) {
                    if (predicate.excluded.empty()) {
                        conditions.push_back(candidate + "." + Quote(source.id_name) +
                                             " IN (" + predicate.members + ")");
                        continue;
                    }
                    auto selected = "__ys_context_selected_" + std::to_string(selection_index++);
                    vector<string> correlations;
                    for (auto &dimension : context_dimensions) {
                        bool excluded = false;
                        for (auto &removed : predicate.excluded) {
                            excluded |= same_dimension(removed, dimension);
                        }
                        if (!excluded) {
                            correlations.push_back(DimensionSQL(source, dimension, candidate) +
                                " IS NOT DISTINCT FROM " + DimensionSQL(source, dimension, selected));
                        }
                    }
                    if (correlations.empty()) continue;
                    correlations.push_back(selected + "." + Quote(source.id_name) +
                                           " IN (" + predicate.members + ")");
                    conditions.push_back("EXISTS (SELECT 1 FROM " + Quote(source.base_name) + " " + selected +
                        " WHERE " + StringUtil::Join(correlations, " AND ") + ")");
                    continue;
                }
                auto expression = predicate.expression->Copy();
                RebindColumns(expression, source, candidate);
                vector<unique_ptr<ParsedExpression>> excluded;
                for (auto &dimension : predicate.excluded) {
                    auto removed = DimensionExpression(source, dimension);
                    RebindColumns(removed, source, candidate);
                    excluded.push_back(std::move(removed));
                }
                RemoveNativeContextDimensions(expression, excluded, candidate);
                conditions.push_back("(" + expression->ToString() + ")");
            }
            return conditions.empty() ? string("true") : StringUtil::Join(conditions, " AND ");
        };
        auto remove_dimension = [&](const string &dimension) {
            for (auto predicate = predicates.begin(); predicate != predicates.end();) {
                if (!predicate->dimension.empty() && same_dimension(predicate->dimension, dimension)) {
                    predicate = predicates.erase(predicate);
                } else {
                    // Only general predicates and frame membership can be
                    // partially removed. A SET binds its entire dimension.
                    if (predicate->dimension.empty()) predicate->excluded.push_back(dimension);
                    ++predicate;
                }
            }
        };
        idx_t layer = 0;
        bool bound_choices = false;
        auto bind_choice = [&](unique_ptr<ParsedExpression> &value) {
            if (choice_layers.size() <= layer) choice_layers.emplace_back();
            bound_choices = true;
            auto name = "__ys_choice_" + std::to_string(layer) + "_" + std::to_string(choice_layers[layer].size());
            value->SetAlias(Identifier(name));
            choice_layers[layer].push_back(std::move(value));
            value = make_uniq<ColumnRefExpression>(Identifier(name), Identifier("__ys_window_stage"));
            return value->ToString();
        };
        bool frame_active = true;
        auto choice_current = [&](const string &dimension, const string &dim, const string &selected) {
            auto binding = std::find_if(predicates.begin(), predicates.end(), [&](const auto &predicate) {
                return !predicate.choices.empty() && same_dimension(predicate.dimension, dimension);
            });
            if (binding == predicates.end() && frame_active) return string();
            // A typed NULL supplies the dimension type even for an empty frame.
            auto witness = Project(Expression("(SELECT " + dim + " FROM " + Quote(source.base_name) +
                                              " " + selected + " LIMIT 0)", options));
            auto type = "__ys_window_stage." + Quote(witness);
            string domain;
            vector<string> filters;
            if (binding != predicates.end()) {
                bool null_safe = binding->expression->GetExpressionType() == ExpressionType::COMPARE_NOT_DISTINCT_FROM;
                auto values = StringUtil::Join(binding->choices, ", ");
                domain = CurrentDomainSQL(values, type, null_safe);
                filters.push_back("__ys_current_item.v " +
                    (null_safe ? "IS NOT DISTINCT FROM " + values : "IN (" + values + ")"));
            }
            // WHERE replaces the frame with a predicate domain. VISIBLE can
            // narrow either this domain or an explicit SET. Apply residual
            // filters after gathering the finite choices, in either order.
            for (auto &predicate : predicates) {
                if (!predicate.expression || !predicate.dimension.empty()) continue;
                if (std::any_of(predicate.excluded.begin(), predicate.excluded.end(),
                                [&](const auto &excluded) { return same_dimension(excluded, dimension); })) continue;
                auto condition = predicate.expression->Copy();
                RebindColumns(condition, source, selected);
                char *residual = nullptr;
                auto other = yardstick_current_choices(condition->ToString().c_str(), dim.c_str(),
                                                        selected.c_str(), type.c_str(), &residual);
                if (other) {
                    domain = domain.empty() ? string(other) : CurrentIntersectionSQL(domain, other);
                    yardstick_free_string(other);
                }
                if (residual) {
                    filters.emplace_back(residual);
                    yardstick_free_string(residual);
                }
            }
            if (domain.empty()) return type;
            for (auto &filter : filters) {
                domain = "list_filter(" + domain + ", lambda __ys_current_item: " + filter + ")";
            }
            return CurrentSingletonSQL(domain);
        };
        idx_t current_index = 0;
        auto resolve_current = [&](unique_ptr<ParsedExpression> &expression, bool bare_dimensions) {
            Walk(expression, [&](unique_ptr<ParsedExpression> &node) {
                string dimension;
                if (node->GetExpressionClass() == ExpressionClass::FUNCTION) {
                    auto &function = node->Cast<FunctionExpression>();
                    if (StringUtil::CIEquals(function.FunctionName().GetIdentifierName(), "current") &&
                        function.GetArguments().size() == 1) {
                        dimension = function.GetArguments()[0].GetExpression().ToString();
                    }
                } else if (bare_dimensions && node->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                    auto &column = node->Cast<ColumnRefExpression>();
                    if (DimensionColumn(source, column)) {
                        dimension = node->ToString();
                    }
                }
                if (dimension.empty()) {
                    return true;
                }
                auto selected = "__ys_current_context_" + std::to_string(current_index++);
                auto dim = DimensionSQL(source, dimension, selected);
                auto current = choice_current(dimension, dim, selected);
                if (current.empty()) {
                    // Without an explicit SET, read the current frame.
                    current = "(SELECT CASE WHEN count(DISTINCT " + dim +
                              ") + max(CASE WHEN " + dim + " IS NULL THEN 1 ELSE 0 END) = 1 THEN first(" + dim +
                              ") ELSE NULL END FROM " + Quote(source.base_name) + " " + selected + " WHERE " +
                              render(selected) + ")";
                }
                node = Expression(current, options);
                // WHERE binds only the snapshot. Its other references still
                // belong to the candidate scan. SET binds the whole operand.
                if (!bare_dimensions) bind_choice(node);
                return false;
            });
        };
        for (auto &modifier : call.modifiers) {
            switch (modifier.type) {
            case WindowContextType::ALL_GLOBAL:
                predicates.clear();
                frame_active = false;
                break;
            case WindowContextType::ALL:
                remove_dimension(modifier.dimension);
                break;
            case WindowContextType::SET_IN: {
                // Parsing IN ((SELECT ...)) directly produces a subquery,
                // but SET IN binds each operand as a scalar choice.
                auto list = ModifierExpression("list_value" + modifier.value, options);
                vector<unique_ptr<ParsedExpression>> operands;
                operands.push_back(DimensionExpression(source, modifier.dimension));
                vector<string> choices;
                for (auto &argument : list->Cast<FunctionExpression>().GetArgumentsMutable()) {
                    auto &value = argument.GetExpressionMutable();
                    resolve_current(value, true);
                    choices.push_back(bind_choice(value));
                    operands.push_back(std::move(value));
                }
                auto condition = make_uniq<OperatorExpression>(ExpressionType::COMPARE_IN, std::move(operands));
                remove_dimension(modifier.dimension);
                predicates.push_back({std::move(condition), modifier.dimension, string(), {},
                                      std::move(choices)});
                break;
            }
            case WindowContextType::SET: {
                auto value = ModifierExpression(modifier.value, options);
                resolve_current(value, true);
                auto choice = bind_choice(value);
                remove_dimension(modifier.dimension);
                auto dimension = DimensionExpression(source, modifier.dimension);
                auto equality = make_uniq<ComparisonExpression>(ExpressionType::COMPARE_NOT_DISTINCT_FROM,
                                                                std::move(dimension), std::move(value));
                predicates.push_back({std::move(equality), modifier.dimension, string(), {}, {choice}});
                break;
            }
            case WindowContextType::WHERE: {
                auto condition = ModifierExpression(modifier.value, options);
                resolve_current(condition, false);
                condition = DimensionExpression(source, condition->ToString());
                predicates.clear();
                frame_active = false;
                predicates.push_back({std::move(condition), string(), string(), {}});
                break;
            }
            case WindowContextType::VISIBLE: {
                for (auto &condition : source.input_predicates) {
                    predicates.push_back({condition->Copy(), string(), string(), {}});
                }
                bool mapped = source.input_predicates_complete &&
                              owner.from_table->type != TableReferenceType::JOIN;
                if (owner.where_clause) {
                    auto condition = owner.where_clause->Copy();
                    if (MapLineageExpression(condition, source.consumer_dimensions)) {
                        predicates.push_back({std::move(condition), string(), string(), {}});
                    } else mapped = false;
                }
                if (!mapped && !visible_frame.empty()) {
                    predicates.push_back({nullptr, string(),
                        "SELECT unnest(flatten(" + Quote(visible_frame) + "))", {}});
                }
                break;
            }
            }
            if (bound_choices) {
                layer++;
                bound_choices = false;
            }
        }
        return render("__ys_candidate");
    }

    void Rewrite(unique_ptr<ParsedExpression> &expression) {
        if (auto call = Call(*expression)) {
            SourcePlan *source = nullptr;
            for (auto &candidate : sources) {
                if (candidate.spec->key == call->source_key) {
                    source = &candidate;
                    break;
                }
            }
            if (!source) {
                throw InternalException("Missing source for measure window %s", call->marker_name);
            }
            auto window = expression->Copy();
            auto &list = window->Cast<WindowExpression>();
            auto measure = Expression(call->expression_sql, options);
            const auto order_count = list.ArgOrders().size();
            vector<unique_ptr<ParsedExpression>> caller_keys;
            Walk(measure, [&](unique_ptr<ParsedExpression> &node) {
                if (!caller_keys.empty() || node->GetExpressionClass() != ExpressionClass::FUNCTION) {
                    return caller_keys.empty();
                }
                auto &function = node->Cast<FunctionExpression>();
                if (order_count && function.OrderBy() && function.OrderBy()->orders.size() >= order_count) {
                    for (idx_t i = 0; i < order_count; i++) {
                        caller_keys.push_back(function.OrderBy()->orders[i].expression->Copy());
                    }
                    return false;
                }
                return true;
            });
            vector<bool> external_keys;
            vector<string> payload_fields;
            bool external_order = false;
            for (idx_t i = 0; i < caller_keys.size(); i++) {
                bool external = false;
                CapturedReferences references(source->qualifiers, [&](unique_ptr<ParsedExpression> &node) {
                    if (IsSourceReference(*node, *source, true)) {
                        return;
                    }
                    external = true;
                    auto field = "__ys_ext_" + std::to_string(payload_fields.size());
                    auto input = node->Copy();
                    ExpandAliases(input, aliases, input_columns);
                    payload_fields.push_back(Quote(field) + " := " + input->ToString());
                    node = Expression("__ys_payload." + Quote(field), options);
                });
                // Grouped consumer keys are evaluated at the window input grain.
                // Source-only keys instead remain expressions over original rows.
                auto raw_key = list.ArgOrders()[i].expression->Copy();
                ExpandAliases(raw_key, aliases, input_columns);
                if (HasAggregate(raw_key)) {
                    external = true;
                    auto field = "__ys_ext_" + std::to_string(payload_fields.size());
                    payload_fields.push_back(Quote(field) + " := " + raw_key->ToString());
                    caller_keys[i] = Expression("__ys_payload." + Quote(field), options);
                } else {
                    references.Expression(caller_keys[i]);
                }
                external_keys.push_back(external);
                external_order |= external;
            }
            vector<string> occurrence_orders;
            for (idx_t i = 0; i < caller_keys.size(); i++) {
                auto &original = list.ArgOrders()[i];
                OrderByNode order(original.type, original.null_order,
                                  Expression("__ys_key_" + std::to_string(i), options));
                occurrence_orders.push_back(order.ToString());
            }
            list.SetFunctionName("list");
            list.DistinctMutable() = false;
            list.ArgOrdersMutable().clear();
            list.GetArgumentsMutable().clear();
            auto alias = source->spec->alias.empty() ? source->spec->relation_name : source->spec->alias;
            auto lineage_sql = Quote(alias) + "." + Quote(source->lineage_name);
            if (grouped) {
                lineage_sql = "flatten(list(" + lineage_sql + "))";
            }
            auto frame_value = lineage_sql;
            if (external_order) {
                frame_value = "struct_pack(ids := " + lineage_sql + ", " +
                              StringUtil::Join(payload_fields, ", ") + ")";
            }
            list.GetArgumentsMutable().emplace_back(Expression(frame_value, options));
            if (list.Filter()) {
                ExpandAliases(list.FilterMutable(), aliases, input_columns);
            }
            for (auto &partition : list.PartitionsMutable()) {
                ExpandAliases(partition, aliases, input_columns);
            }
            for (auto &order : list.OrderByMutable()) {
                ExpandAliases(order.expression, aliases, input_columns);
            }
            if (list.StartExpr()) {
                ExpandAliases(list.StartExprMutable(), aliases, input_columns);
            }
            if (list.EndExpr()) {
                ExpandAliases(list.EndExprMutable(), aliases, input_columns);
            }
            auto frame = Project(std::move(window));
            string visible_frame;
            for (auto &modifier : call->modifiers) {
                if (modifier.type == WindowContextType::VISIBLE) {
                    auto existing = visible_frames.find(source->spec->key);
                    if (existing == visible_frames.end()) {
                        visible_frame = Project(Expression("list(" + lineage_sql + ") OVER ()", options));
                        visible_frames.emplace(source->spec->key, visible_frame);
                    } else {
                        visible_frame = existing->second;
                    }
                    break;
                }
            }
            string order_cte;
            string order_join;
            string frame_ids;
            if (external_order) {
                frame_ids = "SELECT unnest(__ys_payload.ids) FROM unnest(" + Quote(frame) +
                            ") __ys_frames(__ys_payload)";
                vector<string> key_projections;
                for (idx_t i = 0; i < caller_keys.size(); i++) {
                    RebindColumns(caller_keys[i], *source, "__ys_candidate");
                    key_projections.push_back(caller_keys[i]->ToString() + " AS __ys_key_" + std::to_string(i));
                }
                order_cte = "WITH __ys_occurrences AS MATERIALIZED (SELECT __ys_candidate." +
                            Quote(source->id_name) + ", " + StringUtil::Join(key_projections, ", ") +
                            " FROM unnest(" + Quote(frame) + ") __ys_frames(__ys_payload), " +
                            "unnest(__ys_payload.ids) __ys_ids(id) JOIN " + Quote(source->base_name) +
                            " __ys_candidate ON __ys_candidate." + Quote(source->id_name) + " = __ys_ids.id), " +
                            "__ys_order_keys AS (SELECT * FROM __ys_occurrences QUALIFY row_number() OVER " +
                            "(PARTITION BY " + Quote(source->id_name) + " ORDER BY " +
                            StringUtil::Join(occurrence_orders, ", ") + ") = 1) ";
                // Context expansion can introduce rows without frame occurrences.
                // Their joined-input keys are NULL; source keys still recompute.
                order_join = " LEFT JOIN __ys_order_keys USING (" + Quote(source->id_name) + ")";
                Walk(measure, [&](unique_ptr<ParsedExpression> &node) {
                    if (node->GetExpressionClass() != ExpressionClass::FUNCTION) {
                        return true;
                    }
                    auto &function = node->Cast<FunctionExpression>();
                    if (function.OrderBy() && function.OrderBy()->orders.size() >= order_count) {
                        for (idx_t i = 0; i < order_count; i++) {
                            if (external_keys[i]) {
                                function.OrderByMutable()->orders[i].expression =
                                    Expression("__ys_order_keys.__ys_key_" + std::to_string(i), options);
                            }
                        }
                    }
                    return true;
                });
            }
            RebindColumns(measure, *source, "__ys_candidate");
            auto candidates = Quote(source->base_name) + " __ys_candidate";
            auto restriction = " WHERE " + Context(*source, *call, frame, visible_frame, frame_ids);
            if (!source->projected_fact_id.empty()) {
                // Different grouping sets can put the same fact in several
                // frame rows. After testing membership, keep the occurrence
                // that sorts first under the caller's argument ordering.
                string keys;
                if (order_count) {
                    Walk(measure, [&](unique_ptr<ParsedExpression> &node) {
                        if (node->GetExpressionClass() != ExpressionClass::FUNCTION) return true;
                        auto &fn = node->Cast<FunctionExpression>();
                        if (!fn.OrderBy() || fn.OrderBy()->orders.size() < order_count) return true;
                        bool project = keys.empty();
                        for (idx_t i = 0; i < order_count; i++) {
                            auto &order = fn.OrderByMutable()->orders[i];
                            auto name = "__ys_key_" + std::to_string(i);
                            if (project) keys += ", " + order.expression->ToString() + " AS " + name;
                            order.expression = Expression("__ys_candidate." + name, options);
                        }
                        return true;
                    });
                }
                auto order = keys.empty() ? "" : " ORDER BY " + StringUtil::Join(occurrence_orders, ", ");
                candidates = "(SELECT DISTINCT ON (" + Quote(source->projected_fact_id) + ") * FROM (SELECT " +
                             "__ys_candidate.*" + keys + " FROM " + candidates + order_join + restriction +
                             ") occurrences" + order + ") __ys_candidate";
            } else {
                candidates += order_join + restriction;
            }
            expression = Expression("(" + order_cte + "SELECT " + measure->ToString() + " FROM " +
                                    candidates + ")", options);
            return;
        }
        if (!ContainsCall(expression)) {
            auto name = Project(std::move(expression));
            expression = make_uniq<ColumnRefExpression>(Identifier(name));
            return;
        }
        ParsedExpressionIterator::EnumerateChildren(*expression, [&](unique_ptr<ParsedExpression> &child) {
            Rewrite(child);
        });
    }

    SelectNode &owner;
    vector<SourcePlan> &sources;
    const vector<MeasureWindowCall> &calls;
    const ParserOptions &options;
    bool grouped;
    ExpressionMap aliases;
    Names input_columns;
    vector<vector<unique_ptr<ParsedExpression>>> choice_layers;
    std::unordered_map<string, string> visible_frames;
    const std::unordered_map<string, vector<string>> &cell_partitions;
};

} // namespace

void ExpandNativeMeasureProjectionStars(SelectNode &select, const vector<QueryNode *> &scopes) {
    ExpandStars(select, scopes);
}

string PrepareMeasureReplay(SelectNode &select, const LogicalOperator &bound, bool &expands_rows,
                            bool &has_aggregate, bool &needs_projection) {
    auto &options = *CurrentNativeYardstickParserOptions();
    if (!select.from_table || select.from_table->type == TableReferenceType::EMPTY_FROM) {
        // A SELECT without FROM starts with one input. Keep that input
        // distinct from the output of an aggregate over zero surviving rows.
        string name = "__yardstick_singleton";
        auto sql = Key(select.ToString());
        while (StringUtil::Contains(sql, name)) name += "_";
        select.from_table = Subquery(Query("SELECT 1 AS " + name, options), name);
    }
    if (select.where_clause || select.qualify) {
        ResolveProjectionFilters(select, InputColumns(select));
    }
    auto operators = BoundProjectionOperators(select, bound);
    expands_rows = ExpandsRows(select) || operators.expands;
    has_aggregate |= operators.aggregate;
    needs_projection |= operators.window;
    if (!operators.expands_before_group) return "";

    // GROUP BY UNNEST expands its input before evaluating aggregate
    // arguments. Use the same pre-expansion identities as a window frame.
    MeasureWindowSource source {"", "", "", select.ToString()};
    Names reserved;
    auto plan = BuildSource(source, {}, {}, 0, reserved, options);
    auto facts = YardstickParseExpressionList("struct_pack(*COLUMNS(*)) AS fact", options);
    plan.base->Cast<SelectNode>().select_list.push_back(std::move(facts[0]));
    auto lineage = Quote(plan.lineage_name);
    auto id = Quote(plan.id_name);
    return "WITH " + Quote(plan.base_name) + " AS MATERIALIZED (" + plan.base->ToString() +
           ") SELECT original.fact, original." + id + " AS fact_id, retained.projection FROM " +
           Quote(plan.base_name) + " original JOIN (SELECT unnest(" + lineage + ") AS fact_id, " +
           "struct_pack(*COLUMNS(* EXCLUDE (" + lineage + "))) AS projection FROM (" + plan.view->ToString() +
           ")) retained ON original." + id + " = retained.fact_id";
}

// Implicit grouping needs to distinguish scalar from aggregate macro calls
// before the other SELECT items (including bare measures) can bind.
void InspectMeasureMacro(const SelectNode &select, unique_ptr<ParsedExpression> &item,
                         bool &aggregate, bool &window) {
    if (!ContainsMacro(item)) return;
    auto probe = select.Copy();
    auto &layout = probe->Cast<SelectNode>();
    layout.select_list.clear();
    // A macro may refer to an earlier alias whose measure expression
    // cannot bind until lowering. Supply the name without importing its
    // operators (or side effects) into the macro's plan.
    for (auto &projection : select.select_list) {
        if (&projection == &item) break;
        if (!projection->HasAlias()) continue;
        auto placeholder = ConstantExpression::FromValue(Value());
        placeholder->SetAlias(projection->GetAlias());
        layout.select_list.push_back(std::move(placeholder));
    }
    layout.select_list.push_back(item->Copy());
    layout.groups = GroupByNode();
    layout.aggregate_handling = AggregateHandling::STANDARD_HANDLING;
    layout.where_clause.reset();
    layout.having.reset();
    layout.qualify.reset();
    layout.modifiers.clear();
    try {
        auto bound = BindNativeYardstickProbe(*probe);
        auto operators = BoundProjectionOperators(layout, *bound.plan);
        aggregate |= operators.aggregate;
        window |= operators.window;
    } catch (const BinderException &) {
        // A dependent alias or measure input may not bind in isolation.
        // Leave that diagnostic to the complete projection.
    }
}

static bool IsDeclaration(const ParsedExpression &item) {
    return item.GetExpressionClass() == ExpressionClass::FUNCTION &&
           item.Cast<FunctionExpression>().FunctionName() == "__yardstick_measure";
}

// Expanding a SELECT alias inside a lambda can introduce a column whose
// name is bound by that lambda. Rename only the conflicting parameters.
static void AvoidAliasCapture(LambdaExpression &lambda, const ExpressionMap &aliases, const SelectNode &select) {
    Names parameters;
    if (!AddYardstickLambdaBindings(lambda, parameters)) return;
    Names conflicts;
    Walk(lambda.RightMutable(), [&](unique_ptr<ParsedExpression> &node) {
        if (node->GetExpressionClass() != ExpressionClass::COLUMN_REF) return true;
        auto &column = node->Cast<ColumnRefExpression>();
        auto key = Key(column.ColumnNames().front().GetIdentifierName());
        if (column.IsQualified() || parameters.count(key) || !aliases.count(key)) return false;
        auto value = aliases.at(key)->Copy();
        Walk(value, [&](unique_ptr<ParsedExpression> &input) {
            if (input->GetExpressionClass() != ExpressionClass::COLUMN_REF) return true;
            auto root = Key(input->Cast<ColumnRefExpression>().ColumnNames().front().GetIdentifierName());
            if (parameters.count(root)) conflicts.insert(root);
            return false;
        });
        return false;
    });
    if (conflicts.empty()) return;
    auto source = Key(select.ToString());
    string fresh = "__yardstick_lambda";
    for (auto &parameter : conflicts) {
        while (StringUtil::Contains(source, fresh)) fresh += "_";
        auto rename = [&](unique_ptr<ParsedExpression> &node) {
            if (node->GetExpressionClass() != ExpressionClass::COLUMN_REF) return true;
            auto &root = node->Cast<ColumnRefExpression>().ColumnNamesMutable().front();
            if (Key(root.GetIdentifierName()) == parameter) root = Identifier(fresh);
            return false;
        };
        Walk(lambda.LeftMutable(), rename);
        Walk(lambda.RightMutable(), rename);
        fresh += "_";
    }
}

// Metadata and sibling decorations must both see the same row expressions.
// DuckDB resolves an unqualified name against FROM before earlier SELECT aliases.
bool ExpandDeclarationDimensions(SelectNode &select) {
    bool changed = ExpandStars(select);
    ExpressionMap aliases;
    Names inputs;
    bool inspected = false;
    for (auto &item : select.select_list) {
        if (IsDeclaration(*item)) continue;
        auto name = item->GetName();
        bool expanded = false;
        if (!aliases.empty()) {
            Walk(item, [&](unique_ptr<ParsedExpression> &node) {
                if (node->GetExpressionClass() == ExpressionClass::LAMBDA) {
                    AvoidAliasCapture(node->Cast<LambdaExpression>(), aliases, select);
                }
                if (node->GetExpressionClass() != ExpressionClass::COLUMN_REF) return true;
                auto &column = node->Cast<ColumnRefExpression>();
                if (column.IsQualified()) return false;
                auto key = Key(column.GetColumnName().GetIdentifierName());
                auto match = aliases.find(key);
                if (match == aliases.end()) return false;
                if (!inspected) {
                    inputs = InputColumns(select);
                    inspected = true;
                }
                if (inputs.count(key)) return false;
                auto alias = node->GetAlias();
                node = match->second->Copy();
                node->SetAlias(alias);
                expanded = true;
                return false;
            });
        }
        if (expanded) {
            item->SetAlias(name);
            changed = true;
        }
        if (item->HasAlias()) {
            auto expression = item->Copy();
            expression->ClearAlias();
            aliases[Key(name.GetIdentifierName())] = std::move(expression);
        }
    }
    return changed;
}

void VisitDeclarationCaptures(unique_ptr<ParsedExpression> &expression, const TableRef *input,
                              const std::function<void(ParsedExpression &)> &visit, bool include_measure_calls) {
    Names qualifiers;
    if (input) RelationQualifiers(*input, qualifiers);
    CapturedReferences references(qualifiers, [&](unique_ptr<ParsedExpression> &node) { visit(*node); },
                                  include_measure_calls);
    references.Expression(expression);
}

string DeclarationMeasureSource(TableRef &ref) {
    auto source = ProjectedMeasureSource(ref);
    if (!source.empty() || ref.type != TableReferenceType::BASE_TABLE) return source;
    auto &base = ref.Cast<BaseTableRef>();
    // A local CTE can shadow a measure view with ordinary columns.
    if (base.GetQualifiedName().Schema().empty()) {
        if (auto scopes = CurrentNativeYardstickCteBindings()) {
            for (auto &scope : *scopes) {
                if (scope->cte_map.map.find(base.Table()) != scope->cte_map.map.end()) return "";
            }
        }
    }
    source = YardstickStoredRelationName(base);
    return source.empty() ? base.Table().GetIdentifierName() : source;
}

static bool JoinedDeclarationMeasure(TableRef &input, const vector<Identifier> &names) {
    if (input.type == TableReferenceType::JOIN) {
        auto &join = input.Cast<JoinRef>();
        return JoinedDeclarationMeasure(*join.left, names) || JoinedDeclarationMeasure(*join.right, names);
    }
    if (names.size() > 1) {
        Names qualifiers;
        RelationQualifiers(input, qualifiers);
        if (!qualifiers.count(Key(names[names.size() - 2].GetIdentifierName()))) return false;
    }
    auto source = DeclarationMeasureSource(input);
    return !source.empty() && yardstick_is_measure_column(source.c_str(), names.back().GetIdentifierName().c_str());
}

static void FilterAggregateInput(FunctionExpression &function, const string &flag) {
    auto &filter = function.FilterMutable();
    unique_ptr<ParsedExpression> predicate = make_uniq<ColumnRefExpression>(Identifier(flag));
    if (filter) {
        predicate = make_uniq<ConjunctionExpression>(ExpressionType::CONJUNCTION_AND,
                                                     std::move(predicate), std::move(filter));
    }
    filter = std::move(predicate);
}

// Inherited formulas aggregate the underlying facts. Aggregates written in
// this SELECT instead consume each exposed input row once, including computed
// columns. Keep these namespaces distinct even when the names coincide.
bool BindLocalDeclarationAggregate(unique_ptr<ParsedExpression> &expression, const SelectNode &projection,
                                   const string &source, const string &prefix, bool union_row,
                                   const ParsedExpression *declaration, bool *requires_inner_alias) {
    auto &input = *projection.from_table;
    Names qualifiers;
    RelationQualifiers(input, qualifiers);
    bool changed = false;
    Names inputs;
    bool inspected = false;
    auto has_input = [&](const Identifier &column) {
        if (!inspected) {
            inputs = InputColumns(projection);
            inspected = true;
        }
        return inputs.count(Key(column.GetIdentifierName()));
    };
    auto protect_input = [&](unique_ptr<ParsedExpression> &value, const ReferenceScope &scope) {
        if (scope.local_qualifiers.count("_inner") || scope.lambda_parameters.count("_inner")) {
            throw BinderException("Conflicting recomputation alias in AS MEASURE input");
        }
        BindDeclarationDimension(value, projection);
        if (requires_inner_alias) *requires_inner_alias = true;
    };
    if (declaration) {
        // Earlier dimension aliases are visible inside ordinary aggregates.
        // Expand only aliases that DuckDB cannot resolve against FROM.
        ExpressionMap aliases;
        for (auto &item : projection.select_list) {
            if (item.get() == declaration) break;
            if (!item->HasAlias() || IsDeclaration(*item) || has_input(item->GetAlias())) continue;
            auto value = item->Copy();
            value->ClearAlias();
            aliases[Key(item->GetAlias().GetIdentifierName())] = std::move(value);
        }
        if (!aliases.empty()) {
            CapturedReferences substitute(qualifiers, [&](unique_ptr<ParsedExpression> &node, const ReferenceScope &scope) {
                auto &column = node->Cast<ColumnRefExpression>();
                if (column.IsQualified()) return;
                auto match = aliases.find(Key(column.GetColumnName().GetIdentifierName()));
                if (match == aliases.end()) return;
                node = match->second->Copy();
                if (!scope.local_columns.empty() || !scope.aliases.empty() || !scope.lambda_parameters.empty()) {
                    protect_input(node, scope);
                }
                changed = true;
            });
            substitute.Expression(expression);
        }
    }
    // Static field access on a relation has the same input semantics as
    // alias.column. A whole relation also contains its virtual measure slots.
    auto row_alias = [&](const Identifier &name) {
        auto key = Key(name.GetIdentifierName());
        return qualifiers.count(key) && !has_input(name);
    };
    if (!source.empty()) {
        Walk(expression, [&](unique_ptr<ParsedExpression> &node) {
            string field;
            auto row = NativeRowReference(*node, field);
            if (!row || field.empty() || !row_alias(row->GetColumnName())) return true;
            auto ref = make_uniq<ColumnRefExpression>(Identifier(field), row->GetColumnName());
            ref->SetAlias(node->GetAlias());
            node = std::move(ref);
            changed = true;
            return false;
        });
    }
    CapturedReferences references(qualifiers, [&](unique_ptr<ParsedExpression> &node, const ReferenceScope &scope) {
        auto &names = node->Cast<ColumnRefExpression>().ColumnNamesMutable();
        if (!source.empty() && names.size() == 1 && row_alias(names.front())) {
            std::unique_ptr<char, decltype(&yardstick_free)> view(yardstick_measure_query(source.c_str()),
                                                                 yardstick_free);
            if (view) throw BinderException("A row containing measures cannot be used as a declaration input. "
                                            "Select individual ordinary columns instead.");
        }
        // Recomputing over a derived row source hides its original alias.
        // A struct field such as detail.amount keeps its column root.
        bool joined = input.type == TableReferenceType::JOIN;
        bool inner = names.size() >= 2 && names.front() == "_inner" && !qualifiers.count("_inner");
        if (declaration && !inner && names.size() > 1 &&
            (!scope.local_columns.empty() || !scope.aliases.empty() || !scope.lambda_parameters.empty())) {
            // Removing a qualifier in a nested expression could rebind its
            // input to a local column. Resolve it against the declaring FROM.
            protect_input(node, scope);
            inner = true;
            changed = true;
        }
        if (names.size() > 1 && !joined && !inner) {
            auto probe = make_uniq<SelectNode>();
            probe->from_table = input.Copy();
            probe->select_list.push_back(node->Copy());
            auto bound = BindNativeYardstickProbe(*probe);
            // DuckDB resolves table names before struct fields and records
            // each trailing field as a STRUCT_EXTRACT. Never search the path
            // for a qualifier: a later field may have the table's name.
            auto &columns = bound.extra_info.original_expressions;
            if (columns.size() != 1) throw BinderException("Cannot resolve declaration input %s", node->ToString());
            auto root = columns.front().get();
            idx_t depth = 0;
            while (root->GetExpressionType() == ExpressionType::STRUCT_EXTRACT) {
                root = root->Cast<OperatorExpression>().GetChildren().front().get();
                depth++;
            }
            if (depth + 1 < names.size() && root->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
                names.erase(names.begin(), names.end() - depth - 1);
                changed = true;
            }
        }
        auto &column = inner ? names[1] : names.front();
        // A sibling is never an aggregate input. Resolve a colliding name
        // against FROM alone, before a virtual SELECT slot can capture it.
        auto sibling = names.size() == 1 && std::any_of(projection.select_list.begin(), projection.select_list.end(),
                [&](const unique_ptr<ParsedExpression> &item) {
                    return IsDeclaration(*item) && item->GetAlias() == column;
                });
        if ((joined && JoinedDeclarationMeasure(input, names)) ||
            (sibling && !has_input(column)) ||
            (!source.empty() && yardstick_is_measure_column(source.c_str(), column.GetIdentifierName().c_str()))) {
            if (union_row) throw BinderException("Measure UNION branches cannot project or filter on inherited measures. "
                                                 "Evaluate them in a separate SELECT first.");
            throw BinderException("A bare measure cannot be used as an aggregate or window input. "
                                  "Evaluate it in a separate SELECT first.");
        }
        if (declaration && !inner && names.size() == 1 && !has_input(column)) {
            // A missing name must not become a correlated caller reference.
            // Let the binder decide whether this is a virtual column such as rowid.
            SelectNode probe;
            probe.from_table = input.Copy();
            probe.select_list.push_back(node->Copy());
            BindNativeYardstickProbe(probe);
        }
        if (!prefix.empty()) {
            column = Identifier(prefix + "_column_" + column.GetIdentifierName());
        }
    });
    references.Expression(expression);
    if (prefix.empty()) return changed;
    FilterAggregateInput(expression->Cast<FunctionExpression>(), prefix + "_once");
    return true;
}

// A grand total over no inputs has a visible row but no contributing fact.
// Filter inherited leaves so COUNT(*) and aggregates of constants ignore
// a missing payload. Preserve scalar SQL and AT suffixes around the leaves.
string FilterProjectedFacts(const string &formula, const string &present) {
    if (present.empty()) return formula;
    const string prefix = "SELECT ";
    const auto &options = *CurrentNativeYardstickParserOptions();
    Parser parser(options);
    string sql = prefix + formula;
    if (!ParseNativeYardstickQuery(sql, parser)) {
        throw ParserException("Cannot identify aggregates in projected measure");
    }
    auto &select = parser.statements[0]->Cast<SelectStatement>().node->Cast<SelectNode>();
    vector<pair<QueryLocation, string>> edits;
    Walk(select.select_list[0], [&](unique_ptr<ParsedExpression> &node) {
        if (node->GetExpressionClass() != ExpressionClass::FUNCTION) return true;
        auto &function = node->Cast<FunctionExpression>();
        if (function.FunctionName() == "aggregate" || !IsYardstickAggregate(function)) return true;
        auto location = node->GetQueryLocation();
        if (!location.IsValid() || location.Start() < prefix.size() || location.End() > sql.size()) {
            throw ParserException("Missing projected aggregate location");
        }
        FilterAggregateInput(function, present);
        edits.emplace_back(location, function.ToString());
        return false;
    });
    std::sort(edits.begin(), edits.end(), [](const auto &a, const auto &b) { return a.first.Start() > b.first.Start(); });
    for (auto &edit : edits) sql.replace(edit.first.Start(), edit.first.length, edit.second);
    return sql.substr(prefix.size());
}

namespace {
bool MayHaveEmptyGroup(SelectNode &select) {
    auto &sets = select.groups.grouping_sets;
    if (sets.empty()) return select.groups.group_expressions.empty() && IsGrouped(select);
    return std::any_of(sets.begin(), sets.end(), [](const GroupingSet &set) { return set.empty(); });
}

bool ExpandsRows(SelectNode &select) {
    bool expands = false;
    // Sort and DISTINCT ON keys can be hidden projection expressions.
    SelectExpressions(select, [&](unique_ptr<ParsedExpression> &projection) {
        Walk(projection, [&](unique_ptr<ParsedExpression> &node) {
            if (node->GetExpressionClass() == ExpressionClass::FUNCTION) {
                auto &name = node->Cast<FunctionExpression>().FunctionName();
                expands |= name == "unnest" || name == "unlist";
            }
            return !expands;
        });
    });
    return expands;
}

// Resolve projected expressions and all row-selection clauses with the same
// aliases and grouping as the physical declaration, before adding lineage.
void ResolveInheritedMeasureClauses(SelectNode &select, const ParserOptions &options) {
    auto expanded = yardstick_expand_inherited_projection(select.ToString().c_str());
    string sql = expanded.expanded_sql ? expanded.expanded_sql : "";
    string error = expanded.error ? expanded.error : "";
    yardstick_free_aggregate_result(expanded);
    if (!error.empty()) throw BinderException(error);
    if (sql.empty()) return;
    auto lowered = Query(sql, options);
    auto &resolved = lowered->Cast<SelectNode>();
    if (resolved.select_list.size() != select.select_list.size()) {
        throw BinderException("Inherited measure expansion changed the projection width");
    }
    select.select_list = std::move(resolved.select_list);
    select.where_clause = std::move(resolved.where_clause);
    select.qualify = std::move(resolved.qualify);
    // GROUP BY ALL becomes an explicit key list for correlated subqueries.
    select.groups = std::move(resolved.groups);
    select.aggregate_handling = resolved.aggregate_handling;
    select.having = std::move(resolved.having);
    select.modifiers = std::move(resolved.modifiers);
}

// Build the row source for a measure passed through a projection. Only rows
// whose identities survive DISTINCT, filters, grouping and limits contribute.
// Keep the payload (including unprojected aggregate arguments) on the base
// side of the join so it cannot change grouping or duplicate elimination.
string ProjectMeasureRows(const string &source, const string &definition, SelectNode &select,
                          const vector<Identifier> &aliases, const string &relation_key,
                          DeclarationInput *declaration = nullptr, const vector<QueryNode *> &scopes = {},
                          unique_ptr<TableRef> *joined_source = nullptr) {
    auto &options = *CurrentNativeYardstickParserOptions();
    ExpandStars(select);
    MeasureWindowSource spec {source, source, source, definition};
    Names reserved;
    Names exposed;
    for (auto &alias : aliases) exposed.insert(Key(alias.GetIdentifierName()));
    for (auto &item : select.select_list) exposed.insert(Key(item->GetName().GetIdentifierName()));
    auto plan = BuildSource(spec, {}, {}, 0, reserved, options, exposed);
    exposed.insert(plan.input_columns.begin(), plan.input_columns.end());
    auto key = PrivatePrefix(relation_key, exposed);
    if (declaration) declaration->prefix = key;
    vector<string> names, expressions, dimensions, projection;
    vector<pair<Identifier, Identifier>> renames;
    vector<idx_t> measure_positions;
    vector<string> keys;
    // Use the same positional rename and duplicate suffixes as DuckDB's
    // subquery binding. The retained rows and their metadata must agree.
    vector<Identifier> output_names;
    for (auto &expr : select.select_list) output_names.push_back(expr->GetName());
    output_names = BindContext::AliasColumnNames(Identifier(key), output_names, aliases);
    Names owners;
    auto &contributor = joined_source ? *joined_source : select.from_table;
    RelationQualifiers(*contributor, owners);
    bool found = declaration && declaration->inherits_formula;
    for (idx_t i = 0; i < select.select_list.size(); i++) {
        auto &expr = *select.select_list[i];
        auto name = output_names[i].GetIdentifierName();
        names.push_back(name);
        if (declaration && expr.GetExpressionClass() == ExpressionClass::FUNCTION &&
            expr.Cast<FunctionExpression>().FunctionName() == "__yardstick_measure") {
            auto placeholder = ConstantExpression::FromValue(Value());
            placeholder->SetAlias(Identifier(name));
            select.select_list[i] = std::move(placeholder);
            projection.push_back("NULL AS " + Quote(name));
            continue;
        }
        auto *reference = &expr;
        if (expr.GetExpressionClass() == ExpressionClass::FUNCTION) {
            auto &fn = expr.Cast<FunctionExpression>();
            if (fn.FunctionName() == "any_value" && fn.GetArguments().size() == 1) {
                reference = fn.GetArgumentsMutable()[0].GetExpressionMutable().get();
            }
        }
        if (reference->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
            auto &parts = reference->Cast<ColumnRefExpression>().ColumnNamesMutable();
            auto column = parts.back().GetIdentifierName();
            // The last name of a struct path is a field, not an output
            // column of the source, even when a measure shares that name.
            bool direct = parts.size() == 1 || owners.count(Key(parts[parts.size() - 2].GetIdentifierName()));
            if (direct && parts.size() > 2) {
                // For s.s.m, even the penultimate name may be both a field
                // and a relation. Let the binder distinguish field extraction
                // from a catalog-qualified reference to the source column.
                auto probe = make_uniq<SelectNode>();
                probe->from_table = select.from_table->Copy();
                probe->select_list.push_back(reference->Copy());
                auto bound = BindNativeYardstickProbe(*probe, scopes);
                direct = bound.plan->type == LogicalOperatorType::LOGICAL_PROJECTION &&
                         bound.plan->expressions[0]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF;
                // Retained rows are read through a subquery with only the
                // visible relation name, not the original catalog/schema.
                if (direct) parts.erase(parts.begin(), parts.end() - 2);
            }
            if (direct && yardstick_is_measure_column(source.c_str(), column.c_str())) {
                if (declaration) {
                    std::unique_ptr<char, decltype(&yardstick_free)> formula(
                        yardstick_measure_formula(source.c_str(), column.c_str()), yardstick_free);
                    declaration->projected.emplace_back(name, formula.get());
                }
                measure_positions.push_back(i);
                expressions.push_back(column);
                projection.push_back("NULL AS " + Quote(name));
                found = true;
                continue;
            }
            if (direct && column != name) renames.emplace_back(Identifier(column), Identifier(name));
        }
        auto field = key + "_d" + std::to_string(i);
        keys.push_back(Quote(field));
        expressions.push_back(field);
        dimensions.push_back("retained." + Quote(name) + " AS " + Quote(field));
        projection.push_back(Quote(field) + " AS " + Quote(name));
    }
    if (!found) return "";
    if (declaration) ResolveInheritedMeasureClauses(select, options);
    if (!measure_positions.empty() && IsGrouped(select)) {
        // An enclosing declaration can inspect this CTE before the grouped
        // SELECT has been lowered to ANY_VALUE placeholders.
        for (auto position : measure_positions) {
            auto &item = select.select_list[position];
            if (item->GetExpressionClass() != ExpressionClass::COLUMN_REF) continue;
            auto name = item->GetName();
            item = ConstantExpression::FromValue(Value());
            item->SetAlias(name);
        }
    }
    auto &base = plan.base->Cast<SelectNode>();
    base.select_list.push_back(make_uniq<StarExpression>());
    auto id = Quote(plan.id_name);
    auto retained_id = "retained." + id;
    bool overlapping = plan.overlapping;
    bool expands = ExpandsRows(select) || MacroOperators(select, scopes).expands;
    bool empty_input = plan.empty_input;
    string present = empty_input || MayHaveEmptyGroup(select) ? key + "_present" : "";
    if (declaration) {
        declaration->renames = renames;
        declaration->fact_present = present;
        for (auto &measure : declaration->projected) {
            measure.second = FilterProjectedFacts(RemapMeasureDimensions(measure.second, renames), present);
        }
    }
    if (declaration && declaration->local_aggregate) {
        if (overlapping || !plan.projected_fact_id.empty()) {
            throw BinderException("Cannot mix local aggregates and inherited measures over overlapping grouping sets "
                                  "or expanded rows");
        }
        // Carry each exposed row with its contributing identities through
        // the projection, including grouping, DISTINCT and row selection.
        // Only its first identity contributes to local aggregate leaves.
        auto lineage = Quote(plan.lineage_name);
        auto once = Quote(key + "_once");
        string fields = "fact_id := __ys_id, " + once + " := __ys_index = 1";
        dimensions.push_back(retained_id + "." + once + " AS " + once);
        for (auto &projection : plan.view->Cast<SelectNode>().select_list) {
            auto name = projection->GetName().GetIdentifierName();
            if (name != plan.lineage_name && !yardstick_is_measure_column(source.c_str(), name.c_str())) {
                auto field = Quote(key + "_column_" + name);
                fields += ", " + field + " := exposed." + Quote(name);
                dimensions.push_back(retained_id + "." + field + " AS " + field);
            }
        }
        auto identities = empty_input ? "coalesce(nullif(" + lineage + ", []), [NULL])" : lineage;
        plan.view = Query("SELECT * REPLACE (list_transform(" + identities +
                          ", lambda __ys_id, __ys_index : struct_pack(" + fields + ")) AS " + lineage +
                          ") FROM (" + plan.view->ToString() + ") exposed", options);
        retained_id += ".fact_id";
    }
    auto alias = contributor->alias;
    if (alias.empty() && contributor->type == TableReferenceType::BASE_TABLE) {
        alias = contributor->Cast<BaseTableRef>().Table();
    }
    auto sample = std::move(contributor->sample);
    contributor = Relation(source);
    contributor->alias = alias;
    contributor->sample = std::move(sample);
    // This projection already has its immediate input compiled into plan.
    // Resolve that private relation directly, without re-entering a same-name CTE.
    auto input = Subquery(select.Copy(), "retained");
    input->column_name_alias = output_names;
    auto lineage = SourceLineage(plan, options, true).Table(*input, {});
    if (!lineage.found) throw BinderException("Unable to determine rows for %s", source);
    // Only FROM has been compiled away. Predicates can still read sibling
    // CTEs. Keep nested WITH scopes separate so shadowed names stay local.
    bool nested = select.where_clause && select.where_clause->HasSubquery();
    SelectExpressions(select, [&](unique_ptr<ParsedExpression> &expr) { nested |= expr->HasSubquery(); });
    if (nested) {
        for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
            if (*it == &select || (*it)->cte_map.map.empty()) continue;
            auto wrapper = make_uniq<SelectNode>();
            wrapper->select_list.push_back(make_uniq<StarExpression>());
            wrapper->from_table = std::move(lineage.table);
            for (auto &entry : (*it)->cte_map.map) wrapper->cte_map.map.insert(entry.first, entry.second->Copy());
            lineage.table = Subquery(std::move(wrapper), "retained");
        }
    }
    vector<string> internal {Quote(plan.id_name)};
    for (idx_t i = 0; i < plan.columns.size(); i++) internal.push_back(Quote(plan.column_prefix + std::to_string(i)));
    auto visible_id = Quote(key + "_visible");
    auto fact_id = plan.projected_fact_id;
    string rows = "WITH " + Quote(plan.base_name) + " AS MATERIALIZED (" + base.ToString() +
        ") SELECT payload.* EXCLUDE (" + StringUtil::Join(internal, ", ") + ")";
    if (!dimensions.empty()) rows += ", " + StringUtil::Join(dimensions, ", ");
    if (fact_id.empty() && (joined_source || select.groups.grouping_sets.size() > 1 || overlapping || expands)) {
        fact_id = key + "_fact";
        rows += ", payload." + id + " AS " + Quote(fact_id);
    }
    rows += ", retained." + visible_id;
    auto identities = lineage.lineage;
    if (!present.empty()) {
        rows += ", payload." + id + " IS NOT NULL AS " + Quote(present);
        identities = "coalesce(nullif(" + identities + ", []), [NULL])";
    }
    rows += " FROM " + Quote(plan.base_name) + " payload " + (present.empty() ? "" : "RIGHT ") +
            "JOIN (SELECT *, row_number() OVER () AS " + visible_id + ", unnest(" + identities +
            ") AS " + id + " FROM " + lineage.table->ToString() + ") retained ON payload." + id + " = " + retained_id;
    bool volatile_projection = NativeReplayIsVolatile(*Query(rows, options));
    auto clean = "SELECT " + StringUtil::Join(projection, ", ") + " FROM (" + rows + ")";
    // The flattened payload feeds scalar aggregation. The defining projection
    // must instead have one output per row before UNNEST, even if two groups
    // expose the same dimensions. Windows and subsequent LIMITs use this grain.
    keys.push_back(visible_id);
    clean += " GROUP BY " + StringUtil::Join(keys, ", ") + " ORDER BY " + visible_id + " ASC";
    if (declaration) {
        if (volatile_projection) throw BinderException("Cannot replay a volatile measure projection");
        declaration->fact_id = fact_id;
        return clean;
    }
    vector<string> remapped(names.size());
    vector<const char *> formulas(names.size(), nullptr);
    if (!renames.empty() || !present.empty()) {
        for (auto position : measure_positions) {
            std::unique_ptr<char, decltype(&yardstick_free)> formula(
                yardstick_measure_formula(source.c_str(), expressions[position].c_str()), yardstick_free);
            if (!formula) continue;
            remapped[position] = FilterProjectedFacts(RemapMeasureDimensions(formula.get(), renames), present);
            formulas[position] = remapped[position].c_str();
        }
    }
    vector<const char *> columns, values;
    for (auto &name : names) columns.push_back(name.c_str());
    for (auto &expression : expressions) values.push_back(expression.c_str());
    yardstick_project_measure_view(source.c_str(), relation_key.c_str(), rows.c_str(), clean.c_str(),
                                   columns.data(), values.data(), formulas.data(), columns.size(), fact_id.c_str(),
                                   volatile_projection);
    return relation_key;
}

string ProjectSource(TableRef &ref, vector<QueryNode *> scopes, std::unordered_map<string, string> &cache) {
    unique_ptr<QueryNode> query;
    unique_ptr<SelectNode> earlier_ctes;
    auto aliases = ref.column_name_alias;
    vector<Identifier> cte_header;
    bool overlay_cte = false;
    if (ref.type == TableReferenceType::SUBQUERY) {
        auto marker = ref.alias.GetIdentifierName();
        if (cache.count("inline:" + marker)) return marker;
        query = ref.Cast<SubqueryRef>().subquery->node->Copy();
    } else if (ref.type == TableReferenceType::BASE_TABLE) {
        auto &base = ref.Cast<BaseTableRef>();
        if (base.GetQualifiedName().Schema().empty()) {
            for (idx_t i = scopes.size(); i > 0; i--) {
                auto cte = scopes[i - 1]->cte_map.map.find(base.Table());
                if (cte == scopes[i - 1]->cte_map.map.end()) continue;
                query = cte->second->query_node->Copy();
                cte_header = cte->second->aliases;
                overlay_cte = !aliases.empty();
                if (!overlay_cte) aliases = cte_header;
                // A stored WITH has all its declarations in one map. Only
                // earlier siblings are visible when resolving this body.
                for (auto &entry : scopes[i - 1]->cte_map.map) {
                    if (entry.first == base.Table()) break;
                    if (!earlier_ctes) earlier_ctes = make_uniq<SelectNode>();
                    earlier_ctes->cte_map.map.insert(entry.first, entry.second->Copy());
                }
                scopes.resize(i - 1);
                if (earlier_ctes) scopes.push_back(earlier_ctes.get());
                break;
            }
        }
        if (!query) {
            query = PlainMeasureInput(base, aliases);
            if (!query) {
                if (aliases.empty()) return "";
                // A relation column list is a positional projection. Resolve
                // the input under its own names before applying the list.
                auto projection = make_uniq<SelectNode>();
                projection->from_table = base.Copy();
                projection->select_list.push_back(make_uniq<StarExpression>());
                // DuckDB disambiguates duplicate names, including collisions
                // between a partial list and the unchanged trailing columns.
                aliases = BindNativeYardstickProbe(*projection->Copy()).names;
                projection->from_table->column_name_alias.clear();
                query = std::move(projection);
            }
            scopes.clear();
        }
    }
    if (!query || query->type != QueryNodeType::SELECT_NODE) return "";
    auto &select = query->Cast<SelectNode>();
    if (!select.from_table) return "";
    auto descriptor = ref.ToString() + "\n" + select.ToString();
    for (auto &name : cte_header) descriptor += "\n" + Quote(name.GetIdentifierName());
    for (auto *scope : scopes) descriptor += "\n" + scope->ToString();
    auto inserted = cache.emplace(descriptor, "");
    if (!inserted.second) return inserted.first->second;
    auto key = "__yardstick_projection_" + std::to_string(cache.size());
    if (!query->cte_map.map.empty()) scopes.push_back(query.get());
    auto resolve_source = [&](TableRef &input) -> string {
        auto name = ProjectSource(input, scopes, cache);
        if (!name.empty() || input.type != TableReferenceType::BASE_TABLE) return name;
        auto &base = input.Cast<BaseTableRef>();
        if (base.GetQualifiedName().Schema().empty()) {
            for (auto *scope : scopes) {
                if (scope->cte_map.map.find(base.Table()) != scope->cte_map.map.end()) return "";
            }
        }
        name = YardstickStoredRelationName(base);
        return name.empty() ? base.Table().GetIdentifierName() : name;
    };
    auto source = resolve_source(*select.from_table);
    unique_ptr<TableRef> *joined_source = nullptr;
    // DuckDB represents (a JOIN b ...) AS j as an implicit SELECT *.
    // Preserve its join when attaching lineage to the contributing input.
    // The same fact can reach several projected rows through fan-out.
    if (select.from_table->type == TableReferenceType::JOIN && select.select_list.size() == 1 &&
        select.select_list[0]->GetExpressionClass() == ExpressionClass::STAR &&
        !select.select_list[0]->GetQueryLocation().IsValid()) {
        std::function<void(unique_ptr<TableRef> &)> find_source = [&](unique_ptr<TableRef> &input) {
            if (input->type == TableReferenceType::JOIN) {
                auto &join = input->Cast<JoinRef>();
                find_source(join.left);
                if (join.type != JoinType::SEMI && join.type != JoinType::ANTI) find_source(join.right);
                return;
            }
            auto name = resolve_source(*input);
            if (name.empty()) return;
            std::unique_ptr<char, decltype(&yardstick_free)> definition(yardstick_measure_query(name.c_str()), yardstick_free);
            if (!definition) return;
            if (joined_source) throw BinderException("A joined projection must identify one contributing measure relation");
            joined_source = &input;
            source = name;
        };
        find_source(select.from_table);
    }
    if (source.empty()) return "";
    std::unique_ptr<char, decltype(&yardstick_free)> definition(yardstick_measure_query(source.c_str()), yardstick_free);
    if (!definition) return "";
    if (!joined_source && aliases.empty() && select.select_list.size() == 1 &&
        select.select_list[0]->GetExpressionClass() == ExpressionClass::STAR &&
        select.select_list[0]->ToString() == "*" && !select.where_clause && !select.having &&
        !select.qualify && !select.sample && !IsGrouped(select) && select.modifiers.empty()) {
        return cache[descriptor] = source;
    }
    ExpandStars(select, scopes);
    if (overlay_cte) {
        // DuckDB disambiguates the CTE's own exposed names before applying
        // a caller's alias list. A short list must retain those suffixes.
        vector<Identifier> names;
        for (auto &expr : select.select_list) names.push_back(expr->GetName());
        names = BindContext::AliasColumnNames(Identifier(key), names, cte_header);
        aliases = BindContext::AliasColumnNames(Identifier(key), names, aliases);
    }
    return cache[descriptor] = ProjectMeasureRows(source, definition.get(), select, aliases, key, nullptr, scopes,
                                                  joined_source);
}
} // namespace

string InheritedMeasureRows(SelectNode &select, const vector<Identifier> &aliases, const string &source,
                            DeclarationInput &input) {
    std::unique_ptr<char, decltype(&yardstick_free)> definition(yardstick_measure_query(source.c_str()), yardstick_free);
    if (!definition) return "";
    auto &prefix = input.prefix;
    prefix = "__yardstick_input_" + std::to_string(NativeMeasureProjections()->size());
    while (StringUtil::Contains(definition.get(), prefix)) prefix += "_";
    auto query = select.Copy();
    auto &projection = query->Cast<SelectNode>();
    vector<QueryNode *> scopes;
    if (auto bindings = CurrentNativeYardstickCteBindings()) {
        for (auto &scope : *bindings) scopes.push_back(scope.get());
        // The innermost WITH is already part of this declaration.
        if (!select.cte_map.map.empty() && !scopes.empty()) scopes.pop_back();
    }
    return ProjectMeasureRows(source, definition.get(), projection, aliases, prefix, &input, scopes);
}

string ProjectedMeasureSource(TableRef &ref) {
    auto cache = NativeMeasureProjections();
    if (!cache || !CurrentNativeYardstickParserOptions()) return "";
    vector<QueryNode *> scopes;
    if (auto bindings = CurrentNativeYardstickCteBindings()) {
        for (auto &scope : *bindings) scopes.push_back(scope.get());
    }
    return ProjectSource(ref, std::move(scopes), *cache);
}

string RewriteNativeMeasureWindows(const string &scope_sql, const vector<MeasureWindowSource> &sources,
                                   const vector<MeasureWindowCall> &calls, const vector<string> &visible_ctes,
                                   const vector<string> &binding_ctes, const ParserOptions &options) {
    if (calls.empty()) {
        return scope_sql;
    }
    NativeYardstickCteBindScope binding_scope(binding_ctes, options);
    auto query = Query(scope_sql, options);
    auto &owner = query->Cast<SelectNode>();
    ExpandStars(owner);
    auto input_columns = InputColumns(owner);
    std::unordered_map<string, vector<string>> cell_partitions;
    SelectExpressions(owner, [&](unique_ptr<ParsedExpression> &expression) {
        Walk(expression, [&](unique_ptr<ParsedExpression> &node) {
            if (node->GetExpressionClass() != ExpressionClass::FUNCTION) return true;
            auto &function = node->Cast<FunctionExpression>();
            if (function.FunctionName() != "__yardstick_pivot_cell" || function.GetArguments().size() != 1) {
                return true;
            }
            auto value = function.GetArguments()[0].GetExpression().Copy();
            auto alias = node->GetAlias();
            Walk(value, [&](unique_ptr<ParsedExpression> &child) {
                if (child->GetExpressionClass() != ExpressionClass::WINDOW) return true;
                auto &window = child->Cast<WindowExpression>();
                for (auto &call : calls) {
                    if (window.FunctionName() != call.marker_name) continue;
                    auto &partitions = cell_partitions[call.marker_name];
                    for (auto &partition : window.Partitions()) partitions.push_back(partition->ToString());
                }
                return false;
            });
            node = std::move(value);
            node->SetAlias(alias);
            return true;
        });
    });
    std::unordered_map<string, idx_t> caller_order_counts;
    for (auto &call : calls) {
        caller_order_counts.emplace(call.marker_name, 0);
    }
    SelectExpressions(owner, [&](unique_ptr<ParsedExpression> &expression) {
        Walk(expression, [&](unique_ptr<ParsedExpression> &node) {
            if (node->GetExpressionClass() == ExpressionClass::WINDOW) {
                auto &window = node->Cast<WindowExpression>();
                auto entry = caller_order_counts.find(window.FunctionName().GetIdentifierName());
                if (entry != caller_order_counts.end()) {
                    entry->second = window.ArgOrders().size();
                }
            }
            return true;
        });
    });
    vector<SourcePlan> plans;
    Names cte_names;
    for (auto &name : visible_ctes) {
        cte_names.insert(Key(name));
    }
    for (auto &entry : owner.cte_map.map) {
        cte_names.insert(Key(entry.first.GetIdentifierName()));
    }
    for (idx_t i = 0; i < sources.size(); i++) {
        plans.push_back(BuildSource(sources[i], calls, caller_order_counts, i, cte_names, options));
    }
    vector<QueryNode *> scopes;
    if (auto inherited = CurrentNativeYardstickCteBindings()) {
        for (auto &scope : *inherited) scopes.push_back(scope.get());
    }
    scopes.push_back(&owner);
    for (auto &plan : plans) {
        if (!ReplaceSource(owner.from_table, plan, scopes, options)) {
            throw BinderException("Cannot locate measure window source %s in the query", plan.spec->relation_name);
        }
    }
    WindowRewrite rewrite(owner, plans, calls, options, input_columns, cell_partitions);
    auto output = rewrite.Run();
    for (auto &plan : plans) {
        plan.inputs.emplace_back(plan.base_name, std::move(plan.base));
        for (auto &input : plan.inputs) {
            auto cte = make_uniq<CommonTableExpressionInfo>();
            cte->query_node = std::move(input.second);
            cte->materialized = CTEMaterialize::CTE_MATERIALIZE_ALWAYS;
            output->cte_map.map.insert(Identifier(input.first), std::move(cte));
        }
    }
    if (!visible_ctes.empty()) {
        // This SELECT is spliced into a statement with an enclosing WITH.
        // Keep the generated WITH inside a subquery rather than emitting two
        // adjacent WITH clauses at the same query level.
        auto wrapper = make_uniq<SelectNode>();
        wrapper->select_list.push_back(make_uniq<StarExpression>());
        wrapper->from_table = Subquery(std::move(output), "__ys_window_result");
        return wrapper->ToString();
    }
    return output->ToString();
}

} // namespace duckdb
#endif
