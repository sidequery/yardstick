#pragma once

#include "yardstick_compat.hpp"

#if YARDSTICK_GRAMMAR_EXTENSION
#include "duckdb/common/common.hpp"
#include "duckdb/common/pair.hpp"
#include "duckdb/parser/parser_options.hpp"
#include <functional>

namespace duckdb {

class SelectNode;
class QueryNode;
class TableRef;
class ParsedExpression;
string ProjectedMeasureSource(TableRef &ref);
string DeclarationMeasureSource(TableRef &ref);
struct DeclarationInput {
    bool inherits_formula = false;
    bool local_aggregate = false;
    string prefix;
    string fact_id;
    string fact_present;
    vector<pair<string, string>> projected;
    vector<pair<Identifier, Identifier>> renames;
};
string FilterProjectedFacts(const string &formula, const string &present);
void VisitDeclarationCaptures(unique_ptr<ParsedExpression> &expression, const TableRef *input,
                              const std::function<void(ParsedExpression &)> &visit, bool include_measure_calls = true);
bool ExpandDeclarationDimensions(SelectNode &select);
class LogicalOperator;
string PrepareMeasureReplay(SelectNode &select, const LogicalOperator &bound, bool &expands_rows,
                            bool &has_aggregate, bool &needs_projection);
void InspectMeasureMacro(const SelectNode &select, unique_ptr<ParsedExpression> &item,
                         bool &aggregate, bool &window);
bool BindLocalDeclarationAggregate(unique_ptr<ParsedExpression> &expression, const SelectNode &projection,
                                   const string &source, const string &prefix, bool union_row = false,
                                   const ParsedExpression *declaration = nullptr, bool *requires_inner_alias = nullptr);
string InheritedMeasureRows(SelectNode &select, const vector<Identifier> &aliases, const string &source,
                            DeclarationInput &input);

// Expand visible projection stars before adding hidden provenance columns.
void ExpandNativeMeasureProjectionStars(SelectNode &select, const vector<QueryNode *> &scopes = {});

enum class WindowContextType { ALL, ALL_GLOBAL, SET, SET_IN, WHERE, VISIBLE };

struct WindowContextModifier {
    WindowContextType type;
    string dimension;
    string value;
};

struct MeasureWindowSource {
    string key;
    string relation_name;
    string alias;
    string clean_select_sql;
    bool grouped = false;
    vector<pair<string, string>> dimensions;
};

struct MeasureWindowCall {
    string marker_name;
    string source_key;
    string expression_sql;
    vector<WindowContextModifier> modifiers;
};

// Windows select a set of original base-row identities. Repeated identities
// introduced by joins never multiply a measure, while identical original rows
// retain their independent identities.
string RewriteNativeMeasureWindows(const string &scope_sql, const vector<MeasureWindowSource> &sources,
                                   const vector<MeasureWindowCall> &calls, const vector<string> &visible_ctes,
                                   const vector<string> &binding_ctes, const ParserOptions &options);

} // namespace duckdb
#endif
