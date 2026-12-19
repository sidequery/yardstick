#pragma once

#include "yardstick_compat.hpp"
#include "yardstick_ffi.h"
#include "duckdb/parser/parser_extension.hpp"
#include "duckdb/parser/parser_options.hpp"

namespace duckdb {
class DatabaseInstance;
class ParsedExpression;
bool IsYardstickStandardAggregate(const string &name);
bool ContextExpressionCanRepeat(const ParsedExpression &expression);
// A NULL list denotes an unknown domain, an empty list a contradiction.
// A struct with a NULL v field denotes the admissible NULL of a null-safe comparison.
string CurrentDomainSQL(const string &values, const string &type_reference, bool null_safe);
string CurrentIntersectionSQL(const string &left, const string &right);
string CurrentSingletonSQL(const string &domain);
class Parser;
class SQLStatement;

#if YARDSTICK_GRAMMAR_EXTENSION
class ExtensionLoader;
void RegisterYardstickCurrentDomain(ExtensionLoader &loader);
class ColumnRefExpression;
class TableRef;
const ColumnRefExpression *NativeRowReference(const ParsedExpression &expression, string &field,
                                              TableRef *input = nullptr);
class FunctionExpression;
const FunctionExpression *FilteredStar(const ParsedExpression &expression);
shared_ptr<ParserExtensionInfo> RegisterYardstickGrammar(DatabaseInstance &db);
ParserOptions YardstickContextParserOptions(ClientContext &context);

// Keep native parsing scoped to the override's database, active grammar, and
// parser settings. Nested overrides restore the previous scope on return.
class NativeYardstickParseScope {
public:
    NativeYardstickParseScope(ParserExtensionInfo *info, const ParserOptions &options);
    ~NativeYardstickParseScope();
    NativeYardstickParseScope(const NativeYardstickParseScope &) = delete;
    NativeYardstickParseScope &operator=(const NativeYardstickParseScope &) = delete;

    const ParserOptions &ParserConfig() const { return options; }
    void CaptureMacroParameters(const SQLStatement &statement);
    static bool IsMacroParameter(const Identifier &name);

private:
    friend YardstickAggregateCallList *FindNativeYardstickAggregates(const char *sql);
    friend YardstickCreateViewInfo *FindNativeYardstickMeasures(const char *sql);
    friend bool ParseNativeDefinitionSources(const string &sql, Parser &parser);
    friend bool ParseNativeYardstickQuery(const string &sql, Parser &parser, vector<unique_ptr<ParsedExpression>> *,
                                          vector<unique_ptr<ParsedExpression>> *);
    friend YardstickCurrentReferenceList *FindNativeYardstickCurrentReferences(const char *expression);
    friend YardstickQueryScopeList *FindNativeYardstickQueryScopes(const char *sql, bool shorthand);
    friend string LowerInlineMeasureDeclarations(const string &sql);
    ParserOptions options;
    vector<Identifier> macro_parameters;
    const NativeYardstickParseScope *previous;
    bool available;
};

const ParserOptions *CurrentNativeYardstickParserOptions();

// Binding-only schema inspection must use the originating session/transaction.
class Binder;
struct BoundParameterMap;
class NativeYardstickBindScope {
public:
    explicit NativeYardstickBindScope(ClientContext &context, Binder *binder = nullptr);
    ~NativeYardstickBindScope();
private:
    ClientContext *previous;
    BoundParameterMap *previous_parameters;
    std::unordered_map<string, string> projections;
    std::unordered_map<string, string> *previous_projections;
};
ClientContext *CurrentNativeYardstickClientContext();
std::unordered_map<string, string> *NativeMeasureProjections();
string LowerInlineMeasureDeclarations(const string &sql);
string RemapMeasureDimensions(const string &expression, const vector<pair<Identifier, Identifier>> &aliases);

class QueryNode;
struct BoundStatement;

// CTE definitions are visible to schema probes only, never copied into the
// emitted query. Nested scopes restore the caller's lexical binding context.
class NativeYardstickCteBindScope {
public:
    explicit NativeYardstickCteBindScope(const vector<unique_ptr<QueryNode>> *context);
    NativeYardstickCteBindScope(const vector<string> &queries, const ParserOptions &options);
    ~NativeYardstickCteBindScope();
    NativeYardstickCteBindScope(const NativeYardstickCteBindScope &) = delete;
    NativeYardstickCteBindScope &operator=(const NativeYardstickCteBindScope &) = delete;
private:
    vector<unique_ptr<QueryNode>> definitions;
    const vector<unique_ptr<QueryNode>> *previous;
};

const vector<unique_ptr<QueryNode>> *CurrentNativeYardstickCteBindings();
void ValidateNativeProbeInputs(QueryNode &query);
void ValidateNativeProbeInputs(SQLStatement &statement);
BoundStatement BindNativeYardstickProbe(QueryNode &probe, const vector<QueryNode *> &local_scopes = {});
// Check the resolved plan, including expanded macros and catalog views,
// before emitting a second evaluation of an input query.
bool NativeReplayIsVolatile(QueryNode &query, const vector<QueryNode *> &local_scopes = {});

// Parse through the active grammar while retaining Yardstick syntax capture.
bool ParseNativeYardstickQuery(const string &sql, Parser &parser,
                              vector<unique_ptr<ParsedExpression>> *modifier_values = nullptr,
                              vector<unique_ptr<ParsedExpression>> *modifier_dimensions = nullptr);
// For source inspection only. Attach modifier expressions to their markers
// so a lexical traversal sees them in the same scope as their operands.
bool ParseNativeDefinitionSources(const string &sql, Parser &parser);
struct CreateViewInfo;
void ValidateStoredMeasureFormulas(const CreateViewInfo &view, const string &key);
struct QueryLocation;
QueryLocation NativeExpressionSpan(const ParsedExpression &expression, const string &sql);
QueryLocation NativeProjectionSpan(const ParsedExpression &expression, const string &sql);

// Share scalar and window predicate normalization when a context dimension is
// replaced. Inseparable predicates retain the same explicit error behavior.
void RemoveNativeContextDimensions(unique_ptr<ParsedExpression> &expression,
                                    const vector<unique_ptr<ParsedExpression>> &dimensions,
                                    const string &source_alias);

// Stage measure PIVOT cells before ordinary AGGREGATE lowering. Detection is
// parse-only; rewriting probes source columns in the originating bind context.
bool RequiresNativeMeasurePivotBinding(const string &sql);
string RewriteNativeMeasurePivots(const string &sql);

struct NativeMeasurePivotBinding {
    vector<unique_ptr<SQLStatement>> preparations;
    string sql;
};
// Keep DuckDB's dynamic enum preparation outside deferred binding, while the
// deferred SQL retains its original AT syntax and uses those concrete enums.
NativeMeasurePivotBinding PrepareNativeMeasurePivotBinding(const string &sql);

// Returns a complete native result or recognized semantic error, freed with
// yardstick_free_aggregate_list. nullptr retains compatibility for unavailable
// native grammar or source forms outside the native adapter.
YardstickAggregateCallList *FindNativeYardstickAggregates(const char *sql);

// Source-preserving measure declarations. nullptr retains the legacy parser.
YardstickCreateViewInfo *FindNativeYardstickMeasures(const char *sql);
YardstickCurrentReferenceList *FindNativeYardstickCurrentReferences(const char *expression);
YardstickQueryScopeList *FindNativeYardstickQueryScopes(const char *sql, bool shorthand = false);

// Recognize custom syntax with DuckDB's grammar, then adapt its source spans to
// the existing semantic lowerer. False retains the legacy frontend.
bool NormalizeYardstickGrammar(ParserExtensionInfo *info, const ParserOptions &options,
                              string &sql, bool &has_measure);
#endif
} // namespace duckdb
