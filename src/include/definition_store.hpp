#pragma once

#include "yardstick_compat.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/parser_extension.hpp"
#include "duckdb/parser/statement/extension_statement.hpp"
#include "duckdb/planner/bound_statement.hpp"

namespace duckdb {
class BaseTableRef;
#if YARDSTICK_GRAMMAR_EXTENSION
string NormalizeNativeMeasureShorthand(const string &sql);
string ExpandStaticQuerySources(const string &sql, bool preflight = false);
void RetainSemanticMacro(BoundStatement &bound, SQLStatement &original, const string &sql);
bool BatchReadsTemporaryView(SQLStatement &statement, const Identifier &name);
string NormalizeNativeDmlInputs(const string &sql, SQLStatement &statement);
string LowerNativeMeasureStatement(const string &sql, bool *inline_measures = nullptr);
unique_ptr<QueryNode> PlainMeasureInput(const BaseTableRef &ref, vector<Identifier> &aliases);
#else
void ImportLegacyMeasureSources(const string &sql);
bool LegacyMeasureQualifierMatches(const BaseTableRef &ref, const vector<string> &names);
ClientContext *LegacyYardstickBindingContext();
#endif
class Binder;
class ClientContext;
class TableRef;
struct DBConfig;

// DuckDB's ExtensionStatement::Copy drops SQLStatement metadata. Prepared
// statements need that metadata to validate parameters before rebinding.
class YardstickDefinitionStatement : public ExtensionStatement {
public:
    YardstickDefinitionStatement(ParserExtension extension, unique_ptr<ParserExtensionParseData> data)
        : ExtensionStatement(std::move(extension), std::move(data)) {}

    unique_ptr<SQLStatement> Copy() const override {
        auto result = make_uniq<YardstickDefinitionStatement>(extension, parse_data->Copy());
        result->query = query;
        result->stmt_location = stmt_location;
        result->named_param_map = named_param_map;
#if YARDSTICK_NEW_EXPR_API
        result->has_anonymous_parameters = has_anonymous_parameters;
#else
        result->stmt_length = stmt_length;
#endif
        return std::move(result);
    }
};

// The parser has no ClientContext. Once a session selects a store, defer its
// statements until binding, where the setting and transaction are available.
bool RouteYardstickDefinitionStatements(const string &query, const ParserOptions &options);
bool YardstickDefinitionParsingBypassed();
bool YardstickDefinitionStoreConfigured(const ClientContext &context);
bool NeedsYardstickBinding(ClientContext &context, SQLStatement &statement, bool saved_macro = false);
bool NeedsYardstickBinding(ClientContext &context, const string &sql, const ParserOptions &options);
unique_ptr<TableRef> YardstickDefinitionQueryRef(ClientContext &context, const string &sql,
                                                const ParserOptions &options, ParserExtensionInfo *parser_info,
                                                bool report_warnings = true);
void HandleAggregateWarnings(ClientContext &context, const string &warnings);

struct YardstickDefinitionParseData : ParserExtensionParseData {
    string sql;
    ParserOptions options;
    // Only the original PREPARE bind lacks parameter values. DuckDB saves
    // a Copy() of the statement for EXECUTE, which must bind normally.
    bool initial_parameter_bind = false;

    YardstickDefinitionParseData(string sql, ParserOptions options)
        : sql(std::move(sql)), options(std::move(options)) {}
    unique_ptr<ParserExtensionParseData> Copy() const override {
        return make_uniq_base<ParserExtensionParseData, YardstickDefinitionParseData>(sql, options);
    }
    string ToString() const override { return sql; }
};

void RegisterYardstickDefinitionStore(DBConfig &config);
string QualifyNativeMeasureSources(ClientContext &context, const string &sql, const ParserOptions &options);
BoundStatement BindYardstickDefinitionStatement(ClientContext &context, Binder &binder,
                                                const YardstickDefinitionParseData &data,
                                                ParserExtensionInfo *parser_info, bool plan_only = false);
// Preserve legacy behavior when another session enabled parser routing but
// this session has no configured store.
BoundStatement BindYardstickUnstoredStatement(ClientContext &context, Binder &binder,
                                             const string &sql, const ParserOptions &options, bool plan_only);

// Supply a unique query-local measure key, retaining the SQL table alias.
string YardstickStoredRelationName(const BaseTableRef &ref);

// In-memory definitions live with the native view version. Import them into
// Rust only for the duration of the binder resolving the reference.
class NativeCatalogBinding {
public:
    explicit NativeCatalogBinding(ClientContext &context);
    ~NativeCatalogBinding();
    NativeCatalogBinding(const NativeCatalogBinding &) = delete;
    NativeCatalogBinding &operator=(const NativeCatalogBinding &) = delete;
private:
    ClientContext *previous;
    bool active;
};
bool HasCatalogReference(const string &sql);
void AttachMeasureDefinition(BoundStatement &bound, const string &name, const string &projection = "",
                             const string &declaration = "");

void QualifyPermanentViewReferences(ClientContext &context, SQLStatement &statement);
} // namespace duckdb
