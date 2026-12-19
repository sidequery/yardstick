#pragma once

#include "frontend_peg.hpp"
#include <functional>
#include <unordered_set>

namespace duckdb {
#if YARDSTICK_GRAMMAR_EXTENSION
class FunctionExpression;
class LambdaExpression;
class SelectNode;
using NativeColumnVisitor = std::function<void(const ColumnRefExpression &, const string &field)>;
void VisitNativeFreeColumns(unique_ptr<ParsedExpression> &expression, QueryNode &owner, const NativeColumnVisitor &visit);
void VisitNativeFreeColumns(TableRef &table, QueryNode &owner, const NativeColumnVisitor &visit);
bool HasNativeQualifier(const TableRef &table, const Identifier &name);
bool AddYardstickLambdaBindings(const LambdaExpression &lambda, std::unordered_set<string> &bindings);
bool BindDeclarationDecorations(FunctionExpression &call, const SelectNode &projection);
void BindDeclarationDimension(unique_ptr<ParsedExpression> &expression, const SelectNode &projection);
bool IsYardstickAggregate(const FunctionExpression &function);
void ApplyYardstickAggregateDecorations(FunctionExpression &function, const FunctionExpression &call);
string DecorateYardstickMeasureExpression(const string &measure_expression, const string &call_sql,
                                         const vector<pair<string, string>> &dimensions,
                                         const vector<string> &local_qualifiers, const ParserOptions &options,
                                         bool preserve_dimension_qualifiers = false);
#endif
} // namespace duckdb
