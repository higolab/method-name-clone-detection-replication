from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re
from typing import Iterable

from tree_sitter import Node

from .languages import LanguageSpec, language_spec
from .models import (
    Edit,
    CodeOperationError,
    IdentifierKind,
    IdentifierMapping,
    MethodFragment,
    MethodPair,
    ParseResult,
    SourceForm,
    TransformResult,
)
from .parser import parse_methods, reparse, walk


IDENTIFIER_NODES = {"identifier"}


@dataclass(frozen=True)
class _Symbol:
    kind: IdentifierKind
    original: str
    declaration_node: Node
    method_index: int


@dataclass
class _Scope:
    parent: _Scope | None
    symbols: dict[str, list[_Symbol]] = field(default_factory=dict)

    def define(self, symbol: _Symbol) -> None:
        self.symbols.setdefault(symbol.original, []).append(symbol)

    def lookup(self, name: str, position: int) -> _Symbol | None:
        scope: _Scope | None = self
        while scope is not None:
            visible = [
                item
                for item in scope.symbols.get(name, ())
                if item.kind in {IdentifierKind.PARAMETER, IdentifierKind.LOCAL_VARIABLE}
                and (
                    item.kind is IdentifierKind.PARAMETER
                    or item.declaration_node.start_byte <= position
                )
            ]
            if visible:
                return visible[-1]
            scope = scope.parent
        return None


class _Collector:
    def __init__(self, parsed: ParseResult, spec: LanguageSpec, pair: MethodPair) -> None:
        self.parsed = parsed
        self.spec = spec
        self.pair = pair
        self.symbols: list[_Symbol] = []
        self.declarations: dict[tuple[int, int], _Symbol] = {}
        self.node_scopes: dict[tuple[int, int], _Scope] = {}

    def collect(self) -> None:
        self._visit(self.parsed.root, _Scope(None), None)

    def symbol_for(self, node: Node) -> _Symbol | None:
        span = node.byte_range
        if span in self.declarations:
            return self.declarations[span]
        if _external_member_name(node) or _method_reference_name(node):
            return None
        scope = self.node_scopes.get(span)
        return None if scope is None else scope.lookup(_node_text(node), node.start_byte)

    def _visit(self, node: Node, scope: _Scope, method_index: int | None) -> None:
        node_kind = node.type
        current_method = self._method_index(node)
        if current_method is not None:
            method_index = current_method
        elif node_kind in _callable_nodes(self.spec) and method_index is not None:
            return

        current_scope = scope
        if node_kind in self.spec.scope_nodes:
            current_scope = _Scope(scope)

        if node_kind in IDENTIFIER_NODES and self.parsed.contains(node):
            self.node_scopes[node.byte_range] = current_scope

        if method_index is not None:
            self._collect_parameter(node, current_scope, method_index)
            self._collect_variable(node, current_scope, method_index)

        for child in node.named_children:
            self._visit(child, current_scope, method_index)

    def _method_index(self, node: Node) -> int | None:
        if node.type not in self.spec.method_nodes or not self.parsed.contains(node):
            return None
        source_start, source_end = self.parsed.source_span(node)
        for method in self.pair.methods:
            if method.start == source_start and method.end == source_end:
                return method.index
        return None

    def _collect_parameter(self, node: Node, scope: _Scope, method_index: int) -> None:
        if node.type in self.spec.parameter_nodes:
            candidate = _declaration_name_candidate(node, self.spec)
            self._add(IdentifierKind.PARAMETER, _terminal_identifier(candidate), scope, method_index)
        elif node.type in self.spec.parameter_containers:
            for child in node.named_children:
                if child.type in IDENTIFIER_NODES:
                    self._add(IdentifierKind.PARAMETER, child, scope, method_index)

    def _collect_variable(self, node: Node, scope: _Scope, method_index: int) -> None:
        if node.type in self.spec.variable_nodes:
            candidate = _declaration_name_candidate(node, self.spec)
            self._add(IdentifierKind.LOCAL_VARIABLE, _terminal_identifier(candidate), scope, method_index)
        elif node.type in self.spec.assignment_nodes:
            left = node.child_by_field_name("left")
            for identifier in _identifiers(left):
                if not _external_member_name(identifier):
                    self._add(IdentifierKind.LOCAL_VARIABLE, identifier, scope, method_index)
        elif node.type == "for_statement":
            left = node.child_by_field_name("left")
            for identifier in _identifiers(left):
                if not _external_member_name(identifier):
                    self._add(IdentifierKind.LOCAL_VARIABLE, identifier, scope, method_index)

    def _add(self, symbol_kind: IdentifierKind, node: Node | None, scope: _Scope, method_index: int) -> None:
        if node is None or node.type not in IDENTIFIER_NODES or not self.parsed.contains(node):
            return
        original = _node_text(node)
        if symbol_kind is IdentifierKind.PARAMETER and original in self.spec.ignored_parameters:
            return
        span = node.byte_range
        if span in self.declarations:
            return
        symbol = _Symbol(symbol_kind, original, node, method_index)
        self.symbols.append(symbol)
        self.declarations[span] = symbol
        scope.define(symbol)


def extract_method_pair(parsed: ParseResult) -> MethodPair:
    spec = language_spec(parsed.language)
    nodes = [
        node
        for node in walk(parsed.root)
        if node.type in spec.method_nodes
        and parsed.contains(node)
        and not _enclosing_source_method(node, spec, parsed)
    ]
    if len(nodes) != 2:
        raise CodeOperationError(
            "method_cardinality_error",
            f"method-pair input must contain exactly 2 methods; found {len(nodes)}",
        )
    source_bytes = parsed.source.encode("utf-8")
    fragments: list[MethodFragment] = []
    for index, node in enumerate(nodes):
        item_start, item_end = parsed.source_span(node)
        fragments.append(
            MethodFragment(
                index,
                _method_name(node, spec),
                item_start,
                item_end,
                source_bytes[item_start:item_end].decode("utf-8"),
            )
        )
    return MethodPair(parsed.language, parsed.source, (fragments[0], fragments[1]), parsed.strategy)


def extract_method(pair: MethodPair, method_index: int) -> MethodFragment:
    matches = [item for item in pair.methods if item.index == method_index]
    if len(matches) != 1:
        raise CodeOperationError(
            "method_cardinality_error",
            f"method index must identify exactly one method: {method_index!r}"
        )
    return matches[0]


def remove_comments(parsed: ParseResult) -> TransformResult:
    spec = language_spec(parsed.language)
    edits = []
    for node in walk(parsed.root):
        if node.type not in spec.comment_nodes or not parsed.contains(node):
            continue
        item_start, item_end = parsed.source_span(node)
        original = parsed.source.encode("utf-8")[item_start:item_end].decode("utf-8")
        replacement = "".join("\n" if char == "\n" else " " for char in original)
        edits.append(Edit(item_start, item_end, replacement))
    code = apply_edits(parsed.source, edits)
    original_names = [item.name for item in extract_method_pair(parsed).methods]
    try:
        reparsed = reparse(parsed, code)
        reparsed_names = [item.name for item in extract_method_pair(reparsed).methods]
    except ValueError as exc:
        raise CodeOperationError(
            "reparse_verification_error",
            "comment removal failed while reparsing the method pair",
        ) from exc
    if reparsed_names != original_names:
        raise CodeOperationError(
            "reparse_verification_error",
            "comment removal changed method names: "
            f"before={original_names!r}, after={reparsed_names!r}"
        )
    return _result(parsed, code, (), True)


def rename_method(
    method: ParseResult,
    replacement: str,
) -> TransformResult:
    if method.source_form is not SourceForm.METHODS:
        raise CodeOperationError(
            "source_form_error", "method rename input must be parsed with parse_methods"
        )
    spec = language_spec(method.language)
    _validate_replacement(spec, replacement)
    method_nodes = _outer_methods(method, spec)
    if len(method_nodes) != 1:
        raise CodeOperationError(
            "method_cardinality_error",
            f"method rename input must contain exactly 1 method; found {len(method_nodes)}"
        )
    method_node = method_nodes[0]
    name_node = _method_name_node(method_node, spec)
    original = _node_text(name_node)
    recursive_call_names = [
        call_name
        for call_name in _self_call_names(method_node, spec)
        if _node_text(call_name) == original
    ]
    if (
        replacement != original
        and recursive_call_names
        and replacement in _local_declaration_names(method, method_node, spec)
    ):
        raise CodeOperationError(
            "identifier_collision",
            f"method name collides with a parameter or local variable: {replacement!r}",
        )
    method_start, _ = method.source_span(method_node)
    name_start, name_end = method.source_span(name_node)
    edits = [Edit(name_start, name_end, replacement)]
    for call_name in recursive_call_names:
        call_start, call_end = method.source_span(call_name)
        edits.append(Edit(call_start, call_end, replacement))
    entry = IdentifierMapping(
        IdentifierKind.METHOD,
        0,
        original,
        replacement,
        method_start,
    )
    return _verified_transform(method, edits, (entry,))


def _local_declaration_names(
    parsed: ParseResult, method_node: Node, spec: LanguageSpec
) -> set[str]:
    names: set[str] = set()

    def visit(node: Node) -> None:
        if node is not method_node and node.type in _callable_nodes(spec):
            return
        candidates: list[Node] = []
        if node.type in spec.parameter_nodes or node.type in spec.variable_nodes:
            candidate = _terminal_identifier(_declaration_name_candidate(node, spec))
            if candidate is not None:
                candidates.append(candidate)
        elif node.type in spec.parameter_containers:
            candidates.extend(
                child for child in node.named_children if child.type in IDENTIFIER_NODES
            )
        elif node.type in spec.assignment_nodes or node.type == "for_statement":
            candidates.extend(_identifiers(node.child_by_field_name("left")))
        names.update(
            _node_text(candidate)
            for candidate in candidates
            if parsed.contains(candidate) and not _external_member_name(candidate)
        )
        for child in node.named_children:
            visit(child)

    visit(method_node)
    return names


def mask_identifiers(
    parsed: ParseResult,
    kinds: frozenset[IdentifierKind],
) -> TransformResult:
    prefixes = {
        IdentifierKind.METHOD: "method",
        IdentifierKind.PARAMETER: "param",
        IdentifierKind.LOCAL_VARIABLE: "var",
    }
    current = parsed
    all_mappings: list[IdentifierMapping] = []
    if IdentifierKind.METHOD in kinds:
        pair = extract_method_pair(current)
        for method in pair.methods:
            current_method = extract_method_pair(current).methods[method.index]
            method_parsed = parse_methods(
                current.language,
                current_method.code,
                current.profile,
            )
            result = rename_method(
                method_parsed,
                f"{prefixes[IdentifierKind.METHOD]}_{method.index}",
            )
            code = apply_edits(
                current.source,
                (Edit(current_method.start, current_method.end, result.code),),
            )
            mapping = result.mappings[0]
            all_mappings.append(
                IdentifierMapping(
                    mapping.kind,
                    current_method.index,
                    mapping.original,
                    mapping.replacement,
                    current_method.start + mapping.declaration_start,
                )
            )
            current = reparse(current, code)

    for symbol_kind in (IdentifierKind.PARAMETER, IdentifierKind.LOCAL_VARIABLE):
        if symbol_kind not in kinds:
            continue
        spec = language_spec(current.language)
        pair = extract_method_pair(current)
        collector = _Collector(current, spec, pair)
        collector.collect()
        counters: dict[int, int] = {}
        selected: dict[int, str] = {}
        for index, symbol in enumerate(collector.symbols):
            if symbol.kind is not symbol_kind:
                continue
            counter = counters.get(symbol.method_index, 0)
            selected[index] = f"{prefixes[symbol_kind]}_{counter}"
            counters[symbol.method_index] = counter + 1
        _validate_symbol_collisions(collector.symbols, selected)
        result = _rewrite_symbols(current, collector, selected)
        all_mappings.extend(result.mappings)
        current = reparse(current, result.code)

    return TransformResult(
        current.source,
        tuple(all_mappings),
        parsed.strategy,
        _hash(parsed.source),
        _hash(current.source),
        True,
    )


def _validate_symbol_collisions(symbols: list[_Symbol], selected: dict[int, str]) -> None:
    final_names = {
        index: selected.get(index, symbol.original) for index, symbol in enumerate(symbols)
    }
    for index, replacement in selected.items():
        symbol = symbols[index]
        if replacement == symbol.original:
            continue
        for other_index, other in enumerate(symbols):
            if other_index == index or other.method_index != symbol.method_index:
                continue
            if final_names[other_index] == replacement:
                raise CodeOperationError(
                    "identifier_collision",
                    f"identifier collision in method {symbol.method_index}: {replacement!r}"
                )


def _rewrite_symbols(parsed: ParseResult, collector: _Collector, selected: dict[int, str]) -> TransformResult:
    symbol_replacements = {
        id(collector.symbols[index]): replacement for index, replacement in selected.items()
    }
    edits: list[Edit] = []
    entries: list[IdentifierMapping] = []
    for index, symbol in enumerate(collector.symbols):
        replacement = selected.get(index)
        if replacement is None:
            continue
        declaration_start, _ = parsed.source_span(symbol.declaration_node)
        entries.append(
            IdentifierMapping(symbol.kind, symbol.method_index, symbol.original, replacement, declaration_start)
        )
    for node in walk(parsed.root):
        if node.type not in IDENTIFIER_NODES or not parsed.contains(node):
            continue
        symbol = collector.symbol_for(node)
        if symbol is None:
            continue
        replacement = symbol_replacements.get(id(symbol))
        if replacement is None:
            continue
        item_start, item_end = parsed.source_span(node)
        edits.append(Edit(item_start, item_end, replacement))
    return _verified_transform(parsed, edits, entries)


def _verified_transform(
    parsed: ParseResult,
    edits: Iterable[Edit],
    mappings: Iterable[IdentifierMapping],
) -> TransformResult:
    code = apply_edits(parsed.source, edits)
    try:
        reparse(parsed, code)
    except ValueError as exc:
        raise CodeOperationError(
            "reparse_verification_error",
            "transformed source failed reparse verification",
        ) from exc
    return _result(parsed, code, tuple(mappings), True)


def apply_edits(source: str, edits: Iterable[Edit]) -> str:
    ordered = sorted(edits, key=lambda item: (item.start, item.end))
    previous_end = -1
    for edit in ordered:
        if edit.start < 0 or edit.end < edit.start or edit.end > len(source.encode("utf-8")):
            raise ValueError(f"invalid edit span: {edit.start}:{edit.end}")
        if edit.start < previous_end:
            raise ValueError("overlapping edits are not allowed")
        previous_end = edit.end
    data = source.encode("utf-8")
    for edit in reversed(ordered):
        data = data[:edit.start] + edit.text.encode("utf-8") + data[edit.end:]
    return data.decode("utf-8")


def _result(
    parsed: ParseResult,
    code: str,
    mappings: Iterable[IdentifierMapping],
    verified: bool,
) -> TransformResult:
    return TransformResult(
        code,
        tuple(mappings),
        parsed.strategy,
        _hash(parsed.source),
        _hash(code),
        verified,
    )


def _validate_replacement(spec: LanguageSpec, replacement: str) -> None:
    valid = replacement.isidentifier() if spec.name == "py" else bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", replacement))
    if not valid or replacement in spec.reserved_words:
        display = {"cs": "C#", "py": "Python"}.get(spec.name, spec.name.upper() if spec.name == "c" else spec.name.title())
        raise CodeOperationError(
            "invalid_identifier",
            f"replacement is not a valid {display} identifier: {replacement!r}",
        )


def _outer_methods(parsed: ParseResult, spec: LanguageSpec) -> list[Node]:
    return [
        node for node in walk(parsed.root)
        if node.type in spec.method_nodes
        and parsed.contains(node)
        and not _enclosing_source_method(node, spec, parsed)
    ]


def _enclosing_source_method(node: Node, spec: LanguageSpec, parsed: ParseResult) -> bool:
    current = node.parent
    while current is not None:
        if current.type in _callable_nodes(spec) and parsed.contains(current):
            return True
        current = current.parent
    return False


def _callable_nodes(spec: LanguageSpec) -> frozenset[str]:
    return spec.method_nodes | spec.nested_callable_nodes


def _method_name(method: Node, spec: LanguageSpec) -> str:
    return _node_text(_method_name_node(method, spec))


def _method_name_node(method: Node, spec: LanguageSpec) -> Node:
    candidate = _declaration_name_candidate(method, spec)
    identifiers = _identifiers(candidate)
    if not identifiers:
        raise ValueError("method declaration has no identifier")
    return identifiers[0]


def _self_call_names(method: Node, spec: LanguageSpec) -> list[Node]:
    result = []
    for node in _walk_without_nested_methods(method, spec):
        if node.type not in spec.call_nodes:
            continue
        candidate = _self_call_name_node(node, spec.name)
        if candidate is not None:
            result.append(candidate)
    return result


def _walk_without_nested_methods(method: Node, spec: LanguageSpec) -> Iterable[Node]:
    stack = [method]
    while stack:
        node = stack.pop()
        yield node
        for child in reversed(node.named_children):
            if child is not method and child.type in spec.method_nodes:
                continue
            stack.append(child)


def _self_call_name_node(call: Node, language: str) -> Node | None:
    if language == "java":
        name = call.child_by_field_name("name")
        receiver = call.child_by_field_name("object")
        if receiver is not None and _node_text(receiver) != "this":
            return None
        return _identifier(name)
    function = call.child_by_field_name("function")
    if function is None:
        return None
    if function.type in IDENTIFIER_NODES:
        return function
    if language == "py" and function.type == "attribute":
        receiver = function.child_by_field_name("object")
        if receiver is None or _node_text(receiver) not in {"self", "cls"}:
            return None
        return _identifier(function.child_by_field_name("attribute"))
    if language == "cs" and function.type == "member_access_expression":
        receiver = function.child_by_field_name("expression")
        if receiver is None or _node_text(receiver) != "this":
            return None
        return _identifier(function.child_by_field_name("name"))
    return None


def _identifier(node: Node | None) -> Node | None:
    return node if node is not None and node.type in IDENTIFIER_NODES else None


def _identifiers(node: Node | None) -> list[Node]:
    return [] if node is None else [item for item in walk(node) if item.type in IDENTIFIER_NODES]


def _terminal_identifier(node: Node | None) -> Node | None:
    values = _identifiers(node)
    return values[-1] if values else None


def _external_member_name(node: Node) -> bool:
    owner = node.parent
    if owner is None:
        return False
    owner_kind = owner.type
    field_by_owner = {
        "member_access_expression": "name",
        "field_expression": "field",
        "field_access": "field",
        "method_invocation": "name",
        "attribute": "attribute",
    }
    field_name = field_by_owner.get(owner_kind)
    if field_name is not None:
        candidate = owner.child_by_field_name(field_name)
        return candidate is not None and candidate.byte_range == node.byte_range
    return False


def _method_reference_name(node: Node) -> bool:
    owner = node.parent
    if owner is None:
        return False
    field_by_owner = {
        "method_invocation": "name",
        "invocation_expression": "function",
        "call": "function",
        "call_expression": "function",
    }
    field_name = field_by_owner.get(owner.type)
    if field_name is not None:
        candidate = owner.child_by_field_name(field_name)
        return candidate is not None and candidate.byte_range == node.byte_range
    return False


def _declaration_name_candidate(node: Node, spec: LanguageSpec) -> Node | None:
    field_name = "declarator" if spec.name == "c" else "name"
    return node.child_by_field_name(field_name)


def _node_text(node: Node) -> str:
    value = node.text
    if value is None:
        raise ValueError("tree-sitter node is detached from its source text")
    return value.decode("utf-8")


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
