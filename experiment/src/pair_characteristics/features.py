from __future__ import annotations

from dataclasses import dataclass

from apted import APTED, PerEditOperationConfig
from tree_sitter import Node

from lib.code import parse_methods
from lib.code.languages import language_spec
from lib.code.models import ParseResult
from lib.code.parser import walk

from pair_characteristics.models import MaskPair, PairTsed


@dataclass(frozen=True)
class AstTree:
    name: str
    children: tuple["AstTree", ...]


@dataclass(frozen=True)
class ParsedMethodTree:
    tree: AstTree
    parse_strategy: str


def extract_method_tree(language: str, source: str) -> AstTree:
    return _parsed_method_tree(language, source).tree


def pair_tsed(pair: MaskPair) -> PairTsed:
    left = _parsed_method_tree(pair.language, pair.methods[0])
    right = _parsed_method_tree(pair.language, pair.methods[1])
    if left.parse_strategy != right.parse_strategy:
        raise ValueError(
            "method parse strategies disagree: "
            f"{left.parse_strategy} != {right.parse_strategy}"
        )
    return PairTsed(
        pair_id=pair.pair_id,
        dataset=pair.dataset,
        language=pair.language,
        expected=pair.expected,
        input_hash=pair.input_hash,
        parse_strategy=left.parse_strategy,
        tsed=tree_edit_similarity(left.tree, right.tree),
    )


def tree_edit_similarity(left: AstTree, right: AstTree) -> float:
    denominator = max(_count_nodes(left), _count_nodes(right))
    distance = APTED(
        left,
        right,
        PerEditOperationConfig(1.0, 1.0, 1.0),
    ).compute_edit_distance()
    return max(1.0 - distance / denominator, 0.0)


def _parsed_method_tree(language: str, source: str) -> ParsedMethodTree:
    parsed = parse_methods(language, source, "rewrite")
    node = _single_top_level_method(parsed)
    return ParsedMethodTree(_ast_tree(node), parsed.strategy)


def _single_top_level_method(parsed: ParseResult) -> Node:
    method_types = language_spec(parsed.language).method_nodes
    methods = [
        node
        for node in walk(parsed.root)
        if node.type in method_types
        and parsed.contains(node)
        and not _has_enclosing_method(node, parsed, method_types)
    ]
    if len(methods) != 1:
        raise ValueError(
            "method input must contain exactly one top-level method; "
            f"found {len(methods)}"
        )
    return methods[0]


def _has_enclosing_method(
    node: Node,
    parsed: ParseResult,
    method_types: frozenset[str],
) -> bool:
    parent = node.parent
    while parent is not None and parsed.contains(parent):
        if parent.type in method_types:
            return True
        parent = parent.parent
    return False


def _ast_tree(node: Node) -> AstTree:
    return AstTree(
        node.type,
        tuple(_ast_tree(child) for child in node.children if child.is_named),
    )


def _count_nodes(tree: AstTree) -> int:
    return 1 + sum(_count_nodes(child) for child in tree.children)
