from __future__ import annotations

from collections.abc import Iterator

import tree_sitter_c
import tree_sitter_c_sharp
import tree_sitter_java
import tree_sitter_python
from tree_sitter import Language, Node, Parser

from .languages import LanguageSpec, language_spec
from .models import CodeOperationError, ParseResult, SourceForm, SourceWrapper


NO_WRAPPER = SourceWrapper("", "")
SUPPORTED_PROFILES = frozenset({"rewrite", "prompt_pair"})
TREE_SITTER_LANGUAGES = {
    "c": Language(tree_sitter_c.language()),
    "csharp": Language(tree_sitter_c_sharp.language()),
    "java": Language(tree_sitter_java.language()),
    "python": Language(tree_sitter_python.language()),
}


def parse_source(language: str, source: str, profile: str = "rewrite") -> ParseResult:
    return _parse(language_spec(language), source, NO_WRAPPER, profile, SourceForm.FILE)


def parse_methods(language: str, source: str, profile: str = "rewrite") -> ParseResult:
    spec = language_spec(language)
    return _parse(spec, source, spec.method_wrapper, profile, SourceForm.METHODS)


def reparse(parsed: ParseResult, source: str) -> ParseResult:
    if parsed.source_form is SourceForm.FILE:
        return parse_source(parsed.language, source, parsed.profile)
    if parsed.source_form is SourceForm.METHODS:
        return parse_methods(parsed.language, source, parsed.profile)
    raise ValueError(f"unsupported source form: {parsed.source_form!r}")


def _parse(
    spec: LanguageSpec,
    source: str,
    wrapper: SourceWrapper,
    profile: str,
    source_form: SourceForm,
) -> ParseResult:
    if profile not in SUPPORTED_PROFILES:
        raise ValueError(f"unsupported parse profile: {profile}")

    wrapped = f"{wrapper.prefix}{source}{wrapper.suffix}"
    parser = Parser(TREE_SITTER_LANGUAGES[spec.grammar_name])
    tree = parser.parse(wrapped.encode("utf-8"))
    root = tree.root_node
    error_count = sum(
        1 for node in _walk_nodes(root) if node.is_error or node.is_missing
    )
    strategy = f"tree_sitter:{source_form.value}"
    if wrapper.prefix or wrapper.suffix:
        strategy += ":wrapped"
    if error_count:
        raise CodeOperationError(
            "parse_error",
            f"failed to parse {spec.name} {source_form.value} with tree-sitter "
            f"({error_count} error node(s))"
        )

    source_start = len(wrapper.prefix.encode("utf-8"))
    return ParseResult(
        spec.name,
        source,
        strategy,
        error_count,
        root,
        source_start,
        source_start + len(source.encode("utf-8")),
        profile,
        source_form,
    )


def walk(root: Node | None) -> Iterator[Node]:
    if root is None:
        return
    yield from (node for node in _walk_nodes(root) if node.is_named)


def _walk_nodes(root: Node) -> Iterator[Node]:
    cursor = root.walk()
    yield cursor.node
    while True:
        if cursor.goto_first_child():
            yield cursor.node
            continue
        while not cursor.goto_next_sibling():
            if not cursor.goto_parent():
                return
        yield cursor.node
