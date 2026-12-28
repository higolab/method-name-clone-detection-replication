from __future__ import annotations

from dataclasses import dataclass
import keyword

from .models import SourceWrapper


@dataclass(frozen=True)
class LanguageSpec:
    name: str
    grammar_name: str
    extensions: tuple[str, ...]
    method_nodes: frozenset[str]
    parameter_nodes: frozenset[str]
    parameter_containers: frozenset[str]
    variable_nodes: frozenset[str]
    assignment_nodes: frozenset[str]
    call_nodes: frozenset[str]
    comment_nodes: frozenset[str]
    scope_nodes: frozenset[str]
    method_wrapper: SourceWrapper
    reserved_words: frozenset[str]
    ignored_parameters: frozenset[str] = frozenset()
    nested_callable_nodes: frozenset[str] = frozenset()


C_WORDS = frozenset("auto break case char const continue default do double else enum extern float for goto if inline int long register restrict return short signed sizeof static struct switch typedef union unsigned void volatile while _Bool _Complex _Imaginary".split())
JAVA_WORDS = frozenset("abstract assert boolean break byte case catch char class const continue default do double else enum extends final finally float for goto if implements import instanceof int interface long native new package private protected public return short static strictfp super switch synchronized this throw throws transient try void volatile while true false null var".split())
CS_WORDS = frozenset("abstract as base bool break byte case catch char checked class const continue decimal default delegate do double else enum event explicit extern false finally fixed float for foreach goto if implicit in int interface internal is lock long namespace new null object operator out override params private protected public readonly ref return sbyte sealed short sizeof stackalloc static string struct switch this throw true try typeof uint ulong unchecked unsafe ushort using virtual void volatile while var".split())
PY_WORDS = frozenset(keyword.kwlist)


LANGUAGES: dict[str, LanguageSpec] = {
    "c": LanguageSpec(
        "c", "c", (".c", ".h"), frozenset({"function_definition"}),
        frozenset({"parameter_declaration"}), frozenset(), frozenset({"init_declarator"}),
        frozenset(), frozenset({"call_expression"}), frozenset({"comment"}),
        frozenset({"function_definition", "compound_statement", "for_statement", "while_statement", "if_statement"}),
        SourceWrapper("", ""), C_WORDS,
    ),
    "cs": LanguageSpec(
        "cs", "csharp", (".cs",), frozenset({"method_declaration"}),
        frozenset({"parameter"}), frozenset(), frozenset({"variable_declarator"}), frozenset(),
        frozenset({"invocation_expression"}), frozenset({"comment"}),
        frozenset({"class_declaration", "struct_declaration", "method_declaration", "local_function_statement", "constructor_declaration", "block", "for_statement", "foreach_statement", "while_statement", "if_statement", "lambda_expression", "anonymous_method_expression"}),
        SourceWrapper("class __MethodHost {\n", "\n}"), CS_WORDS,
        nested_callable_nodes=frozenset(
            {"constructor_declaration", "local_function_statement"}
        ),
    ),
    "java": LanguageSpec(
        "java", "java", (".java",), frozenset({"method_declaration"}),
        frozenset({"formal_parameter", "spread_parameter"}), frozenset(), frozenset({"variable_declarator"}), frozenset(),
        frozenset({"method_invocation"}), frozenset({"line_comment", "block_comment"}),
        frozenset({"class_declaration", "interface_declaration", "enum_declaration", "method_declaration", "constructor_declaration", "block", "for_statement", "enhanced_for_statement", "while_statement", "if_statement", "lambda_expression"}),
        SourceWrapper("", ""), JAVA_WORDS,
        nested_callable_nodes=frozenset({"constructor_declaration"}),
    ),
    "py": LanguageSpec(
        "py", "python", (".py",), frozenset({"function_definition"}), frozenset(),
        frozenset({"parameters"}), frozenset(), frozenset({"assignment", "named_expression"}),
        frozenset({"call"}), frozenset({"comment"}),
        frozenset({"class_definition", "function_definition", "lambda", "block", "for_statement", "while_statement", "if_statement", "with_statement", "try_statement"}),
        SourceWrapper("", ""), PY_WORDS, frozenset({"self", "cls"}),
    ),
}


ALIASES = {"csharp": "cs", "python": "py"}
PROMPT_FENCE_LABELS = {"c": "c", "cs": "csharp", "java": "java", "py": "python"}


def language_spec(language: str) -> LanguageSpec:
    normalized = ALIASES.get(language.lower(), language.lower())
    try:
        return LANGUAGES[normalized]
    except KeyError as exc:
        raise ValueError(f"unsupported language: {language}") from exc


def prompt_fence_label(language: str) -> str:
    return PROMPT_FENCE_LABELS[language_spec(language).name]
