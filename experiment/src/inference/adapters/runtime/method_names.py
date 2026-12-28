from __future__ import annotations

import keyword
import re
from collections.abc import Callable


ASCII_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
C_KEYWORDS = frozenset(
    "auto break case char const continue default do double else enum extern float "
    "for goto if inline int long register restrict return short signed sizeof static "
    "struct switch typedef union unsigned void volatile while _Bool _Complex "
    "_Imaginary".split()
)
CPP_KEYWORDS = C_KEYWORDS | frozenset(
    "alignas alignof and and_eq asm bitand bitor bool catch char8_t char16_t "
    "char32_t class compl concept consteval constexpr constinit const_cast co_await "
    "co_return co_yield decltype delete dynamic_cast explicit export false friend "
    "mutable namespace new noexcept not not_eq nullptr operator or or_eq private "
    "protected public reinterpret_cast requires static_assert static_cast template "
    "this thread_local throw true try typeid typename using virtual wchar_t xor "
    "xor_eq".split()
)
CS_KEYWORDS = frozenset(
    "abstract as base bool break byte case catch char checked class const continue "
    "decimal default delegate do double else enum event explicit extern false finally "
    "fixed float for foreach goto if implicit in int interface internal is lock long "
    "namespace new null object operator out override params private protected public "
    "readonly ref return sbyte sealed short sizeof stackalloc static string struct "
    "switch this throw true try typeof uint ulong unchecked unsafe ushort using virtual "
    "void volatile while".split()
)
JAVA_KEYWORDS = frozenset(
    "abstract assert boolean break byte case catch char class const continue default "
    "do double else enum extends final finally float for goto if implements import "
    "instanceof int interface long native new package private protected public return "
    "short static strictfp super switch synchronized this throw throws transient try "
    "void volatile while true false null".split()
)
JAVASCRIPT_KEYWORDS = frozenset(
    "await break case catch class const continue debugger default delete do else enum "
    "export extends false finally for function if import in instanceof let new null "
    "return super switch this throw true try typeof var void while with yield".split()
)
TYPESCRIPT_KEYWORDS = JAVASCRIPT_KEYWORDS | frozenset(
    "abstract any as asserts bigint boolean declare get infer interface is keyof "
    "module namespace never number object readonly require set string symbol type "
    "undefined unique unknown".split()
)
GO_KEYWORDS = frozenset(
    "break default func interface select case defer go map struct chan else goto "
    "package switch const fallthrough if range type continue for import return var".split()
)
RUBY_KEYWORDS = frozenset(
    "BEGIN END alias and begin break case class def defined do else elsif end ensure "
    "false for if in module next nil not or redo rescue retry return self super then "
    "true undef unless until when while yield".split()
)
RUST_KEYWORDS = frozenset(
    "as break const continue crate else enum extern false fn for if impl in let loop "
    "match mod move mut pub ref return self Self static struct super trait true type "
    "unsafe use where while async await dyn abstract become box do final macro override "
    "priv typeof unsized virtual yield try".split()
)


def _ascii_identifier(name: str, keywords: frozenset[str]) -> bool:
    return bool(ASCII_IDENTIFIER.fullmatch(name)) and name not in keywords


def _unicode_identifier(name: str, *, allow_dollar: bool = False) -> bool:
    if not name:
        return False
    first = name[0]
    if first != "_" and not first.isalpha() and not (allow_dollar and first == "$"):
        return False
    return all(
        character == "_"
        or character.isalnum()
        or (allow_dollar and character == "$")
        for character in name[1:]
    )


def _csharp_identifier(name: str) -> bool:
    escaped = name.startswith("@")
    value = name[1:] if escaped else name
    return _unicode_identifier(value) and (escaped or value not in CS_KEYWORDS)


def _java_identifier(name: str) -> bool:
    return _unicode_identifier(name, allow_dollar=True) and name not in JAVA_KEYWORDS


def _javascript_identifier(name: str) -> bool:
    return (
        _unicode_identifier(name, allow_dollar=True)
        and name not in JAVASCRIPT_KEYWORDS
    )


def _typescript_identifier(name: str) -> bool:
    return (
        _unicode_identifier(name, allow_dollar=True)
        and name not in TYPESCRIPT_KEYWORDS
    )


def _go_identifier(name: str) -> bool:
    return _unicode_identifier(name) and name not in GO_KEYWORDS


def _ruby_identifier(name: str) -> bool:
    value = name[:-1] if name.endswith(("?", "!", "=")) else name
    return (
        bool(value)
        and (value[0] == "_" or value[0].islower())
        and all(character == "_" or character.isalnum() for character in value[1:])
        and value not in RUBY_KEYWORDS
    )


def _rust_identifier(name: str) -> bool:
    raw = name.startswith("r#")
    value = name[2:] if raw else name
    return (
        value != "_"
        and _unicode_identifier(value)
        and (raw or value not in RUST_KEYWORDS)
    )


METHOD_NAME_RULES: dict[str, Callable[[str], bool]] = {
    "c": lambda name: _ascii_identifier(name, C_KEYWORDS),
    "cpp": lambda name: _ascii_identifier(name, CPP_KEYWORDS),
    "cs": _csharp_identifier,
    "java": _java_identifier,
    "javascript": _javascript_identifier,
    "typescript": _typescript_identifier,
    "go": _go_identifier,
    "ruby": _ruby_identifier,
    "rust": _rust_identifier,
    "py": lambda name: name.isidentifier() and not keyword.iskeyword(name),
}


def valid_method_name(language: str, name: str) -> bool:
    try:
        rule = METHOD_NAME_RULES[language]
    except KeyError as exc:
        raise ValueError(
            f"unsupported method-naming result language: {language}"
        ) from exc
    return rule(name)
