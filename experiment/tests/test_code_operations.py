from __future__ import annotations

import unittest

from lib.code import (
    IdentifierKind,
    extract_method,
    extract_method_pair,
    mask_identifiers,
    parse_methods,
    parse_source,
    remove_comments,
    rename_method,
)

JAVA_PAIR = """class Pair {
    // remove me
    int sum(int value) {
        int total = value;
        return value == 0 ? total : sum(value - 1);
    }

    int sum(int value) {
        String text = "// keep me";
        int total = value + 1;
        return other.sum(total);
    }
}
"""


class CodeOperationsTest(unittest.TestCase):
    def test_shared_pipeline_supports_every_registered_language(self) -> None:
        fixtures = {
            "c": "int first(int x) { /* gone */ return x; }\nint second(int y) { return y; }\n",
            "cs": "class Pair { int First(int x) { // gone\n return x; } int Second(int y) { return y; } }\n",
            "java": "class Pair { int first(int x) { /* gone */ return x; } int second(int y) { return y; } }\n",
            "python": "def first(x):\n    # gone\n    return x\n\ndef second(y):\n    return y\n",
        }

        for language, source in fixtures.items():
            with self.subTest(language=language):
                parsed = parse_source(language, source, "rewrite")
                self.assertEqual(len(extract_method_pair(parsed).methods), 2)
                uncommented = remove_comments(parsed)
                self.assertNotIn("gone", uncommented.code)
                masked = mask_identifiers(
                    parse_source(language, uncommented.code, "rewrite"),
                    frozenset({IdentifierKind.METHOD}),
                )
                self.assertIn("method_0", masked.code)
                self.assertIn("method_1", masked.code)

    def test_extracts_exactly_two_outer_methods_in_source_order(self) -> None:
        pair = extract_method_pair(parse_source("java", JAVA_PAIR, "rewrite"))

        self.assertEqual([item.index for item in pair.methods], [0, 1])
        self.assertEqual([item.name for item in pair.methods], ["sum", "sum"])
        self.assertIn("return value == 0", extract_method(pair, 0).code)

    def test_java_constructors_are_not_method_pair_members(self) -> None:
        source = "class Pair { Pair(int value) { } Pair(String value) { } }"

        with self.assertRaisesRegex(ValueError, "exactly 2 methods; found 0"):
            extract_method_pair(parse_source("java", source, "rewrite"))

    def test_constructor_does_not_complete_a_one_method_pair(self) -> None:
        source = "class Pair { Pair(int value) { } int read() { return 1; } }"

        with self.assertRaisesRegex(ValueError, "exactly 2 methods; found 1"):
            extract_method_pair(parse_source("java", source, "rewrite"))


    def test_anonymous_methods_inside_constructors_do_not_form_a_pair(self) -> None:
        source = (
            "class Pair { "
            "Pair() { use(new Listener() { public void run() { } }); } "
            "Pair(int value) { use(new Listener() { public void run() { } }); } "
            "}"
        )

        with self.assertRaisesRegex(ValueError, "exactly 2 methods; found 0"):
            extract_method_pair(parse_source("java", source, "rewrite"))

    def test_nested_local_function_is_not_a_third_pair_member(self) -> None:
        source = (
            "class Pair { "
            "int First(int value) { int Nested(int x) { return x; } return Nested(value); } "
            "int Second(int value) { return value; } "
            "}"
        )

        pair = extract_method_pair(parse_source("cs", source, "rewrite"))

        self.assertEqual([item.name for item in pair.methods], ["First", "Second"])


    def test_local_function_parameters_are_not_outer_method_symbols(self) -> None:
        source = (
            "class Pair { "
            "int First(int visible) { "
            "int Nested(int hidden) { return hidden; } return Nested(visible); } "
            "int Second(int value) { return value; } "
            "}"
        )

        result = mask_identifiers(
            parse_source("cs", source, "rewrite"),
            frozenset({IdentifierKind.PARAMETER}),
        )

        self.assertIn("int First(int param_0)", result.code)
        self.assertIn("int Nested(int hidden) { return hidden; }", result.code)

    def test_comment_removal_preserves_lines_and_comment_like_strings(self) -> None:
        parsed = parse_source("java", JAVA_PAIR, "rewrite")

        result = remove_comments(parsed)

        self.assertEqual(result.code.count("\n"), JAVA_PAIR.count("\n"))
        self.assertNotIn("remove me", result.code)
        self.assertIn('"// keep me"', result.code)
        self.assertTrue(result.verified)

    def test_method_rename_changes_only_its_own_recursive_calls(self) -> None:
        parsed = parse_source("java", JAVA_PAIR, "rewrite")
        pair = extract_method_pair(parsed)

        first = rename_method(
            parse_methods("java", pair.methods[0].code, "rewrite"),
            "firstSum",
        )
        second = rename_method(
            parse_methods("java", pair.methods[1].code, "rewrite"),
            "secondSum",
        )

        self.assertIn("int firstSum(int value)", first.code)
        self.assertIn("firstSum(value - 1)", first.code)
        self.assertIn("int secondSum(int value)", second.code)
        self.assertIn("other.sum(total)", second.code)

    def test_parameter_and_local_renames_are_scope_limited(self) -> None:
        parsed = parse_source("java", JAVA_PAIR, "rewrite")

        result = mask_identifiers(
            parsed,
            frozenset({IdentifierKind.PARAMETER, IdentifierKind.LOCAL_VARIABLE}),
        )

        self.assertIn("int sum(int param_0)", result.code)
        self.assertIn("int var_0 = param_0", result.code)
        self.assertIn("int var_1 = param_0 + 1", result.code)

    def test_mask_kinds_use_deterministic_names_per_method(self) -> None:
        result = mask_identifiers(
            parse_source("java", JAVA_PAIR, "rewrite"),
            frozenset(
                {
                    IdentifierKind.METHOD,
                    IdentifierKind.PARAMETER,
                    IdentifierKind.LOCAL_VARIABLE,
                }
            ),
        )

        self.assertIn("int method_0(int param_0)", result.code)
        self.assertIn("int var_0 = param_0", result.code)
        self.assertIn("int method_1(int param_0)", result.code)
        self.assertIn("int var_1 = param_0 + 1", result.code)

    def test_invalid_identifier_is_rejected_before_editing(self) -> None:
        with self.assertRaisesRegex(ValueError, "valid Java identifier"):
            pair = extract_method_pair(parse_source("java", JAVA_PAIR, "rewrite"))
            rename_method(
                parse_methods("java", pair.methods[0].code, "rewrite"),
                "not-valid",
            )

    def test_method_rename_rejects_two_method_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly 1 method; found 2"):
            rename_method(
                parse_methods(
                    "java",
                    "int first() { return 1; }\nint second() { return 2; }",
                    "rewrite",
                ),
                "renamed",
            )

    def test_method_rename_rejects_file_parse_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "parsed with parse_methods"):
            rename_method(
                parse_source("java", "class Pair { int first() { return 1; } }"),
                "renamed",
            )

    def test_python_method_rename_allows_local_collision_without_self_call(self) -> None:
        result = rename_method(
            parse_methods(
                "python",
                "def original(value):\n    total = value + 1\n    return total\n",
                "rewrite",
            ),
            "total",
        )

        self.assertIn("def total(value):", result.code)
        self.assertIn("total = value + 1", result.code)
        self.assertTrue(result.verified)

    def test_python_method_rename_allows_parameter_collision_without_self_call(self) -> None:
        result = rename_method(
            parse_methods(
                "python",
                "def original(value):\n    return value\n",
                "rewrite",
            ),
            "value",
        )

        self.assertIn("def value(value):", result.code)
        self.assertTrue(result.verified)

    def test_python_method_rename_rejects_parameter_collision_with_self_call(self) -> None:
        with self.assertRaisesRegex(ValueError, "collides with a parameter"):
            rename_method(
                parse_methods(
                    "python",
                    "def original(method_0):\n    return original(method_0)\n",
                    "rewrite",
                ),
                "method_0",
            )

    def test_java_method_fragments_are_parsed_without_a_wrapper(self) -> None:
        source = "int first(int x) { return x; }\nint second(int y) { return y; }\n"

        parsed = parse_methods("java", source, "rewrite")
        pair = extract_method_pair(parsed)

        self.assertEqual([method.name for method in pair.methods], ["first", "second"])
        self.assertEqual(parsed.source_start, 0)
        self.assertEqual(pair.parse_strategy, "tree_sitter:methods")

    def test_csharp_method_fragments_receive_the_configured_class_wrapper(self) -> None:
        source = "int First(int x) { return x; }\nint Second(int y) { return y; }\n"

        parsed = parse_methods("cs", source, "rewrite")
        pair = extract_method_pair(parsed)

        self.assertEqual([method.name for method in pair.methods], ["First", "Second"])
        self.assertGreater(parsed.source_start, 0)
        self.assertEqual(pair.parse_strategy, "tree_sitter:methods:wrapped")

    def test_c_method_fragments_do_not_receive_a_wrapper(self) -> None:
        source = "int first(int x) { return x; }\nint second(int y) { return y; }\n"

        pair = extract_method_pair(parse_methods("c", source, "rewrite"))

        self.assertEqual([method.name for method in pair.methods], ["first", "second"])
        self.assertEqual(pair.parse_strategy, "tree_sitter:methods")

    def test_syntax_error_is_reported_without_another_parse_strategy(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            r"failed to parse java file with tree-sitter \(1 error node\(s\)\)",
        ):
            parse_source("java", "class Pair { int broken( {")


if __name__ == "__main__":
    unittest.main()
