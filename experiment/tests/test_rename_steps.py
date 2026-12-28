from __future__ import annotations

import unittest

from lib.code import extract_method, extract_method_pair, parse_methods, parse_source, rename_method


MASKED = """class Pair {
    int method_0(int value) { return value == 0 ? 0 : method_0(value - 1); }
    int method_1(int value) { return other.method_1(value); }
}
"""


class RenameStepsTest(unittest.TestCase):
    def test_good_name_application_renames_only_self_calls(self) -> None:
        pair = extract_method_pair(parse_source("java", MASKED, "rewrite"))
        first = extract_method(pair, 0)
        second = extract_method(pair, 1)

        renamed_first = rename_method(
            parse_methods("java", first.code, "rewrite"), "sumValues"
        )
        renamed_second = rename_method(
            parse_methods("java", second.code, "rewrite"), "readValue"
        )

        self.assertIn("int sumValues(int value)", renamed_first.code)
        self.assertIn("sumValues(value - 1)", renamed_first.code)
        self.assertNotIn("method_1", renamed_first.code)
        self.assertIn("int readValue(int value)", renamed_second.code)
        self.assertIn("other.method_1(value)", renamed_second.code)


if __name__ == "__main__":
    unittest.main()
