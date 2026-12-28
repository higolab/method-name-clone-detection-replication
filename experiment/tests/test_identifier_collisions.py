from __future__ import annotations

import unittest

from lib.code import IdentifierKind, mask_identifiers, parse_source


SOURCE = """class Pair {
    int first(int value) { int total = value; return total; }
    int second(int value) { int count = value; return count; }
}
"""


class IdentifierCollisionTest(unittest.TestCase):
    def test_parameter_rename_rejects_local_name_in_same_method(self) -> None:
        source = """class Pair {
    int first(int value) { int param_0 = value; return param_0; }
    int second(int value) { return value; }
}
"""

        with self.assertRaisesRegex(ValueError, "identifier collision"):
            mask_identifiers(
                parse_source("java", source, "rewrite"),
                frozenset({IdentifierKind.PARAMETER}),
            )


if __name__ == "__main__":
    unittest.main()
