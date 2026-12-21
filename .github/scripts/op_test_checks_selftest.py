# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import ast
import unittest
from textwrap import dedent

from check_op_tests import new_unchecked_lines, unchecked_comparisons
from op_test_runner import test_runner


def parse(source):
    return ast.parse(dedent(source).strip())


class TestRunner(unittest.TestCase):
    def test_pytest_cases(self):
        cases = [
            "def test_shape(fixture): assert fixture.shape",
            "class TestOutput:\n    def test_shape(self): assert True",
            "from unittest import TestCase\nclass Example(TestCase):\n    def test_value(self): pass",
            "from other_test import test_shape",
        ]
        for source in cases:
            with self.subTest(source=source):
                self.assertEqual(
                    test_runner("op_tests/test_sample.py", parse(source)), "pytest"
                )

    def test_script_cases(self):
        cases = [
            """
            def main():
                launch()
            if __name__ == "__main__":
                main()
            """,
            """
            def test_kernel(rows):
                assert run_kernel(rows)
            for rows in shapes:
                test_kernel(rows)
            """,
        ]
        for source in cases:
            with self.subTest(source=source):
                self.assertEqual(
                    test_runner("op_tests/test_sample.py", parse(source)), "script"
                )

    def test_definition_without_a_runner(self):
        cases = [
            "import torch\ntorch.set_default_device('cuda')\ndef helper(): pass",
            """
            def main():
                print("help")
            if "__main__" == __name__:
                main()
            """,
            "if __name__ == '__main__': raise SystemExit(0)",
            "class TestEmpty:\n    def __init__(self): pass\n    def test_a(self): pass",
            "def check_case(): pass\nif False:\n    check_case()",
        ]
        for source in cases:
            with self.subTest(source=source):
                self.assertIsNone(test_runner("op_tests/test_sample.py", parse(source)))


class TestAccuracyLint(unittest.TestCase):
    def test_failing_checks(self):
        cases = [
            "assertAllclose(actual, expected)",
            "assert checkAllclose(actual, expected) <= 0.05",
            "assert not checkAllclose(actual, expected)",
            "ratio = checkAllclose(actual, expected)\nassert ratio <= limit, ratio",
            "ratio = checkAllclose(actual, expected)\nif ratio > limit: pytest.fail('mismatch')",
            "if checkAllclose(actual, expected): raise AssertionError('mismatch')",
        ]
        for source in cases:
            with self.subTest(source=source):
                self.assertEqual(list(unchecked_comparisons(parse(source))), [])

    def test_log_only_checks(self):
        cases = [
            "checkAllclose(actual, expected, catastrophic_check=True)",
            "ratio = test_common.checkAllclose(actual, expected)\nprint(ratio)",
            "ratio = checkAllclose(actual, expected)\nassert ok, ratio",
            "ratio = checkAllclose(actual, expected)\nif ratio > 0.05: print(ratio)",
            "ratio = checkAllclose(actual, expected)\nratio = 0\nassert ratio == 0",
            "from aiter.test_common import checkAllclose as compare\ncompare(actual, expected)",
            "def test_a():\n    return {'ratio': checkAllclose(actual, expected)}",
        ]
        for source in cases:
            with self.subTest(source=source):
                self.assertEqual(len(list(unchecked_comparisons(parse(source)))), 1)

    def test_new_violations_in_diff(self):
        before = parse("""
            checkAllclose(a, b)
            ratio = checkAllclose(c, d)
            assert ratio <= limit
        """)
        after = parse("""
            checkAllclose(a, b)
            ratio = checkAllclose(c, d)
            checkAllclose(e, f)
        """)
        self.assertEqual(list(new_unchecked_lines(after, before)), [2, 3])


if __name__ == "__main__":
    unittest.main()
