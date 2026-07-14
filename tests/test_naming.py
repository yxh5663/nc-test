from __future__ import annotations

import unittest

from utils.naming import benchmark_stem, safe_component


class NamingTests(unittest.TestCase):
    def test_safe_component_removes_paths_and_special_characters(self) -> None:
        value = safe_component(" /data 1/Qwen:27B*FP8? ")
        self.assertEqual(value, "data-1-Qwen-27B-FP8")
        self.assertNotIn("/", value)
        self.assertNotIn(" ", value)

    def test_reserved_windows_name_is_prefixed(self) -> None:
        self.assertEqual(safe_component("CON"), "_CON")

    def test_benchmark_name_contains_full_case_identity(self) -> None:
        stem = benchmark_stem(
            "Model", "DP1_PP1_TP8_EP8", "inf", 32, 2048, 1024, "2026-01-01-00-00-00"
        )
        self.assertIn("Rinf_C32_IN2048_OUT1024", stem)


if __name__ == "__main__":
    unittest.main()
