import unittest

from scripts.ahef.audit_benchmark_families import holm


class BenchmarkFamilyAuditTests(unittest.TestCase):
    def test_manuscript_eight_family(self):
        values = [0.00006103515625, 0.001203558952489263, 0.0067138671875,
                  0.012435604238369457, 0.05535888671875, 0.0946044921875,
                  0.1181643089332235, 0.29328555139466594]
        rows = holm([{"name": str(i), "p_value": p} for i, p in enumerate(values)])
        self.assertEqual(rows[2]["holm_rank"], 3)
        self.assertEqual(rows[2]["holm_multiplier"], 6)
        self.assertEqual(rows[2]["recomputed_holm_p"], 0.040283203125)
        self.assertEqual(rows[6]["recomputed_holm_p"], rows[5]["recomputed_holm_p"])

    def test_auxiliary_four_family_is_different(self):
        rows = holm([{"name": str(i), "p_value": p} for i, p in enumerate(
            [0.0067138671875, 0.0946044921875, 0.6541026035396191, 0.42201391566394053])])
        self.assertEqual(rows[0]["family_size"], 4)
        self.assertEqual(rows[0]["recomputed_holm_p"], 0.02685546875)

    def test_sorted_rank_retains_comparison_identity(self):
        rows = holm([{"comparison": "last", "p_value": 0.5},
                     {"comparison": "first", "p_value": 0.001},
                     {"comparison": "middle", "p_value": 0.01}])
        self.assertEqual([row["comparison"] for row in rows], ["first", "middle", "last"])
        self.assertEqual([row["holm_rank"] for row in rows], [1, 2, 3])
        self.assertEqual([row["recomputed_holm_p"] for row in rows], [0.003, 0.02, 0.5])


if __name__ == "__main__":
    unittest.main()
