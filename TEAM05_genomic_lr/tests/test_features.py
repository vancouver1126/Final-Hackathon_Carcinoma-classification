"""실제 데이터 없이 기본 파싱, 수축 및 fold별 피처 선택 검증."""
import unittest
import numpy as np
import pandas as pd

from features import (DIRECTIONS, DIRECTION_INDEX, build_features, make_matrix,
                      parse_records, parse_token, select_pairs)


class FeatureTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(len(DIRECTIONS), 380)
        self.assertEqual(parse_token("R132H"), ("miss", DIRECTION_INDEX["R>H"]))
        self.assertEqual(parse_token("R132R"), ("syn", None))
        self.assertEqual(parse_token("*123*"), ("stop", None))

    def test_feature_selection(self):
        genes = ["IDH1", "TP53", "ATRX", "RB1"]
        frame = pd.DataFrame([
            ["R132H R132H", "WT", "WT", "WT"],
            ["WT", "R175H", "WT", "WT"],
            ["WT", "R175H", "WT", "WT"],
        ], columns=genes)
        records, groups = parse_records(frame, genes)
        self.assertEqual(groups[1], groups[2])
        self.assertEqual(records[0][0][1], ("R132H",))
        data = build_features(records, genes)
        idx = DIRECTION_INDEX["R>H"]
        self.assertAlmostEqual(float(data["all_aasp"][0, idx]), 5/11)
        self.assertEqual(float(data["nonhot_aasp"][0, idx]), 0)
        self.assertEqual(len(select_pairs(data, np.array([0, 1]), minimum=2)), 0)
        keep = select_pairs(data, np.array([1, 2]), minimum=2)
        self.assertEqual(len(keep), 1)
        self.assertEqual(make_matrix(data, keep).shape, (3, 4+1+380+380+3+1+7))


if __name__ == "__main__":
    unittest.main()
