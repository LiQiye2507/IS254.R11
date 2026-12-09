"""Kiểm thử chọn ngưỡng 3 mức rủi ro trên tập Validation. Chạy: python -m pytest tests -q"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '4.Model_training', 'scripts'))
from metrics import tier_metrics, tune_risk_tiers


def test_tiers_meet_targets_on_validation():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    p = np.clip(0.5 + (y - 0.5) * 0.4 + rng.normal(0, 0.2, y.size), 0, 1)
    low, high = tune_risk_tiers(y, p)
    m = tier_metrics(y, p, low, high)
    assert low < high
    assert m['recall_flagged'] >= 0.90
    assert m['risk_rate_high'] >= 0.80
    assert abs(m['share_low'] + m['share_medium'] + m['share_high'] - 1) < 1e-9


def test_unreachable_precision_falls_back_to_grid_edge():
    y = np.array([0, 1] * 50)
    p = np.full(y.size, 0.5)  # mô hình không phân biệt được: không nhóm nào đạt 80% At-risk
    assert tune_risk_tiers(y, p)[1] == 0.95
