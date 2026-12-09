"""Chỉ số đánh giá dùng chung: chọn ngưỡng F1, ECE và bộ chỉ số phân loại."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

THRESHOLD_GRID = np.round(np.arange(0.20, 0.801, 0.01), 2)


def tune_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Ngưỡng phân loại tối đa F1 trên tập Validation (dùng chung cho mọi mô hình)."""
    return float(max(THRESHOLD_GRID, key=lambda th: f1_score(y_val, (p_val >= th).astype(int), zero_division=0)))


TIER_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
TIER_MIN_RECALL = 0.90     # nhóm Medium + High phải bắt được >= 90% sinh viên At-risk (Low bỏ sót <= 10%)
TIER_MIN_PRECISION = 0.80  # trong nhóm High, >= 80% là At-risk thật (ít cảnh báo sai khi cố vấn liên hệ)


def tune_risk_tiers(y_val: np.ndarray, p_val: np.ndarray,
                    min_recall: float = TIER_MIN_RECALL, min_precision: float = TIER_MIN_PRECISION) -> tuple[float, float]:
    """
    Chọn ngưỡng (Low/Medium, Medium/High) trên tập Validation (Mục 5.2 DSS_plan.docx):
    - low : ngưỡng cao nhất mà tỷ lệ At-risk có P >= low vẫn >= min_recall;
    - high: ngưỡng thấp nhất (> low) mà tỷ lệ At-risk thật trong nhóm P >= high đạt >= min_precision.
    Không đạt được mục tiêu thì lấy biên của lưới (low = 0.05, high = 0.95).
    """
    pos = p_val[y_val == 1]
    low = max((t for t in TIER_GRID if (pos >= t).mean() >= min_recall), default=TIER_GRID[0])
    high = min(
        (t for t in TIER_GRID if t > low and (p_val >= t).any() and y_val[p_val >= t].mean() >= min_precision),
        default=TIER_GRID[-1],
    )
    return float(low), float(high)


def tier_metrics(y_true: np.ndarray, probs: np.ndarray, low: float, high: float) -> dict:
    """Tỷ trọng và tỷ lệ At-risk thực tế trong từng mức, cùng tỷ lệ sinh viên At-risk bị cảnh báo."""
    level = np.where(probs < low, 0, np.where(probs < high, 1, 2))
    out = {}
    for k, name in enumerate(['low', 'medium', 'high']):
        m = level == k
        out[f'share_{name}'] = float(m.mean())
        out[f'risk_rate_{name}'] = float(y_true[m].mean()) if m.any() else float('nan')
    out['recall_flagged'] = float((level[y_true == 1] >= 1).mean())  # Medium + High
    out['recall_high'] = float((level[y_true == 1] == 2).mean())
    return out


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """ECE: trung bình có trọng số |tỷ lệ At-risk thực tế − xác suất dự đoán| trên 10 khoảng xác suất đều nhau."""
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    return float(sum(
        abs(y_true[bins == b].mean() - probs[bins == b].mean()) * (bins == b).mean()
        for b in range(n_bins) if (bins == b).any()
    ))


def compute_all_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(np.int32)
    return {
        'accuracy': float(accuracy_score(y_true, preds)),
        'precision': float(precision_score(y_true, preds, zero_division=0)),
        'recall': float(recall_score(y_true, preds, zero_division=0)),
        'f1': float(f1_score(y_true, preds, zero_division=0)),
        'auc_roc': float(roc_auc_score(y_true, probs)),
        'auc_pr': float(average_precision_score(y_true, probs)),
        'brier': float(brier_score_loss(y_true, probs)),
        'ece': expected_calibration_error(y_true, probs),
    }
