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
