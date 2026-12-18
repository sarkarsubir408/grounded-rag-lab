from __future__ import annotations

import math
from collections.abc import Sequence

from .models import RetrievalHit


def abstention_signal(method: str, hits: Sequence[RetrievalHit]) -> float:
    """Return a retriever-specific score feature, not a calibrated probability."""
    if not hits:
        return float("-inf")
    if method == "dense":
        return max(hit.dense_score for hit in hits)
    if method == "bm25":
        return max(hit.bm25_score for hit in hits)
    if method == "hybrid":
        # RRF scores are rank-constant-dependent; calibrate the dense component instead.
        return max(hit.dense_score for hit in hits)
    raise ValueError("method must be dense, bm25, or hybrid")


def _binary_metrics(labels: Sequence[bool], predictions: Sequence[bool]) -> dict[str, float]:
    tp = sum(label and pred for label, pred in zip(labels, predictions))
    tn = sum(not label and not pred for label, pred in zip(labels, predictions))
    fp = sum(not label and pred for label, pred in zip(labels, predictions))
    fn = sum(label and not pred for label, pred in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_accuracy": (recall + specificity) / 2,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
    }


def calibrate_threshold(scores: Sequence[float], answerable: Sequence[bool]) -> dict[str, float | int | str]:
    """Select a validation-only threshold maximizing balanced accuracy; ties reduce false alarms."""
    if len(scores) != len(answerable) or len(scores) < 2:
        raise ValueError("Threshold calibration needs paired validation scores and labels.")
    if len(set(answerable)) < 2:
        raise ValueError("Validation labels must include both answerable and unanswerable queries.")
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("Calibration scores must be finite.")
    candidates = sorted({float(score) for score in scores})
    candidates = [candidates[0] - 1e-9, *candidates, candidates[-1] + 1e-9]
    evaluations = []
    for threshold in candidates:
        predictions = [float(score) >= threshold for score in scores]
        metrics = _binary_metrics(answerable, predictions)
        evaluations.append((metrics["balanced_accuracy"], -metrics["false_positive_rate"], threshold, metrics))
    _, _, threshold, metrics = max(evaluations, key=lambda item: (item[0], item[1], item[2]))
    return {
        "threshold": float(threshold),
        "objective": "validation balanced accuracy; tie-break minimizes false-positive rate",
        "validation_count": len(scores),
        **metrics,
        "status": "provisional; validation score is a decision signal, not a probability",
    }


def is_sufficient(signal: float, threshold: float) -> bool:
    return math.isfinite(signal) and math.isfinite(threshold) and signal >= threshold


def analyze_abstention(
    scores: Sequence[float],
    answerable: Sequence[bool],
    threshold: float,
    case_ids: Sequence[str] | None = None,
) -> dict[str, object]:
    """M6 error analysis at a FIXED threshold; never recalibrates.

    Positive = answerable, predicted positive = score >= threshold (answer).
    false_accept: unanswerable but answered. false_abstain: answerable but
    withheld. answer_coverage: fraction of all cases answered. Use only on
    synthetic/validation-labelled fixtures; preserved calibration artifacts
    and thresholds are inputs here, never modified.
    """
    if len(scores) != len(answerable) or not scores:
        raise ValueError("scores and answerable must be paired and non-empty")
    if case_ids is not None and len(case_ids) != len(scores):
        raise ValueError("case_ids must match scores length")
    ids = list(case_ids) if case_ids is not None else [str(i) for i in range(len(scores))]
    predictions = [float(s) >= threshold for s in scores]
    metrics = _binary_metrics(answerable, predictions)
    false_accepts = [ids[i] for i, (a, p) in enumerate(zip(answerable, predictions)) if p and not a]
    false_abstains = [ids[i] for i, (a, p) in enumerate(zip(answerable, predictions)) if a and not p]
    n_answerable = sum(answerable)
    n_unanswerable = len(answerable) - n_answerable
    return {
        "threshold": float(threshold),
        "total": len(scores),
        "answerable": n_answerable,
        "unanswerable": n_unanswerable,
        "answered": sum(predictions),
        "answer_coverage": sum(predictions) / len(scores),
        "false_accept_count": len(false_accepts),
        "false_accept_rate": len(false_accepts) / n_unanswerable if n_unanswerable else None,
        "false_accept_case_ids": false_accepts,
        "false_abstain_count": len(false_abstains),
        "false_abstain_rate": len(false_abstains) / n_answerable if n_answerable else None,
        "false_abstain_case_ids": false_abstains,
        "balanced_accuracy": metrics["balanced_accuracy"] if n_answerable and n_unanswerable else None,
        "precision": metrics["precision"],
        "recall": metrics["recall"] if n_answerable else None,
        "specificity": metrics["specificity"] if n_unanswerable else None,
        "note": "fixed-threshold analysis only; calibration artifacts unchanged",
    }
