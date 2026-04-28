"""
src/fairness_metrics.py
=======================
Fairness Metrics – FairHire
Evaluates selection fairness across demographic groups using
the Fairlearn library.

Metrics computed
----------------
1. Demographic Parity Difference  – selection rate gap across groups.
   Ideal: 0.0  (groups are selected at equal rates).
2. Demographic Parity Ratio       – ratio of min/max selection rates.
   Ideal: 1.0  (all groups equally likely to be selected).
3. Equal Opportunity Difference   – TPR gap across groups (requires y_true).
   Ideal: 0.0  (groups have equal true-positive rate).
4. Disparate Impact Ratio         – EEOC "4/5ths rule".
   Flag if any group ratio < 0.80.
5. Per-group selection statistics (count, selected, rate).

Usage
-----
>>> from src.fairness_metrics import FairnessEvaluator
>>> evaluator = FairnessEvaluator()
>>> report = evaluator.evaluate(
...     scores=[0.8, 0.6, 0.9, 0.4, 0.7, 0.3],
...     groups=["A", "B", "A", "B", "A", "B"],
...     threshold=0.5,
... )
>>> print(report.summary)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger

# Fairlearn metric helpers
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    selection_rate,
    true_positive_rate,
    false_positive_rate,
)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class GroupStats:
    """Per-demographic-group statistics."""
    group: str
    count: int
    selected: int
    selection_rate: float
    true_positive_rate: Optional[float] = None
    false_positive_rate: Optional[float] = None


@dataclass
class FairnessReport:
    """
    Comprehensive fairness evaluation report.

    Attributes
    ----------
    demographic_parity_difference : Max selection-rate gap (lower is fairer).
    demographic_parity_ratio      : Min/max selection-rate ratio (higher is fairer).
    equal_opportunity_difference  : Max TPR gap (None if y_true unavailable).
    disparate_impact_ratio        : EEOC 4/5ths ratio (>= 0.8 = pass).
    disparate_impact_pass         : Boolean EEOC compliance flag.
    group_stats                   : Per-group breakdown.
    overall_selection_rate        : Fraction selected overall.
    threshold                     : Decision threshold used.
    summary                       : Plain-English summary.
    recommendations               : Actionable recommendations.
    """

    demographic_parity_difference: float
    demographic_parity_ratio: float
    equal_opportunity_difference: Optional[float]
    disparate_impact_ratio: float
    disparate_impact_pass: bool
    group_stats: list[GroupStats]
    overall_selection_rate: float
    threshold: float
    summary: str
    recommendations: list[str]

    def to_dict(self) -> dict:
        return {
            "demographic_parity_difference": round(self.demographic_parity_difference, 4),
            "demographic_parity_ratio": round(self.demographic_parity_ratio, 4),
            "equal_opportunity_difference": (
                round(self.equal_opportunity_difference, 4)
                if self.equal_opportunity_difference is not None
                else None
            ),
            "disparate_impact_ratio": round(self.disparate_impact_ratio, 4),
            "disparate_impact_pass": self.disparate_impact_pass,
            "overall_selection_rate": round(self.overall_selection_rate, 4),
            "threshold": self.threshold,
            "group_stats": [
                {
                    "group": g.group,
                    "count": g.count,
                    "selected": g.selected,
                    "selection_rate": round(g.selection_rate, 4),
                    "true_positive_rate": (
                        round(g.true_positive_rate, 4)
                        if g.true_positive_rate is not None
                        else None
                    ),
                    "false_positive_rate": (
                        round(g.false_positive_rate, 4)
                        if g.false_positive_rate is not None
                        else None
                    ),
                }
                for g in self.group_stats
            ],
            "summary": self.summary,
            "recommendations": self.recommendations,
        }


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class FairnessEvaluator:
    """
    Evaluate demographic fairness of a hiring pipeline.

    Parameters
    ----------
    disparate_impact_threshold : float
        EEOC 4/5ths threshold. Default 0.80.
    parity_tolerance : float
        Acceptable demographic parity difference. Default 0.10.

    Usage
    -----
    evaluator = FairnessEvaluator()

    # Minimal: just scores + group labels
    report = evaluator.evaluate(
        scores=[0.8, 0.6, 0.9, 0.4],
        groups=["M", "F", "M", "F"],
        threshold=0.6,
    )

    # Full: include ground-truth labels for equal opportunity
    report = evaluator.evaluate(
        scores=[0.8, 0.6, 0.9, 0.4],
        groups=["M", "F", "M", "F"],
        y_true=[1, 1, 0, 0],
        threshold=0.6,
    )
    """

    def __init__(
        self,
        disparate_impact_threshold: float = 0.80,
        parity_tolerance: float = 0.10,
    ) -> None:
        self.disparate_impact_threshold = disparate_impact_threshold
        self.parity_tolerance = parity_tolerance

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        scores: list[float],
        groups: list[str],
        threshold: float = 0.5,
        y_true: Optional[list[int]] = None,
        candidate_ids: Optional[list[str]] = None,
    ) -> FairnessReport:
        """
        Compute fairness metrics for a set of scored candidates.

        Parameters
        ----------
        scores        : Continuous match scores [0, 1] per candidate.
        groups        : Sensitive attribute label per candidate
                        (e.g. 'M'/'F', 'GroupA'/'GroupB').
        threshold     : Decision threshold to binarise scores.
        y_true        : Ground-truth hire labels (1=hired, 0=not). Optional.
        candidate_ids : Optional list of candidate identifiers for logging.
        """
        if len(scores) != len(groups):
            raise ValueError("scores and groups must have equal length.")
        if y_true is not None and len(y_true) != len(scores):
            raise ValueError("y_true must have same length as scores.")

        scores_arr = np.array(scores, dtype=float)
        groups_arr = np.array(groups, dtype=str)
        y_pred = (scores_arr >= threshold).astype(int)

        # ── Core Fairlearn metrics ────────────────────────────────────
        dp_diff = float(
            demographic_parity_difference(
                y_true=y_pred,          # no ground truth needed; use predictions
                y_pred=y_pred,
                sensitive_features=groups_arr,
            )
        )
        dp_ratio = float(
            demographic_parity_ratio(
                y_true=y_pred,
                y_pred=y_pred,
                sensitive_features=groups_arr,
            )
        )

        # Equal opportunity (requires y_true)
        eod: Optional[float] = None
        if y_true is not None:
            try:
                eod = float(
                    equalized_odds_difference(
                        y_true=np.array(y_true),
                        y_pred=y_pred,
                        sensitive_features=groups_arr,
                    )
                )
            except Exception as exc:
                logger.warning(f"[FairnessEvaluator] EOD failed: {exc}")

        # ── Disparate impact (EEOC 4/5ths rule) ──────────────────────
        group_rates = self._group_selection_rates(y_pred, groups_arr)
        rates = list(group_rates.values())
        di_ratio = min(rates) / max(rates) if max(rates) > 0 else 1.0
        di_pass = di_ratio >= self.disparate_impact_threshold

        # ── Per-group stats ───────────────────────────────────────────
        group_stats = self._per_group_stats(
            y_pred, groups_arr,
            y_true=np.array(y_true) if y_true else None,
        )

        overall_rate = float(y_pred.mean())

        recommendations = self._recommendations(dp_diff, di_ratio, di_pass, eod)
        summary = self._build_summary(dp_diff, dp_ratio, di_ratio, di_pass, eod)

        logger.info(
            "[FairnessEvaluator] DPD={:.3f} DPR={:.3f} DI={:.3f} EEOC={}",
            dp_diff,
            dp_ratio,
            di_ratio,
            "PASS" if di_pass else "FAIL",
        )

        return FairnessReport(
            demographic_parity_difference=round(dp_diff, 4),
            demographic_parity_ratio=round(dp_ratio, 4),
            equal_opportunity_difference=eod,
            disparate_impact_ratio=round(di_ratio, 4),
            disparate_impact_pass=di_pass,
            group_stats=group_stats,
            overall_selection_rate=round(overall_rate, 4),
            threshold=threshold,
            summary=summary,
            recommendations=recommendations,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _group_selection_rates(
        y_pred: np.ndarray,
        groups: np.ndarray,
    ) -> dict[str, float]:
        result: dict[str, float] = {}
        for g in np.unique(groups):
            mask = groups == g
            result[g] = float(y_pred[mask].mean()) if mask.sum() > 0 else 0.0
        return result

    @staticmethod
    def _per_group_stats(
        y_pred: np.ndarray,
        groups: np.ndarray,
        y_true: Optional[np.ndarray] = None,
    ) -> list[GroupStats]:
        stats: list[GroupStats] = []
        for g in sorted(np.unique(groups)):
            mask = groups == g
            count = int(mask.sum())
            selected = int(y_pred[mask].sum())
            rate = selected / count if count else 0.0

            tpr: Optional[float] = None
            fpr: Optional[float] = None
            if y_true is not None:
                yt_g = y_true[mask]
                yp_g = y_pred[mask]
                tp = int(((yp_g == 1) & (yt_g == 1)).sum())
                fn = int(((yp_g == 0) & (yt_g == 1)).sum())
                fp = int(((yp_g == 1) & (yt_g == 0)).sum())
                tn = int(((yp_g == 0) & (yt_g == 0)).sum())
                tpr = tp / (tp + fn) if (tp + fn) > 0 else None
                fpr = fp / (fp + tn) if (fp + tn) > 0 else None

            stats.append(
                GroupStats(
                    group=g,
                    count=count,
                    selected=selected,
                    selection_rate=round(rate, 4),
                    true_positive_rate=round(tpr, 4) if tpr is not None else None,
                    false_positive_rate=round(fpr, 4) if fpr is not None else None,
                )
            )
        return stats

    def _recommendations(
        self,
        dp_diff: float,
        di_ratio: float,
        di_pass: bool,
        eod: Optional[float],
    ) -> list[str]:
        recs: list[str] = []
        if dp_diff > self.parity_tolerance:
            recs.append(
                f"Demographic Parity Difference ({dp_diff:.2f}) exceeds tolerance "
                f"({self.parity_tolerance}). Consider re-calibrating the scoring "
                "threshold per group or applying post-processing fairness constraints."
            )
        if not di_pass:
            recs.append(
                f"Disparate Impact Ratio ({di_ratio:.2f}) is below the EEOC 4/5ths "
                f"threshold ({self.disparate_impact_threshold}). Review job requirements "
                "for potential proxies of protected attributes."
            )
        if eod is not None and abs(eod) > 0.10:
            recs.append(
                f"Equal Opportunity Difference ({eod:.2f}) is elevated. "
                "The model may be systematically under-selecting qualified candidates "
                "from certain groups."
            )
        if not recs:
            recs.append(
                "No significant fairness issues detected at current threshold. "
                "Continue monitoring as candidate pool evolves."
            )
        return recs

    @staticmethod
    def _build_summary(
        dp_diff: float,
        dp_ratio: float,
        di_ratio: float,
        di_pass: bool,
        eod: Optional[float],
    ) -> str:
        parts = [
            f"Demographic Parity Difference: {dp_diff:.3f}",
            f"Demographic Parity Ratio: {dp_ratio:.3f}",
            f"Disparate Impact Ratio: {di_ratio:.3f} ({'PASS' if di_pass else 'FAIL – EEOC 4/5ths'})",
        ]
        if eod is not None:
            parts.append(f"Equal Opportunity Difference: {eod:.3f}")
        return " | ".join(parts)


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    import random

    random.seed(42)
    n = 60
    scores = [round(random.uniform(0.2, 0.95), 2) for _ in range(n)]
    # Introduce artificial disparity: group B gets slightly lower scores
    groups = ["A" if i % 3 != 0 else "B" for i in range(n)]
    scores = [
        s - 0.15 if g == "B" else s
        for s, g in zip(scores, groups)
    ]
    y_true = [1 if s > 0.6 else 0 for s in scores]

    evaluator = FairnessEvaluator()
    report = evaluator.evaluate(scores, groups, threshold=0.5, y_true=y_true)
    print(json.dumps(report.to_dict(), indent=2))