"""Split conformal multiclass sets and paired exact comparisons on fixed samples."""

from collections import Counter
from decimal import Decimal
from fractions import Fraction
from itertools import combinations
import math

import numpy as np
from scipy.stats import binomtest


def probability_matrix(values):
    matrix = np.asarray(values, dtype=float)
    if (
        matrix.ndim != 2
        or not matrix.shape[0]
        or matrix.shape[1] < 2
        or not np.isfinite(matrix).all()
        or np.any((matrix < 0) | (matrix > 1))
        or not np.allclose(matrix.sum(axis=1), 1, atol=1e-8, rtol=0)
    ):
        raise ValueError("invalid multiclass probability rows")
    return matrix


def calibrate(probabilities, true_indices, alpha="0.1"):
    matrix = probability_matrix(probabilities)
    targets = np.asarray(true_indices)
    alpha = Fraction(str(alpha))
    if not 0 < alpha < 1 or targets.shape != (len(matrix),) or targets.dtype.kind not in "iu":
        raise ValueError("invalid target vector or miscoverage")
    if np.any((targets < 0) | (targets >= matrix.shape[1])):
        raise ValueError("target outside declared labels")
    rank = math.ceil((len(matrix) + 1) * (1 - alpha))
    scores = 1.0 - matrix[np.arange(len(matrix)), targets]
    # One includes every class if the finite-sample rank exceeds the observed range.
    threshold = 1.0 if rank > len(scores) else float(np.partition(scores, rank - 1)[rank - 1])
    return {"rows": len(matrix), "rank": rank, "alpha": str(float(alpha)), "threshold": threshold}


def prediction_sets(probabilities, threshold):
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("threshold outside [0,1]")
    return 1.0 - probability_matrix(probabilities) <= threshold


def paired_exact(left, right):
    if len(left) != len(right) or not len(left):
        raise ValueError("comparison requires equally many paired outcomes")
    groups = Counter(zip(left, right, strict=True))
    b, c = groups[True, False], groups[False, True]
    return {
        "both_correct": groups[True, True],
        "left_only": b,
        "right_only": c,
        "both_incorrect": groups[False, False],
        "p_two_sided": float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0,
    }


def comparison(rows, expected_count):
    if len(rows) != expected_count or not expected_count:
        raise ValueError("comparison requires all frozen IDs")
    if len({row["id"] for row in rows}) != expected_count:
        raise ValueError("duplicate evaluation IDs")
    methods = ("local", "teacher", "cascade")
    outcomes = {key: [] for key in methods}
    counts = {key: Counter() for key in methods}
    usage = {key: Counter() for key in methods}
    money = {key: Decimal(0) for key in methods}
    sizes, covered, referred, local_missing = Counter(), 0, 0, 0
    for row in rows:
        local, teacher = row["local"], row["teacher"]
        route = local is not None and local["set_size"] != 1
        if local:
            sizes[local["set_size"]] += 1
            covered += local["covered"]
            referred += route
        else:
            local_missing += 1
        outputs = {
            "local": local and local["predicted"],
            "teacher": teacher and teacher["label"],
            "cascade": (teacher and teacher["label"]) if route else (local and local["singleton"]),
        }
        for key, value in outputs.items():
            outcomes[key].append(value == row["gold"])
            counts[key]["missing_predictions"] += value is None
            needs_api = key == "teacher" or (key == "cascade" and route)
            if needs_api:
                counts[key]["eligible_api_calls"] += 1
                if teacher:
                    counts[key]["dispatched_calls"] += 1
                    if teacher["usage"] is None:
                        counts[key]["unknown_calls"] += 1
                    else:
                        usage[key].update(teacher["usage"])
                        money[key] += Decimal(teacher["cost"])
                else:
                    counts[key]["not_dispatched"] += 1
    result = {}
    for key in methods:
        correct = sum(outcomes[key])
        result[key] = {
            "correct": correct,
            "rows": expected_count,
            "accuracy": correct / expected_count,
            **{
                k: counts[key][k]
                for k in (
                    "missing_predictions",
                    "eligible_api_calls",
                    "dispatched_calls",
                    "unknown_calls",
                    "not_dispatched",
                )
            },
            "confirmed_usage": dict(usage[key]),
            "confirmed_api_yuan": str(money[key]),
            "confirmed_api_yuan_per_1000": str(money[key] * 1000 / expected_count),
        }
    fully_priced = not any(
        counts[k]["unknown_calls"] or counts[k]["not_dispatched"] for k in ("cascade", "teacher")
    )
    return {
        "methods": result,
        "confirmed_cost_ratio_cascade_to_teacher": float(money["cascade"] / money["teacher"])
        if fully_priced and not local_missing and money["teacher"]
        else None,
        "set_size_counts": {str(k): v for k, v in sorted(sizes.items())},
        "covered": covered,
        "observed_coverage_frozen_denominator": covered / expected_count,
        "referred": referred,
        "referral_rate_frozen_denominator": referred / expected_count,
        "missing_local_sets": local_missing,
        "paired": {
            a + "_vs_" + b: paired_exact(outcomes[a], outcomes[b])
            for a, b in combinations(methods, 2)
        },
    }
