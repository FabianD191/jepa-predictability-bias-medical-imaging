"""Summarize recovery on fixed rows with shared bootstrap draws."""

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts import recovery_protocol as common


def summarize(labels, predictions, classes, groups, universe, task, reference):
    lookup = {g: i for i, g in enumerate(universe)}
    gi = np.asarray([lookup[g] for g in groups])
    draws = np.random.default_rng(common.SEED).multinomial(
        len(universe), np.full(len(universe), 1 / len(universe)), size=1000
    )
    levels = {s: reference["levels"][s] for s in ("baseline", "rich_baseline")}
    reps = {
        s: np.asarray(v["_skill_replicates"], dtype=float) for s, v in levels.items()
    }
    for state, prob in predictions.items():
        scorer = common.ClassScorer(labels, prob, classes)
        observed = scorer(np.ones(len(labels)))
        point = float(common.primary_values(observed, classes, task))
        assert np.isclose(point, common.metric_skill(labels, prob, classes, task))
        samples = np.asarray([scorer(w[gi]) for w in draws])
        values = common.primary_values(samples, classes, task)
        reps[state] = values
        levels[state] = {
            "skill": point,
            "skill_ci95": common.interval(values),
            "valid_bootstraps": int(np.isfinite(values).sum()),
            "_skill_replicates": common.finite(values),
            "per_class": {
                str(c): {
                    "prevalence": observed[j, 2],
                    "ap": observed[j, 0],
                    "skill": observed[j, 1],
                    "prevalence_ci95": common.interval(samples[:, j, 2]),
                    "ap_ci95": common.interval(samples[:, j, 0]),
                    "skill_ci95": common.interval(samples[:, j, 1]),
                    "auroc": roc_auc_score(labels == c, prob[:, j]),
                }
                for j, c in enumerate(classes)
            },
        }
    ratios = {}
    for floor in ("baseline", "rich_baseline"):
        gap = levels["teacher"]["skill"] - levels[floor]["skill"]
        delta = levels["predicted"]["skill"] - levels[floor]["skill"]
        gaps = reps["teacher"] - reps[floor]
        nums = reps["predicted"] - reps[floor]
        values = np.divide(nums, gaps, out=np.full(1000, np.nan), where=gaps > 1e-9)
        ci = common.interval(gaps)
        valid = int(np.isfinite(values).sum())
        ratios[floor] = {
            "rho": delta / gap if gap > 1e-9 else None,
            "rho_ci95": common.interval(values),
            "_rho_replicates": common.finite(values),
            "floor_to_ceiling_gap": gap,
            "gap_ci95": ci,
            "prediction_above_floor": delta,
            "valid_ratio_bootstraps": valid,
            "estimable": bool(
                gap > 0.1 and ci[0] is not None and ci[0] > 0 and valid >= 950
            ),
        }
    return common.finite({"levels": levels, "recoverability": ratios})
