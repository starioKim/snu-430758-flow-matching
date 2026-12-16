"""Summarize solver scores and paired differences across seeds and test sets."""

from overnight_evaluation import summarize


def report_scores(raw, pairs, weights):
    return {
        "scores": {
            arm: {
                solver: {metric: {**summarize(matrix, weights), "by_seed_and_cloud": matrix.tolist()}
                         for metric, matrix in metrics.items()}
                for solver, metrics in solvers.items()
            }
            for arm, solvers in raw.items()
        },
        "paired_contrasts": {
            f"{a}_minus_{b}": {
                solver: {metric: summarize(matrix - raw[b][solver][metric], weights)
                         for metric, matrix in values.items()}
                for solver, values in raw[a].items()
            }
            for a, b in pairs
        },
    }
