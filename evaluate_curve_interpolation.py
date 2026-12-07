#!/usr/bin/env python3
"""Evaluates a model on curve interpolation: a few curves are held out of every paper figure, predicted, compared with the
baseline and plotted. Only interior curves are held out, the outermost curves of a figure stay in training.

    python evaluate_curve_interpolation.py --model tabpfn --n-held-out 1
    python evaluate_curve_interpolation.py --model tabpfn_client --figures huang2020_fig7 --n-held-out 2
    python evaluate_curve_interpolation.py --model tabpfn_client_per_paper --n-held-out 2
    python evaluate_curve_interpolation.py --model parameterized_exponential --n-held-out 1 \
        --checkpoint results/curve_interpolation/parameterized_exponential/checkpoint.pt
"""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import torch

from baselines import CONFIDENCE_LEVEL, ProbabilisticCurveInterpolationBaseline
from curve_dataset import CurveDataset
from curve_split import HoldOutMode, split_dataset_for_curve_interpolation
from evaluation import predict_parameterized_exponential, predict_tabpfn
from metrics import coverage, relative_interval_score, relative_rmse
from models.parameterized_exponential import ParameterizedExponential
from plot_digitizer.paper_setups import PAPERS
from plots import plot_interpolation, plot_learned_parameters, plot_probabilistic_interpolation

logger = logging.getLogger(__name__)

SEED = 0
BASELINE_NAME = "Baseline"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["parameterized_exponential", "tabpfn", "tabpfn_client", "tabpfn_client_per_paper"],
                        required=True,
                        help="the model to evaluate. tabpfn runs locally, tabpfn_client in the cloud of Prior Labs, with the API "
                             "key in TABPFN_TOKEN. tabpfn_client_per_paper runs in the cloud, too, but with only the training "
                             "curves of the same paper as context")
    parser.add_argument("--checkpoint", type=Path,
                        help="the checkpoint written by train_curve_interpolation.py, needed by a trained model for its weights")
    parser.add_argument("--figures", nargs="+", choices=list(PAPERS), help="the figures to use (default: all)")
    parser.add_argument("--n-held-out", type=int, required=True, help="number of curves held out of every selected figure")
    parser.add_argument("--points-per-curve", type=int, default=50,
                        help="TabPFN only: number of evenly spaced points of every training curve in the context (default: 50)")
    args = parser.parse_args()
    if args.n_held_out < 1:
        raise ValueError("Without held-out curves there is nothing to evaluate, set --n-held-out to 1 or more.")

    # The split as in the training script. Only figures with a complete setup, i.e. no None entries, are used.
    selected_figures = args.figures or list(PAPERS)
    usable_figures = [figure for figure in selected_figures if None not in PAPERS[figure].values()]
    dataset = CurveDataset(papers=usable_figures)
    training_dataset, validation_dataset = split_dataset_for_curve_interpolation(
        dataset, HoldOutMode.INTERIOR, args.n_held_out, seed=SEED)
    held_out_curves = [curve["curve_id"] for curve in validation_dataset.curves]
    logger.info("%d training curves, held out: %s", len(training_dataset), held_out_curves)
    output_directory = Path("results") / "curve_interpolation" / args.model

    match args.model:
        case "parameterized_exponential":
            if args.checkpoint is None:
                raise ValueError("The parameterized exponential needs the --checkpoint of its training for its weights.")
            checkpoint = torch.load(args.checkpoint)
            if checkpoint["model"] != "parameterized_exponential":
                raise ValueError(f"{args.checkpoint} holds no weights of the parameterized exponential.")
            if checkpoint["held_out_curves"] != held_out_curves:
                raise ValueError(f"{args.checkpoint} was trained with the held-out curves {checkpoint['held_out_curves']}, "
                                 f"not {held_out_curves}. Use the split arguments of its training.")
            model = ParameterizedExponential(training_dataset.curves)
            model.load_state_dict(checkpoint["state_dict"])
            means = predict_parameterized_exponential(model, validation_dataset.curves)
            lower_bounds, upper_bounds = None, None
            # The learned parameters on a fine grid from the lowest to the highest training curve of every paper.
            for paper in training_dataset.paper_names:
                paper_train = [curve for curve in training_dataset.curves if curve["paper_name"] == paper]
                train_stress_levels = [float(curve["stress_level"]) for curve in paper_train]
                grid = torch.linspace(min(train_stress_levels), max(train_stress_levels), 200, dtype=torch.float64)
                with torch.no_grad():
                    delta_T_stab, tau = model.predict_parameters(grid, [paper_train[0]["setup"]] * len(grid))
                plot_learned_parameters(paper, (100 * grid).tolist(), delta_T_stab.tolist(), tau.tolist(),
                                        [100 * stress_level for stress_level in train_stress_levels],
                                        output_directory / paper / "learned_parameters.png")
                logger.info("Wrote %s.", output_directory / paper / "learned_parameters.png")
        case "tabpfn":
            means, lower_bounds, upper_bounds = predict_tabpfn(training_dataset.curves, validation_dataset.curves,
                                                               args.points_per_curve, SEED, use_client=False)
        case "tabpfn_client":
            means, lower_bounds, upper_bounds = predict_tabpfn(training_dataset.curves, validation_dataset.curves,
                                                               args.points_per_curve, SEED, use_client=True)
        case "tabpfn_client_per_paper":
            # One TabPFN per paper, with only the training curves of that paper as context. So it cannot copy the curves of
            # other papers, it has to interpolate between the neighbouring curves.
            predictions = {}
            for paper in validation_dataset.paper_names:
                paper_train = [curve for curve in training_dataset.curves if curve["paper_name"] == paper]
                paper_test = [curve for curve in validation_dataset.curves if curve["paper_name"] == paper]
                paper_means, paper_lower_bounds, paper_upper_bounds = predict_tabpfn(
                    paper_train, paper_test, args.points_per_curve, SEED, use_client=True)
                for curve, mean, lower, upper in zip(paper_test, paper_means, paper_lower_bounds, paper_upper_bounds):
                    predictions[curve["curve_id"]] = (mean, lower, upper)
            means = [predictions[curve["curve_id"]][0] for curve in validation_dataset.curves]
            lower_bounds = [predictions[curve["curve_id"]][1] for curve in validation_dataset.curves]
            upper_bounds = [predictions[curve["curve_id"]][2] for curve in validation_dataset.curves]
        case _:
            raise ValueError(f"Unknown model {args.model!r}.")

    # Compute the baseline.
    baseline = ProbabilisticCurveInterpolationBaseline(training_dataset.curves, args.n_held_out)
    logger.info("Sigma of the baseline in log space, calibrated on the training curves: %.3g", baseline.sigma)
    baseline_predictions = baseline.predict(validation_dataset.curves)
    baseline_means = [prediction.mean for prediction in baseline_predictions]
    baseline_lower_bounds = [prediction.icdf(torch.tensor(0.025)) for prediction in baseline_predictions]
    baseline_upper_bounds = [prediction.icdf(torch.tensor(0.975)) for prediction in baseline_predictions]

    # Compute and Plot the evaluation metrics.
    predictors = {args.model: (means, lower_bounds, upper_bounds),
                  BASELINE_NAME: (baseline_means, baseline_lower_bounds, baseline_upper_bounds)}
    metric_rows = []
    for name, (predicted_means, predicted_lower_bounds, predicted_upper_bounds) in predictors.items():
        rmses = [relative_rmse(mean, curve) for mean, curve in zip(predicted_means, validation_dataset.curves)]
        for curve, rmse in zip(validation_dataset.curves, rmses):
            logger.info("%s, %s: relative RMSE %.3g", name, curve["curve_id"], rmse)
        logger.info("%s, mean over the held-out curves: relative RMSE %.3g", name, sum(rmses) / len(rmses))
        coverages = [None] * len(validation_dataset.curves)
        interval_scores = [None] * len(validation_dataset.curves)
        if predicted_lower_bounds is not None and predicted_upper_bounds is not None:
            coverages = [coverage(lower, upper, curve) for lower, upper, curve
                         in zip(predicted_lower_bounds, predicted_upper_bounds, validation_dataset.curves)]
            interval_scores = [relative_interval_score(lower, upper, curve, CONFIDENCE_LEVEL) for lower, upper, curve
                               in zip(predicted_lower_bounds, predicted_upper_bounds, validation_dataset.curves)]
            for curve, curve_coverage, interval_score in zip(validation_dataset.curves, coverages, interval_scores):
                logger.info("%s, %s: coverage of the 95 %% band %.2f, relative interval score %.3g", name,
                            curve["curve_id"], curve_coverage, interval_score)
            logger.info("%s, mean over the held-out curves: coverage of the 95 %% band %.2f, relative interval score "
                        "%.3g", name, sum(coverages) / len(coverages), sum(interval_scores) / len(interval_scores))
        for curve, rmse, curve_coverage, interval_score in zip(validation_dataset.curves, rmses, coverages,
                                                               interval_scores):
            metric_rows.append({"curve_id": curve["curve_id"], "paper": curve["paper_name"], "predictor": name,
                                "relative_rmse": rmse, "coverage": curve_coverage,
                                "relative_interval_score": interval_score})

    # Save the metrics of every held-out curve, one row per curve and predictor.
    output_directory.mkdir(parents=True, exist_ok=True)
    with open(output_directory / "metrics.csv", "w", newline="") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    logger.info("Wrote %s.", output_directory / "metrics.csv")

    # The plots, per paper.
    for paper in validation_dataset.paper_names:
        paper_train = [curve for curve in training_dataset.curves if curve["paper_name"] == paper]
        rows = [row for row, curve in enumerate(validation_dataset.curves) if curve["paper_name"] == paper]
        paper_test = [validation_dataset.curves[row] for row in rows]
        if lower_bounds is None or upper_bounds is None:
            plot_interpolation(paper, paper_train, paper_test, [means[row] for row in rows], args.model,
                               [baseline_means[row] for row in rows], BASELINE_NAME,
                               output_directory / paper / "interpolation.png")
        else:
            plot_probabilistic_interpolation(paper, paper_train, paper_test, [means[row] for row in rows],
                                             [lower_bounds[row] for row in rows], [upper_bounds[row] for row in rows],
                                             args.model, [baseline_means[row] for row in rows],
                                             [baseline_lower_bounds[row] for row in rows],
                                             [baseline_upper_bounds[row] for row in rows], BASELINE_NAME,
                                             output_directory / paper / "interpolation.png")
        logger.info("Wrote %s.", output_directory / paper / "interpolation.png")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
