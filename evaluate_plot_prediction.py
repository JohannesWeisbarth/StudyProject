#!/usr/bin/env python3
"""Evaluates a model on plot prediction: whole papers are held out, and their curves are predicted from their stress level and
setup, compared with the baseline and plotted. The split is made from the same arguments as in train_plot_prediction.py, with
the same seed, so the same arguments hold out the same curves. A trained model needs the checkpoint of its training for its
weights; its held-out curves must match the split. TabPFN is not trained, it predicts in context: tabpfn runs locally,
tabpfn_client in the cloud of Prior Labs, with the API key in the environment variable TABPFN_TOKEN.

    python evaluate_plot_prediction.py --model tabpfn --test-papers huang2020_fig7
    python evaluate_plot_prediction.py --model tabpfn_client --test-papers najd2022_fig13 --n-context 2
    python evaluate_plot_prediction.py --model parameterized_exponential --test-papers huang2020_fig7 \
        --checkpoint results/plot_prediction/parameterized_exponential/checkpoint.pt

The baseline is the average paper, made to pass through the context curves of the held-out paper: the simple exponential is
fitted to every training curve, log delta_T_stab and log tau are interpolated linearly over the stress level within every
training paper, shifted onto the context curves and averaged over the training papers. It is a log-normal, its width is
calibrated on the training papers. It ignores the setup, so a model that does not beat it
has not learned anything from the setup. A point model is compared with the mean of the baseline, a probabilistic model with
its log-normal.
"""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import torch

from baselines import CONFIDENCE_LEVEL, ProbabilisticPlotPredictionBaseline
from curve_dataset import CurveDataset
from curve_split import split_dataset_for_plot_prediction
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
    parser.add_argument("--model", choices=["parameterized_exponential", "tabpfn", "tabpfn_client"], required=True,
                        help="the model to evaluate. tabpfn runs locally, tabpfn_client in the cloud of Prior Labs, with the API "
                             "key in TABPFN_TOKEN")
    parser.add_argument("--checkpoint", type=Path,
                        help="the checkpoint written by train_plot_prediction.py, needed by a trained model for its weights")
    parser.add_argument("--test-papers", nargs="+", required=True, help="the papers to hold out")
    parser.add_argument("--n-context", type=int, default=0,
                        help="number of curves of every held-out paper that stay in the training set (default: 0, unseen)")
    parser.add_argument("--points-per-curve", type=int, default=50,
                        help="TabPFN only: number of evenly spaced points of every training curve in the context (default: 50)")
    args = parser.parse_args()

    # The split as in the training script. A paper with a setup value None does not provide complete input. It is skipped.
    usable_papers = [paper for paper in PAPERS if None not in PAPERS[paper].values()]
    dataset = CurveDataset(papers=usable_papers)
    train, test = split_dataset_for_plot_prediction(dataset, set(args.test_papers), args.n_context, SEED)
    held_out_curves = [curve["curve_id"] for curve in test.curves]
    logger.info("%d training curves, held out: %s", len(train), held_out_curves)
    output_directory = Path("results") / "plot_prediction" / args.model

    # The model-specific part: the predictions of the held-out curves. A probabilistic model also gives the bounds of its
    # central 95 % interval, a point model gives None.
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
            # The model is built from the same training curves as in training, then its weights are loaded.
            model = ParameterizedExponential(train.curves)
            model.load_state_dict(checkpoint["state_dict"])
            means = predict_parameterized_exponential(model, test.curves)
            lower_bounds, upper_bounds = None, None
            # The learned parameters on a fine grid over the curves of every paper. For a held-out paper, the grid spans
            # all its curves, and the ticks are its context curves, if any.
            for paper in sorted(set(train.paper_names) | set(test.paper_names)):
                paper_train = [curve for curve in train.curves if curve["paper_name"] == paper]
                paper_curves = paper_train + [curve for curve in test.curves if curve["paper_name"] == paper]
                stress_levels = [float(curve["stress_level"]) for curve in paper_curves]
                grid = torch.linspace(min(stress_levels), max(stress_levels), 200, dtype=torch.float64)
                with torch.no_grad():
                    delta_T_stab, tau = model.predict_parameters(grid, [paper_curves[0]["setup"]] * len(grid))
                plot_learned_parameters(paper, (100 * grid).tolist(), delta_T_stab.tolist(), tau.tolist(),
                                        [100 * float(curve["stress_level"]) for curve in paper_train],
                                        output_directory / paper / "learned_parameters.png")
                logger.info("Wrote %s.", output_directory / paper / "learned_parameters.png")
        case "tabpfn":
            means, lower_bounds, upper_bounds = predict_tabpfn(train.curves, test.curves, args.points_per_curve, SEED,
                                                               use_client=False)
        case "tabpfn_client":
            means, lower_bounds, upper_bounds = predict_tabpfn(train.curves, test.curves, args.points_per_curve, SEED,
                                                               use_client=True)
        case _:
            raise ValueError(f"Unknown model {args.model!r}.")

    # Compute the baseline. It averages over the other papers only, shifted onto the context curves of the held-out paper.
    baseline = ProbabilisticPlotPredictionBaseline(train.curves, set(args.test_papers))
    baseline_predictions = baseline.predict(test.curves)
    baseline_means = [prediction.mean for prediction in baseline_predictions]
    baseline_lower_bounds = [prediction.icdf(torch.tensor(0.025)) for prediction in baseline_predictions]
    baseline_upper_bounds = [prediction.icdf(torch.tensor(0.975)) for prediction in baseline_predictions]

    # Compute the evaluation metrics of every held-out curve, then their mean over all held-out curves.
    predictors = {args.model: (means, lower_bounds, upper_bounds),
                  BASELINE_NAME: (baseline_means, baseline_lower_bounds, baseline_upper_bounds)}
    metric_rows = []
    for name, (predicted_means, predicted_lower_bounds, predicted_upper_bounds) in predictors.items():
        rmses = [relative_rmse(mean, curve) for mean, curve in zip(predicted_means, test.curves)]
        for curve, rmse in zip(test.curves, rmses):
            logger.info("%s, %s: relative RMSE %.3g", name, curve["curve_id"], rmse)
        logger.info("%s, mean over the held-out curves: relative RMSE %.3g", name, sum(rmses) / len(rmses))
        # A point model has no band, its coverage and interval score stay empty in the CSV.
        coverages = [None] * len(test.curves)
        interval_scores = [None] * len(test.curves)
        if predicted_lower_bounds is not None and predicted_upper_bounds is not None:
            coverages = [coverage(lower, upper, curve) for lower, upper, curve
                         in zip(predicted_lower_bounds, predicted_upper_bounds, test.curves)]
            interval_scores = [relative_interval_score(lower, upper, curve, CONFIDENCE_LEVEL) for lower, upper, curve
                               in zip(predicted_lower_bounds, predicted_upper_bounds, test.curves)]
            for curve, curve_coverage, interval_score in zip(test.curves, coverages, interval_scores):
                logger.info("%s, %s: coverage of the 95 %% band %.2f, relative interval score %.3g", name,
                            curve["curve_id"], curve_coverage, interval_score)
            logger.info("%s, mean over the held-out curves: coverage of the 95 %% band %.2f, relative interval score "
                        "%.3g", name, sum(coverages) / len(coverages), sum(interval_scores) / len(interval_scores))
        for curve, rmse, curve_coverage, interval_score in zip(test.curves, rmses, coverages, interval_scores):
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

    # The plots, per held-out paper.
    for paper in args.test_papers:
        paper_context = [curve for curve in train.curves if curve["paper_name"] == paper]
        rows = [row for row, curve in enumerate(test.curves) if curve["paper_name"] == paper]
        paper_test = [test.curves[row] for row in rows]
        if lower_bounds is None or upper_bounds is None:
            plot_interpolation(paper, paper_context, paper_test, [means[row] for row in rows], args.model,
                               [baseline_means[row] for row in rows], BASELINE_NAME,
                               output_directory / paper / "prediction.png")
        else:
            plot_probabilistic_interpolation(paper, paper_context, paper_test, [means[row] for row in rows],
                                             [lower_bounds[row] for row in rows], [upper_bounds[row] for row in rows],
                                             args.model, [baseline_means[row] for row in rows],
                                             [baseline_lower_bounds[row] for row in rows],
                                             [baseline_upper_bounds[row] for row in rows], BASELINE_NAME,
                                             output_directory / paper / "prediction.png")
        logger.info("Wrote %s.", output_directory / paper / "prediction.png")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
