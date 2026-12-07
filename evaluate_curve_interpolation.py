#!/usr/bin/env python3
"""Evaluates a model on curve interpolation: a few curves are held out of every paper figure, predicted, compared with the
baseline and plotted. The split is made from the same arguments as in train_curve_interpolation.py, with the same seed, so
the same arguments hold out the same curves. A trained model needs the checkpoint of its training for its weights; its
held-out curves must match the split. TabPFN is not trained, it predicts in context: tabpfn runs locally, tabpfn_client in
the cloud of Prior Labs, with the API key in the environment variable TABPFN_TOKEN.

    python evaluate_curve_interpolation.py --model tabpfn --n-held-out 1 --hold-out-mode random
    python evaluate_curve_interpolation.py --model tabpfn_client --figures huang2020_fig7 --n-held-out 2 --hold-out-mode interior
    python evaluate_curve_interpolation.py --model parameterized_exponential --n-held-out 1 --hold-out-mode random \
        --checkpoint results/curve_interpolation/parameterized_exponential/checkpoint.pt

The baseline is linear interpolation in log space: a simple exponential is fitted to every training curve of a figure, then
log delta_T_stab and log tau of a held-out curve are interpolated linearly from the fits of the neighbouring training curves.
Its spread makes it a Gaussian. A point model is compared with the mean of the baseline, a probabilistic model with its
Gaussian.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from curve_dataset import Curve, CurveDataset
from curve_sampling import CurveBatch, collate_curves
from curve_split import HoldOutMode, split_dataset_for_curve_interpolation
from evaluation import predict_parameterized_exponential, predict_tabpfn
from fit_simple_exponential import fit_simple_exponential
from models.parameterized_exponential import ParameterizedExponential
from models.simple_exponential import exponential
from plot_digitizer.paper_setups import PAPERS
from plots import plot_interpolation, plot_learned_parameters, plot_probabilistic_interpolation
from training import relative_mse_per_curve

logger = logging.getLogger(__name__)

SEED = 0


def gaussian_interpolation_baseline(train_curves: list[Curve], batch: CurveBatch) -> tuple[torch.Tensor, torch.Tensor]:
    """A simple probabilistic baseline for interpolation. It fits a gaussian to the range between the paper curves.

    - Mean: the log parameter is interpolated linearly from exponential fits to the surrounding curves. For an outermost
    curve, it is extrapolated linearly from the two nearest curves on its one side.
    - Standard deviation: the temperature plateau rises monotonically with the stress level, thus the held-out curve lies
    between the surrounding curves. They are placed at about ±2 standard deviations, about 95 % of the probability."""
    fits = [fit_simple_exponential(curve, steps=3000, learning_rate=0.05) for curve in train_curves]
    stress_levels = [float(curve["stress_level"]) for curve in train_curves]
    log_delta_T_stab = np.interp(batch["stress_level"].numpy(), stress_levels, [fit.log_delta_T_stab.item() for fit in fits])
    log_tau = np.interp(batch["stress_level"].numpy(), stress_levels, [fit.log_tau.item() for fit in fits])

    # The first training curve of every stress level, so the two curves used never share a stress level.
    first_curve_of_level = {}
    for index in sorted(range(len(train_curves)), key=lambda index: stress_levels[index]):
        first_curve_of_level.setdefault(stress_levels[index], index)
    levels = sorted(first_curve_of_level)
    std = torch.zeros(batch["x"].shape, dtype=torch.float64)
    for row, stress_level in enumerate(batch["stress_level"].tolist()):
        below = [level for level in levels if level < stress_level]
        above = [level for level in levels if level > stress_level]
        if below and above:
            lower_level, upper_level = below[-1], above[0]
        elif len(below) >= 2:
            lower_level, upper_level = below[-2], below[-1]
        elif len(above) >= 2:
            lower_level, upper_level = above[0], above[1]
        else:
            raise ValueError(f"The curve at stress level {stress_level:g} has fewer than two training stress levels around it.")
        lower, upper = fits[first_curve_of_level[lower_level]], fits[first_curve_of_level[upper_level]]
        if not (below and above):
            # Outside the training curves, the line through the log parameters of the two nearest curves is extrapolated.
            weight = (stress_level - lower_level) / (upper_level - lower_level)
            log_delta_T_stab[row] = lower.log_delta_T_stab.item() + weight * (upper.log_delta_T_stab.item() - lower.log_delta_T_stab.item())
            log_tau[row] = lower.log_tau.item() + weight * (upper.log_tau.item() - lower.log_tau.item())
        lower_fit = exponential(batch["x"][row], lower.delta_T_stab.item(), lower.tau.item())
        upper_fit = exponential(batch["x"][row], upper.delta_T_stab.item(), upper.tau.item())
        std[row] = (upper_fit - lower_fit).abs() / 4
    mean = exponential(batch["x"], torch.from_numpy(np.exp(log_delta_T_stab))[:, None], torch.from_numpy(np.exp(log_tau))[:, None])
    return mean, std


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["parameterized_exponential", "tabpfn", "tabpfn_client"], required=True,
                        help="the model to evaluate. tabpfn runs locally, tabpfn_client in the cloud of Prior Labs, with the API "
                             "key in TABPFN_TOKEN")
    parser.add_argument("--checkpoint", type=Path,
                        help="the checkpoint written by train_curve_interpolation.py, needed by a trained model for its weights")
    parser.add_argument("--figures", nargs="+", choices=list(PAPERS), help="the figures to use (default: all)")
    parser.add_argument("--n-held-out", type=int, required=True, help="number of curves held out of every selected figure")
    parser.add_argument("--hold-out-mode", choices=["random", "interior"], default="random",
                        help="sets which curves are held out. Options are: randomly selected, interior (not the outmost curves)")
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
        dataset, HoldOutMode(args.hold_out_mode), args.n_held_out, seed=SEED)
    held_out_curves = [curve["curve_id"] for curve in validation_dataset.curves]
    logger.info("%d training curves, held out: %s", len(training_dataset), held_out_curves)
    output_directory = Path("results") / "curve_interpolation" / args.model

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
        case _:
            raise ValueError(f"Unknown model {args.model!r}.")

    # The shared part: the comparison with the baseline, per paper.
    for paper in validation_dataset.paper_names:
        paper_train = [curve for curve in training_dataset.curves if curve["paper_name"] == paper]
        rows = [row for row, curve in enumerate(validation_dataset.curves) if curve["paper_name"] == paper]
        paper_test = [validation_dataset.curves[row] for row in rows]
        test_batch = collate_curves(paper_test)
        baseline, baseline_std = gaussian_interpolation_baseline(paper_train, test_batch)
        # Padded like the batch, the padding is masked out of the metric.
        padded_means = torch.nn.utils.rnn.pad_sequence([means[row] for row in rows], batch_first=True)
        logger.info("%s, relative MSE on the held-out curves: %s %.4g, linear interpolation %.4g", paper, args.model,
                    relative_mse_per_curve(padded_means, test_batch).mean().item(),
                    relative_mse_per_curve(baseline, test_batch).mean().item())
        # The baseline without the padding of the batch.
        baseline_means = [baseline[row, :len(curve["x"])] for row, curve in enumerate(paper_test)]
        baseline_stds = [baseline_std[row, :len(curve["x"])] for row, curve in enumerate(paper_test)]
        if lower_bounds is None or upper_bounds is None:
            plot_interpolation(paper, paper_train, paper_test, [means[row] for row in rows], args.model, baseline_means,
                               "linear interpolation", output_directory / paper / "interpolation.png")
        else:
            plot_probabilistic_interpolation(paper, paper_train, paper_test, [means[row] for row in rows],
                                             [lower_bounds[row] for row in rows], [upper_bounds[row] for row in rows],
                                             args.model, baseline_means, baseline_stds, "linear interpolation",
                                             output_directory / paper / "interpolation.png")
        logger.info("Wrote %s.", output_directory / paper / "interpolation.png")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
