#!/usr/bin/env python3
"""Curve interpolation: hold out curves within every paper, train the parameterized exponential on the rest, and plot its
training loss, its validation loss on the held-out curves and its predictions of the held-out curves.

    python train_curve_interpolation.py --papers Huang2020_EFM --n-held-out 2 --hold-out-mode interior

The parameterized exponential learns delta_T_stab and tau as functions of the stress level and the setup. One model is trained
on the curves of all selected papers. A held-out curve is predicted at its stress level and setup.
The simple exponential, a curve fit and not a learned model, is fitted in fit_simple_exponential.py.

The baseline is linear interpolation: the simple exponential is fitted to every training curve of a paper, and log delta_T_stab
and log tau of a held-out curve are interpolated linearly over the stress level between its neighbouring training curves.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from curve_dataset import Curve, CurveDataset, curve_id
from curve_sampling import CurveBatch, InterpolationSampler, collate_curves
from curve_split import split_curves
from fit_simple_exponential import fit_simple_exponential
from models import MODELS
from models.simple_exponential import exponential
from plots import plot_interpolation, plot_learned_parameters, plot_losses
from training import relative_mse_per_curve, train_model

logger = logging.getLogger(__name__)

SEED = 0


def linear_interpolation_baseline(train_curves: list[Curve], batch: CurveBatch) -> torch.Tensor:
    """A simple baseline for parameter interpolation within a plot. log delta_T_stab and log tau are interpolated linearly
    from exponential fits to the surrounding curves. Not really, applicable for predicting the outermost curve. There, the
    outermost curve's parameters are simply repeated."""
    fits = [fit_simple_exponential(curve, steps=3000, learning_rate=0.05) for curve in train_curves]
    stress_levels = [float(curve["stress_level"]) for curve in train_curves]
    log_delta_T_stab = np.interp(batch["stress_level"].numpy(), stress_levels, [fit.log_delta_T_stab.item() for fit in fits])
    log_tau = np.interp(batch["stress_level"].numpy(), stress_levels, [fit.log_tau.item() for fit in fits])
    return exponential(batch["x"], torch.from_numpy(np.exp(log_delta_T_stab))[:, None], torch.from_numpy(np.exp(log_tau))[:, None])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=list(MODELS), default="parameterized_exponential", help="the model to train")
    parser.add_argument("--epochs", type=int, default=1000, help="number of passes through the training curves")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="learning rate")
    parser.add_argument("--papers", nargs="+", help="the papers to use (default: all)")
    parser.add_argument("--n-held-out", type=int, default=0, help="number of curves held out of every selected paper (default: 0)")
    parser.add_argument("--hold-out-mode", choices=["random", "interior"], default="random",
                        help="sets which curves are held out. Options are: randomly selected, interior (not the outmost curves)")
    parser.add_argument("--batch-size", type=int, default=8, help="number of curves per batch")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    dataset = CurveDataset(papers=args.papers)
    # A paper with a setup value None does not provide complete input. It is skipped.
    skipped_papers = sorted({curve["paper_name"] for curve in dataset.curves if None in curve["setup"].values()})
    if skipped_papers:
        logger.info("Skipped for missing setup values: %s", skipped_papers)
        dataset = CurveDataset.from_curves([curve for curve in dataset.curves if curve["paper_name"] not in skipped_papers])
    if args.n_held_out > 0:
        split = split_curves(dataset, args.n_held_out, args.hold_out_mode, SEED)
        train, test = split.train, split.test
    else:
        train, test = dataset, CurveDataset.from_curves([])
    logger.info("%d training curves, held out: %s", len(train), [curve_id(curve) for curve in test.curves] or "none")

    model = MODELS[args.model](train.curves)
    output_directory = Path("results") / "curve_interpolation" / args.model
    # The batches are formed within one paper, so all curves of a batch share their setup.
    sampler = InterpolationSampler(train, batch_size=args.batch_size, seed=SEED)
    train_losses, validation_losses, train_losses_per_paper, validation_losses_per_paper = train_model(
        model, train, test, sampler, args.epochs, args.learning_rate)

    plot_losses("All papers", train_losses, validation_losses, output_directory / "loss.png")
    logger.info("Wrote %s.", output_directory / "loss.png")
    if validation_losses:
        logger.info("All papers, relative MSE: training %.4g, held-out curves %.4g", train_losses[-1], validation_losses[-1])
    for paper in train.paper_names:
        plot_losses(paper, train_losses_per_paper[paper], validation_losses_per_paper.get(paper, []),
                    output_directory / paper / "loss.png")
        logger.info("Wrote %s.", output_directory / paper / "loss.png")
        paper_train = [curve for curve in train.curves if curve["paper_name"] == paper]
        train_stress_levels = [float(curve["stress_level"]) for curve in paper_train]
        # The learned parameters on a fine grid from the lowest to the highest training curve of the paper.
        grid = torch.linspace(min(train_stress_levels), max(train_stress_levels), 200, dtype=torch.float64)
        with torch.no_grad():
            delta_T_stab, tau = model.predict_parameters(grid, [paper_train[0]["setup"]] * len(grid))
        plot_learned_parameters(paper, (100 * grid).tolist(), delta_T_stab.tolist(), tau.tolist(),
                                [100 * stress_level for stress_level in train_stress_levels],
                                output_directory / paper / "learned_parameters.png")
        logger.info("Wrote %s.", output_directory / paper / "learned_parameters.png")
        paper_test = [curve for curve in test.curves if curve["paper_name"] == paper]
        if paper_test:
            test_batch = collate_curves(paper_test)
            with torch.no_grad():
                network = model(test_batch)
            baseline = linear_interpolation_baseline(paper_train, test_batch)
            logger.info("%s, relative MSE on the held-out curves: network %.4g, linear interpolation %.4g", paper,
                        relative_mse_per_curve(network, test_batch).mean().item(),
                        relative_mse_per_curve(baseline, test_batch).mean().item())
            # The predictions without the padding of the batch.
            network_predictions = [network[row, :len(curve["x"])] for row, curve in enumerate(paper_test)]
            baseline_predictions = [baseline[row, :len(curve["x"])] for row, curve in enumerate(paper_test)]
            plot_interpolation(paper, paper_train, paper_test, network_predictions, baseline_predictions,
                               "linear interpolation", output_directory / paper / "interpolation.png")
            logger.info("Wrote %s.", output_directory / paper / "interpolation.png")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
