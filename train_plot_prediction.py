#!/usr/bin/env python3
"""Plot prediction: hold out whole papers, train the parameterized exponential on the other papers, and predict the curves of
the held-out papers from their stress level and setup alone. Shows whether the network learns how the setup changes the
heating, or only the setups it has seen.

    python train_plot_prediction.py --test-papers Huang2020_EFM
    python train_plot_prediction.py --test-papers Najd2022 --n-context 2

With --n-context, that many randomly drawn curves of each held-out paper stay in the training set as its context (few-shot);
without, the held-out papers are unseen (zero-shot). Najd2022 and Dolbachin2025 are the only glass papers: holding out both
leaves no glass in training, so the network has learned nothing about glass.

The baseline is the average paper: the simple exponential is fitted to every training curve, log delta_T_stab and log tau are
interpolated linearly over the stress level within every training paper, and averaged over the training papers. It ignores the
setup, so a network that does not beat it has not learned anything from the setup.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from curve_dataset import Curve, CurveDataset, curve_id
from curve_sampling import CurveBatch, RandomCurveSampler, collate_curves
from curve_split import split_plots
from fit_simple_exponential import fit_simple_exponential
from models import MODELS
from models.simple_exponential import exponential
from plots import plot_interpolation, plot_learned_parameters, plot_losses
from training import relative_mse_per_curve, train_model

logger = logging.getLogger(__name__)

SEED = 0


def average_paper_baseline(train_curves: list[Curve], batch: CurveBatch) -> torch.Tensor:
    """The temperature rise in K of every curve of the batch, predicted by the average paper. log delta_T_stab and log tau of
    the fits to the curves of every training paper are interpolated linearly to the stress levels of the batch, and averaged
    over the papers, each paper counting once. Outside the stress levels of a paper, its outermost curve is used."""
    log_delta_T_stab_per_paper, log_tau_per_paper = [], []
    for paper in sorted({curve["paper_name"] for curve in train_curves}):
        paper_curves = [curve for curve in train_curves if curve["paper_name"] == paper]
        fits = [fit_simple_exponential(curve, steps=3000, learning_rate=0.05) for curve in paper_curves]
        stress_levels = [float(curve["stress_level"]) for curve in paper_curves]
        log_delta_T_stab_per_paper.append(np.interp(batch["stress_level"].numpy(), stress_levels,
                                                    [fit.log_delta_T_stab.item() for fit in fits]))
        log_tau_per_paper.append(np.interp(batch["stress_level"].numpy(), stress_levels, [fit.log_tau.item() for fit in fits]))
    delta_T_stab = np.exp(np.mean(log_delta_T_stab_per_paper, axis=0))
    tau = np.exp(np.mean(log_tau_per_paper, axis=0))
    return exponential(batch["x"], torch.from_numpy(delta_T_stab)[:, None], torch.from_numpy(tau)[:, None])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-papers", nargs="+", required=True, help="the papers to hold out")
    parser.add_argument("--n-context", type=int, default=0,
                        help="number of curves of every held-out paper that stay in the training set (default: 0, unseen)")
    parser.add_argument("--model", choices=list(MODELS), default="parameterized_exponential", help="the model to train")
    parser.add_argument("--epochs", type=int, default=1000, help="number of passes through the training curves")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="learning rate")
    parser.add_argument("--batch-size", type=int, default=8, help="number of curves per batch")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    dataset = CurveDataset()
    # A paper with a setup value None does not provide complete input. It is skipped.
    skipped_papers = sorted({curve["paper_name"] for curve in dataset.curves if None in curve["setup"].values()})
    if skipped_papers:
        logger.info("Skipped for missing setup values: %s", skipped_papers)
        dataset = CurveDataset.from_curves([curve for curve in dataset.curves if curve["paper_name"] not in skipped_papers])
    split = split_plots(dataset, args.test_papers, args.n_context, SEED)
    train, test = split.train, split.test
    logger.info("%d training curves, held out: %s", len(train), [curve_id(curve) for curve in test.curves])

    model = MODELS[args.model](train.curves)
    output_directory = Path("results") / "plot_prediction" / args.model
    # The batches mix the papers, so the network sees different setups in every step.
    sampler = RandomCurveSampler(train, batch_size=args.batch_size, seed=SEED)
    train_losses, validation_losses, train_losses_per_paper, validation_losses_per_paper = train_model(
        model, train, test, sampler, args.epochs, args.learning_rate)

    plot_losses("All papers", train_losses, validation_losses, output_directory / "loss.png")
    logger.info("Wrote %s.", output_directory / "loss.png")
    logger.info("All papers, relative MSE: training %.4g, held-out curves %.4g", train_losses[-1], validation_losses[-1])

    # The training papers: their loss and learned parameters.
    for paper in train.paper_names:
        if paper in args.test_papers:
            continue
        plot_losses(paper, train_losses_per_paper[paper], [], output_directory / paper / "loss.png")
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

    # The held-out papers: their loss, the learned parameters at their setup and the predictions of their curves. The baseline
    # averages over the other papers only, not over the context curves of the held-out paper.
    other_train_curves = [curve for curve in train.curves if curve["paper_name"] not in args.test_papers]
    for paper in args.test_papers:
        paper_context = [curve for curve in train.curves if curve["paper_name"] == paper]
        paper_test = [curve for curve in test.curves if curve["paper_name"] == paper]
        plot_losses(paper, train_losses_per_paper.get(paper, []), validation_losses_per_paper[paper],
                    output_directory / paper / "loss.png")
        logger.info("Wrote %s.", output_directory / paper / "loss.png")
        stress_levels = [float(curve["stress_level"]) for curve in paper_context + paper_test]
        # The learned parameters on a fine grid over all curves of the paper. The ticks are its context curves, if any.
        grid = torch.linspace(min(stress_levels), max(stress_levels), 200, dtype=torch.float64)
        with torch.no_grad():
            delta_T_stab, tau = model.predict_parameters(grid, [paper_test[0]["setup"]] * len(grid))
        plot_learned_parameters(paper, (100 * grid).tolist(), delta_T_stab.tolist(), tau.tolist(),
                                [100 * float(curve["stress_level"]) for curve in paper_context],
                                output_directory / paper / "learned_parameters.png")
        logger.info("Wrote %s.", output_directory / paper / "learned_parameters.png")
        test_batch = collate_curves(paper_test)
        with torch.no_grad():
            network = model(test_batch)
        baseline = average_paper_baseline(other_train_curves, test_batch)
        logger.info("%s, relative MSE on the held-out curves: network %.4g, average paper %.4g", paper,
                    relative_mse_per_curve(network, test_batch).mean().item(),
                    relative_mse_per_curve(baseline, test_batch).mean().item())
        # The predictions without the padding of the batch.
        network_predictions = [network[row, :len(curve["x"])] for row, curve in enumerate(paper_test)]
        baseline_predictions = [baseline[row, :len(curve["x"])] for row, curve in enumerate(paper_test)]
        plot_interpolation(paper, paper_context, paper_test, network_predictions, baseline_predictions, "average paper",
                           output_directory / paper / "prediction.png")
        logger.info("Wrote %s.", output_directory / paper / "prediction.png")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
