#!/usr/bin/env python3
"""Plot prediction: hold out whole papers and train a model on the other papers. The validation task is to predict the curves
of the held-out papers from their stress level and setup alone, which evaluate_plot_prediction.py does. Shows whether the
network learns how the setup changes the heating, or only the setups it has seen. The training loss and the validation loss
on the held-out curves are plotted. The model and the split are written to a checkpoint for the evaluation.

    python train_plot_prediction.py --test-papers huang2020_fig7
    python train_plot_prediction.py --test-papers najd2022_fig13 --n-context 2
    python train_plot_prediction.py --test-papers zhang2026_fig_a2_a zhang2026_fig_a2_b

With --n-context, that many randomly drawn curves of each held-out paper stay in the training set as its context (few-shot);
without, the held-out papers are unseen (zero-shot). Najd2022 and Dolbachin2025 are the only glass papers: holding out both
leaves no glass in training, so the network has learned nothing about glass. zhang2026_fig_a2_a and zhang2026_fig_a2_b are the
two layups of one paper (same lab, prepreg, thickness and frequency): hold out both for an unseen paper; holding out one
tests only the change of layup.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from curve_dataset import CurveDataset
from curve_sampling import RandomCurveSampler
from curve_split import split_dataset_for_plot_prediction
from models.parameterized_exponential import ParameterizedExponential
from plot_digitizer.paper_setups import PAPERS
from plots import plot_losses
from training import train_model

logger = logging.getLogger(__name__)

SEED = 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-papers", nargs="+", required=True, help="the papers to hold out")
    parser.add_argument("--n-context", type=int, default=0,
                        help="number of curves of every held-out paper that stay in the training set (default: 0, unseen)")
    parser.add_argument("--model", choices=["parameterized_exponential"], default="parameterized_exponential",
                        help="the model to train")
    parser.add_argument("--epochs", type=int, default=1000, help="number of passes through the training curves")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="learning rate")
    parser.add_argument("--batch-size", type=int, default=8, help="number of curves per batch")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    # A paper with a setup value None does not provide complete input. It is skipped.
    usable_papers = [paper for paper in PAPERS if None not in PAPERS[paper].values()]
    skipped_papers = sorted(set(PAPERS) - set(usable_papers))
    if skipped_papers:
        logger.info("Skipped for missing setup values: %s", skipped_papers)
    dataset = CurveDataset(papers=usable_papers)
    train, test = split_dataset_for_plot_prediction(dataset, set(args.test_papers), args.n_context, SEED)
    logger.info("%d training curves, held out: %s", len(train), [curve["curve_id"] for curve in test.curves])
    output_directory = Path("results") / "plot_prediction" / args.model

    # The model-specific part: the training. Its result is the state dict of the model.
    match args.model:
        case "parameterized_exponential":
            model = ParameterizedExponential(train.curves)
            # The batches mix the papers, so the network sees different setups in every step.
            sampler = RandomCurveSampler(train, batch_size=args.batch_size, seed=SEED)
            train_losses, validation_losses, train_losses_per_paper, validation_losses_per_paper = train_model(
                model, train, test, sampler, args.epochs, args.learning_rate)
            plot_losses("All papers", train_losses, validation_losses, output_directory / "loss.png")
            logger.info("Wrote %s.", output_directory / "loss.png")
            logger.info("All papers, relative MSE: training %.4g, held-out curves %.4g", train_losses[-1], validation_losses[-1])
            # A held-out paper has a training loss only for its context curves, if it has any.
            for paper in sorted(set(train.paper_names) | set(test.paper_names)):
                plot_losses(paper, train_losses_per_paper.get(paper, []), validation_losses_per_paper.get(paper, []),
                            output_directory / paper / "loss.png")
                logger.info("Wrote %s.", output_directory / paper / "loss.png")
            state_dict = model.state_dict()
        case _:
            raise ValueError(f"Unknown model {args.model!r}.")

    # The IDs of the held-out curves let the evaluation check that it makes the same split.
    output_directory.mkdir(parents=True, exist_ok=True)
    torch.save({"model": args.model, "state_dict": state_dict,
                "held_out_curves": [curve["curve_id"] for curve in test.curves]},
               output_directory / "checkpoint.pt")
    logger.info("Wrote %s.", output_directory / "checkpoint.pt")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
