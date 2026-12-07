#!/usr/bin/env python3
"""Training script for curve interpolation: hold out a few curves within every paper figure, then train a model on the
training curves. The validation task is to interpolate the held out curves.

Run e.g.

    python train_curve_interpolation.py --figures huang2020_fig7 --n-held-out 2 --hold-out-mode interior
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from curve_dataset import CurveDataset
from curve_sampling import InterpolationSampler
from curve_split import HoldOutMode, split_dataset_for_curve_interpolation
from models.parameterized_exponential import ParameterizedExponential
from plot_digitizer.paper_setups import PAPERS
from plots import plot_losses
from training import train_model

logger = logging.getLogger(__name__)

SEED = 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["parameterized_exponential"], default="parameterized_exponential",
                        help="the model to train")
    parser.add_argument("--epochs", type=int, default=1000, help="number of passes through the training curves")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="learning rate")
    parser.add_argument("--figures", nargs="+", choices=list(PAPERS), help="the figures to use (default: all)")
    parser.add_argument("--n-held-out", type=int, default=0, help="number of curves held out of every selected figure (default: 0)")
    parser.add_argument("--hold-out-mode", choices=["random", "interior"], default="random",
                        help="sets which curves are held out. Options are: randomly selected, interior (not the outmost curves)")
    parser.add_argument("--batch-size", type=int, default=8, help="number of curves per batch")
    args = parser.parse_args()

    torch.manual_seed(SEED)

    # Build the full dataset.
    # The dataset consist of the figures specified by the cli argument, or all of them if no selection was done.
    # Only figures with a complete setup, i.e. no None entries, are used!.
    selected_figures = args.figures or list(PAPERS)
    usable_figures = [figure for figure in selected_figures if None not in PAPERS[figure].values()]
    dataset = CurveDataset(papers=usable_figures)
    logger.info("Used figures: %s", usable_figures)
    if args.n_held_out > 0:
        training_dataset, validation_dataset = split_dataset_for_curve_interpolation(
            dataset, HoldOutMode(args.hold_out_mode), args.n_held_out, seed=SEED)
    else:
        training_dataset, validation_dataset = dataset, CurveDataset.from_curves([])
    logger.info("%d training curves, held out: %s", len(training_dataset), [curve["curve_id"] for curve in validation_dataset.curves] or "none")
    output_directory = Path("results") / "curve_interpolation" / args.model

    match args.model:
        case "parameterized_exponential":
            model = ParameterizedExponential(training_dataset.curves)
            # The batches are formed within one paper, so all curves of a batch share their setup.
            sampler = InterpolationSampler(training_dataset, batch_size=args.batch_size, seed=SEED)
            train_losses, validation_losses, train_losses_per_paper, validation_losses_per_paper = train_model(
                model, training_dataset, validation_dataset, sampler, args.epochs, args.learning_rate)
            plot_losses("All papers", train_losses, validation_losses, output_directory / "loss.png")
            logger.info("Wrote %s.", output_directory / "loss.png")
            if validation_losses:
                logger.info("All papers, relative MSE: training %.4g, held-out curves %.4g", train_losses[-1], validation_losses[-1])
            for paper in training_dataset.paper_names:
                plot_losses(paper, train_losses_per_paper[paper], validation_losses_per_paper.get(paper, []),
                            output_directory / paper / "loss.png")
                logger.info("Wrote %s.", output_directory / paper / "loss.png")
            state_dict = model.state_dict()
        case _:
            raise ValueError(f"Unknown model {args.model!r}.")

    # The IDs of the held-out curves let the evaluation check that it makes the same split.
    output_directory.mkdir(parents=True, exist_ok=True)
    torch.save({"model": args.model, "state_dict": state_dict,
                "held_out_curves": [curve["curve_id"] for curve in validation_dataset.curves]},
               output_directory / "checkpoint.pt")
    logger.info("Wrote %s.", output_directory / "checkpoint.pt")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
