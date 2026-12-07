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
training paper, shifted onto the context curves and averaged over the training papers. Their spread makes it a Gaussian. It
ignores the setup, so a model that does not beat it has not learned anything from the setup. A point model is compared with
the mean of the baseline, a probabilistic model with its Gaussian.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from curve_dataset import Curve, CurveDataset
from curve_sampling import CurveBatch, collate_curves
from curve_split import split_dataset_for_plot_prediction
from evaluation import predict_parameterized_exponential, predict_tabpfn
from fit_simple_exponential import fit_simple_exponential
from models.parameterized_exponential import ParameterizedExponential
from models.simple_exponential import exponential
from plot_digitizer.paper_setups import PAPERS
from plots import plot_interpolation, plot_learned_parameters, plot_probabilistic_interpolation
from training import relative_mse_per_curve

logger = logging.getLogger(__name__)

SEED = 0


def gaussian_average_paper_baseline(train_curves: list[Curve], context_curves: list[Curve], batch: CurveBatch
                                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """A simple probabilistic baseline for few-shot plot prediction: a Gaussian at every point of every curve of the batch.
    Returns its mean and its standard deviation, both of the shape of batch["x"].

    For every training paper, log delta_T_stab and log tau of the fits to its curves are interpolated linearly to the stress
    levels of the batch. Outside the stress levels of a paper, its outermost curve is used. Every paper is shifted by a
    constant in log delta_T_stab and in log tau, so it passes through the context curves of the held-out paper as well as
    possible (least squares, the mean residual). The papers keep their trend over the stress level, the context sets the
    level. Without context curves, there is no shift.
    - Mean: the shifted log parameters, averaged over the papers, each paper counting once. Without context, this is the
    average paper.
    - Standard deviation: the spread of the temperature rise of the shifted papers at every time, as the papers disagree on
    how the curves change away from the context curves."""
    context_fits = [fit_simple_exponential(curve, steps=3000, learning_rate=0.05) for curve in context_curves]
    context_stress_levels = np.array([float(curve["stress_level"]) for curve in context_curves])
    # The shifted log parameters of every paper at the stress levels of the batch.
    per_paper = []
    for paper in sorted({curve["paper_name"] for curve in train_curves}):
        paper_curves = [curve for curve in train_curves if curve["paper_name"] == paper]
        fits = [fit_simple_exponential(curve, steps=3000, learning_rate=0.05) for curve in paper_curves]
        stress_levels = [float(curve["stress_level"]) for curve in paper_curves]
        log_delta_T_stabs = [fit.log_delta_T_stab.item() for fit in fits]
        log_taus = [fit.log_tau.item() for fit in fits]
        log_delta_T_stab = np.interp(batch["stress_level"].numpy(), stress_levels, log_delta_T_stabs)
        log_tau = np.interp(batch["stress_level"].numpy(), stress_levels, log_taus)
        if context_curves:
            # The shift is the mean residual of the context curves to the paper, at their stress levels.
            log_delta_T_stab += np.mean([fit.log_delta_T_stab.item() for fit in context_fits]
                                        - np.interp(context_stress_levels, stress_levels, log_delta_T_stabs))
            log_tau += np.mean([fit.log_tau.item() for fit in context_fits]
                               - np.interp(context_stress_levels, stress_levels, log_taus))
        per_paper.append((log_delta_T_stab, log_tau))

    mean_log_delta_T_stab = np.mean([log_delta_T_stab for log_delta_T_stab, _ in per_paper], axis=0)
    mean_log_tau = np.mean([log_tau for _, log_tau in per_paper], axis=0)
    mean = exponential(batch["x"], torch.from_numpy(np.exp(mean_log_delta_T_stab))[:, None],
                       torch.from_numpy(np.exp(mean_log_tau))[:, None])
    # The temperature rise of every shifted paper, of shape (n_papers, n_curves, n_points).
    temperature_rise_per_paper = torch.stack([exponential(batch["x"], torch.from_numpy(np.exp(log_delta_T_stab))[:, None],
                                                          torch.from_numpy(np.exp(log_tau))[:, None])
                                              for log_delta_T_stab, log_tau in per_paper])
    return mean, temperature_rise_per_paper.std(dim=0)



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

    # The shared part: the comparison with the baseline, per held-out paper. The baseline averages over the other papers
    # only, and is shifted onto the context curves of the held-out paper.
    other_train_curves = [curve for curve in train.curves if curve["paper_name"] not in args.test_papers]
    for paper in args.test_papers:
        paper_context = [curve for curve in train.curves if curve["paper_name"] == paper]
        rows = [row for row, curve in enumerate(test.curves) if curve["paper_name"] == paper]
        paper_test = [test.curves[row] for row in rows]
        test_batch = collate_curves(paper_test)
        baseline, baseline_std = gaussian_average_paper_baseline(other_train_curves, paper_context, test_batch)
        # Padded like the batch, the padding is masked out of the metric.
        padded_means = torch.nn.utils.rnn.pad_sequence([means[row] for row in rows], batch_first=True)
        logger.info("%s, relative MSE on the held-out curves: %s %.4g, average paper %.4g", paper, args.model,
                    relative_mse_per_curve(padded_means, test_batch).mean().item(),
                    relative_mse_per_curve(baseline, test_batch).mean().item())
        # The baseline without the padding of the batch.
        baseline_means = [baseline[row, :len(curve["x"])] for row, curve in enumerate(paper_test)]
        baseline_stds = [baseline_std[row, :len(curve["x"])] for row, curve in enumerate(paper_test)]
        if lower_bounds is None or upper_bounds is None:
            plot_interpolation(paper, paper_context, paper_test, [means[row] for row in rows], args.model, baseline_means,
                               "average paper", output_directory / paper / "prediction.png")
        else:
            plot_probabilistic_interpolation(paper, paper_context, paper_test, [means[row] for row in rows],
                                             [lower_bounds[row] for row in rows], [upper_bounds[row] for row in rows],
                                             args.model, baseline_means, baseline_stds, "average paper",
                                             output_directory / paper / "prediction.png")
        logger.info("Wrote %s.", output_directory / paper / "prediction.png")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
