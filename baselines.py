"""This file holds the baselines of the training tasks."""
from __future__ import annotations

import random

import numpy as np
import torch
from torch.distributions import Distribution, LogNormal, Normal

from curve_dataset import Curve
from fit_simple_exponential import fit_simple_exponential
from models.simple_exponential import SimpleExponential, exponential

# The baselines are calibrated such that 95% of the predicted points lie inside their 95% confidence band.
CONFIDENCE_LEVEL = 0.95
# The half-width of the confidence band of a normal distribution, in standard deviations (1.96 for 95 %).
BAND_HALF_WIDTH = Normal(0.0, 1.0).icdf(torch.tensor((1 + CONFIDENCE_LEVEL) / 2)).item()


def _interpolate_log_rise(
        curve: Curve,
        paper_curves: list[Curve],
        exponential_fits: dict[str, SimpleExponential],
    ) -> torch.Tensor:
    """Interpolate the log median of a curve from its two neighbouring curves, at every time of the curve."""
    x, stress_level = curve["x"], float(curve["stress_level"])
    paper_stress_levels = [float(paper_curve["stress_level"]) for paper_curve in paper_curves]
    paper_fits = [exponential_fits[paper_curve["curve_id"]] for paper_curve in paper_curves]
    # Find the neighbouring curves.
    lower_level = max(level for level in paper_stress_levels if level < stress_level)
    upper_level = min(level for level in paper_stress_levels if level > stress_level)
    lower = paper_fits[paper_stress_levels.index(lower_level)]
    upper = paper_fits[paper_stress_levels.index(upper_level)]
    # Linearly interpolate parameters in log space
    weight = (stress_level - lower_level) / (upper_level - lower_level)
    log_delta_T_stab = lower.log_delta_T_stab.item() + weight * (upper.log_delta_T_stab.item() - lower.log_delta_T_stab.item())
    log_tau = lower.log_tau.item() + weight * (upper.log_tau.item() - lower.log_tau.item())
    return exponential(x, float(np.exp(log_delta_T_stab)), float(np.exp(log_tau))).log()


class ProbabilisticCurveInterpolationBaseline:
    """A simple probabilistic baseline for curve interpolation. It is a gaussian in log space (a log-normal).

    First, exponentials are fitted to every training curve. Then, in log space:
    - mu: interpolate linearly between the fits of the two neighbouring curves.
    - sigma: one standard deviation for the whole dataset. It is calibrated on the training curves, such that 95 % of
    their points lie in the 95 % confidence band.

    The outermost curves of a paper cannot be interpolated.
    """

    def __init__(self, training_curves: list[Curve], n_held_out: int) -> None:
        self.training_curves = training_curves
        # Fit exponentials to the known curves
        self.exponential_fits = {curve["curve_id"]: fit_simple_exponential(curve, steps=3000, learning_rate=0.05)
                                 for curve in training_curves}

        # Now calibrate the standard deviation:
        # 1. Interpolate every curve as if it were unknown. As in the split, n_held_out - 1 further interior curves of its
        #    paper are unknown, too, so the gaps between neighbouring curves are as large as for the held-out curves.
        # 2. Compute the deviation of its measured points from this interpolation, in log space.
        # 3. Choose sigma such that 95 % of all deviations lie inside the 95 % confidence band.
        # A fixed seed, so sigma is reproducible.
        rng = random.Random(0)
        deviations = []
        for calibration_curve in training_curves:
            other_curves = [paper_curve for paper_curve in training_curves
                            if paper_curve["paper_name"] == calibration_curve["paper_name"]
                            and paper_curve["curve_id"] != calibration_curve["curve_id"]]
            if len(other_curves) == 0:
                continue
            other_stress_levels = [float(other_curve["stress_level"]) for other_curve in other_curves]
            interior_curves = [other_curve for other_curve, level in zip(other_curves, other_stress_levels)
                               if min(other_stress_levels) < level < max(other_stress_levels)]
            unknown_ids = {curve["curve_id"] for curve in rng.sample(interior_curves, min(n_held_out - 1, len(interior_curves)))}
            paper_curves = [other_curve for other_curve in other_curves if other_curve["curve_id"] not in unknown_ids]
            paper_stress_levels = [float(paper_curve["stress_level"]) for paper_curve in paper_curves]
            stress_level = float(calibration_curve["stress_level"])
            # Only a curve between two surrounding curves can be interpolated. The outermost curves are skipped.
            if not min(paper_stress_levels) < stress_level < max(paper_stress_levels):
                continue
            log_median = _interpolate_log_rise(calibration_curve, paper_curves, self.exponential_fits)
            y = calibration_curve["y"].double()
            deviation = (y.log() - log_median).abs()
            # A measured temperature rise at or below 0K is always considered outside the band.
            deviation[y <= 0] = torch.inf
            # Skip t = 0
            deviations.append(deviation[calibration_curve["x"] > 0])
        if len(deviations) == 0:
            raise ValueError("No training curve lies between two other curves of its paper, sigma is not calibrated.")
        self.sigma = torch.quantile(torch.cat(deviations), CONFIDENCE_LEVEL).item() / BAND_HALF_WIDTH

    def predict(self, curves: list[Curve]) -> list[Distribution]:
        """Predict the temperature rise of every curve as a log-normal distribution at every point of the curve. Every
        curve is predicted from the training curves of its paper."""
        predictions = []
        for curve in curves:
            paper_curves = [training_curve for training_curve in self.training_curves
                            if training_curve["paper_name"] == curve["paper_name"]]
            paper_stress_levels = {float(paper_curve["stress_level"]) for paper_curve in paper_curves}
            stress_level = float(curve["stress_level"])
            if not min(paper_stress_levels) < stress_level < max(paper_stress_levels):
                raise ValueError(f"The curve {curve['curve_id']} is not between two training curves of its paper, it "
                                 f"cannot be interpolated.")
            mu = _interpolate_log_rise(curve, paper_curves, self.exponential_fits)
            # No argument validation: the metrics also evaluate measured rises at or below 0 K, where a log-normal is 0.
            predictions.append(LogNormal(mu, torch.full_like(mu, self.sigma), validate_args=False))
        return predictions


def _average_paper_log_rise(
        curve: Curve,
        reference_curves: list[Curve],
        context_curves: list[Curve],
        fits: dict[str, SimpleExponential]
    ) -> torch.Tensor:
    """Predict the log median of a curve of a held-out paper from the reference papers, at every time of the curve.

    For every reference paper, interpolate log delta_T_stab and log tau linearly to the stress level of the curve. Outside
    the stress levels of a paper, its outermost curve is used. Then shift every paper by a constant in log delta_T_stab and
    in log tau, so it passes through the context curves as well as possible. Finally, average the shifted papers. Without
    context curves, there is no shift, and the prediction is the average paper."""
    x, stress_level = curve["x"], float(curve["stress_level"])
    context_fits = [fits[context_curve["curve_id"]] for context_curve in context_curves]
    context_stress_levels = np.array([float(context_curve["stress_level"]) for context_curve in context_curves])
    # The shifted log parameters of every paper at the stress level.
    per_paper = []
    for paper in sorted({reference_curve["paper_name"] for reference_curve in reference_curves}):
        # The curves sorted by stress level, as np.interp needs.
        paper_curves = sorted([reference_curve for reference_curve in reference_curves
                               if reference_curve["paper_name"] == paper],
                              key=lambda paper_curve: float(paper_curve["stress_level"]))
        paper_fits = [fits[paper_curve["curve_id"]] for paper_curve in paper_curves]
        stress_levels = [float(paper_curve["stress_level"]) for paper_curve in paper_curves]
        log_delta_T_stabs = [fit.log_delta_T_stab.item() for fit in paper_fits]
        log_taus = [fit.log_tau.item() for fit in paper_fits]
        log_delta_T_stab = np.interp(stress_level, stress_levels, log_delta_T_stabs)
        log_tau = np.interp(stress_level, stress_levels, log_taus)
        if context_curves:
            # The shift is the mean residual of the context curves to the paper, at their stress levels.
            log_delta_T_stab += np.mean([fit.log_delta_T_stab.item() for fit in context_fits]
                                        - np.interp(context_stress_levels, stress_levels, log_delta_T_stabs))
            log_tau += np.mean([fit.log_tau.item() for fit in context_fits]
                               - np.interp(context_stress_levels, stress_levels, log_taus))
        per_paper.append((log_delta_T_stab, log_tau))
    # Average the shifted papers, each paper counting once.
    mean_log_delta_T_stab = np.mean([log_delta_T_stab for log_delta_T_stab, _ in per_paper])
    mean_log_tau = np.mean([log_tau for _, log_tau in per_paper])
    return exponential(x, float(np.exp(mean_log_delta_T_stab)), float(np.exp(mean_log_tau))).log()


def _calibrate_average_paper_sigma(
        reference_curves: list[Curve],
        fits: dict[str, SimpleExponential],
        n_context: int
    ) -> float:
    """Calibrate the standard deviation of the average paper in log space, such that 95 % of the points of the reference
    curves lie in the 95 % confidence band."""
    papers = sorted({reference_curve["paper_name"] for reference_curve in reference_curves})
    if len(papers) < 2:
        raise ValueError(f"Leave one paper out needs at least 2 reference papers, got {papers}.")
    # 1. Hold out every reference paper in turn. Predict its curves from the other papers, with n_context of its curves,
    #    drawn at random, as context. A paper with n_context or fewer curves is skipped.
    # 2. Compute the deviation of the measured points from this prediction, in log space.
    # 3. Choose sigma such that 95 % of all deviations lie inside the 95 % confidence band.
    # A fixed seed, so sigma is reproducible.
    rng = random.Random(0)
    deviations = []
    for paper in papers:
        paper_curves = [reference_curve for reference_curve in reference_curves if reference_curve["paper_name"] == paper]
        if n_context >= len(paper_curves):
            continue
        context_ids = set(rng.sample([paper_curve["curve_id"] for paper_curve in paper_curves], n_context))
        context_curves = [paper_curve for paper_curve in paper_curves if paper_curve["curve_id"] in context_ids]
        other_reference_curves = [reference_curve for reference_curve in reference_curves
                                  if reference_curve["paper_name"] != paper]
        for calibration_curve in paper_curves:
            if calibration_curve["curve_id"] in context_ids:
                continue
            log_median = _average_paper_log_rise(calibration_curve, other_reference_curves, context_curves, fits)
            y = calibration_curve["y"].double()
            deviation = (y.log() - log_median).abs()
            # A measured temperature rise at or below 0K is always considered outside the band.
            deviation[y <= 0] = torch.inf
            # Skip t = 0
            deviations.append(deviation[calibration_curve["x"] > 0])
    if len(deviations) == 0:
        raise ValueError("No reference paper has more than n_context curves, sigma is not calibrated.")
    return torch.quantile(torch.cat(deviations), CONFIDENCE_LEVEL).item() / BAND_HALF_WIDTH


class ProbabilisticPlotPredictionBaseline:
    """A simple probabilistic baseline for few-shot plot prediction. It is a gaussian in log space (a log-normal).

    The baseline is computed from the other papers.The training curves of a held-out paper are its context curves, the other training papers are the reference papers.
    First, exponentials are fitted to every training curve. Then, in log space:
    - mu: the average of the reference papers, shifted onto the context curves.
    - sigma: one standard deviation per held-out paper, because it depends on the number of its context curves. It is
    calibrated on the reference papers, such that 95 % of their points lie in the 95 % confidence band.
    """

    def __init__(self, training_curves: list[Curve], held_out_papers: set[str]) -> None:
        # The training curves of the held-out papers are their context curves, all others are reference curves.
        self.reference_curves = [curve for curve in training_curves if curve["paper_name"] not in held_out_papers]
        self.context_curves = {paper: [curve for curve in training_curves if curve["paper_name"] == paper]
                               for paper in held_out_papers}
        # Fit exponentials to the known curves
        self.fits = {curve["curve_id"]: fit_simple_exponential(curve, steps=3000, learning_rate=0.05)
                     for curve in training_curves}
        # Sigma depends on the number of context curves of the held-out paper.
        self.sigmas = {paper: _calibrate_average_paper_sigma(self.reference_curves, self.fits, len(context))
                       for paper, context in self.context_curves.items()}

    def predict(self, curves: list[Curve]) -> list[Distribution]:
        """Predict the temperature rise of every curve as a log-normal distribution at every point of the curve. Every
        curve must belong to a held-out paper."""
        predictions = []
        for curve in curves:
            paper = curve["paper_name"]
            mu = _average_paper_log_rise(curve, self.reference_curves, self.context_curves[paper], self.fits)
            # No argument validation: the metrics also evaluate measured rises at or below 0 K, where a log-normal is 0.
            predictions.append(LogNormal(mu, torch.full_like(mu, self.sigmas[paper]), validate_args=False))
        return predictions
