"""This file holds the metrics to evaluate probabilistic curve predictions.

A model predicts a curve as its mean and the bounds of a central confidence interval, with one entry per curve point. For a
torch Distribution, these are its mean and its quantiles (icdf). The PIT needs the full Distribution.
Points at t = 0 are skipped, as every curve is 0 there. Errors are relative to the largest temperature rise of the curve,
as the plateaus span orders of magnitude."""
from __future__ import annotations

import torch
from torch.distributions import Distribution

from curve_dataset import Curve


def relative_rmse(mean: torch.Tensor, curve: Curve) -> float:
    """Compute the root mean squared error of the predicted mean, relative to the largest temperature rise."""
    evaluated = curve["x"] > 0
    y = curve["y"].double()
    error = (mean - y)[evaluated] / y.abs().max()
    return error.pow(2).mean().sqrt().item()


def coverage(lower: torch.Tensor, upper: torch.Tensor, curve: Curve) -> float:
    """Compute the share of measured points inside the central confidence interval. For a well-calibrated prediction, it is
    close to the confidence level of the interval."""
    y = curve["y"].double()
    inside = (lower <= y) & (y <= upper)
    return inside[curve["x"] > 0].double().mean().item()


def relative_interval_score(lower: torch.Tensor, upper: torch.Tensor, curve: Curve, confidence_level: float) -> float:
    """Compute the interval score of the central confidence interval (Gneiting and Raftery, 2007), relative to the largest
    temperature rise. Lower is better.

    The score is the width of the interval plus a penalty for every point outside of it. The penalty grows with the
    distance to the interval. Thus, neither a too wide nor a too narrow interval improves the score."""
    y = curve["y"].double()
    alpha = 1 - confidence_level
    score = (upper - lower) + 2 / alpha * (lower - y).clamp_min(0) + 2 / alpha * (y - upper).clamp_min(0)
    return (score[curve["x"] > 0].mean() / y.abs().max()).item()


def pit_values(prediction: Distribution, curve: Curve) -> torch.Tensor:
    """Compute the probability integral transform (PIT) of every measured point, i.e. the predicted probability of a
    temperature rise at or below the measured one.
    For a well calibrated prediction, the PIT values are uniformly distributed. Their histogram is flat."""
    evaluated = curve["x"] > 0
    return prediction.cdf(curve["y"].double())[evaluated]
