"""The predictions shared by both evaluation scripts, evaluate_curve_interpolation.py and evaluate_plot_prediction.py: one
predict function per model. A model predicts the temperature rise of every test curve at its own times. A probabilistic
model also predicts the central 95 % interval."""
from __future__ import annotations

import logging

import numpy as np
import torch
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

from curve_dataset import Curve
from curve_sampling import collate_curves

logger = logging.getLogger(__name__)


def predict_parameterized_exponential(model: torch.nn.Module, test_curves: list[Curve]) -> list[torch.Tensor]:
    """The temperature rise of every test curve at its times, predicted by the trained network, without the padding."""
    with torch.no_grad():
        prediction = model(collate_curves(test_curves))
    return [prediction[row, :len(curve["x"])] for row, curve in enumerate(test_curves)]


def tabpfn_features(curve: Curve, x: np.ndarray) -> np.ndarray:
    """The TabPFN rows of the curve at the times x, of shape (len(x), 7): time, stress level, frequency, glass or not,
    volume to surface, and two numbers for the layup. The mean cos² of the ply angles is the share of fibre stiffness along
    the load, the mean sin² of twice the ply angles is the share of in-plane shear in the plies."""
    setup = curve["setup"]
    angles = np.radians(setup["ply_angles_deg"])
    setup_row = [float(curve["stress_level"]), setup["frequency_hz"], float(setup["fibre_material"] == "glass"),
                 setup["volume_to_surface_mm"], np.mean(np.cos(angles) ** 2), np.mean(np.sin(2 * angles) ** 2)]
    return np.column_stack([x, np.tile(setup_row, (len(x), 1))])


def predict_tabpfn(train_curves: list[Curve], test_curves: list[Curve], points_per_curve: int, seed: int, use_client: bool
                   ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """The temperature rise of every test curve at its times, predicted by TabPFN with the training curves as context: the
    mean, and the 2.5 % and the 97.5 % quantiles, the bounds of the central 95 % interval. TabPFN is not trained, it predicts
    in context. Every point of a curve is one row of the table. The curves have about 600 points each, too many rows for the
    context, so points_per_curve evenly spaced points of every training curve form the context.

    TabPFN runs locally, or with use_client in the cloud of Prior Labs, with the package tabpfn-client. The client sends the
    context and the test rows to their servers and reads the API key from the environment variable TABPFN_TOKEN. Both use
    the same model version."""
    context_features, context_targets = [], []
    for curve in train_curves:
        # Evenly spaced points, the first and the last point included.
        indices = np.unique(np.linspace(0, len(curve["x"]) - 1, points_per_curve).round().astype(int))
        context_features.append(tabpfn_features(curve, curve["x"].numpy()[indices]))
        context_targets.append(curve["y"].numpy()[indices])
    # The model version is pinned, so an update of the tabpfn packages does not change the results.
    if use_client:
        # Imported here, so the local TabPFN works without the client installed.
        from tabpfn_client import TabPFNRegressor as TabPFNClientRegressor
        regressor = TabPFNClientRegressor.create_default_for_version("v3.5", random_state=seed, ignore_pretraining_limits=True)
    else:
        regressor = TabPFNRegressor.create_default_for_version(ModelVersion.V3_5, random_state=seed,
                                                               ignore_pretraining_limits=True)
    regressor.fit(np.concatenate(context_features), np.concatenate(context_targets))
    logger.info("TabPFN %s, context: %d rows.", "in the cloud" if use_client else "locally",
                sum(len(targets) for targets in context_targets))

    # All test curves in one table, so the context is processed once. The predictions are split back into the curves.
    prediction = regressor.predict(np.concatenate([tabpfn_features(curve, curve["x"].numpy()) for curve in test_curves]),
                                   output_type="main", quantiles=[0.025, 0.975])
    curve_ends = np.cumsum([len(curve["x"]) for curve in test_curves])[:-1]
    means = [torch.from_numpy(mean).double() for mean in np.split(prediction["mean"], curve_ends)]
    lower_bounds = [torch.from_numpy(lower).double() for lower in np.split(prediction["quantiles"][0], curve_ends)]
    upper_bounds = [torch.from_numpy(upper).double() for upper in np.split(prediction["quantiles"][1], curve_ends)]
    return means, lower_bounds, upper_bounds
