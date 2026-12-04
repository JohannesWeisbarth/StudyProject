"""The training shared by both tasks, curve interpolation (train_curve_interpolation.py) and plot prediction
(train_plot_prediction.py): the loss and the training loop. The tasks differ in how the curves are split, how batches are
formed and what they are compared with, which each script decides itself."""
from __future__ import annotations

import logging

import torch
from torch.utils.data import DataLoader

from curve_dataset import CurveDataset
from curve_sampling import CurveBatch, InterpolationSampler, RandomCurveSampler, collate_curves

logger = logging.getLogger(__name__)


def relative_mse_per_curve(prediction: torch.Tensor, batch: CurveBatch) -> torch.Tensor:
    """The mean squared error of every curve relative to its largest measured temperature rise, of shape (n_curves,).
    Within a paper the plateaus span orders of magnitude, so an MSE in K² would strongly overweight the curves of the
    highest stress levels. MSE must be weighted!"""
    # The batches of measured temperatures and padding masks. Both have shape (n_batch, n_points).
    measured = batch["y"].double()
    mask = batch["mask"]
    # The largest temperature rise for each curve, shape (n_curves, 1). Unaffected by zero-padding.
    max_rise_per_curve = measured.abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
    relative_error = (prediction - measured) / max_rise_per_curve
    return (relative_error ** 2 * mask).sum(dim=1) / mask.sum(dim=1)


def train_model(
        model: torch.nn.Module,
        training_dataset: CurveDataset,
        validation_dataset: CurveDataset,
        sampler: InterpolationSampler | RandomCurveSampler,
        epochs: int,
        learning_rate: float
    ) -> tuple[list[float], list[float], dict[str, list[float]], dict[str, list[float]]]:
    dataloader = DataLoader(training_dataset, batch_sampler=sampler, collate_fn=collate_curves)
    # All held-out curves in one batch, evaluated once per epoch.
    validation_batch = collate_curves(validation_dataset.curves) if validation_dataset.curves else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    train_losses: list[float] = []
    validation_losses: list[float] = []
    train_losses_per_paper: dict[str, list[float]] = {paper: [] for paper in training_dataset.paper_names}
    validation_losses_per_paper: dict[str, list[float]] = {paper: [] for paper in validation_dataset.paper_names}
    for epoch in range(1, epochs + 1):
        # The running training loss: the loss of every training curve, from the batch it was trained in. Every curve is in
        # exactly one batch per epoch.
        epoch_losses: list[torch.Tensor] = []
        epoch_papers: list[str] = []
        for batch in dataloader:
            optimizer.zero_grad()
            loss_per_curve = relative_mse_per_curve(model(batch), batch)
            loss_per_curve.mean().backward()
            optimizer.step()
            epoch_losses.append(loss_per_curve.detach())
            epoch_papers += batch["paper_name"]
        train_loss_per_curve = torch.cat(epoch_losses)
        train_losses.append(train_loss_per_curve.mean().item())
        for paper, losses in train_losses_per_paper.items():
            is_paper = torch.tensor([name == paper for name in epoch_papers])
            losses.append(train_loss_per_curve[is_paper].mean().item())

        if validation_batch is not None:
            with torch.no_grad():
                validation_loss_per_curve = relative_mse_per_curve(model(validation_batch), validation_batch)
            validation_losses.append(validation_loss_per_curve.mean().item())
            for paper, losses in validation_losses_per_paper.items():
                is_paper = torch.tensor([name == paper for name in validation_batch["paper_name"]])
                losses.append(validation_loss_per_curve[is_paper].mean().item())

        if epoch % 100 == 0:
            logger.info("epoch %d: training loss %.4g, validation loss %s", epoch, train_losses[-1],
                        f"{validation_losses[-1]:.4g}" if validation_losses else "none")
    return train_losses, validation_losses, train_losses_per_paper, validation_losses_per_paper
