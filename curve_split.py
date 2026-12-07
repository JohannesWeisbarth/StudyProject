"""Splits a CurveDataset into training and validation datasets.
"""
from __future__ import annotations

import itertools
import random
from collections.abc import Iterator
from enum import Enum

from curve_dataset import CurveDataset


class HoldOutMode(Enum):
    """How the curves to hold out are drawn."""
    # Select held out curves randomly.
    RANDOM = "random"
    # Select held out curves randomly, however not the curve with the lowest or highest stress level.
    INTERIOR = "interior"
    # Select from the lowest or highest stress level, so the held-out curve lies outside the training curves.
    EDGE = "edge"
    # A list of curves is given by the caller.
    EXPLICIT = "explicit"


def _edge_curve_ids(dataset: CurveDataset) -> set[str]:
    """Loads the IDs of the curves at the lowest and the highest stress level for every figure."""
    edge_curve_ids = set()
    for figure in dataset.paper_names:
        figure_curves = [curve for curve in dataset.curves if curve["paper_name"] == figure]
        figure_stress_levels = [float(curve["stress_level"]) for curve in figure_curves]
        edge_curve_ids |= {curve["curve_id"] for curve in figure_curves
                           if float(curve["stress_level"]) in (min(figure_stress_levels), max(figure_stress_levels))}
    return edge_curve_ids


def _draw_from_every_figure(dataset: CurveDataset, candidate_ids: set[str], n_held_out: int, seed: int) -> set[str]:
    """Randomly draw n_held_out of the candidate curves of every figure. A figure without candidates is skipped, all its
    curves stay in the training set."""
    rng = random.Random(seed)
    drawn_ids = set()
    for figure in dataset.paper_names:
        candidates = [curve["curve_id"] for curve in dataset.curves
                      if curve["paper_name"] == figure and curve["curve_id"] in candidate_ids]
        # Skip figures with no interior curves.
        if len(candidates) == 0:
            continue
        if n_held_out > len(candidates):
            raise ValueError(f"n_held_out={n_held_out}, but only {len(candidates)} curves of {figure} can be held out.")
        drawn_ids |= set(rng.sample(candidates, n_held_out))
    return drawn_ids


def split_dataset_for_curve_interpolation(
        dataset: CurveDataset,
        mode: HoldOutMode,
        n_held_out: int,
        held_out_curves: set[str] | None = None,
        seed: int = 0,
    ) -> tuple[CurveDataset, CurveDataset]:
    """Split the dataset into a training and a validation dataset. The mode controls which curves are held out for validation."""
    all_ids = {curve["curve_id"] for curve in dataset.curves}
    edge_ids = _edge_curve_ids(dataset)
    interior_ids = all_ids - edge_ids
    match mode:
        case HoldOutMode.RANDOM:
            held_out_ids = _draw_from_every_figure(dataset, all_ids, n_held_out, seed)
        case HoldOutMode.INTERIOR:
            held_out_ids = _draw_from_every_figure(dataset, interior_ids, n_held_out, seed)
        case HoldOutMode.EDGE:
            held_out_ids = _draw_from_every_figure(dataset, edge_ids, n_held_out, seed)
        case HoldOutMode.EXPLICIT:
            if not held_out_curves or not held_out_curves <= all_ids:
                raise ValueError(f"The explicit mode needs curve IDs from the dataset, got {held_out_curves}.")
            held_out_ids = held_out_curves

    training_curves = [curve for curve in dataset.curves if curve["curve_id"] not in held_out_ids]
    validation_curves = [curve for curve in dataset.curves if curve["curve_id"] in held_out_ids]
    untrained_papers = set(dataset.paper_names) - {curve["paper_name"] for curve in training_curves}
    if untrained_papers:
        raise ValueError(f"The split leaves no training curve for {sorted(untrained_papers)}.")
    return CurveDataset.from_curves(training_curves), CurveDataset.from_curves(validation_curves)


def folds(dataset: CurveDataset, n_out: int, mode: HoldOutMode = HoldOutMode.RANDOM, max_folds: int | None = None,
          seed: int = 0) -> Iterator[tuple[CurveDataset, CurveDataset]]:
    """Yields the splits for leave-p-out cross-validation, with p = n_out. max_folds limits them to a random sample."""
    edge_ids = _edge_curve_ids(dataset)
    candidates = [curve["curve_id"] for curve in dataset.curves
                  if mode == HoldOutMode.RANDOM or (mode == HoldOutMode.EDGE) == (curve["curve_id"] in edge_ids)]
    combinations = list(itertools.combinations(candidates, n_out))
    if max_folds is not None and max_folds < len(combinations):
        combinations = random.Random(seed).sample(combinations, max_folds)
    for held_out_ids in combinations:
        training_curves = [curve for curve in dataset.curves if curve["curve_id"] not in held_out_ids]
        validation_curves = [curve for curve in dataset.curves if curve["curve_id"] in held_out_ids]
        untrained_papers = set(dataset.paper_names) - {curve["paper_name"] for curve in training_curves}
        if untrained_papers:
            raise ValueError(f"The fold leaves no training curve for {sorted(untrained_papers)}, lower n_out.")
        yield CurveDataset.from_curves(training_curves), CurveDataset.from_curves(validation_curves)


def split_dataset_for_plot_prediction(
        dataset: CurveDataset,
        held_out_figures: set[str],
        n_context: int = 0,
        seed: int = 0,
    ) -> tuple[CurveDataset, CurveDataset]:
    """Split the dataset into a training and a validation dataset for full-plot prediction. In this setup, complete figures are
    held-out for validation, thus the task is to learn the effect of a test setup.
    Optionally, a few randomly sampled curves of the hekd out figures can be included. That turns the task into few-shot
    prediction."""
    if not held_out_figures or not held_out_figures <= set(dataset.paper_names):
        raise ValueError(f"The held-out figures must be in the dataset, got {sorted(held_out_figures)}.")
    rng = random.Random(seed)
    held_out_ids = set()
    for figure in sorted(held_out_figures):
        figure_ids = [curve["curve_id"] for curve in dataset.curves if curve["paper_name"] == figure]
        if n_context >= len(figure_ids):
            raise ValueError(f"n_context={n_context}, but {figure} has only {len(figure_ids)} curves.")
        context_ids = set(rng.sample(figure_ids, n_context))
        held_out_ids |= set(figure_ids) - context_ids

    training_curves = [curve for curve in dataset.curves if curve["curve_id"] not in held_out_ids]
    validation_curves = [curve for curve in dataset.curves if curve["curve_id"] in held_out_ids]
    if not training_curves:
        raise ValueError("The split leaves no training curves.")
    return CurveDataset.from_curves(training_curves), CurveDataset.from_curves(validation_curves)
