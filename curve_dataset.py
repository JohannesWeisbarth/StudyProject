"""PyTorch dataset of the extracted temperature curves. This dataset does not
impose any grouping or restrictions on the sampled data, this is handled by separate samplers!
"""
from __future__ import annotations

import json
from typing import TypedDict

import torch
from torch.utils.data import Dataset

from plot_digitizer.paper_setups import FAILURE_CURVES, PAPERS, curve_setup


class Curve(TypedDict):
    """The temperature rise over time at one stress level of one paper."""
    # Name of the paper the curve was extracted from.
    paper_name: str
    # The stress level as a fraction of the UTS of the paper, e.g. 0.875 for 87.5 % UTS.
    stress_level: torch.Tensor
    # The number of the specimen at this stress level: 1, or 2 for a second specimen tested at the same stress level.
    replicate: int
    # The setup of the test of this curve. It is the setup of the paper, except where the curves of a paper differ, e.g. in
    # the frequency (Han 2025) or the layup (Zhang 2026).
    setup: dict[str, float | str | list[float] | None]
    # The time in seconds, a tensor of shape (n_points,).
    x: torch.Tensor
    # The temperature rise in K at the discrete times in x, a tensor of shape (n_points,).
    y: torch.Tensor


def curve_id(curve: Curve) -> str:
    """Creates a unique name for each curve from paper_name@stress_level in %, e.g. "Jia2023@87.5", with "#2" for a second
    specimen at the same stress level, e.g. "Han_2025@67.9208#2"."""
    replicate = f"#{curve['replicate']}" if curve["replicate"] > 1 else ""
    return f"{curve['paper_name']}@{100.0 * float(curve['stress_level']):g}{replicate}"


class CurveDataset(Dataset):
    """Represents the data extracted from the papers
    - Montesano 2013
    - Huang 2019
    - Huang 2020
    - Jia 2023
    - Najd 2022
    - Dolbachin 2025
    - Zhang 2026, two layups
    - Han 2025, at 5 Hz and at a constant loading rate."""

    def __init__(self, papers: list[str] | None = None, filepath: str = "results/digitization/extracted_curves.json", dtype: torch.dtype = torch.float32) -> None:
        """Loads the curves of the papers (default: all in paper_setups.py) from the extracted curves, and the setup of every
        curve, the stress unit and the UTS from paper_setups.py."""
        with open(filepath) as file:
            extracted_curves = json.load(file)
        if papers is None:
            papers = list(PAPERS)
        for paper_name in papers:
            if paper_name not in PAPERS:
                raise ValueError(f"Unknown paper {paper_name!r}. Choose papers from: {sorted(PAPERS)}!")
            if paper_name not in extracted_curves:
                raise ValueError(f"No curves of {paper_name!r} in {filepath}, run plot_digitizer/data_extractor.py.")
        self.curves: list[Curve] = []
        for paper_name in papers:
            for stress_level, curve in extracted_curves[paper_name]["curves"].items():
                # The stress level in the stress unit of the paper, with "#2" for a second specimen, e.g. "343#2".
                stress, _, replicate = stress_level.partition("#")
                # Exclude the failing cures for now, they might influence the training too much.
                if float(stress) in FAILURE_CURVES.get(paper_name, []):
                    continue
                # A stress level in % UTS is a fraction of the UTS already; one in MPa is divided by the UTS in MPa.
                uts = 100.0 if PAPERS[paper_name]["stress_unit"] == "% UTS" else PAPERS[paper_name]["uts"]
                self.curves.append({"paper_name": paper_name,
                                    "stress_level": torch.tensor(float(stress) / uts, dtype=dtype),
                                    "replicate": int(replicate or 1),
                                    "setup": curve_setup(paper_name, stress_level),
                                    "x": torch.tensor(curve["x"], dtype=dtype),
                                    "y": torch.tensor(curve["y"], dtype=dtype)})
        # The papers in the given order, their curves in the order of the stress levels, a second specimen after the first.
        self.curves.sort(key=lambda curve: (papers.index(curve["paper_name"]), float(curve["stress_level"]), curve["replicate"]))

    @classmethod
    def from_curves(cls, curves: list[Curve]) -> CurveDataset:
        """Creates a dataset from the given curves. Does not copy the curves."""
        dataset = cls.__new__(cls)
        dataset.curves = list(curves)
        return dataset

    @property
    def paper_names(self) -> list[str]:
        """Lists the papers in the dataset, in alphanumerical order."""
        return sorted({curve["paper_name"] for curve in self.curves})

    def __len__(self) -> int:
        return len(self.curves)

    def __getitem__(self, index: int) -> Curve:
        return self.curves[index]
