"""PyTorch dataset of the extracted temperature curves. This dataset does not
impose any grouping or restrictions on the sampled data, this is handled by separate samplers!
"""
from __future__ import annotations

import json
from typing import TypedDict

import torch
from torch.utils.data import Dataset

from plot_digitizer.paper_setups import PAPERS, curve_id, curve_setup


class Curve(TypedDict):
    """The temperature rise over time at one stress level of one paper."""
    # Name of the paper the curve was extracted from.
    paper_name: str
    # The stress level as a fraction of the UTS of the paper, e.g. 0.875 for 87.5 % UTS.
    stress_level: torch.Tensor
    # The unique ID of the curve
    curve_id: str
    # Setup of the test of this curve.
    setup: dict[str, float | str | list[float] | None]
    # The time in seconds, a tensor of shape (n_points,).
    x: torch.Tensor
    # The temperature rise in K at the discrete times in x, a tensor of shape (n_points,).
    y: torch.Tensor


class CurveDataset(Dataset):
    """Represents the data extracted from the papers
    - Montesano 2013
    - Huang 2019
    - Huang 2020, the first and the second tests
    - Jia 2023, quasi-isotropic and cross-ply
    - Najd 2022
    - Dolbachin 2025
    - Zhang 2026, [±45]6s and [-30/60]6s
    - Han 2025, at 5 Hz and at a constant loading rate."""

    def __init__(self, papers: list[str] | None = None, filepath: str = "results/digitization/extracted_curves.json", dtype: torch.dtype = torch.float32,
                 include_failure_curves: bool = False) -> None:
        """Loads the extracted curves with their setups. All curves are loaded by default, however this can be restricted."""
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
            for curve_name, curve in extracted_curves[paper_name]["curves"].items():
                # The stress level in the stress unit of the paper, with "#2" for a second specimen, e.g. "343#2".
                stress = curve_name.partition("#")[0]
                if not include_failure_curves and float(stress) in PAPERS[paper_name]["failure_stress_levels"]:
                    continue
                # A stress level in % UTS is a fraction of the UTS already.
                uts = 100.0 if PAPERS[paper_name]["stress_unit"] == "% UTS" else PAPERS[paper_name]["uts"]
                self.curves.append({"paper_name": paper_name,
                                    "stress_level": torch.tensor(float(stress) / uts, dtype=dtype),
                                    "curve_id": curve_id(paper_name, curve_name),
                                    "setup": curve_setup(paper_name, curve_name),
                                    "x": torch.tensor(curve["x"], dtype=dtype),
                                    "y": torch.tensor(curve["y"], dtype=dtype)})
        self.curves.sort(key=lambda curve: (papers.index(curve["paper_name"]), float(curve["stress_level"]), curve["curve_id"]))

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
