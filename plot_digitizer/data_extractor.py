#!/usr/bin/env python3
"""Extract data from figures in PDFs: extract the data of every figure, then save the results.
"""
from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from typing import Callable

import pymupdf

from extract_raster_plots import extract_dolbachin2025_fig7, extract_jia2023_fig14, extract_najd2022_fig13
from extract_vector_plots import extract_huang2019_fig10, extract_huang2020_fig7, extract_montesano2013_fig6
from extraction_common import (ExtractedFigure, ExtractionError, ExtractionResult, FigureMetadata, normalize_curves,
                               x_to_seconds)
from save_results import save_curves, save_figure

logger = logging.getLogger(__name__)

# The path to the papers directory
PAPERS_DIRECTORY = Path(__file__).resolve().parent / ".." / "papers"

def open_document(pdf_file: Path) -> pymupdf.Document:
    """Open the paper, raising an ExtractionError if that fails."""
    try:
        return pymupdf.open(pdf_file)
    except (FileNotFoundError, RuntimeError) as error:
        # PyMuPDF raises its own FileNotFoundError (a RuntimeError) or a plain RuntimeError, depending on version.
        raise ExtractionError(f"Could not open PDF '{pdf_file}': {error}") from error


def find_caption(document: pymupdf.Document, fig: int) -> tuple[pymupdf.Page, pymupdf.Rect]:
    """Locate the caption of the to-be-digitized figure."""
    # Look for a text block that starts with "Fig. N" or "Figure N", followed by "." or ":".
    figure_pattern: re.Pattern[str] = re.compile(rf"^\s*(Fig\.|Figure)\s*{fig}\s*[.:]", re.I)
    for page in document.pages():
        for block in page.get_text("blocks"):
            if figure_pattern.match(block[4]):
                return page, pymupdf.Rect(block[:4])
    raise ExtractionError(f"Caption for figure {fig} not found in PDF {Path(document.name or '').name}!")


def extract_figure(metadata: FigureMetadata,
                   # The extraction function for this plot.
                   extraction_function: Callable[[pymupdf.Document, pymupdf.Page, pymupdf.Rect], ExtractedFigure]) -> ExtractionResult:
    """Extract the data of one figure and normalize it: the time in s on the x axis, the temperature rise on the y axis."""
    pdf_file = PAPERS_DIRECTORY / f"{metadata.paper_name}.pdf"

    # Open the document and try to find a caption to localize this figure.
    document: pymupdf.Document = open_document(pdf_file)
    page, caption = find_caption(document, metadata.figure)
    logger.info(f"Caption for Fig. {metadata.figure} found on page {(page.number or 0) + 1}")

    # Every step returns its own result.
    logger.info(f"Extracting figure {metadata.figure} of {metadata.paper_name}.")
    extracted = extraction_function(document, page, caption)
    logger.info(f"Normalizing the axes of {pdf_file.name} figure {metadata.figure}.")
    normalized_data = normalize_curves(extracted.extracted_data, metadata, extracted.block_starts)
    normalized_x_accuracy = float(x_to_seconds(extracted.x_accuracy, metadata))
    # Normalizing y only subtracts the ambient temperature, which does not change the uncertainty.
    normalized_y_accuracy = extracted.y_accuracy

    return ExtractionResult(extracted_data=extracted.extracted_data, original_plot=extracted.original_plot,
                            calibration_data=extracted.calibration_data, line_colors=extracted.line_colors,
                            normalized_data=normalized_data, normalized_x_accuracy=normalized_x_accuracy,
                            normalized_y_accuracy=normalized_y_accuracy)


def main() -> None:
    # The known metadata of every figure to digitize:
    # - the name of the PDF file
    # - the number of the figure
    # - the unit of its x axis: the time in s or h, or the cycles.
    # - whether its y axis is the absolute temperature or delta T.
    # The test setup of every paper is in paper_setups.py.
    montesano2013 = FigureMetadata("Montesano2013_CS", 6, x_unit="cycles", y_is_absolute=True)
    huang2019 = FigureMetadata("Huang2019_IJF", 10, x_unit="cycles", y_is_absolute=False)
    huang2020 = FigureMetadata("Huang2020_EFM", 7, x_unit="s", y_is_absolute=False)
    jia2023 = FigureMetadata("Jia2023", 14, x_unit="cycles", y_is_absolute=False)
    najd2022 = FigureMetadata("Najd2022", 13, x_unit="h", y_is_absolute=False)
    dolbachin2025 = FigureMetadata("Dolbachin2025", 7, x_unit="s", y_is_absolute=False)

    figures = [(montesano2013, extract_figure(montesano2013, extract_montesano2013_fig6)),
               (huang2019, extract_figure(huang2019, extract_huang2019_fig10)),
               (huang2020, extract_figure(huang2020, extract_huang2020_fig7)),
               (jia2023, extract_figure(jia2023, extract_jia2023_fig14)),
               (najd2022, extract_figure(najd2022, extract_najd2022_fig13)),
               (dolbachin2025, extract_figure(dolbachin2025, extract_dolbachin2025_fig7))]

    for metadata, result in figures:
        save_figure(metadata, result)
    save_curves(figures)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        main()
    except ExtractionError as error:
        sys.exit(f"Extraction failed: {error}")
