"""Extraction of the known raster figures, one function for each. Run through data_extractor.py.

The colours and the names of the curves are known and hardcoded in the function of the figure, so the curves
are found by their colours. The axes are calibrated from the tick labels, which are read by OCR:
    pip install rapidocr-onnxruntime
"""
from __future__ import annotations

import logging
import re
import unicodedata

import numpy as np
import pymupdf
from PIL import Image

from extraction_common import (MAX_GAP, ExtractionError, ExtractedFigure, PixelCalibration, parse_stress_level, hex_to_rgb,
                               rgb_to_hex)

logger = logging.getLogger(__name__)

# A number, for example a tick label. The minus can be the typographic minus or the en dash.
NUMBER_PATTERN = re.compile(r"^[-−–]?\d+(\.\d+)?$")

OCR_SCALE = 2                # enlarge the image before OCR, small tick labels are read better
DARK_THRESHOLD = 110         # all colour channels below this count as black (frame, ticks, text)
FOREGROUND_DISTANCE = 120    # min RGB distance from white for a pixel to count as curve ink
FRAME_MARGIN = 3             # px ignored next to the frame
TICK_MARGIN = 8              # px next to the left/bottom frame where black tick marks are ignored
TICK_WIDTH = 5               # max px over which a tick mark touches the frame
MIN_CURVE_COLUMNS = 30       # min pixel columns for a colour cluster to count as a curve
_OCR_ENGINE = None
LABEL_GAP = 6                # px between the frame and the tick label band
LABEL_BAND = 30              # px width/height of the band in which tick labels are searched
LABEL_INK_THRESHOLD = 160    # a pixel with any channel below this counts as label ink
TICK_LABEL_SCALE = 4         # enlargement of a single tick label crop before recognition
COLOR_TOLERANCE = 45         # max RGB distance between a pixel and its curve colour
MAX_TRACK_GAP = 150          # max pixel columns a curve may be hidden behind other curves
MAX_STEP = 3                 # px a curve may move vertically per column beyond its own thickness
GAP_SLOPE = 0.5              # px of extra vertical movement allowed per hidden column
JUMP_COST = 0.2              # track score lost per px of vertical gap between the runs of two columns
GAP_COST = 0.1               # track score lost per hidden column; low, so short visible pieces of a mostly hidden curve still connect
# Several curves of the same colour (Han2025) are traced one after the other.
REMOVE_BAND = 3              # px above and below a traced curve whose pixels of its colour are removed before the next curve
MIN_PATH_COLUMNS = 5         # a path of fewer columns is noise, tracing stops
MIN_PIECE_COLUMNS = 15       # min columns of a piece of a curve to be joined to it
# Dolbachinn and Najd show figures of a whole step test: one red temperature line over the time, the blocks are marked by grey load bars.
GREY_SATURATION = 20         # max difference between the colour channels of a grey pixel
LIGHT_THRESHOLD = 235        # all colour channels above this count as white
MIN_LOAD_PIXELS = 25         # min grey pixels in a pixel column of a load bar
MIN_BLOCK_COLUMNS = 20       # min pixel columns of a block
TICK_LENGTH = 6              # px right of the temperature axis in which its tick marks are searched
LINE_JUMP = 40               # max px a line moves vertically per pixel column where it is hidden


def normalize_minus(text: str) -> str:
    """Convert typographic minus and en dash to ASCII '-', so that float() can parse the label."""
    return text.replace("−", "-").replace("–", "-")


def fit_axis(label_positions: list[float] | np.ndarray, label_values: list[float] | np.ndarray,
             axis: str) -> tuple[float, float]:
    """Linear fit position -> data value from tick labels -> (slope, intercept)."""
    positions, values = np.asarray(label_positions, dtype=float), np.asarray(label_values, dtype=float)
    slope, intercept = np.polyfit(positions, values, 1)
    max_residual = np.max(np.abs(slope * positions + intercept - values)) if len(positions) > 2 else 0.0
    logger.info(f"{axis}-axis: {len(positions)} labels, max residual {max_residual:.3g}")
    return slope, intercept


def find_figure_image(page: pymupdf.Page, caption_rect: pymupdf.Rect) -> tuple[int, pymupdf.Rect]:
    """Embedded image directly above the caption (overlapping its columns) -> (xref, image rect)."""
    best_gap, best_xref, best_rect = None, None, None
    for image_info in page.get_images(full=True):
        xref = image_info[0]
        for image_rect in page.get_image_rects(xref):
            horizontal_overlap = min(image_rect.x1, caption_rect.x1) - max(image_rect.x0, caption_rect.x0)
            gap = caption_rect.y0 - image_rect.y1
            if horizontal_overlap <= 0 or gap < -2 or gap > MAX_GAP:
                continue
            if best_gap is None or gap < best_gap:
                best_gap, best_xref, best_rect = gap, xref, image_rect
    if best_xref is None or best_rect is None:
        raise ExtractionError("No embedded image found directly above the caption.")
    return best_xref, best_rect


def load_image_pixels(document: pymupdf.Document, xref: int) -> np.ndarray:
    """RGB pixels of an embedded image, shape (height, width, 3)."""
    pixmap = pymupdf.Pixmap(document, xref)
    if pixmap.colorspace is None or pixmap.colorspace.n != 3 or pixmap.alpha:
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)
    pixels = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, pixmap.n)
    return pixels[:, :, :3].copy()


def get_ocr_engine():
    """The OCR engine, created on first use."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            raise ExtractionError("OCR engine missing. Install it with: pip install rapidocr-onnxruntime")
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def read_text(pixels: np.ndarray) -> list[tuple[str, float, float, float, float]]:
    """OCR the image -> list of (text, x0, y0, x1, y1) in image pixels."""
    height, width = pixels.shape[:2]
    enlarged = np.array(Image.fromarray(pixels).resize((width * OCR_SCALE, height * OCR_SCALE), Image.Resampling.LANCZOS))
    result, _ = get_ocr_engine()(enlarged)
    text_boxes = []
    for corners, text, _ in result or []:
        corners = np.array(corners, dtype=float) / OCR_SCALE
        text_boxes.append((text.strip(), corners[:, 0].min(), corners[:, 1].min(),
                           corners[:, 0].max(), corners[:, 1].max()))
    return text_boxes


def longest_run(mask: np.ndarray) -> tuple[int, int]:
    """(start, end) indices of the longest run of True values in a 1D mask."""
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    changes = np.diff(padded)
    starts, ends = np.where(changes == 1)[0], np.where(changes == -1)[0] - 1
    if len(starts) == 0:
        raise ExtractionError("No axes frame found in the image.")
    longest = np.argmax(ends - starts)
    return int(starts[longest]), int(ends[longest])


def find_image_frame(pixels: np.ndarray) -> tuple[int, int, int, int]:
    """Axes frame from the long black lines -> (x_left, x_right, y_top, y_bottom)."""
    height, width = pixels.shape[:2]
    dark = pixels.max(axis=2) < DARK_THRESHOLD
    row_counts, column_counts = dark.sum(axis=1), dark.sum(axis=0)
    y_bottom = height // 2 + int(np.argmax(row_counts[height // 2:]))
    x_left = int(np.argmax(column_counts[:width // 2]))
    _, x_right = longest_run(dark[y_bottom])
    y_top, _ = longest_run(dark[:, x_left])
    logger.info(f"Plot frame (px): x {x_left}..{x_right}, y {y_top}..{y_bottom}")
    return x_left, x_right, y_top, y_bottom


def dark_runs(mask: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """(start, end) of runs of True in a 1D mask; runs closer than max_gap are merged."""
    indices = np.where(mask)[0]
    if len(indices) == 0:
        return []
    runs = [[indices[0], indices[0]]]
    for index in indices[1:]:
        if index - runs[-1][1] <= max_gap:
            runs[-1][1] = index
        else:
            runs.append([index, index])
    return [(int(start), int(end)) for start, end in runs]


def read_labels_by_projection(pixels: np.ndarray, frame: tuple[int, int, int, int], axis: str) -> tuple[list[float], list[float]]:
    """Fallback when text detection misses the (often single-digit) tick labels:
    locate each label glyph group next to the axis by projecting dark pixels,
    then recognise only that small crop."""
    x_left, x_right, y_top, y_bottom = frame
    ink = pixels.min(axis=2) < LABEL_INK_THRESHOLD
    if axis == "x":
        # Below the axis, the first rows with ink are the axis and its tick marks, the next rows are the labels.
        row_runs = dark_runs(ink[y_bottom:, x_left:x_right + 1].any(axis=1), max_gap=1)
        if len(row_runs) < 2:
            return [], []
        band = (slice(y_bottom + row_runs[1][0] - 3, y_bottom + row_runs[1][1] + 4), slice(x_left - 20, x_right + 21))
        runs = dark_runs(ink[band].any(axis=0), max_gap=8)
        offset = x_left - 20
    else:
        band = (slice(max(y_top - 12, 0), y_bottom + 13), slice(max(x_left - LABEL_GAP - LABEL_BAND, 0), x_left - LABEL_GAP))
        runs = dark_runs(ink[band].any(axis=1), max_gap=3)
        offset = max(y_top - 12, 0)

    crops, centers = [], []
    for start, end in runs:
        if end - start < 4:
            continue  # speck, not a glyph group
        if axis == "x":
            crop = pixels[band[0], offset + start - 3:offset + end + 4]
        else:
            crop = pixels[offset + start - 3:offset + end + 4, band[1]]
        enlarged = np.array(Image.fromarray(crop).resize(
            (crop.shape[1] * TICK_LABEL_SCALE, crop.shape[0] * TICK_LABEL_SCALE), Image.Resampling.LANCZOS))
        crops.append(np.pad(enlarged, ((24, 24), (24, 24), (0, 0)), constant_values=255))
        centers.append(offset + (start + end) / 2)
    if not crops:
        return [], []

    # The recogniser is called directly: the OCR wrapper returns nothing for lone digits
    # (it needs the text detector, which does not fire on them) and drops low-confidence results.
    recognised, _ = get_ocr_engine().text_recognizer(crops)
    positions, values = [], []
    for center, (text, _) in zip(centers, recognised):
        text = normalize_minus(unicodedata.normalize("NFKC", text).strip())
        if NUMBER_PATTERN.match(text):
            positions.append(center); values.append(float(text))
    return positions, values


def calibrate_axis(text_boxes: list, frame: tuple[int, int, int, int], axis: str,
                   pixels: np.ndarray) -> tuple[float, float]:
    """Fit pixel position -> data value from numeric tick labels -> (slope, intercept)."""
    x_left, x_right, y_top, y_bottom = frame
    label_positions, label_values = [], []
    for text, x0, y0, x1, y1 in text_boxes:
        text = normalize_minus(text)
        if not NUMBER_PATTERN.match(text):
            continue
        center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
        if axis == "x" and y_bottom < center_y <= y_bottom + 40 and x_left - 15 <= center_x <= x_right + 15:
            label_positions.append(center_x); label_values.append(float(text))
        if axis == "y" and x_left - 60 <= center_x < x_left and y_top - 10 <= center_y <= y_bottom + 10:
            label_positions.append(center_y); label_values.append(float(text))
    if len(label_positions) < 2:
        label_positions, label_values = read_labels_by_projection(pixels, frame, axis)
        logger.info(f"{axis}-axis: text detection found <2 labels, recognised {len(label_positions)} by projection")
    if len(label_positions) < 2:
        raise ExtractionError(f"Found <2 numeric tick labels for the {axis} axis (OCR read: "
                              f"{[box[0] for box in text_boxes]}).")
    return fit_axis(label_positions, label_values, axis)


def curve_ink_mask(pixels: np.ndarray, frame: tuple[int, int, int, int], text_boxes: list) -> np.ndarray:
    """Boolean mask over the whole image: True for pixels that belong to a curve."""
    x_left, x_right, y_top, y_bottom = frame
    distance_from_white = np.linalg.norm(255.0 - pixels.astype(float), axis=2)
    mask = distance_from_white > FOREGROUND_DISTANCE
    # Keep only the inside of the frame.
    inside = np.zeros_like(mask)
    inside[y_top + FRAME_MARGIN:y_bottom - FRAME_MARGIN, x_left + FRAME_MARGIN:x_right - FRAME_MARGIN] = True
    mask &= inside
    # Black tick marks stick into the plot from the left and bottom frame. A tick is a short stub that touches the frame
    # over at most TICK_WIDTH px, a black curve along the frame touches it over a longer stretch. So only the black
    # pixels of the stubs are removed, and a black curve close to the frame is kept.
    is_black = pixels.max(axis=2) < DARK_THRESHOLD
    # The frame lines are a few px thick: the first row above the bottom line and the first column right of the left line.
    frame_top, frame_right = y_bottom, x_left
    while is_black[frame_top - 1, x_left:x_right].mean() > 0.9:
        frame_top -= 1
    while is_black[y_top:y_bottom, frame_right + 1].mean() > 0.9:
        frame_right += 1
    tick_end_row, tick_end_column = y_bottom - TICK_MARGIN - FRAME_MARGIN, x_left + TICK_MARGIN + FRAME_MARGIN
    for start, end in dark_runs(is_black[frame_top - 1, frame_right + 1:x_right], max_gap=1):
        if end - start < TICK_WIDTH:
            columns = slice(frame_right + start, frame_right + end + 3)
            mask[tick_end_row:frame_top, columns] &= ~is_black[tick_end_row:frame_top, columns]
    for start, end in dark_runs(is_black[y_top:frame_top, frame_right + 1], max_gap=1):
        if end - start < TICK_WIDTH:
            rows = slice(y_top + start - 1, y_top + end + 2)
            mask[rows, frame_right + 1:tick_end_column] &= ~is_black[rows, frame_right + 1:tick_end_column]
    # Text inside the plot (curve labels).
    for _, x0, y0, x1, y1 in text_boxes:
        mask[max(int(y0) - 2, 0):int(y1) + 3, max(int(x0) - 2, 0):int(x1) + 3] = False
    return mask


def nearest_color(colors: np.ndarray, palette: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index of the closest palette colour for each colour -> (indices, RGB distances)."""
    distances = np.linalg.norm(colors[:, None, :].astype(float) - palette[None, :, :], axis=2)
    indices = np.argmin(distances, axis=1)
    return indices, distances[np.arange(len(colors)), indices]


def track_curve(columns: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Longest consistent path through the pixels of one colour -> (column, row) array.

    Per pixel column the pixels form vertical runs: the curve itself, plus stray pixels of
    other curves with a similar colour. The path picks at most one run per column and may
    skip columns where the curve is hidden behind others, paying for vertical gaps between runs and
    skipped columns (dynamic programming over the runs). Hidden stretches stay empty."""
    order = np.lexsort((rows, columns))
    sorted_rows, sorted_columns = rows[order], columns[order]
    run_starts = np.concatenate(([0], np.where((np.diff(sorted_columns) != 0) | (np.diff(sorted_rows) > 2))[0] + 1))
    run_sizes = np.diff(np.concatenate((run_starts, [len(sorted_rows)])))
    run_columns = sorted_columns[run_starts]
    run_rows = np.add.reduceat(sorted_rows.astype(float), run_starts) / run_sizes

    score, previous_run = np.ones(len(run_starts)), np.full(len(run_starts), -1)
    for run in range(len(run_starts)):
        first = np.searchsorted(run_columns, run_columns[run] - MAX_TRACK_GAP)
        last = np.searchsorted(run_columns, run_columns[run])  # runs in earlier columns only
        if first == last:
            continue
        column_steps = run_columns[run] - run_columns[first:last]
        # The vertical gap between the runs, 0 if they touch. A steep line has tall runs that touch from column to column,
        # so it costs nothing, though its centre moves by several px per column.
        gaps = np.maximum(0, np.abs(run_rows[run] - run_rows[first:last]) - (run_sizes[run] + run_sizes[first:last]) / 2)
        reachable = gaps <= MAX_STEP + GAP_SLOPE * (column_steps - 1)
        candidate_scores = np.where(reachable, score[first:last] - JUMP_COST * gaps - GAP_COST * (column_steps - 1), -np.inf)
        best = int(np.argmax(candidate_scores))
        if candidate_scores[best] > 0:
            score[run] += candidate_scores[best]
            previous_run[run] = first + best

    path = [int(np.argmax(score))]
    while previous_run[path[-1]] >= 0:
        path.append(int(previous_run[path[-1]]))
    path = path[::-1]
    return np.column_stack([run_columns[path], run_rows[path]])


def trace_curves(pixels: np.ndarray, mask: np.ndarray, curve_colors: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Trace one curve for every curve colour. Return the curves as (column, row) arrays and their colours.

    A pixel belongs to the closest curve colour, if it is close enough to it. Pixels where curves overlap
    are ignored. If a curve is hidden behind another curve, it has a gap there."""
    rows, columns = np.where(mask)
    assignment, distances = nearest_color(pixels[rows, columns], curve_colors)
    curves, colors = [], []
    for color_index, color in enumerate(curve_colors):
        in_color = (assignment == color_index) & (distances < COLOR_TOLERANCE)
        if len(np.unique(columns[in_color])) < MIN_CURVE_COLUMNS:
            logger.warning(f"colour {rgb_to_hex(color)} covers <{MIN_CURVE_COLUMNS} pixel columns, skipped.")
            continue
        curves.append(track_curve(columns[in_color], rows[in_color]))
        colors.append(color)
    return curves, colors


def trace_through_ink(ink: np.ndarray, start: tuple[float, float], end: tuple[float, float]) -> np.ndarray | None:
    """The smoothest path through the ink from start to end, both (column, row) -> (column, row) array of the columns in
    between, or None if the ink does not connect them.

    The path takes one ink pixel per column. Between two neighbouring columns it may only move within ink, so it cannot
    cross the white space between two curves. Among these paths it takes the one with the smallest sum of squared
    vertical steps, which is a straight line where the ink allows it (dynamic programming over the rows). Columns
    without ink, such as the frame margin, are skipped and impose no constraint."""
    start_column, start_row = int(round(start[0])), start[1]
    end_column, end_row = int(round(end[0])), end[1]
    columns = [column for column in range(start_column + 1, end_column) if ink[:, column].any()]
    # Cost of the best path to every ink row of the current column, and the row it came from in the previous column.
    previous_column, previous_rows = start_column, np.array([start_row])
    costs = np.zeros(1)
    came_from: list[np.ndarray] = []
    for column in columns + [end_column]:
        rows = np.where(ink[:, column])[0] if column != end_column else np.array([end_row])
        steps = rows[None, :] - previous_rows[:, None]
        step_costs = steps ** 2 / (column - previous_column)
        if column - previous_column == 1:
            # The step must stay within one run of ink of the two columns together. The run of a row is labelled by the
            # number of non-ink rows above it.
            joint_ink = ink[:, previous_column] | ink[:, column]
            run_labels = np.cumsum(~joint_ink)
            same_run = (run_labels[np.round(previous_rows).astype(int)][:, None]
                        == run_labels[np.round(rows).astype(int)][None, :])
            step_costs = np.where(same_run, step_costs, np.inf)
        total_costs = costs[:, None] + step_costs
        best = np.argmin(total_costs, axis=0)
        costs = total_costs[best, np.arange(len(rows))]
        came_from.append(best)
        previous_column, previous_rows = column, rows
        if not np.isfinite(costs).any():
            return None
    # Follow the best path back from the end.
    path_rows, index = [], 0
    all_rows = [np.where(ink[:, column])[0] for column in columns]
    for step in range(len(columns) - 1, -1, -1):
        index = came_from[step + 1][index]
        path_rows.append(all_rows[step][index])
    return np.column_stack([columns, path_rows[::-1]]).astype(float)


def fill_hidden_stretches(curve: np.ndarray, ink: np.ndarray, origin: tuple[float, float]) -> np.ndarray:
    """Fill the stretches where a curve is hidden behind other curves -> (column, row) array from the origin on.

    A hidden curve lies under the ink that covers it, so it is followed through the ink of any colour
    (trace_through_ink). A stretch is filled only between two known points, so the path cannot drift off to another
    curve: between two visible pieces of the curve, and before its first visible point from the origin, where every
    temperature rise starts. A stretch that the ink does not connect stays empty."""
    points = np.vstack([origin, curve])
    pieces = [points[:1]]
    for start, end in zip(points[:-1], points[1:]):
        if end[0] - start[0] > 1:
            filled = trace_through_ink(ink, start, end)
            if filled is not None:
                pieces.append(filled)
        pieces.append(end[None, :])
    return np.vstack(pieces)


def extract_jia2023(document: pymupdf.Document, page: pymupdf.Page, caption_rect: pymupdf.Rect,
                    curve_names: dict[str, str]) -> ExtractedFigure:
    """Digitize Fig. 14 or 15 of Jia2023: the temperature rise in °C over the cycles. The figure is an image. The curves are
    found by their colours, curve_names maps the colour of every curve to its name."""
    xref, _ = find_figure_image(page, caption_rect)
    pixels = load_image_pixels(document, xref)
    logger.info(f"Figure image: xref {xref}, {pixels.shape[1]}x{pixels.shape[0]} px")

    # The axes are calibrated with the tick labels, which are read by OCR.
    text_boxes = read_text(pixels)
    frame = find_image_frame(pixels)
    x_slope, x_intercept = calibrate_axis(text_boxes, frame, "x", pixels)
    y_slope, y_intercept = calibrate_axis(text_boxes, frame, "y", pixels)

    # Text inside the plot, for example the label of a curve, is not part of a curve.
    mask = curve_ink_mask(pixels, frame, [box for box in text_boxes if not NUMBER_PATTERN.match(box[0])])
    curves, colors = trace_curves(pixels, mask, np.array([hex_to_rgb(color) for color in curve_names]))
    logger.info(f"Found {len(curves)} of {len(curve_names)} curves")
    names = [curve_names[rgb_to_hex(color)] for color in colors]
    # Every curve starts at 0 cycles and 0 °C. The pixel of the origin follows from the calibration.
    origin = (-x_intercept / x_slope, -y_intercept / y_slope)
    curves = [fill_hidden_stretches(curve, mask, origin) for curve in curves]

    lines: dict[str, np.ndarray] = {
        parse_stress_level(curve_name): np.column_stack([x_slope * curve[:, 0] + x_intercept, y_slope * curve[:, 1] + y_intercept])
        for curve_name, curve in zip(names, curves)}
    if not lines:
        raise ExtractionError("Nothing extracted.")

    line_colors = {parse_stress_level(curve_name): color / 255.0 for curve_name, color in zip(names, colors)}
    # The accuracy of the visible points is 2.2 px: the calibration is good to 1 px, and the centre of a line that is
    # about 4 px thick is good to 2 px. Its size in the data follows from the calibration (80 px per °C, 8 cycles per px).
    # The plateaus of Fig. 14 differ from the stabilised temperatures in Fig. 16 of the paper by 0.11 °C (RMS), which
    # also includes how the paper defines them.
    # In Fig. 14, about 17 % of the points are filled where the curve is hidden (fill_hidden_stretches), mostly in the rise
    # of the bundles at 5 °C and 3.7 °C. A filled point is only known to lie within the ink that covers it. After the first
    # 150 cycles, half the height of that ink is below 0.12 °C for 75 % of the filled points and below 0.27 °C for 90 %.
    # In the first 150 cycles all curves start in one band of ink up to 2 °C high, so the ink bounds a filled point only
    # to ±1 °C there. The path is fixed at the origin and at the first visible point, at most 150 cycles later, and runs
    # straight through the band. For an exponential rise (plateau 5 °C, time constant 250 cycles) that straight line is
    # at most 0.17 °C off the curve, so these points are good to about 0.2 °C. The single accuracy below is that of the
    # visible points.
    pixel_accuracy = 2.2
    return ExtractedFigure(lines, pixels, PixelCalibration(x_slope, x_intercept, y_slope, y_intercept), line_colors,
                            x_accuracy=pixel_accuracy * abs(x_slope), y_accuracy=pixel_accuracy * abs(y_slope))


def extract_jia2023_fig14(document: pymupdf.Document, page: pymupdf.Page, caption_rect: pymupdf.Rect) -> ExtractedFigure:
    """Digitize Fig. 14 of Jia2023, the quasi-isotropic laminate: 20 stress levels."""
    curve_names = {
        "#8c6365": "87.5% UTS", "#7b7b7c": "85% UTS", "#8fa73e": "82.5% UTS", "#394084": "77.5% UTS",
        "#47babc": "80% UTS", "#a12a6e": "75% UTS", "#25b546": "72.5% UTS", "#8a6227": "70% UTS",
        "#2b8b8a": "67.5% UTS", "#6c066b": "57.5% UTS", "#355c8b": "65% UTS", "#7c7a16": "62.5% UTS",
        "#6c0304": "60% UTS", "#6f08db": "55% UTS", "#010165": "52.5% UTS", "#097109": "50% UTS",
        "#dd13dc": "45% UTS", "#0302c9": "40% UTS", "#d40a0a": "35% UTS", "#000000": "30% UTS",
    }
    return extract_jia2023(document, page, caption_rect, curve_names)


def extract_jia2023_fig15(document: pymupdf.Document, page: pymupdf.Page, caption_rect: pymupdf.Rect) -> ExtractedFigure:
    """Digitize Fig. 15 of Jia2023, the cross-ply laminate: 13 stress levels."""
    # The stress level have the same colour as in Fig. 14.
    curve_names = {
        "#8a6227": "70% UTS", "#2b8b8a": "67.5% UTS", "#355c8b": "65% UTS", "#7c7a16": "62.5% UTS",
        "#6c0304": "60% UTS", "#6c066b": "57.5% UTS", "#010165": "52.5% UTS", "#6f08db": "55% UTS",
        "#097109": "50% UTS", "#dd13dc": "45% UTS", "#0302c9": "40% UTS", "#d40a0a": "35% UTS",
        "#000000": "30% UTS",
    }
    return extract_jia2023(document, page, caption_rect, curve_names)


def panel_pixels(image: np.ndarray, panel: int) -> np.ndarray:
    """The pixels of one of the two panels side by side in an image: 0 is the left one, 1 the right one. The panels are
    separated by the widest run of empty columns in the middle third of the image."""
    width = image.shape[1]
    empty = ~(image[:, width // 3:2 * width // 3].min(axis=2) < LIGHT_THRESHOLD).any(axis=0)
    gap_start, gap_end = longest_run(empty)
    split_column = width // 3 + (gap_start + gap_end) // 2
    return image[:, :split_column].copy() if panel == 0 else image[:, split_column:].copy()


def trace_curves_of_color(columns: np.ndarray, rows: np.ndarray, count: int) -> list[np.ndarray]:
    """Trace count curves that have the same colour, from the pixels of that colour -> list of (column, row) arrays.

    The longest path through the pixels is a curve (track_curve). Its pixels are removed and the next path is traced,
    until no pixels are left. Where two curves of the colour touch, removing the first one cuts the second one into
    pieces. So the count longest paths are the curves, and every further piece of at least MIN_PIECE_COLUMNS columns
    belongs to the curve that has no points in the columns of the piece and is closest to its ends. Shorter pieces are
    the ends of steep rises, which fill_hidden_stretches restores."""
    paths: list[np.ndarray] = []
    while len(columns) > 0:
        path = track_curve(columns, rows)
        if len(path) < MIN_PATH_COLUMNS:
            break
        paths.append(path)
        path_rows = dict(zip(path[:, 0].astype(int), path[:, 1]))
        on_path = np.array([column in path_rows and abs(row - path_rows[column]) <= REMOVE_BAND
                            for row, column in zip(rows, columns)])
        columns, rows = columns[~on_path], rows[~on_path]
    curves = paths[:count]
    for piece in paths[count:]:
        if len(piece) < MIN_PIECE_COLUMNS:
            continue
        free = [index for index, curve in enumerate(curves)
                if not ((curve[:, 0] >= piece[0, 0]) & (curve[:, 0] <= piece[-1, 0])).any()]
        if not free:
            continue

        def distance_to_piece(curve: np.ndarray) -> float:
            """The vertical distance between the ends of the piece and the curve next to them."""
            before, after = curve[curve[:, 0] < piece[0, 0]], curve[curve[:, 0] > piece[-1, 0]]
            distances = [abs(before[-1, 1] - piece[0, 1])] if len(before) else []
            distances += [abs(after[0, 1] - piece[-1, 1])] if len(after) else []
            return min(distances, default=np.inf)

        closest = min(free, key=lambda index: distance_to_piece(curves[index]))
        joined = np.vstack([curves[closest], piece])
        curves[closest] = joined[np.argsort(joined[:, 0])]
    if len(curves) < count:
        raise ExtractionError(f"Found {len(curves)} curves of one colour, expected {count}.")
    return curves


def find_inset_box(pixels: np.ndarray) -> tuple[int, int, int, int]:
    """The orange dashed box around the zoomed inset of a plot -> (x_left, x_right, y_top, y_bottom). The plot has other
    orange marks, a smaller dashed box around the zoomed region and an arrow, so the inset box is the widest group of
    columns with orange. Its top and bottom are the rows that are orange over a large part of that width."""
    channels = pixels.astype(int)
    orange = ((channels[:, :, 0] > 200) & (channels[:, :, 1] > 100) & (channels[:, :, 1] < 170)
              & (channels[:, :, 2] < 90))
    x_left, x_right = max(dark_runs(orange.any(axis=0), max_gap=5), key=lambda run: run[1] - run[0])
    box_rows = np.where(orange[:, x_left:x_right + 1].sum(axis=1) > 0.3 * (x_right - x_left))[0]
    if len(box_rows) == 0:
        raise ExtractionError("No orange inset box found.")
    logger.info(f"Inset box (px): x {x_left}..{x_right}, y {box_rows[0]}..{box_rows[-1]}")
    return x_left, x_right, int(box_rows[0]), int(box_rows[-1])


def extract_zhang2026_fig_a2(document: pymupdf.Document, page: pymupdf.Page, caption_rect: pymupdf.Rect,
                             panel: int) -> ExtractedFigure:
    """Digitize one panel of Fig. A.2 of Zhang2026: the temperature rise in °C over the cycles at 20, 30, 45 and 50 % UTS.
    Panel 0 is (a), the [±45]6s laminate, panel 1 is (b), the [-30/60]6s laminate. Both panels are in one image.

    Every panel has an inset that zooms into the first 2000 (a) or 3500 (b) cycles. The 45 and 50 % curves fail within
    them, so they are taken from the inset, which resolves the cycles 6 (a) or 3.4 (b) times finer than the main plot. The
    20 and 30 % curves are taken from the main plot, which shows them up to 20000 cycles."""
    # The colours of the curves, rounded from the figure, and their names.
    main_curves = {"#0a0a0a": "20% UTS", "#f03232": "30% UTS"}
    inset_curves = {"#1464d7": "45% UTS", "#28a564": "50% UTS"}
    xref, _ = find_figure_image(page, caption_rect)
    image = load_image_pixels(document, xref)
    logger.info(f"Figure image: xref {xref}, {image.shape[1]}x{image.shape[0]} px")
    pixels = panel_pixels(image, panel)

    # The main plot. Its axes are calibrated with the tick labels, which are read by OCR.
    text_boxes = read_text(pixels)
    frame = find_image_frame(pixels)
    x_slope, x_intercept = calibrate_axis(text_boxes, frame, "x", pixels)
    y_slope, y_intercept = calibrate_axis(text_boxes, frame, "y", pixels)
    mask = curve_ink_mask(pixels, frame, [box for box in text_boxes if not NUMBER_PATTERN.match(box[0])])
    # The inset is not part of the main plot.
    inset_left, inset_right, inset_top, inset_bottom = find_inset_box(pixels)
    mask[inset_top - FRAME_MARGIN:inset_bottom + FRAME_MARGIN + 1, inset_left - FRAME_MARGIN:inset_right + FRAME_MARGIN + 1] = False
    curves, colors = trace_curves(pixels, mask, np.array([hex_to_rgb(color) for color in main_curves]))
    # Every curve starts at 0 cycles and 0 °C. The pixel of the origin follows from the calibration.
    origin = (-x_intercept / x_slope, -y_intercept / y_slope)
    lines: dict[str, np.ndarray] = {}
    line_colors: dict[str, np.ndarray] = {}
    for curve, color in zip(curves, colors):
        curve = fill_hidden_stretches(curve, mask, origin)
        stress_level = parse_stress_level(main_curves[rgb_to_hex(color)])
        lines[stress_level] = np.column_stack([x_slope * curve[:, 0] + x_intercept, y_slope * curve[:, 1] + y_intercept])
        line_colors[stress_level] = color / 255.0

    # The inset, inside its orange box. It has its own frame and tick labels.
    inset = pixels[inset_top + FRAME_MARGIN + 1:inset_bottom - FRAME_MARGIN, inset_left + FRAME_MARGIN + 1:inset_right - FRAME_MARGIN]
    inset_text_boxes = read_text(inset)
    inset_frame = find_image_frame(inset)
    inset_x_slope, inset_x_intercept = calibrate_axis(inset_text_boxes, inset_frame, "x", inset)
    inset_y_slope, inset_y_intercept = calibrate_axis(inset_text_boxes, inset_frame, "y", inset)
    inset_mask = curve_ink_mask(inset, inset_frame, [box for box in inset_text_boxes if not NUMBER_PATTERN.match(box[0])])
    curves, colors = trace_curves(inset, inset_mask, np.array([hex_to_rgb(color) for color in inset_curves]))
    inset_origin = (-inset_x_intercept / inset_x_slope, -inset_y_intercept / inset_y_slope)
    for curve, color in zip(curves, colors):
        curve = fill_hidden_stretches(curve, inset_mask, inset_origin)
        stress_level = parse_stress_level(inset_curves[rgb_to_hex(color)])
        lines[stress_level] = np.column_stack([inset_x_slope * curve[:, 0] + inset_x_intercept,
                                      inset_y_slope * curve[:, 1] + inset_y_intercept])
        line_colors[stress_level] = color / 255.0
    logger.info(f"Found {len(lines)} of {len(main_curves) + len(inset_curves)} curves")
    if len(lines) != len(main_curves) + len(inset_curves):
        raise ExtractionError(f"Found the curves {sorted(lines)}, expected 20, 30, 45 and 50 % UTS.")

    # The accuracy is 2 px, as for Jia2023: the calibration is good to 1 px (the largest residual of a tick label is 1.1 px)
    # and the centre of a line that is 3 to 4 px thick to 2 px. A pixel of the main plot is 30 cycles and 0.18 °C, one of
    # the inset 4.9 (a) or 8.7 (b) cycles and 0.43 °C, so the coarser of the two is given for every curve. Where the inset
    # and the main plot both show the 20 and 30 % curves, from 200 cycles to the end of the inset, they agree to 0.11 to
    # 0.14 °C (RMS) with no offset, which checks the two calibrations against each other.
    # The overlay draws all curves with the calibration of the main plot, so the curves of the inset lie on their copies
    # in the main plot.
    pixel_accuracy = 2.0
    return ExtractedFigure(lines, pixels, PixelCalibration(x_slope, x_intercept, y_slope, y_intercept), line_colors,
                           x_accuracy=pixel_accuracy * max(abs(x_slope), abs(inset_x_slope)),
                           y_accuracy=pixel_accuracy * max(abs(y_slope), abs(inset_y_slope)))


def extract_zhang2026_fig_a2_a(document: pymupdf.Document, page: pymupdf.Page, caption_rect: pymupdf.Rect) -> ExtractedFigure:
    """Digitize panel (a) of Fig. A.2 of Zhang2026, the [±45]6s laminate."""
    return extract_zhang2026_fig_a2(document, page, caption_rect, panel=0)


def extract_zhang2026_fig_a2_b(document: pymupdf.Document, page: pymupdf.Page, caption_rect: pymupdf.Rect) -> ExtractedFigure:
    """Digitize panel (b) of Fig. A.2 of Zhang2026, the [-30/60]6s laminate."""
    return extract_zhang2026_fig_a2(document, page, caption_rect, panel=1)


def extract_han2025_fig6a(document: pymupdf.Document, page: pymupdf.Page, caption_rect: pymupdf.Rect) -> ExtractedFigure:
    """Digitize the 10 curves of Fig. 6(a) of Han2025: the absolute temperature in °C over the normalized cycles n/N of
    uninterrupted tests. Panel (b), the interrupted tests, is on the right of the same image.

    At 5 Hz (solid) there are two specimens at 404, 343 and 292 MPa and one at 242 MPa, at a constant loading rate
    (dashed) one specimen at 343, 292 and 242 MPa. A dashed curve is the last specimen of its stress level, "343#3",
    "292#3" and "242#2"; paper_setups.py gives its frequency. The colour gives the stress level; the curves of one colour
    are told apart by their mean temperature.

    The x axis is n/N, the cycles to failure N of every curve come from the S-N data of the paper (Fig. 5, and Fig. 16,
    where the markers overlap less). Fig. 5 and 6 together hold every specimen once: each specimen of 6(a) is one of the
    specimens of its stress level and frequency that is not in 6(b). Where that leaves several, the rise of the curve
    decides: with the cooling law of the paper, dT/dt = -3.63e-4 K/s (T - T0)² (Eq. 26), a constant heat input rises as
    T0 + ΔT tanh(t / τ) with τ = 1 / (3.63e-4 ΔT), so the width s of the rise in n/N gives N = τ f / s. On the two curves
    with a known N (7072 from the inset, and the 343 MPa curve of 6(b), 35.6k) it is good to ±20 %. It decides between
    candidates far apart; where the rise is only a few pixels wide, or the candidates are close, the geometric mean of
    the candidates is used, and its factor to them is the uncertainty of the time axis of that curve."""
    # The curves of every colour in the order of their mean temperature, from the highest: their stress level and their
    # cycles to failure.
    curves_by_color = {
        # 343 MPa at 5 Hz: the curve with the markers is N = 7072 (inset). The faster rising one fits N = 11.2k, the
        # candidates are 11.6k and 35.6k; 35.6k is the interrupted curve of 6(b), which fits 30.0k.
        # 343 MPa dashed (2.43 Hz): fits 20.3k, the candidates are 6.2k and 21.5k. Its twin in 6(b) rises 1.8 times slower,
        # so it has the shorter life.
        "#f81010": [("343#2", 11600.0), ("343", 7072.0), ("343#3", 21500.0)],
        # 292 MPa at 5 Hz: the candidates are 92k, 101k and 183 to 186k. The lower curve fits 204k, so it is 185k. The
        # upper one fits 101k, between 92k and 101k the rise of 6 px cannot decide: their geometric mean, ±5 %.
        # 292 MPa dashed (2.85 Hz): the rise is 3 px wide; the geometric mean of 42k and 98k, ±1.5 times.
        "#5a14f5": [("292", 96400.0), ("292#2", 185000.0), ("292#3", 64500.0)],
        # 242 MPa: the rises are 3 to 4 px wide. At 5 Hz the geometric mean of 0.61M and 1.01M, ±1.3 times; dashed
        # (3.44 Hz) of 0.50M and 1.33M, ±1.6 times.
        "#0c78f8": [("242", 784000.0), ("242#2", 818000.0)],
        # 404 MPa at 5 Hz: the third specimen, N = 1648, is the interrupted one of 6(b) (inset); these two are 919 and 1045,
        # their geometric mean, ±7 %. They fail without a plateau.
        "#289e33": [("404", 980.0), ("404#2", 980.0)],
    }
    # Regions of the plot without curves, in n/N and °C, read from the figure: the inset with the thermal images, the two
    # legends, and the three markers of the 7072 curve, whose red outline is not part of it.
    blanked_regions = [(0.03, 0.55, 63.5, 101.0), (0.60, 0.965, 73.5, 101.0), (0.68, 0.965, 20.0, 33.5),
                       (0.085, 0.115, 52.0, 56.0), (0.49, 0.515, 53.0, 57.0), (0.98, 1.01, 61.0, 65.5)]
    xref, _ = find_figure_image(page, caption_rect)
    image = load_image_pixels(document, xref)
    logger.info(f"Figure image: xref {xref}, {image.shape[1]}x{image.shape[0]} px")
    pixels = panel_pixels(image, 0)

    # The axes are calibrated with the tick labels, which are read by OCR.
    text_boxes = read_text(pixels)
    frame = find_image_frame(pixels)
    x_slope, x_intercept = calibrate_axis(text_boxes, frame, "x", pixels)
    y_slope, y_intercept = calibrate_axis(text_boxes, frame, "y", pixels)
    mask = curve_ink_mask(pixels, frame, [box for box in text_boxes if not NUMBER_PATTERN.match(box[0])])
    for x_start, x_end, y_start, y_end in blanked_regions:
        columns = slice(int((x_start - x_intercept) / x_slope), int((x_end - x_intercept) / x_slope) + 1)
        mask[int((y_end - y_intercept) / y_slope):int((y_start - y_intercept) / y_slope) + 1, columns] = False

    rows, columns = np.where(mask)
    palette = np.array([hex_to_rgb(color) for color in curves_by_color])
    assignment, distances = nearest_color(pixels[rows, columns], palette)
    traced: list[tuple[str, float, np.ndarray, np.ndarray]] = []
    for color_index, (color, names) in enumerate(curves_by_color.items()):
        in_color = (assignment == color_index) & (distances < COLOR_TOLERANCE)
        curves = trace_curves_of_color(columns[in_color], rows[in_color], len(names))
        # The highest mean temperature is the smallest mean row.
        curves.sort(key=lambda curve: curve[:, 1].mean())
        for (stress_level, cycles), curve in zip(names, curves):
            traced.append((stress_level, cycles, palette[color_index], curve))
    # Every test starts at the ambient temperature, which is the lowest first temperature of all curves (24.3 °C). Its
    # pixel at n/N = 0 is the origin of every curve.
    ambient_row = max(curve[0, 1] for *_, curve in traced)
    origin = (-x_intercept / x_slope, ambient_row)

    lines: dict[str, np.ndarray] = {}
    line_colors: dict[str, np.ndarray] = {}
    cycles_to_failure: dict[str, float] = {}
    for stress_level, cycles, color, curve in traced:
        curve = fill_hidden_stretches(curve, mask, origin)
        lines[stress_level] = np.column_stack([x_slope * curve[:, 0] + x_intercept, y_slope * curve[:, 1] + y_intercept])
        line_colors[stress_level] = color / 255.0
        cycles_to_failure[stress_level] = cycles
    expected = sum(len(names) for names in curves_by_color.values())
    if len(lines) != expected:
        raise ExtractionError(f"Found {len(lines)} of the {expected} curves of Fig. 6(a) of Han2025.")

    # The accuracy is 2 px, as for Jia2023: a pixel is 0.0013 n/N and 0.13 °C. In s it is given for the longest life of the
    # figure. The uncertainty of N is not in it: a wrong N stretches the time axis of its curve as a whole, by the factors
    # given above.
    pixel_accuracy = 2.0
    return ExtractedFigure(lines, pixels, PixelCalibration(x_slope, x_intercept, y_slope, y_intercept), line_colors,
                           x_accuracy=pixel_accuracy * abs(x_slope), y_accuracy=pixel_accuracy * abs(y_slope),
                           cycles_to_failure=cycles_to_failure)


def is_red(pixels: np.ndarray) -> np.ndarray:
    """Boolean mask over the image: True for red pixels."""
    channels = pixels.astype(int)
    return (channels[:, :, 0] > 200) & (channels[:, :, 1] < 100) & (channels[:, :, 2] < 100)


def find_step_test_frame(pixels: np.ndarray) -> tuple[int, int, int, int]:
    """Axes frame of a step test figure -> (x_left, x_right, y_top, y_bottom). The black time axis at the bottom gives
    the left and right end, the red temperature axis at its right end gives the top."""
    dark = pixels.max(axis=2) < DARK_THRESHOLD
    height = dark.shape[0]
    y_bottom = height // 2 + int(np.argmax(dark.sum(axis=1)[height // 2:]))
    x_left, x_right = longest_run(dark[y_bottom])
    y_top, _ = longest_run(is_red(pixels)[:, x_right])
    logger.info(f"Plot frame (px): x {x_left}..{x_right}, y {y_top}..{y_bottom}")
    return x_left, x_right, y_top, y_bottom


def calibrate_temperature_axis(red: np.ndarray, frame: tuple[int, int, int, int],
                               tick_values: list[float]) -> tuple[float, float]:
    """Fit pixel row -> temperature from the tick marks on the right of the red temperature axis -> (slope, intercept).
    The tick values, from bottom to top, are read from the figure. OCR misses most of the single digit labels."""
    _, x_right, y_top, y_bottom = frame
    is_tick = red[y_top - 2:y_bottom + 3, x_right + 2:x_right + 2 + TICK_LENGTH].sum(axis=1) >= TICK_LENGTH - 1
    tick_rows = [y_top - 2 + (start + end) / 2 for start, end in dark_runs(is_tick, max_gap=1)]
    if len(tick_rows) != len(tick_values):
        raise ExtractionError(f"Found {len(tick_rows)} tick marks on the temperature axis, expected {len(tick_values)}.")
    # The rows grow downwards, the values upwards.
    return fit_axis(tick_rows[::-1], tick_values, "temperature")


def trace_single_line(mask: np.ndarray) -> np.ndarray:
    """The only line of a colour, one point per pixel column -> (column, row) array.

    The point is the centre of the run of pixels in the column, so a steep part of the line gives the middle of its
    vertical run. The line continues with the run closest to the previous run. A run that is further away than
    LINE_JUMP px per column is not the line, for example the legend in a column where other lines hide the line. Columns
    without the line are skipped."""
    points: list[tuple[int, float]] = []
    previous_column, previous_start, previous_end = -1, 0, 0
    for column in np.where(mask.any(axis=0))[0]:
        runs = np.array(dark_runs(mask[:, column], max_gap=2))
        if points:
            # The vertical distance between the runs, 0 if they overlap.
            distances = np.maximum(0, np.maximum(runs[:, 0] - previous_end, previous_start - runs[:, 1]))
            closest = int(np.argmin(distances))
            if distances[closest] > LINE_JUMP * (column - previous_column):
                continue
        else:
            closest = 0
        previous_column, (previous_start, previous_end) = column, runs[closest]
        points.append((int(column), (previous_start + previous_end) / 2))
    return np.array(points)


def find_load_blocks(pixels: np.ndarray, frame: tuple[int, int, int, int], text_boxes: list,
                     line_gap: int) -> list[tuple[int, int]]:
    """First and last pixel column of every block, from the grey load bars -> list of (start, end), in time order.

    The columns with grey load lines that are at most line_gap columns apart form a block. The thin load ramps before
    and after a block are cut off: a column of the block holds at least half the grey of the fullest column."""
    x_left, x_right, y_top, y_bottom = frame
    channels = pixels.astype(int)
    grey = ((channels.max(axis=2) - channels.min(axis=2) < GREY_SATURATION) & (channels.max(axis=2) > DARK_THRESHOLD)
            & (channels.max(axis=2) < LIGHT_THRESHOLD))
    # The edges of text are grey, too.
    for _, x0, y0, x1, y1 in text_boxes:
        grey[max(int(y0) - 2, 0):int(y1) + 3, max(int(x0) - 2, 0):int(x1) + 3] = False
    first_column = x_left + FRAME_MARGIN
    counts = grey[y_top:y_bottom - FRAME_MARGIN, first_column:x_right - 2 * FRAME_MARGIN].sum(axis=0)
    blocks = []
    for start, end in dark_runs(counts >= MIN_LOAD_PIXELS, line_gap):
        full = np.where(counts[start:end + 1] >= counts[start:end + 1].max() / 2)[0]
        if full[-1] - full[0] >= MIN_BLOCK_COLUMNS:
            blocks.append((first_column + start + int(full[0]), first_column + start + int(full[-1])))
    return blocks


def extract_step_test(document: pymupdf.Document, page: pymupdf.Page, caption_rect: pymupdf.Rect,
                      tick_values: list[float], stresses: list[float], line_gap: int,
                      block_length: float, temperature_lead: float = 0.0) -> ExtractedFigure:
    """Digitize a figure that shows a whole step test: the temperature as one red line over the time, the load as grey
    bars, one per block. The figure is an image. The red line is cut into one curve per block, its x values stay the
    time of the figure, the start of every block is returned with it.

    tick_values: the values of the ticks on the temperature axis, from bottom to top.
    stresses: the σ_max of the blocks in time order, from the text of the paper.
    line_gap: the largest gap in pixel columns between the grey load lines of one block.
    block_length: the time of the cycles of one block in the unit of the time axis. The grey bars end a few pixels after
    the cycles, when the line already drops, so a block ends at the end of its bar or after block_length.
    temperature_lead: the time in the unit of the time axis by which the temperature line runs ahead of the load bars.
    Every block is moved back by it."""
    xref, _ = find_figure_image(page, caption_rect)
    pixels = load_image_pixels(document, xref)
    logger.info(f"Figure image: xref {xref}, {pixels.shape[1]}x{pixels.shape[0]} px")

    text_boxes = read_text(pixels)
    frame = find_step_test_frame(pixels)
    # Text detection misses most of the time labels, and two labels next to each other would give a poor fit. Every
    # label is recognised on its own instead.
    label_positions, label_values = read_labels_by_projection(pixels, frame, "x")
    if len(label_positions) < 2:
        raise ExtractionError(f"Recognised {len(label_positions)} time labels, at least 2 are needed.")
    x_slope, x_intercept = fit_axis(label_positions, label_values, "x")
    red = is_red(pixels)
    y_slope, y_intercept = calibrate_temperature_axis(red, frame, tick_values)

    blocks = find_load_blocks(pixels, frame, [box for box in text_boxes if not NUMBER_PATTERN.match(box[0])], line_gap)
    if len(blocks) != len(stresses):
        raise ExtractionError(f"Found {len(blocks)} load blocks, expected {len(stresses)}: {blocks}")

    # The red line inside the frame, without the red temperature axis on its right.
    x_left, x_right, y_top, y_bottom = frame
    inside = np.zeros_like(red)
    inside[y_top:y_bottom - FRAME_MARGIN, x_left + FRAME_MARGIN:x_right - 2 * FRAME_MARGIN] = True
    curve = trace_single_line(red & inside)

    lines: dict[str, np.ndarray] = {}
    block_starts: dict[str, float] = {}
    for stress, (start, end) in zip(stresses, blocks):
        start, end = start - temperature_lead / x_slope, end - temperature_lead / x_slope
        end = min(end, start + block_length / x_slope)
        in_block = (curve[:, 0] >= start) & (curve[:, 0] <= end)
        lines[f"{stress:g}"] = np.column_stack([x_slope * curve[in_block, 0] + x_intercept, y_slope * curve[in_block, 1] + y_intercept])
        block_starts[f"{stress:g}"] = x_slope * start + x_intercept
    # The accuracy is 2 px: the ticks give the calibration to 1 px, the centre of a line that is 2 to 4 px thick is good to
    # 1 to 2 px, and the start of a block is good to 1 px.
    pixel_accuracy = 2.0
    return ExtractedFigure(lines, pixels, PixelCalibration(x_slope, x_intercept, y_slope, y_intercept), None,
                           x_accuracy=pixel_accuracy * abs(x_slope), y_accuracy=pixel_accuracy * abs(y_slope),
                           block_starts=block_starts)


def extract_najd2022_fig13(document: pymupdf.Document, page: pymupdf.Page, caption_rect: pymupdf.Rect) -> ExtractedFigure:
    """Digitize Fig. 13 of Najd2022: the temperature rise in °C over the time in h of a whole step test on a pristine
    specimen. σ_max starts at 50 MPa and grows by 10 MPa per block. A block is 5000 cycles at 2 Hz. The specimen fails in
    the 13th block."""
    return extract_step_test(document, page, caption_rect, tick_values=list(range(11)),
                             stresses=[50.0 + 10.0 * block for block in range(13)], line_gap=10, block_length=2500.0 / 3600.0)


def extract_dolbachin2025_fig7(document: pymupdf.Document, page: pymupdf.Page, caption_rect: pymupdf.Rect) -> ExtractedFigure:
    """Digitize Fig. 7 of Dolbachin2025: the temperature rise in °C over the time in s of a whole step test in four-point
    bending. F_max starts at 187.5 N and grows by 187.5 N per block, the outer fibre stress σ = F L / (b h²) with
    L = 150 mm, b = 50 mm, h = 5 mm is 22.5 MPa per block. A block is 5000 cycles at 5 Hz. The figure shows the first 10
    blocks, the specimen fails in the 11th. The blue capacitance line is not extracted."""
    # The temperature line runs ahead of the load bars: in blocks 4 to 10 it starts rising 17 to 117 s before the bar
    # starts and drops 17 to 117 s before the bar ends, and from rise to drop it takes 984 to 1051 s, the 1000 s of a
    # block. The median of these 14 leads is 83 s (5 px). Blocks 1 to 3 rise too little to measure; the lead is constant
    # over blocks 4 to 10, so it is applied to them too. The lead was measured on the figure, the trace of the red line
    # against find_load_blocks.
    return extract_step_test(document, page, caption_rect, tick_values=list(range(6)),
                             stresses=[22.5 * block for block in range(1, 11)], line_gap=6, block_length=1000.0,
                             temperature_lead=83.0)
