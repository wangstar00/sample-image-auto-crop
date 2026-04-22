import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
LogCallback = Optional[Callable[[str], None]]


@dataclass
class Candidate:
    bbox: Tuple[int, int, int, int]
    contour_area: float
    rect_area: float
    fill_ratio: float
    aspect_ratio: float
    center_score: float
    area_score: float
    aspect_score: float
    fill_score: float
    penalty: float
    total_score: float
    source: str


@dataclass
class ForegroundMaskResult:
    mask: np.ndarray
    tight_box: Tuple[int, int, int, int]
    score: float
    source: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch auto-crop dark rectangular sample boards.")
    parser.add_argument("--config", default="config.json", help="Path to JSON config file.")
    parser.add_argument("--input", dest="input_dir", help="Override input directory.")
    parser.add_argument("--output", dest="output_dir", help="Override output directory.")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug previews and verbose per-image logs.",
    )
    parser.add_argument(
        "--margin",
        type=float,
        dest="margin_ratio",
        help="Override extra crop margin ratio, for example 0.03.",
    )
    parser.add_argument(
        "--output-mode",
        choices=["crop", "mask_white", "mask_transparent"],
        dest="output_mode",
        help="Override output mode: rectangular crop, white background cutout, or transparent PNG cutout.",
    )
    return parser.parse_args()


def load_config(config_path: Path) -> Dict:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_default_args() -> argparse.Namespace:
    return argparse.Namespace(
        config="config.json",
        input_dir=None,
        output_dir=None,
        debug=False,
        margin_ratio=None,
        output_mode=None,
    )


def merge_config(config: Dict, args: argparse.Namespace) -> Dict:
    merged = dict(config)
    if args.input_dir:
        merged["input_dir"] = args.input_dir
    if args.output_dir:
        merged["output_dir"] = args.output_dir
    if args.margin_ratio is not None:
        merged["margin_ratio"] = args.margin_ratio
    if args.output_mode:
        merged["output_mode"] = args.output_mode
    if args.debug:
        merged["debug"] = True

    score_weights = dict(merged.get("score_weights", {}))
    center_weight = merged.get("center_weight")
    if center_weight is not None:
        score_weights["center"] = float(center_weight)

    score_weights.setdefault("area", 0.35)
    score_weights.setdefault("center", 0.35)
    score_weights.setdefault("aspect", 0.2)
    score_weights.setdefault("fill", 0.1)
    merged["score_weights"] = score_weights
    merged["center_weight"] = score_weights["center"]

    output_naming = dict(merged.get("output_naming", {}))
    output_naming.setdefault("mode", "numbered")
    output_naming.setdefault("prefix", "crop_")
    output_naming.setdefault("start_index", 1)
    output_naming.setdefault("padding", 4)
    merged["output_naming"] = output_naming

    merged.setdefault("output_mode", "mask_transparent")

    mask_refine = dict(merged.get("mask_refine", {}))
    mask_refine.setdefault("enabled", True)
    mask_refine.setdefault("min_component_area_ratio", 0.18)
    mask_refine.setdefault("min_fill_ratio", 0.45)
    mask_refine.setdefault("max_full_width_ratio", 0.98)
    mask_refine.setdefault("max_full_height_ratio", 0.99)
    mask_refine.setdefault("dilate_pixels", 2)
    mask_refine.setdefault("feather_blur", 3)
    mask_refine.setdefault("min_width_ratio", 0.45)
    mask_refine.setdefault("min_height_ratio", 0.45)
    merged["mask_refine"] = mask_refine
    return merged


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def scan_input_directory(input_dir: Path) -> Tuple[List[Path], List[Path]]:
    images: List[Path] = []
    skipped: List[Path] = []

    for file in sorted(input_dir.iterdir()):
        if not file.is_file():
            continue
        if file.suffix.lower() in SUPPORTED_EXTENSIONS:
            images.append(file)
        else:
            skipped.append(file)

    return images, skipped


def kernel_size_from_ratio(image_shape: Tuple[int, int], ratio: float, axis: str) -> int:
    height, width = image_shape[:2]
    base = width if axis == "x" else height
    size = max(3, int(base * ratio))
    if size % 2 == 0:
        size += 1
    return size


def clean_mask(mask: np.ndarray, image_shape: Tuple[int, int], config: Dict) -> np.ndarray:
    close_x = kernel_size_from_ratio(image_shape, 0.035, "x")
    close_y = kernel_size_from_ratio(image_shape, 0.03, "y")
    open_x = kernel_size_from_ratio(image_shape, 0.012, "x")
    open_y = kernel_size_from_ratio(image_shape, 0.02, "y")

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_x, close_y))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (open_x, open_y))

    cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, open_kernel)

    if config.get("horizontal_suppression", {}).get("enabled", True):
        cleaned = suppress_horizontal_structures(cleaned, image_shape, config)

    return cleaned


def suppress_horizontal_structures(mask: np.ndarray, image_shape: Tuple[int, int], config: Dict) -> np.ndarray:
    settings = config.get("horizontal_suppression", {})
    min_ratio = float(settings.get("min_width_ratio", 0.18))
    max_height_ratio = float(settings.get("max_height_ratio", 0.035))
    kernel_ratio = float(settings.get("kernel_width_ratio", 0.12))

    height, width = image_shape[:2]
    horizontal_kernel_width = max(9, int(width * kernel_ratio))
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_kernel_width, 3))
    horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, horizontal_kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(horizontal, connectivity=8)
    filtered_horizontal = np.zeros_like(horizontal)

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area <= 0:
            continue
        if w >= width * min_ratio and h <= max(3, int(height * max_height_ratio)):
            filtered_horizontal[labels == label] = 255

    return cv2.bitwise_and(mask, cv2.bitwise_not(filtered_horizontal))


def build_candidate_masks(gray: np.ndarray, config: Dict) -> List[Tuple[str, np.ndarray]]:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, otsu_mask = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    dark_threshold = int(config.get("dark_threshold", 115))
    _, fixed_mask = cv2.threshold(
        blurred,
        dark_threshold,
        255,
        cv2.THRESH_BINARY_INV,
    )

    adaptive_mask = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        35,
        6,
    )

    return [
        ("otsu", otsu_mask),
        ("fixed", fixed_mask),
        ("adaptive", adaptive_mask),
    ]


def resolve_min_area(configured_min_area: float, image_area: float) -> float:
    return configured_min_area * image_area if configured_min_area <= 1 else configured_min_area


def aspect_score(aspect_ratio: float, aspect_range: Tuple[float, float]) -> float:
    min_aspect, max_aspect = aspect_range
    if min_aspect <= aspect_ratio <= max_aspect:
        mid = (min_aspect + max_aspect) / 2.0
        half_span = max((max_aspect - min_aspect) / 2.0, 1e-6)
        return max(0.4, 1.0 - abs(aspect_ratio - mid) / half_span)

    if aspect_ratio < min_aspect:
        gap = min_aspect - aspect_ratio
    else:
        gap = aspect_ratio - max_aspect
    return max(0.0, 0.5 - gap / max(max_aspect, 1e-6))


def compute_candidate(
    contour: np.ndarray,
    image_shape: Tuple[int, int],
    config: Dict,
    source: str,
) -> Optional[Candidate]:
    height, width = image_shape[:2]
    image_area = float(height * width)
    min_area = resolve_min_area(float(config.get("min_area", 0.03)), image_area)

    contour_area = float(cv2.contourArea(contour))
    if contour_area < min_area:
        return None

    x, y, w, h = cv2.boundingRect(contour)
    if w <= 0 or h <= 0:
        return None

    rect_area = float(w * h)
    fill_ratio = contour_area / max(rect_area, 1.0)
    aspect_ratio = h / max(float(w), 1.0)

    center_x = x + w / 2.0
    center_y = y + h / 2.0
    dist_x = abs(center_x - width / 2.0) / max(width / 2.0, 1.0)
    dist_y = abs(center_y - height / 2.0) / max(height / 2.0, 1.0)
    distance = math.sqrt(dist_x**2 + dist_y**2) / math.sqrt(2.0)
    center_score = max(0.0, 1.0 - distance)

    area_score = min(1.0, rect_area / image_area / 0.45)
    expected_range = tuple(config.get("expected_aspect_ratio_range", [1.8, 5.5]))
    aspect_fit = aspect_score(aspect_ratio, expected_range)
    fill_score = min(1.0, max(0.0, (fill_ratio - 0.2) / 0.7))

    weights = config.get("score_weights", {})
    total = (
        weights.get("area", 0.35) * area_score
        + weights.get("center", 0.35) * center_score
        + weights.get("aspect", 0.2) * aspect_fit
        + weights.get("fill", 0.1) * fill_score
    )

    penalty = 0.0
    horizontalish = aspect_ratio < expected_range[0] * 0.7
    if horizontalish:
        penalty += 0.2

    near_side = x <= width * 0.04 or (x + w) >= width * 0.96
    if near_side and center_score < 0.75:
        penalty += 0.12

    if fill_ratio < 0.35:
        penalty += 0.12

    total -= penalty

    return Candidate(
        bbox=(x, y, w, h),
        contour_area=contour_area,
        rect_area=rect_area,
        fill_ratio=fill_ratio,
        aspect_ratio=aspect_ratio,
        center_score=center_score,
        area_score=area_score,
        aspect_score=aspect_fit,
        fill_score=fill_score,
        penalty=penalty,
        total_score=total,
        source=source,
    )


def detect_best_candidate(image: np.ndarray, config: Dict) -> Tuple[Optional[Candidate], List[Candidate]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    all_candidates: List[Candidate] = []

    for source, raw_mask in build_candidate_masks(gray, config):
        mask = clean_mask(raw_mask, image.shape[:2], config)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            candidate = compute_candidate(contour, image.shape[:2], config, source)
            if candidate is not None:
                all_candidates.append(candidate)

    if not all_candidates:
        return None, []

    best = max(all_candidates, key=lambda item: item.total_score)
    return best, sorted(all_candidates, key=lambda item: item.total_score, reverse=True)


def expand_bbox(
    bbox: Tuple[int, int, int, int],
    image_shape: Tuple[int, int],
    margin_ratio: float,
) -> Tuple[int, int, int, int]:
    height, width = image_shape[:2]
    x, y, w, h = bbox
    margin_x = int(round(w * margin_ratio))
    margin_y = int(round(h * margin_ratio))

    left = max(0, x - margin_x)
    top = max(0, y - margin_y)
    right = min(width, x + w + margin_x)
    bottom = min(height, y + h + margin_y)
    return left, top, right, bottom


def fallback_center_crop(image_shape: Tuple[int, int], config: Dict) -> Tuple[int, int, int, int]:
    height, width = image_shape[:2]
    ratios = config.get("fallback_center_crop_ratio", {})
    width_ratio = float(ratios.get("width", 0.55))
    height_ratio = float(ratios.get("height", 0.92))

    crop_width = max(1, int(width * width_ratio))
    crop_height = max(1, int(height * height_ratio))
    left = max(0, (width - crop_width) // 2)
    top = max(0, (height - crop_height) // 2)
    return left, top, min(width, left + crop_width), min(height, top + crop_height)


def crop_image(image: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    left, top, right, bottom = box
    return image[top:bottom, left:right]


def build_output_path(output_dir: Path, image_path: Path, index: int, config: Dict) -> Path:
    suffix = ".png" if config.get("output_mode") == "mask_transparent" else image_path.suffix.lower()
    naming_config = config.get("output_naming", {})
    if naming_config.get("mode", "numbered") == "original":
        return output_dir / f"{image_path.stem}_crop{suffix}"

    prefix = naming_config.get("prefix", "crop_")
    start_index = int(naming_config.get("start_index", 1))
    padding = int(naming_config.get("padding", 4))
    serial = str(start_index + index).zfill(padding)
    return output_dir / f"{prefix}{serial}{suffix}"


def build_debug_path(debug_dir: Path, image_path: Path, index: int, config: Dict) -> Path:
    naming_config = config.get("output_naming", {})
    if naming_config.get("mode", "numbered") == "original":
        return debug_dir / f"{image_path.stem}_debug{image_path.suffix.lower()}"

    prefix = naming_config.get("prefix", "crop_")
    start_index = int(naming_config.get("start_index", 1))
    padding = int(naming_config.get("padding", 4))
    serial = str(start_index + index).zfill(padding)
    return debug_dir / f"{prefix}{serial}_debug{image_path.suffix.lower()}"


def write_image_with_fallback(target_path: Path, image: np.ndarray) -> Path:
    ensure_directory(target_path.parent)
    if cv2.imwrite(str(target_path), image):
        return target_path

    fallback_path = target_path.with_suffix(".png")
    if cv2.imwrite(str(fallback_path), image):
        print(f"[WARN] Failed to write {target_path.name}, saved PNG fallback: {fallback_path.name}")
        return fallback_path

    raise IOError(f"Failed to write output image: {target_path}")


def emit_log(message: str, log_callback: LogCallback = None) -> None:
    print(message)
    if log_callback is not None:
        log_callback(message)


def render_debug_preview(
    image: np.ndarray,
    selected_box: Tuple[int, int, int, int],
    method: str,
    score: Optional[float],
    candidates: List[Candidate],
    mask_box: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    preview = image.copy()
    preview_height, preview_width = preview.shape[:2]

    for candidate in candidates[:3]:
        x, y, w, h = candidate.bbox
        cv2.rectangle(preview, (x, y), (x + w, y + h), (255, 200, 0), 2)

    left, top, right, bottom = selected_box
    cv2.rectangle(preview, (left, top), (right, bottom), (0, 255, 0), 3)
    if mask_box is not None:
        mask_left, mask_top, mask_right, mask_bottom = mask_box
        cv2.rectangle(preview, (mask_left, mask_top), (mask_right, mask_bottom), (255, 0, 255), 2)

    label = f"{method}"
    if score is not None:
        label += f" score={score:.3f}"

    cv2.putText(
        preview,
        label,
        (20, max(30, preview_height // 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.7, preview_width / 1800.0),
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    return preview


def select_local_component_box(gray: np.ndarray, config: Dict) -> Optional[Tuple[int, int, int, int]]:
    refine_config = config.get("secondary_refine", {})
    min_area_ratio = float(refine_config.get("min_component_area_ratio", 0.1))
    min_fill_ratio = float(refine_config.get("min_fill_ratio", 0.5))
    max_full_width_ratio = float(refine_config.get("max_full_width_ratio", 0.95))
    max_full_height_ratio = float(refine_config.get("max_full_height_ratio", 0.97))
    erode_ratio = float(refine_config.get("erode_ratio", 0.004))

    height, width = gray.shape[:2]
    image_area = float(height * width)
    center_x = width / 2.0
    center_y = height / 2.0

    best_score = -1.0
    best_component_mask: Optional[np.ndarray] = None

    for source, raw_mask in build_candidate_masks(gray, config)[:2]:
        mask = clean_mask(raw_mask, gray.shape[:2], config)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

        for label in range(1, num_labels):
            x, y, w, h, area = stats[label]
            if area < image_area * min_area_ratio or w <= 0 or h <= 0:
                continue

            fill_ratio = area / max(w * h, 1)
            if fill_ratio < min_fill_ratio:
                continue

            component_center_x, component_center_y = centroids[label]
            dist_x = (component_center_x - center_x) / max(center_x, 1.0)
            dist_y = (component_center_y - center_y) / max(center_y, 1.0)
            center_score = max(0.0, 1.0 - math.sqrt(dist_x**2 + dist_y**2) / math.sqrt(2.0))
            area_score = min(1.0, area / max(image_area * 0.75, 1.0))

            touch_count = sum([x <= 1, y <= 1, x + w >= width - 1, y + h >= height - 1])
            penalty = 0.18 if touch_count >= 2 else 0.0
            if w > width * max_full_width_ratio or h > height * max_full_height_ratio:
                penalty += 0.1
            if source == "adaptive":
                penalty += 0.08

            score = area_score * 0.55 + center_score * 0.30 + fill_ratio * 0.15 - penalty
            if score > best_score:
                best_score = score
                best_component_mask = (labels == label).astype(np.uint8) * 255

    if best_component_mask is None:
        return None

    kernel_size = max(3, int(round(max(height, width) * erode_ratio)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    refined_mask = cv2.erode(best_component_mask, erode_kernel, iterations=1)
    if cv2.countNonZero(refined_mask) == 0:
        refined_mask = best_component_mask

    ys, xs = np.where(refined_mask > 0)
    if xs.size == 0 or ys.size == 0:
        return None

    left = int(xs.min())
    top = int(ys.min())
    right = int(xs.max()) + 1
    bottom = int(ys.max()) + 1
    return left, top, right, bottom


def refine_crop_box(
    image: np.ndarray,
    box: Tuple[int, int, int, int],
    config: Dict,
) -> Tuple[int, int, int, int]:
    refine_config = config.get("secondary_refine", {})
    if not refine_config.get("enabled", True):
        return box

    left, top, right, bottom = box
    sub_image = image[top:bottom, left:right]
    if sub_image.size == 0:
        return box

    gray = cv2.cvtColor(sub_image, cv2.COLOR_BGR2GRAY)
    local_component_box = select_local_component_box(gray, config)
    if local_component_box is None:
        return box

    refined_left, refined_top, refined_right, refined_bottom = local_component_box
    padding = int(refine_config.get("padding_pixels", 0))
    refined_left = max(0, refined_left - padding)
    refined_top = max(0, refined_top - padding)
    refined_right = min(sub_image.shape[1], refined_right + padding)
    refined_bottom = min(sub_image.shape[0], refined_bottom + padding)

    refined_width = refined_right - refined_left
    refined_height = refined_bottom - refined_top
    min_width_ratio = float(refine_config.get("min_width_ratio", 0.5))
    min_height_ratio = float(refine_config.get("min_height_ratio", 0.5))
    if refined_width <= 0 or refined_height <= 0:
        return box
    if refined_width < sub_image.shape[1] * min_width_ratio:
        return box
    if refined_height < sub_image.shape[0] * min_height_ratio:
        return box

    return (
        left + refined_left,
        top + refined_top,
        left + refined_right,
        top + refined_bottom,
    )


def select_foreground_mask(sub_image: np.ndarray, config: Dict) -> Optional[ForegroundMaskResult]:
    refine_config = config.get("mask_refine", {})
    if not refine_config.get("enabled", True):
        return None

    gray = cv2.cvtColor(sub_image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    image_area = float(height * width)
    center_x = width / 2.0
    center_y = height / 2.0

    min_area_ratio = float(refine_config.get("min_component_area_ratio", 0.18))
    min_fill_ratio = float(refine_config.get("min_fill_ratio", 0.45))
    max_full_width_ratio = float(refine_config.get("max_full_width_ratio", 0.98))
    max_full_height_ratio = float(refine_config.get("max_full_height_ratio", 0.99))

    best_mask: Optional[np.ndarray] = None
    best_score = -1.0
    best_source = ""

    for source, raw_mask in build_candidate_masks(gray, config):
        mask = clean_mask(raw_mask, sub_image.shape[:2], config)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for label in range(1, num_labels):
            x, y, w, h, area = stats[label]
            if w <= 0 or h <= 0 or area < image_area * min_area_ratio:
                continue

            fill_ratio = area / max(w * h, 1)
            if fill_ratio < min_fill_ratio:
                continue

            component_center_x, component_center_y = centroids[label]
            dist_x = (component_center_x - center_x) / max(center_x, 1.0)
            dist_y = (component_center_y - center_y) / max(center_y, 1.0)
            center_score = max(0.0, 1.0 - math.sqrt(dist_x**2 + dist_y**2) / math.sqrt(2.0))
            area_score = min(1.0, area / max(image_area * 0.78, 1.0))

            touch_count = sum([x <= 1, y <= 1, x + w >= width - 1, y + h >= height - 1])
            penalty = 0.0
            if touch_count >= 3:
                penalty += 0.15
            if w > width * max_full_width_ratio or h > height * max_full_height_ratio:
                penalty += 0.12
            if source == "adaptive":
                penalty += 0.05

            score = area_score * 0.50 + center_score * 0.30 + fill_ratio * 0.20 - penalty
            if score > best_score:
                best_score = score
                best_source = source
                best_mask = (labels == label).astype(np.uint8) * 255

    if best_mask is None:
        return None

    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            kernel_size_from_ratio(sub_image.shape[:2], 0.015, "x"),
            kernel_size_from_ratio(sub_image.shape[:2], 0.015, "y"),
        ),
    )
    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            kernel_size_from_ratio(sub_image.shape[:2], 0.006, "x"),
            kernel_size_from_ratio(sub_image.shape[:2], 0.006, "y"),
        ),
    )

    refined_mask = cv2.morphologyEx(best_mask, cv2.MORPH_CLOSE, close_kernel)
    refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_OPEN, open_kernel)

    dilate_pixels = int(refine_config.get("dilate_pixels", 2))
    if dilate_pixels > 0:
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_pixels * 2 + 1, dilate_pixels * 2 + 1))
        refined_mask = cv2.dilate(refined_mask, dilate_kernel, iterations=1)

    ys, xs = np.where(refined_mask > 0)
    if xs.size == 0 or ys.size == 0:
        return None

    left = int(xs.min())
    top = int(ys.min())
    right = int(xs.max()) + 1
    bottom = int(ys.max()) + 1

    refined_width = right - left
    refined_height = bottom - top
    min_width_ratio = float(refine_config.get("min_width_ratio", 0.45))
    min_height_ratio = float(refine_config.get("min_height_ratio", 0.45))
    if refined_width < width * min_width_ratio or refined_height < height * min_height_ratio:
        return None

    return ForegroundMaskResult(
        mask=refined_mask,
        tight_box=(left, top, right, bottom),
        score=best_score,
        source=best_source,
    )


def feather_mask(mask: np.ndarray, feather_blur: int) -> np.ndarray:
    if feather_blur <= 0:
        return mask

    kernel_size = feather_blur if feather_blur % 2 == 1 else feather_blur + 1
    return cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)


def apply_final_trim(
    image: np.ndarray,
    config: Dict,
) -> np.ndarray:
    trim_config = config.get("final_trim", {})
    if not trim_config.get("enabled", False):
        return image

    height, width = image.shape[:2]
    if height <= 2 or width <= 2:
        return image

    left_ratio = float(trim_config.get("left_ratio", 0.0))
    right_ratio = float(trim_config.get("right_ratio", 0.0))
    top_ratio = float(trim_config.get("top_ratio", 0.0))
    bottom_ratio = float(trim_config.get("bottom_ratio", 0.0))

    left_trim = int(round(width * left_ratio))
    right_trim = int(round(width * right_ratio))
    top_trim = int(round(height * top_ratio))
    bottom_trim = int(round(height * bottom_ratio))

    min_width = max(1, int(round(width * float(trim_config.get("min_width_ratio", 0.88)))))
    min_height = max(1, int(round(height * float(trim_config.get("min_height_ratio", 0.92)))))

    left = left_trim
    top = top_trim
    right = width - right_trim
    bottom = height - bottom_trim

    if right - left < min_width:
        deficit = min_width - (right - left)
        left = max(0, left - deficit // 2)
        right = min(width, right + deficit - deficit // 2)

    if bottom - top < min_height:
        deficit = min_height - (bottom - top)
        top = max(0, top - deficit // 2)
        bottom = min(height, bottom + deficit - deficit // 2)

    if right <= left or bottom <= top:
        return image

    return image[top:bottom, left:right]


def trim_sparse_border_artifacts(
    image: np.ndarray,
    alpha: np.ndarray,
    config: Dict,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    cleanup_config = config.get("border_cleanup", {})
    if not cleanup_config.get("enabled", True):
        height, width = alpha.shape[:2]
        return image, alpha, (0, 0, width, height)

    height, width = alpha.shape[:2]
    if height <= 2 or width <= 2:
        return image, alpha, (0, 0, width, height)

    alpha_binary = alpha > int(cleanup_config.get("alpha_threshold", 28))
    min_col_occupancy = float(cleanup_config.get("min_column_occupancy", 0.12))
    min_row_occupancy = float(cleanup_config.get("min_row_occupancy", 0.7))
    max_left_trim = int(round(width * float(cleanup_config.get("max_left_trim_ratio", 0.03))))
    max_right_trim = int(round(width * float(cleanup_config.get("max_right_trim_ratio", 0.03))))
    max_top_trim = int(round(height * float(cleanup_config.get("max_top_trim_ratio", 0.02))))
    max_bottom_trim = int(round(height * float(cleanup_config.get("max_bottom_trim_ratio", 0.02))))

    left = 0
    while left < min(width - 1, max_left_trim):
        if alpha_binary[:, left].mean() >= min_col_occupancy:
            break
        left += 1

    right = width
    trimmed_right = 0
    while trimmed_right < min(width - 1, max_right_trim):
        if alpha_binary[:, right - 1].mean() >= min_col_occupancy:
            break
        right -= 1
        trimmed_right += 1

    top = 0
    while top < min(height - 1, max_top_trim):
        if alpha_binary[top, :].mean() >= min_row_occupancy:
            break
        top += 1

    bottom = height
    trimmed_bottom = 0
    while trimmed_bottom < min(height - 1, max_bottom_trim):
        if alpha_binary[bottom - 1, :].mean() >= min_row_occupancy:
            break
        bottom -= 1
        trimmed_bottom += 1

    min_width = max(1, int(round(width * float(cleanup_config.get("min_width_ratio", 0.88)))))
    min_height = max(1, int(round(height * float(cleanup_config.get("min_height_ratio", 0.92)))))
    if right - left < min_width or bottom - top < min_height:
        return image, alpha, (0, 0, width, height)

    return image[top:bottom, left:right], alpha[top:bottom, left:right], (left, top, right, bottom)


def regularize_edge_bounds(
    image: np.ndarray,
    alpha: np.ndarray,
    config: Dict,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    regularize_config = config.get("edge_regularization", {})
    if not regularize_config.get("enabled", True):
        height, width = alpha.shape[:2]
        return image, alpha, (0, 0, width, height)

    height, width = alpha.shape[:2]
    if height <= 2 or width <= 2:
        return image, alpha, (0, 0, width, height)

    alpha_threshold = int(regularize_config.get("alpha_threshold", 28))
    binary = alpha > alpha_threshold
    row_fill = binary.mean(axis=1)
    valid_row_fill = float(regularize_config.get("min_row_fill", 0.58))
    valid_rows = np.flatnonzero(row_fill >= valid_row_fill)
    if valid_rows.size < max(5, int(height * 0.2)):
        return image, alpha, (0, 0, width, height)

    top_percentile = float(regularize_config.get("top_percentile", 12.0))
    bottom_percentile = float(regularize_config.get("bottom_percentile", 88.0))
    top = int(round(np.percentile(valid_rows, top_percentile)))
    bottom = int(round(np.percentile(valid_rows, bottom_percentile))) + 1
    top = max(0, min(top, height - 1))
    bottom = max(top + 1, min(bottom, height))

    working = binary[top:bottom]
    left_edges: List[int] = []
    right_edges: List[int] = []
    min_inner_row_fill = float(regularize_config.get("min_inner_row_fill", 0.72))

    for row in working:
        if row.mean() < min_inner_row_fill:
            continue
        xs = np.flatnonzero(row)
        if xs.size == 0:
            continue
        left_edges.append(int(xs[0]))
        right_edges.append(int(xs[-1]) + 1)

    if len(left_edges) < 5 or len(right_edges) < 5:
        return image, alpha, (0, 0, width, height)

    left_percentile = float(regularize_config.get("left_percentile", 72.0))
    right_percentile = float(regularize_config.get("right_percentile", 28.0))
    left = int(round(np.percentile(left_edges, left_percentile)))
    right = int(round(np.percentile(right_edges, right_percentile)))

    # Allow a small extra inward trim so the final border is continuous and less affected by local protrusions.
    left_bias = int(regularize_config.get("left_bias_pixels", 0))
    right_bias = int(regularize_config.get("right_bias_pixels", 2))
    top_bias = int(regularize_config.get("top_bias_pixels", 0))
    bottom_bias = int(regularize_config.get("bottom_bias_pixels", 0))
    left += left_bias
    right -= right_bias
    top += top_bias
    bottom -= bottom_bias

    max_left_inset = int(round(width * float(regularize_config.get("max_left_inset_ratio", 0.05))))
    max_right_inset = int(round(width * float(regularize_config.get("max_right_inset_ratio", 0.06))))
    max_top_inset = int(round(height * float(regularize_config.get("max_top_inset_ratio", 0.03))))
    max_bottom_inset = int(round(height * float(regularize_config.get("max_bottom_inset_ratio", 0.03))))

    left = max(0, min(left, max_left_inset))
    right = min(width, max(width - max_right_inset, right))
    top = max(0, min(top, max_top_inset))
    bottom = min(height, max(height - max_bottom_inset, bottom))

    min_width = max(1, int(round(width * float(regularize_config.get("min_width_ratio", 0.82)))))
    min_height = max(1, int(round(height * float(regularize_config.get("min_height_ratio", 0.90)))))
    if right - left < min_width or bottom - top < min_height:
        return image, alpha, (0, 0, width, height)

    return image[top:bottom, left:right], alpha[top:bottom, left:right], (left, top, right, bottom)


def build_mask_output(
    image: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    config: Dict,
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]], str]:
    output_mode = config.get("output_mode", "crop")
    if output_mode == "crop":
        trimmed = apply_final_trim(crop_image(image, crop_box), config)
        return trimmed, None, "rectangular_crop"

    left, top, right, bottom = crop_box
    sub_image = image[top:bottom, left:right]
    if sub_image.size == 0:
        raise ValueError("Computed crop box is empty")

    mask_result = select_foreground_mask(sub_image, config)
    if mask_result is None:
        if output_mode == "mask_transparent":
            fallback = cv2.cvtColor(sub_image, cv2.COLOR_BGR2BGRA)
            fallback[:, :, 3] = 255
        else:
            fallback = sub_image
        return fallback, None, "mask_unavailable_fallback"

    mask = mask_result.mask
    tight_left, tight_top, tight_right, tight_bottom = mask_result.tight_box
    tight_mask = mask[tight_top:tight_bottom, tight_left:tight_right]
    tight_image = sub_image[tight_top:tight_bottom, tight_left:tight_right]
    offset_left = tight_left
    offset_top = tight_top

    feather_blur = int(config.get("mask_refine", {}).get("feather_blur", 3))
    alpha = feather_mask(tight_mask, feather_blur)
    tight_image, alpha, cleanup_box = trim_sparse_border_artifacts(tight_image, alpha, config)
    offset_left += cleanup_box[0]
    offset_top += cleanup_box[1]
    tight_image, alpha, regular_box = regularize_edge_bounds(tight_image, alpha, config)
    offset_left += regular_box[0]
    offset_top += regular_box[1]

    if output_mode == "mask_transparent":
        bgra = cv2.cvtColor(tight_image, cv2.COLOR_BGR2BGRA)
        bgra[:, :, 3] = alpha
        render_mode = "transparent_cutout"
    else:
        alpha_float = (alpha.astype(np.float32) / 255.0)[..., None]
        white_bg = np.full_like(tight_image, 255)
        blended = tight_image.astype(np.float32) * alpha_float + white_bg.astype(np.float32) * (1.0 - alpha_float)
        bgra = blended.astype(np.uint8)
        render_mode = "white_bg_cutout"

    bgra = apply_final_trim(bgra, config)

    absolute_mask_box = (
        left + offset_left,
        top + offset_top,
        left + offset_left + tight_image.shape[1],
        top + offset_top + tight_image.shape[0],
    )
    return bgra, absolute_mask_box, render_mode


def process_single_image(image_path: Path, config: Dict, output_dir: Path, debug_dir: Path, index: int) -> Dict:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Unable to read image file")

    best_candidate, candidates = detect_best_candidate(image, config)
    min_score_for_auto = float(config.get("min_score_for_auto", 0.38))
    margin_ratio = float(config.get("margin_ratio", 0.03))

    if best_candidate and best_candidate.total_score >= min_score_for_auto:
        selected_box = expand_bbox(best_candidate.bbox, image.shape[:2], margin_ratio)
        selected_box = refine_crop_box(image, selected_box, config)
        method = "auto"
        score = best_candidate.total_score
    else:
        selected_box = fallback_center_crop(image.shape[:2], config)
        method = "fallback_center_crop"
        score = best_candidate.total_score if best_candidate else None

    rendered_output, mask_box, render_mode = build_mask_output(image, selected_box, config)
    if rendered_output.size == 0:
        raise ValueError("Computed crop box is empty")

    output_path = write_image_with_fallback(build_output_path(output_dir, image_path, index, config), rendered_output)

    if config.get("debug", False):
        debug_preview = render_debug_preview(image, selected_box, method, score, candidates, mask_box=mask_box)
        write_image_with_fallback(build_debug_path(debug_dir, image_path, index, config), debug_preview)

    return {
        "method": method,
        "render_mode": render_mode,
        "score": score,
        "output_path": output_path,
        "candidates": len(candidates),
    }


def print_config_summary(config: Dict, input_dir: Path, output_dir: Path) -> None:
    print("[INFO] Batch auto crop started")
    print(f"[INFO] Input directory : {input_dir}")
    print(f"[INFO] Output directory: {output_dir}")
    print(f"[INFO] Margin ratio    : {config.get('margin_ratio')}")
    print(f"[INFO] Debug mode      : {config.get('debug')}")


def prepare_runtime_paths(config: Dict, script_dir: Path) -> Tuple[Path, Path, Path]:
    input_dir = Path(config.get("input_dir", "input"))
    output_dir = Path(config.get("output_dir", "output"))
    if not input_dir.is_absolute():
        input_dir = script_dir / input_dir
    if not output_dir.is_absolute():
        output_dir = script_dir / output_dir
    debug_dir = output_dir / "debug"
    return input_dir, output_dir, debug_dir


def run_batch(config: Dict, script_dir: Path, log_callback: LogCallback = None) -> int:
    input_dir, output_dir, debug_dir = prepare_runtime_paths(config, script_dir)

    ensure_directory(output_dir)
    if config.get("debug", False):
        ensure_directory(debug_dir)

    if not input_dir.exists():
        emit_log(f"[ERROR] Input directory does not exist: {input_dir}", log_callback)
        return 1

    images, skipped_files = scan_input_directory(input_dir)
    emit_log("[INFO] Batch auto crop started", log_callback)
    emit_log(f"[INFO] Input directory : {input_dir}", log_callback)
    emit_log(f"[INFO] Output directory: {output_dir}", log_callback)
    emit_log(f"[INFO] Margin ratio    : {config.get('margin_ratio')}", log_callback)
    emit_log(f"[INFO] Output mode     : {config.get('output_mode')}", log_callback)
    emit_log(f"[INFO] Debug mode      : {config.get('debug')}", log_callback)

    if skipped_files:
        emit_log(f"[INFO] Skipped non-image files: {len(skipped_files)}", log_callback)
        for skipped in skipped_files:
            emit_log(f"[INFO] Skipped: {skipped.name}", log_callback)

    if not images:
        emit_log("[INFO] No supported images found. Supported formats: .jpg .jpeg .png", log_callback)
        return 0

    success_count = 0
    auto_count = 0
    fallback_count = 0
    failures: List[Tuple[str, str]] = []

    for index, image_path in enumerate(images):
        try:
            result = process_single_image(image_path, config, output_dir, debug_dir, index)
            success_count += 1
            if result["method"] == "auto":
                auto_count += 1
            else:
                fallback_count += 1

            if config.get("debug", False):
                score_text = "n/a" if result["score"] is None else f"{result['score']:.3f}"
                emit_log(
                    f"[DEBUG] {image_path.name}: method={result['method']}, "
                    f"render={result['render_mode']}, score={score_text}, candidates={result['candidates']}",
                    log_callback,
                )
        except Exception as exc:
            failures.append((image_path.name, str(exc)))
            emit_log(f"[WARN] Failed to process {image_path.name}: {exc}", log_callback)

    emit_log("", log_callback)
    emit_log("[SUMMARY]", log_callback)
    emit_log(f"Total images         : {len(images)}", log_callback)
    emit_log(f"Successful           : {success_count}", log_callback)
    emit_log(f"Auto detected        : {auto_count}", log_callback)
    emit_log(f"Fallback center crop : {fallback_count}", log_callback)
    emit_log(f"Failed               : {len(failures)}", log_callback)

    if failures:
        emit_log("[FAILED FILES]", log_callback)
        for file_name, reason in failures:
            emit_log(f"- {file_name}: {reason}", log_callback)

    return 0 if not failures else 2


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = script_dir / config_path

    try:
        config = merge_config(load_config(config_path), args)
    except Exception as exc:
        print(f"[ERROR] Failed to load config: {exc}")
        return 1
    return run_batch(config, script_dir)


if __name__ == "__main__":
    sys.exit(main())
