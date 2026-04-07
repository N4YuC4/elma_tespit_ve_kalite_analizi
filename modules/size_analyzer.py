import cv2
import numpy as np
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

@dataclass
class MeasurementConfig:
    box_long_mm: float = 480.0
    box_short_mm: float = 330.0
    apple_class_id: int = 0
    box_class_id: int = 1
    ar_threshold: float = 1.15
    fallback_scale_mm_per_px: float = 1.9531926789316958
    max_scale_discrepancy_pct: float = 25.0
    max_box_ar_error_pct: float = 25.0
    min_mask_area_px: float = 100.0

@dataclass
class PolygonAnnotation:
    class_id: int
    points_norm: np.ndarray  # shape: (N, 2), normalized [0,1]

@dataclass
class BoxScaleResult:
    image_width: int
    image_height: int
    box_long_px: float
    box_short_px: float
    scale_long_mm_per_px: float
    scale_short_mm_per_px: float
    scale_avg_mm_per_px: float
    scale_discrepancy_pct: float
    box_ar_true: float
    box_ar_measured: float
    box_ar_error_pct: float
    is_reliable: bool
    scale_source: str

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    if abs(denominator) < 1e-12:
        return default
    return numerator / denominator

def denormalize_polygon(points_norm: np.ndarray, image_width: int, image_height: int) -> np.ndarray:
    pts = points_norm.astype(np.float32).copy()
    pts[:, 0] *= float(image_width)
    pts[:, 1] *= float(image_height)
    pts[:, 0] = np.clip(pts[:, 0], 0, image_width - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, image_height - 1)
    return np.round(pts).astype(np.int32)

def compute_box_scale_from_annotation(
    box_annotation: PolygonAnnotation,
    image_width: int,
    image_height: int,
    config: MeasurementConfig,
) -> BoxScaleResult:
    polygon_px = denormalize_polygon(box_annotation.points_norm, image_width, image_height)
    rect = cv2.minAreaRect(polygon_px.astype(np.float32))
    (_, _), (w_rect, h_rect), _ = rect

    long_px = float(max(w_rect, h_rect))
    short_px = float(min(w_rect, h_rect))

    if long_px <= 0 or short_px <= 0:
        raise ValueError("Kasa için geçerli dikdörtgen boyutu hesaplanamadı.")

    scale_long = config.box_long_mm / long_px
    scale_short = config.box_short_mm / short_px
    scale_avg = (scale_long + scale_short) / 2.0

    scale_discrepancy_pct = safe_divide(abs(scale_long - scale_short), scale_avg, 0.0) * 100.0

    box_ar_true = config.box_long_mm / config.box_short_mm
    box_ar_measured = long_px / short_px
    box_ar_error_pct = safe_divide(abs(box_ar_measured - box_ar_true), box_ar_true, 0.0) * 100.0

    is_reliable = (
        scale_discrepancy_pct <= config.max_scale_discrepancy_pct
        and box_ar_error_pct <= config.max_box_ar_error_pct
    )
    scale_source = "per_image_box_scale" if is_reliable else "fallback_scale"

    return BoxScaleResult(
        image_width=image_width,
        image_height=image_height,
        box_long_px=long_px,
        box_short_px=short_px,
        scale_long_mm_per_px=scale_long,
        scale_short_mm_per_px=scale_short,
        scale_avg_mm_per_px=scale_avg,
        scale_discrepancy_pct=scale_discrepancy_pct,
        box_ar_true=box_ar_true,
        box_ar_measured=box_ar_measured,
        box_ar_error_pct=box_ar_error_pct,
        is_reliable=is_reliable,
        scale_source=scale_source,
    )

def contour_from_mask(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Maskeden kontur çıkarılamadı.")
    contour = max(contours, key=cv2.contourArea)
    return contour

def fit_ellipse_or_minrect(contour: np.ndarray) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
    if len(contour) >= 5:
        (cx, cy), (axis_a, axis_b), angle = cv2.fitEllipse(contour)
        major_px = float(max(axis_a, axis_b))
        minor_px = float(min(axis_a, axis_b))
        return (float(cx), float(cy)), (major_px, minor_px), float(angle)

    (cx, cy), (w_rect, h_rect), angle = cv2.minAreaRect(contour)
    major_px = float(max(w_rect, h_rect))
    minor_px = float(min(w_rect, h_rect))
    return (float(cx), float(cy)), (major_px, minor_px), float(angle)

def compute_equivalent_diameter(area_px: float) -> float:
    if area_px <= 0:
        return 0.0
    return math.sqrt((4.0 * area_px) / math.pi)

def compute_circularity(area_px: float, perimeter_px: float) -> float:
    if area_px <= 0 or perimeter_px <= 0:
        return 0.0
    return (4.0 * math.pi * area_px) / (perimeter_px ** 2)

def choose_recommended_size_px(
    minor_axis_px: float,
    equivalent_diameter_px: float,
    aspect_ratio: float,
    ar_threshold: float,
) -> float:
    if aspect_ratio > ar_threshold:
        return float(minor_axis_px)
    return float((minor_axis_px + equivalent_diameter_px) / 2.0)

class SizeAnalyzer:
    def __init__(self):
        self.config = MeasurementConfig()

    def get_scale_from_detections(self, image_width, image_height, detections):
        for det in detections:
            cls_name = det.get('name', '').lower()
            if 'kasa' in cls_name or 'crate' in cls_name:
                mask_points = det.get('mask')
                if mask_points is not None:
                    points_norm = mask_points.astype(np.float32).copy()
                    points_norm[:, 0] /= float(image_width)
                    points_norm[:, 1] /= float(image_height)
                    
                    box_ann = PolygonAnnotation(class_id=1, points_norm=points_norm)
                    box_scale_result = compute_box_scale_from_annotation(
                        box_ann, image_width, image_height, self.config
                    )
                    if box_scale_result.is_reliable:
                        return box_scale_result.scale_avg_mm_per_px
                    
        return self.config.fallback_scale_mm_per_px

    def measure_apple(self, mask_points, image_shape, scale_mm_per_px):
        if mask_points is None or len(mask_points) < 3:
            return 0.0

        h, w = image_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [mask_points], 255)
        
        try:
            contour = contour_from_mask(mask)
            area_px = float(cv2.contourArea(contour))
            if area_px < self.config.min_mask_area_px:
                return 0.0

            (cx, cy), (major_px, minor_px), angle_deg = fit_ellipse_or_minrect(contour)
            if minor_px <= 0:
                return 0.0
                
            aspect_ratio = major_px / minor_px
            equivalent_diameter_px = compute_equivalent_diameter(area_px)
            
            recommended_size_px = choose_recommended_size_px(
                minor_axis_px=minor_px,
                equivalent_diameter_px=equivalent_diameter_px,
                aspect_ratio=aspect_ratio,
                ar_threshold=self.config.ar_threshold
            )
            
            return recommended_size_px * scale_mm_per_px
        except Exception:
            return 0.0
