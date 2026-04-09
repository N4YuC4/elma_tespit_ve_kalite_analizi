"""
# size_analyzer.py

Bu modul, yazilimdaki elmalari cevreleyen piksellerden fiziksel gercek dunya boyutlarina (mm)
donusturme islemlerini gerceklestirir. Algilanan standart bir plastik elma kasasini referans alir
(ornegin kasanin uzunlugunu bilindigi icin), kameranin uzakligina gore mm piksel oranini hesaplar
ve bu orani kullanarak elmalari mm cinsinden olcer.

Gelismis yaklasimlar:
- Perspektif duzeltme (homography) ile kasadan daha dogru olcek
- PCA tabanli yonelim algilama ve dondurulmus maske
- Robust caliper cap olcumu (merkez bant medyani)
- 3-yontem medyan fuzyonu (robust caliper + ellipse minor + equivalent diameter)
- Morfolojik maske temizleme
- Coklu olcek modu (long/short/avg)
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Veri Yapilari (Dataclasses)
# ---------------------------------------------------------------------------

@dataclass
class MeasurementConfig:
    """
    Fiziksel boyut olcumleri icin yapilandirma parametreleri.

    Referans nesneler icin endustriyel standart boyutlari ve guvenilmez
    olcumleri filtrelemek icin kullanilan esik degerlerini icerir.
    """
    box_long_mm: float = 480.0
    box_short_mm: float = 330.0
    apple_class_id: int = 0
    box_class_id: int = 1

    # Yeni akis: perspektif duzeltme sonrasi metrik duzlem cozunurlugu
    rectified_px_per_mm: float = 2.0

    # Eski akisla uyumluluk / box yoksa fallback
    fallback_scale_mm_per_px: float = 1.9531926789316958
    max_scale_discrepancy_pct: float = 25.0
    max_box_ar_error_pct: float = 25.0

    # Maske temizleme
    morph_kernel_size: int = 5
    morph_open_iterations: int = 1
    morph_close_iterations: int = 1

    # Elma olcum esikleri
    min_mask_area_px: float = 100.0
    ar_threshold: float = 1.15
    central_band_ratio: float = 0.50
    min_central_columns: int = 15

    # Nihai mm sonucu icin tek skaler olcek modu.
    # "avg", "long", "short"
    scale_mode: str = "avg"

    # Debug / teshis
    disable_apple_warp_for_debug: bool = False

    # Kasa polygonundan 4 kose cikarmaya calisirken approxPolyDP epsilon oranlari
    box_quad_epsilons: Tuple[float, ...] = (0.01, 0.015, 0.02, 0.03, 0.04, 0.05)


@dataclass
class PolygonAnnotation:
    """
    Normallesmis bir poligon tespitini temsil eder.

    Hem elma segmentleri hem de referans kasa segmentleri icin kullanilir.
    """
    class_id: int
    points_norm: np.ndarray  # Sekil: (N, 2), normallesmis [0,1]


@dataclass
class BoxScaleResult:
    """
    Kamera-fiziksel olcek hesaplama sonuclari icin tasiyici sinif.

    Referans bir nesnenin (kasa) olculen boyutlarini saklar ve
    turetilen olcegin kullanim icin yeterince guvenilir olup olmadigini belirler.
    """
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
    rectified_width_px: Optional[int] = None
    rectified_height_px: Optional[int] = None
    rectified_scale_mm_per_px: Optional[float] = None
    homography_matrix: Optional[List[List[float]]] = None
    used_perspective_rectification: bool = False
    selected_scale_mode: str = "avg"


@dataclass
class AppleMeasurement:
    """
    Tek bir elmanin tum olcum metriklerini iceren veri yapisi.
    """
    apple_index: int
    contour_points: int
    area_px: float
    perimeter_px: float
    center_x_px: float
    center_y_px: float
    angle_deg: float

    # Uyumluluk icin major/minor alanlari korunuyor
    major_axis_px: float
    minor_axis_px: float

    # Yeni akis metrikleri
    pca_major_length_px: float
    robust_caliper_diameter_px: float
    equivalent_diameter_px: float
    ellipse_minor_axis_px: float
    aspect_ratio: float
    alpha_eq_weight: float
    alpha_rc_weight: float
    circularity: float

    recommended_size_px: float
    scale_mm_per_px: float
    recommended_size_mm: float
    scale_source: str
    measurement_mode: str

    selected_scale_mode: str
    selected_scale_mm_per_px: float
    size_mm_long_scale: float
    size_mm_short_scale: float
    size_mm_avg_scale: float

    bbox_x1: int
    bbox_y1: int
    bbox_x2: int
    bbox_y2: int


@dataclass
class MeasurementResult:
    """
    Bir goruntudeki tum olcum sonuclarini iceren ust duzey veri yapisi.
    """
    image_path: Optional[str]
    txt_path: Optional[str]
    image_width: int
    image_height: int
    config: Dict[str, Any]
    box_scale: Optional[Dict[str, Any]]
    apple_count: int
    apples: List[Dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Yardimci Fonksiyonlar
# ---------------------------------------------------------------------------

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Sifir veya sifira yakin paydalar icin kontrol iceren bolme islemi yapar.

    Args:
        numerator (float): Pay.
        denominator (float): Payda.
        default (float): Payda cok kucukse dondurelecek varsayilan deger.

    Returns:
        float: Bolme sonucu veya varsayilan deger.
    """
    if abs(denominator) < 1e-12:
        return default
    return numerator / denominator


def denormalize_polygon_float(
    points_norm: np.ndarray, image_width: int, image_height: int
) -> np.ndarray:
    """
    Normalize polygon noktalarini goruntu boyutuna gore float piksel koordinatlarina cevirir.

    Args:
        points_norm (np.ndarray): Normallesmis noktalardan olusan Nx2 dizisi.
        image_width (int): Hedef goruntu genisligi.
        image_height (int): Hedef goruntu yuksekligi.

    Returns:
        np.ndarray: Piksel uzayinda float32 turunde polygon noktalari.
    """
    pts = points_norm.astype(np.float32).copy()
    pts[:, 0] *= float(image_width)
    pts[:, 1] *= float(image_height)
    pts[:, 0] = np.clip(pts[:, 0], 0, image_width - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, image_height - 1)
    return pts.astype(np.float32)


def denormalize_polygon(
    points_norm: np.ndarray, image_width: int, image_height: int
) -> np.ndarray:
    """
    Normalize polygon noktalarini goruntu boyutuna gore tam sayi piksel koordinatlarina cevirir.

    Args:
        points_norm (np.ndarray): Normallesmis noktalardan olusan Nx2 dizisi.
        image_width (int): Hedef goruntu genisligi.
        image_height (int): Hedef goruntu yuksekligi.

    Returns:
        np.ndarray: Piksel koordinatlarindan olusan Nx2 dizisi (int32).
    """
    return np.round(
        denormalize_polygon_float(points_norm, image_width, image_height)
    ).astype(np.int32)


def polygon_to_mask(
    polygon_px: np.ndarray, image_shape: Tuple[int, int, int]
) -> np.ndarray:
    """
    Polygon sinirlarini kullanarak nesnenin icini dolduran ikili maske uretir.

    Args:
        polygon_px (np.ndarray): Piksel koordinatlarinda polygon noktalari.
        image_shape (Tuple): Goruntunun (yukseklik, genislik, kanal) boyutu.

    Returns:
        np.ndarray: Nesne bolgesi beyaz, arka plan siyah olan maske.
    """
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    polygon_px = np.asarray(polygon_px, dtype=np.float32)

    if polygon_px.ndim != 2 or polygon_px.shape[1] != 2 or len(polygon_px) < 3:
        return mask

    pts = polygon_px.copy()
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    pts = np.round(pts).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def polygon_area(points_px: np.ndarray) -> float:
    """
    Polygon kose noktalarindan geometrik alani Shoelace formulu ile hesaplar.

    Args:
        points_px (np.ndarray): Piksel koordinatlarinda polygon noktalari.

    Returns:
        float: Polygon alani.
    """
    pts = points_px.astype(np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def select_largest_annotation(
    annotations: Sequence[PolygonAnnotation],
    class_id: int,
    image_width: int,
    image_height: int,
) -> Optional[PolygonAnnotation]:
    """
    Belirli bir sinifa ait annotation'lar arasindan alani en buyuk olani secer.

    Args:
        annotations (Sequence[PolygonAnnotation]): Tum annotation listesi.
        class_id (int): Hedef sinif etiketi.
        image_width (int): Goruntu genisligi.
        image_height (int): Goruntu yuksekligi.

    Returns:
        Optional[PolygonAnnotation]: En buyuk annotation veya None.
    """
    candidates = [ann for ann in annotations if ann.class_id == class_id]
    if not candidates:
        return None

    best_ann = None
    best_area = -1.0
    for ann in candidates:
        poly_px = denormalize_polygon_float(ann.points_norm, image_width, image_height)
        area = polygon_area(poly_px)
        if area > best_area:
            best_area = area
            best_ann = ann
    return best_ann


def contour_from_mask(mask: np.ndarray) -> np.ndarray:
    """
    Ikili maskeden en buyuk dis konturu cikarir.

    Args:
        mask (np.ndarray): Ikili maske goruntusu (8-bit).

    Returns:
        np.ndarray: Bulunan en buyuk kontur.

    Raises:
        ValueError: Maskede kontur bulunamazsa.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Maskeden kontur cikarilamadi.")
    return max(contours, key=cv2.contourArea)


def compute_equivalent_diameter(area_px: float) -> float:
    """
    Verilen alana esdeger dairenin capini hesaplar.

    Args:
        area_px (float): Piksel cinsinden alan.

    Returns:
        float: Piksel cinsinden esdeger cap.
    """
    if area_px <= 0:
        return 0.0
    return math.sqrt((4.0 * area_px) / math.pi)


def compute_circularity(area_px: float, perimeter_px: float) -> float:
    """
    Alan ve cevre bilgisine gore seklin daireye benzerligini hesaplar.

    Args:
        area_px (float): Piksel cinsinden alan.
        perimeter_px (float): Piksel cinsinden cevre.

    Returns:
        float: Circularity degeri (1.0 mukemmel daire).
    """
    if area_px <= 0 or perimeter_px <= 0:
        return 0.0
    return (4.0 * math.pi * area_px) / (perimeter_px ** 2)


def ensure_odd_positive(value: int, minimum: int = 1) -> int:
    """
    Bir sayiyi en az minimum olacak sekilde pozitif ve tek hale getirir.

    Args:
        value (int): Giris degeri.
        minimum (int): Minimum kabul edilen deger.

    Returns:
        int: Pozitif tek sayi.
    """
    value = max(int(value), minimum)
    if value % 2 == 0:
        value += 1
    return value


def clean_binary_mask(mask: np.ndarray, config: MeasurementConfig) -> np.ndarray:
    """
    Ikili maskeyi morfolojik islemlerle temizleyip daha duzgun hale getirir.

    Args:
        mask (np.ndarray): Giris ikili maskesi.
        config (MeasurementConfig): Morfolojik islem parametreleri.

    Returns:
        np.ndarray: Gurultusu azaltilmis temiz maske.
    """
    kernel_size = ensure_odd_positive(config.morph_kernel_size, minimum=1)
    if kernel_size <= 1:
        return mask.copy()

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = mask.copy()

    if config.morph_open_iterations > 0:
        cleaned = cv2.morphologyEx(
            cleaned, cv2.MORPH_OPEN, kernel,
            iterations=int(config.morph_open_iterations),
        )

    if config.morph_close_iterations > 0:
        cleaned = cv2.morphologyEx(
            cleaned, cv2.MORPH_CLOSE, kernel,
            iterations=int(config.morph_close_iterations),
        )

    return cleaned


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """
    Dort kose noktasini sol-ust, sag-ust, sag-alt, sol-alt sirasina dizer.

    Args:
        pts (np.ndarray): 4x2 kose noktalari dizisi.

    Returns:
        np.ndarray: Standart siraya sokulmus 4x2 kose dizisi.

    Raises:
        ValueError: Tam 4 benzersiz nokta yoksa.
    """
    pts = np.asarray(pts, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ValueError("Dort kose noktasi bekleniyor.")

    uniq = np.unique(np.round(pts, 4), axis=0)
    if uniq.shape[0] != 4:
        raise ValueError("Quad koseleri benzersiz degil.")

    # Noktalari merkeze gore acilarına gore saat yonunde siralar.
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]

    # Baslangic noktasini top-left yapar.
    sums = ordered.sum(axis=1)
    start_idx = int(np.argmin(sums))
    ordered = np.roll(ordered, -start_idx, axis=0)

    # Yon saat yonunde degilse duzeltir.
    def _signed_area(poly: np.ndarray) -> float:
        x = poly[:, 0]
        y = poly[:, 1]
        return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    if _signed_area(ordered) > 0:
        ordered = np.array(
            [ordered[0], ordered[3], ordered[2], ordered[1]], dtype=np.float32
        )

    return ordered.astype(np.float32)


def extract_box_quad_from_polygon(
    polygon_px: np.ndarray,
    config: MeasurementConfig,
) -> Tuple[np.ndarray, str]:
    """
    Kasa polygonundan mumkunse gercek 4 kose cikarir.

    Args:
        polygon_px (np.ndarray): Piksel koordinatlarinda kasa polygonu.
        config (MeasurementConfig): Yapilandirma parametreleri.

    Returns:
        Tuple[np.ndarray, str]: Siralanmis 4 kose ve hangi yontemle cikarildigi bilgisi.
    """
    polygon_px = np.asarray(polygon_px, dtype=np.float32)
    if polygon_px.ndim != 2 or polygon_px.shape[1] != 2 or len(polygon_px) < 4:
        raise ValueError("Kasa polygonu 4 kose cikarmak icin yetersiz.")

    contour = np.round(polygon_px).astype(np.int32).reshape(-1, 1, 2)
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)

    if peri > 0:
        for eps_ratio in config.box_quad_epsilons:
            approx = cv2.approxPolyDP(hull, eps_ratio * peri, True)
            if len(approx) == 4:
                quad = approx.reshape(4, 2).astype(np.float32)
                try:
                    ordered = order_quad_points(quad)
                    widths = [
                        np.linalg.norm(ordered[1] - ordered[0]),
                        np.linalg.norm(ordered[2] - ordered[3]),
                    ]
                    heights = [
                        np.linalg.norm(ordered[2] - ordered[1]),
                        np.linalg.norm(ordered[3] - ordered[0]),
                    ]
                    if min(widths + heights) > 1e-6:
                        return ordered, "polygon_quad"
                except Exception:
                    pass

    # 4 kose bulunamazsa minimum alanli dikdortgen ile guvenli fallback yapar.
    rect = cv2.minAreaRect(polygon_px.astype(np.float32))
    (_, _), (w_rect, h_rect), _ = rect
    if w_rect <= 1e-6 or h_rect <= 1e-6:
        raise ValueError("Kasa polygonu cok bozuk; minAreaRect boyutu sifira dustu.")
    box_pts = cv2.boxPoints(rect).astype(np.float32)
    ordered = order_quad_points(box_pts)
    return ordered, "min_area_rect_fallback"


def compute_ellipse_minor_axis_from_contour(contour: np.ndarray) -> float:
    """
    Kontura fitEllipse uygular ve kucuk ekseni dondurur.

    Args:
        contour (np.ndarray): Kontur noktalari.

    Returns:
        float: Ellipse minor axis uzunlugu piksel cinsinden.
    """
    pts = contour.reshape(-1, 1, 2).astype(np.float32)
    if len(pts) < 5:
        return 0.0
    try:
        (_, _), (axis_a, axis_b), _ = cv2.fitEllipse(pts)
        return float(min(axis_a, axis_b))
    except cv2.error:
        return 0.0


def warp_polygon(polygon_px: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """
    Polygon noktalarini homography matrisi ile yeni duzleme tasir.

    Args:
        polygon_px (np.ndarray): Orijinal piksel koordinatlarinda polygon.
        homography (np.ndarray): 3x3 perspektif donusum matrisi.

    Returns:
        np.ndarray: Perspektif donusumu uygulanmis polygon noktalari.
    """
    polygon_px = np.asarray(polygon_px, dtype=np.float32)
    warped = cv2.perspectiveTransform(polygon_px.reshape(1, -1, 2), homography)
    return warped.reshape(-1, 2).astype(np.float32)


def compute_pca_orientation(
    contour: np.ndarray,
) -> Tuple[Tuple[float, float], float, np.ndarray, np.ndarray]:
    """
    Konturun ana yonunu ve merkezini PCA ile hesaplar.

    Args:
        contour (np.ndarray): Kontur noktalari.

    Returns:
        Tuple: (merkez, aci_derece, birinci_eksen_vektoru, ikinci_eksen_vektoru)
    """
    pts = contour.reshape(-1, 2).astype(np.float64)

    if len(pts) < 5:
        x, y, w, h = cv2.boundingRect(contour)
        center = (x + w / 2.0, y + h / 2.0)
        angle_deg = 0.0
        e1 = np.array([1.0, 0.0], dtype=np.float64)
        e2 = np.array([0.0, 1.0], dtype=np.float64)
        return center, angle_deg, e1, e2

    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)

    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]

    e1 = eigvecs[:, 0]
    e2 = eigvecs[:, 1]
    angle_deg = math.degrees(math.atan2(e1[1], e1[0]))
    center = (float(mean[0]), float(mean[1]))

    return center, float(angle_deg), e1.astype(np.float64), e2.astype(np.float64)


def rotate_mask_keep_all(
    mask: np.ndarray, center: Tuple[float, float], angle_deg: float
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float]]:
    """
    Maskeyi verilen merkez etrafinda dondururken hicbir kismin kesilmemesini saglar.

    Args:
        mask (np.ndarray): Giris maskesi.
        center (Tuple[float, float]): Donme merkezi (x, y).
        angle_deg (float): Donme acisi (derece).

    Returns:
        Tuple: (dondurulmus_maske, donusum_matrisi, yeni_merkez)
    """
    h, w = mask.shape[:2]
    cx, cy = center

    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])

    new_w = int(math.ceil((h * sin) + (w * cos)))
    new_h = int(math.ceil((h * cos) + (w * sin)))

    M[0, 2] += (new_w / 2.0) - cx
    M[1, 2] += (new_h / 2.0) - cy

    rotated = cv2.warpAffine(mask, M, (new_w, new_h), flags=cv2.INTER_NEAREST)

    center_arr = np.array([[[cx, cy]]], dtype=np.float32)
    new_center = cv2.transform(center_arr, M)[0, 0]

    return rotated, M, (float(new_center[0]), float(new_center[1]))


def compute_robust_caliper_diameter_from_rotated_mask(
    rotated_mask: np.ndarray,
    config: MeasurementConfig,
) -> Tuple[float, float, int, int]:
    """
    Dondurulmus maskeden uzun eksen ve merkez bant tabanli saglam cap olcusu cikarir.

    Args:
        rotated_mask (np.ndarray): Dondurulmus ikili maske.
        config (MeasurementConfig): Yapilandirma parametreleri.

    Returns:
        Tuple: (major_length_px, robust_caliper_diameter_px, x_min, x_max)

    Raises:
        ValueError: Maskede on plan pikseli bulunamazsa veya cap hesaplanamazsa.
    """
    ys, xs = np.where(rotated_mask > 0)
    if xs.size == 0:
        raise ValueError("Dondurulmus maskede on plan pikseli bulunamadi.")

    x_min = int(xs.min())
    x_max = int(xs.max())
    major_length_px = float(x_max - x_min + 1)

    if major_length_px <= 0:
        raise ValueError("Major axis benzeri uzunluk hesaplanamadi.")

    x_center = 0.5 * (x_min + x_max)
    half_band = 0.5 * config.central_band_ratio * major_length_px

    central_cols = np.arange(x_min, x_max + 1)
    central_cols = central_cols[np.abs(central_cols - x_center) <= half_band]

    if central_cols.size < config.min_central_columns:
        central_cols = np.arange(x_min, x_max + 1)

    widths: List[float] = []
    for x in central_cols:
        ys_col = np.where(rotated_mask[:, int(x)] > 0)[0]
        if ys_col.size == 0:
            continue
        widths.append(float(ys_col.max() - ys_col.min() + 1))

    if not widths:
        raise ValueError("Merkez bantta cap benzeri genislik uretilemedi.")

    robust_caliper_diameter_px = float(
        np.median(np.asarray(widths, dtype=np.float64))
    )
    if robust_caliper_diameter_px <= 0:
        raise ValueError("Robust kumpas capi gecersiz hesaplandi.")

    return major_length_px, robust_caliper_diameter_px, x_min, x_max


def compute_alpha_eq_weight(aspect_ratio: float, ar_threshold: float) -> float:
    """
    Aspect ratio degerine gore equivalent diameter icin agirlik katsayisi hesaplar.

    Args:
        aspect_ratio (float): Uzunluk/genislik orani.
        ar_threshold (float): Esik degeri.

    Returns:
        float: 0 ile 1 arasinda alpha agirligi.
    """
    if ar_threshold <= 1.0:
        return 0.0
    alpha = (ar_threshold - aspect_ratio) / (ar_threshold - 1.0)
    return float(np.clip(alpha, 0.0, 1.0))


def normalize_scale_mode(scale_mode: str) -> str:
    """
    Olcek modunu standart hale getirir ve gecerli olup olmadigini kontrol eder.

    Args:
        scale_mode (str): Giris olcek modu.

    Returns:
        str: 'avg', 'long' veya 'short' biciminde normalize edilmis mod.

    Raises:
        ValueError: Gecersiz mod verilirse.
    """
    mode = str(scale_mode).strip().lower()
    if mode not in {"avg", "long", "short"}:
        raise ValueError(
            f"Gecersiz scale_mode: {scale_mode}. Beklenen: avg, long, short"
        )
    return mode


def get_scale_value_by_mode(box_scale_result: BoxScaleResult, scale_mode: str) -> float:
    """
    Secilen scale mode'a gore uygun mm/pixel degerini box scale sonucundan alir.

    Args:
        box_scale_result (BoxScaleResult): Kasa olcek sonucu.
        scale_mode (str): Olcek modu.

    Returns:
        float: Kullanilacak olcek degeri.
    """
    mode = normalize_scale_mode(scale_mode)
    if mode == "long":
        return float(box_scale_result.scale_long_mm_per_px)
    if mode == "short":
        return float(box_scale_result.scale_short_mm_per_px)
    return float(box_scale_result.scale_avg_mm_per_px)


# ---------------------------------------------------------------------------
# Perspektif Duzeltme
# ---------------------------------------------------------------------------

def compute_rectification_for_scale_mode(
    box_annotation: PolygonAnnotation,
    image_width: int,
    image_height: int,
    config: MeasurementConfig,
    scale_mode: str,
) -> Tuple[np.ndarray, int, int, float]:
    """
    Secilen olcek moduna gore kasa icin perspektif duzeltme matrisi ve hedef duzlem
    boyutlarini hesaplar.

    Args:
        box_annotation (PolygonAnnotation): Kasa annotation'i.
        image_width (int): Goruntu genisligi.
        image_height (int): Goruntu yuksekligi.
        config (MeasurementConfig): Yapilandirma.
        scale_mode (str): Olcek modu.

    Returns:
        Tuple: (homography_matrisi, cikti_genisligi, cikti_yuksekligi, olcek_degeri)
    """
    polygon_px = denormalize_polygon_float(
        box_annotation.points_norm, image_width, image_height
    )

    src, _ = extract_box_quad_from_polygon(polygon_px, config)

    base_box = compute_box_scale_from_annotation(
        box_annotation, image_width, image_height, config
    )
    scale_mm_per_px = get_scale_value_by_mode(base_box, scale_mode)

    out_w = max(int(round(config.box_long_mm / scale_mm_per_px)), 2)
    out_h = max(int(round(config.box_short_mm / scale_mm_per_px)), 2)

    width_top = float(np.linalg.norm(src[1] - src[0]))
    width_bottom = float(np.linalg.norm(src[2] - src[3]))
    height_right = float(np.linalg.norm(src[2] - src[1]))
    height_left = float(np.linalg.norm(src[3] - src[0]))

    mean_width = 0.5 * (width_top + width_bottom)
    mean_height = 0.5 * (height_right + height_left)

    if mean_width >= mean_height:
        dst = np.array(
            [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
            dtype=np.float32,
        )
    else:
        dst = np.array(
            [[0, 0], [out_h - 1, 0], [out_h - 1, out_w - 1], [0, out_w - 1]],
            dtype=np.float32,
        )
        out_w, out_h = out_h, out_w

    H = cv2.getPerspectiveTransform(src, dst)
    return H, out_w, out_h, float(scale_mm_per_px)


# ---------------------------------------------------------------------------
# Kasa Olcek Hesabi
# ---------------------------------------------------------------------------

def compute_box_scale_from_annotation(
    box_annotation: PolygonAnnotation,
    image_width: int,
    image_height: int,
    config: MeasurementConfig,
) -> BoxScaleResult:
    """
    Kasa annotation'indan uzun, kisa ve ortalama mm/pixel olceklerini hesaplar
    ve guvenilirligini degerlendirir. Quad kose cikarma ile daha stabil olcek uretir.

    Args:
        box_annotation (PolygonAnnotation): Tespit edilen kasa segmenti.
        image_width (int): Mevcut goruntu genisligi.
        image_height (int): Mevcut goruntu yuksekligi.
        config (MeasurementConfig): Donanim ve fiziksel standartlar.

    Returns:
        BoxScaleResult: Ayrintili olcek hesaplamalari ve guvenilirlik bayragi.
    """
    polygon_px = denormalize_polygon_float(
        box_annotation.points_norm, image_width, image_height
    )

    # Kasa polygonundan mumkunse gercek 4 kose cikarir.
    src, quad_source = extract_box_quad_from_polygon(polygon_px, config)

    # Karsilikli kenar uzunluklarini olcer.
    width_top = float(np.linalg.norm(src[1] - src[0]))
    width_bottom = float(np.linalg.norm(src[2] - src[3]))
    height_right = float(np.linalg.norm(src[2] - src[1]))
    height_left = float(np.linalg.norm(src[3] - src[0]))

    # Ust-alt ve sag-sol kenar ciftlerini ortalama alarak daha stabil hale getirir.
    mean_width = 0.5 * (width_top + width_bottom)
    mean_height = 0.5 * (height_right + height_left)

    # Uzun ve kisa kenari piksel cinsinden belirler.
    long_px = float(max(mean_width, mean_height))
    short_px = float(min(mean_width, mean_height))

    # Eger quad koseleri cokmusse guvenli fallback olarak minAreaRect olcusune don.
    if (
        not np.isfinite(long_px) or not np.isfinite(short_px)
        or long_px <= 0 or short_px <= 0
    ):
        rect = cv2.minAreaRect(polygon_px.astype(np.float32))
        (_, _), (w_rect, h_rect), _ = rect
        long_px = float(max(w_rect, h_rect))
        short_px = float(min(w_rect, h_rect))
        src = order_quad_points(cv2.boxPoints(rect).astype(np.float32))
        quad_source = "min_area_rect_forced_fallback"

    if long_px <= 0 or short_px <= 0:
        raise ValueError("Kasa icin gecerli quad boyutu hesaplanamadi.")

    # Uzun, kisa ve ortalama olcekleri hesaplar.
    scale_long = config.box_long_mm / long_px
    scale_short = config.box_short_mm / short_px
    scale_avg = (scale_long + scale_short) / 2.0

    # Olcek tutarsizligini ve oran hatasini hesaplar.
    scale_discrepancy_pct = (
        safe_divide(abs(scale_long - scale_short), scale_avg, 0.0) * 100.0
    )

    box_ar_true = config.box_long_mm / config.box_short_mm
    box_ar_measured = safe_divide(long_px, short_px, 0.0)
    box_ar_error_pct = (
        safe_divide(abs(box_ar_measured - box_ar_true), box_ar_true, 0.0) * 100.0
    )

    is_reliable = (
        scale_discrepancy_pct <= config.max_scale_discrepancy_pct
        and box_ar_error_pct <= config.max_box_ar_error_pct
    )

    # Hedef metrik duzlem boyutlarini olusturur.
    out_long_px = int(round(config.box_long_mm * config.rectified_px_per_mm))
    out_short_px = int(round(config.box_short_mm * config.rectified_px_per_mm))
    out_long_px = max(out_long_px, 2)
    out_short_px = max(out_short_px, 2)

    # Kaynak quad'in baskin yonune gore hedef koseleri kurar.
    if mean_width >= mean_height:
        dst = np.array(
            [
                [0, 0],
                [out_long_px - 1, 0],
                [out_long_px - 1, out_short_px - 1],
                [0, out_short_px - 1],
            ],
            dtype=np.float32,
        )
        rectified_width_px = out_long_px
        rectified_height_px = out_short_px
    else:
        dst = np.array(
            [
                [0, 0],
                [out_short_px - 1, 0],
                [out_short_px - 1, out_long_px - 1],
                [0, out_long_px - 1],
            ],
            dtype=np.float32,
        )
        rectified_width_px = out_short_px
        rectified_height_px = out_long_px

    # Homography matrisini hesaplar.
    H = cv2.getPerspectiveTransform(src, dst)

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
        scale_source=f"box_quad_rectified::{quad_source}",
        rectified_width_px=rectified_width_px,
        rectified_height_px=rectified_height_px,
        rectified_scale_mm_per_px=1.0 / float(config.rectified_px_per_mm),
        homography_matrix=H.astype(float).tolist(),
        used_perspective_rectification=True,
        selected_scale_mode=normalize_scale_mode(config.scale_mode),
    )


# ---------------------------------------------------------------------------
# Tek Elma Olcumu
# ---------------------------------------------------------------------------

def measure_single_apple_from_polygon(
    apple_polygon_px: np.ndarray,
    apple_index: int,
    canvas_shape: Tuple[int, int, int],
    scale_mm_per_px: float,
    scale_source: str,
    config: MeasurementConfig,
    measurement_mode: str,
) -> AppleMeasurement:
    """
    Tek bir elma polygonu uzerinden maske, kontur, eksen ve boyut olcumlerini hesaplar.

    Gelismis akis: PCA yonelim -> dondurulmus maske -> robust caliper ->
    3-yontem medyan fuzyonu (robust caliper + ellipse minor + equivalent diameter)

    Args:
        apple_polygon_px (np.ndarray): Piksel koordinatlarinda elma polygonu.
        apple_index (int): Elma sira numarasi.
        canvas_shape (Tuple): Tuval boyutu (h, w, c).
        scale_mm_per_px (float): mm/piksel donusum katsayisi.
        scale_source (str): Olcek kaynagi aciklamasi.
        config (MeasurementConfig): Yapilandirma parametreleri.
        measurement_mode (str): Olcum modu aciklamasi.

    Returns:
        AppleMeasurement: Elmaya ait tum olcum sonuclari.

    Raises:
        ValueError: Elma maskesi cok kucukse.
    """
    # Elma polygonunu goruntu boyutunda ikili maskeye donusturur.
    raw_mask = polygon_to_mask(apple_polygon_px, canvas_shape)

    # Maskeyi morfolojik islemlerle temizleyerek daha duzgun hale getirir.
    mask = clean_binary_mask(raw_mask, config)

    # Temiz maskeden elmanin dis konturunu cikarir.
    contour = contour_from_mask(mask)

    # Konturun kapladigi alani piksel cinsinden hesaplar.
    area_px = float(cv2.contourArea(contour))

    # Alan cok kucukse bunun guvenilir bir elma maskesi olmadigini kabul edip hata verir.
    if area_px < config.min_mask_area_px:
        raise ValueError(f"Elma maskesi cok kucuk: area_px={area_px:.2f}")

    # Konturun cevre uzunlugunu piksel cinsinden hesaplar.
    perimeter_px = float(cv2.arcLength(contour, True))

    # Seklin daireye ne kadar benzerligini olcen circularity degerini hesaplar.
    circularity = compute_circularity(area_px, perimeter_px)

    # Alana esdeger dairenin capini hesaplar.
    equivalent_diameter_px = compute_equivalent_diameter(area_px)

    # Elmanin ana yonunu ve merkezini PCA ile bulur.
    center, angle_deg, _, _ = compute_pca_orientation(contour)

    # Elmayi ana ekseni yatay olacak sekilde dondurur.
    rotated_mask, _, _ = rotate_mask_keep_all(mask, center, -angle_deg)

    # Dondurulmus maskeden uzun eksen ve saglam cap benzeri genislik olcusunu hesaplar.
    pca_major_length_px, robust_caliper_diameter_px, _, _ = (
        compute_robust_caliper_diameter_from_rotated_mask(rotated_mask, config)
    )

    # Kontura elips uydurarak ikinci bir kisa eksen tahmini uretir.
    ellipse_minor_axis_px = compute_ellipse_minor_axis_from_contour(contour)
    if ellipse_minor_axis_px <= 0:
        ellipse_minor_axis_px = equivalent_diameter_px

    # Eski akistaki aspect ratio ve alpha alanlarini korumak icin hesaplanir.
    aspect_ratio = safe_divide(pca_major_length_px, robust_caliper_diameter_px, 1.0)
    alpha_eq = compute_alpha_eq_weight(aspect_ratio, config.ar_threshold)
    alpha_rc = 1.0 - alpha_eq

    # Uc ayri cap tahminini bir araya getirir ve medyan ile saglam nihai boyut secer.
    fused_candidates = np.asarray(
        [
            robust_caliper_diameter_px,
            ellipse_minor_axis_px,
            equivalent_diameter_px,
        ],
        dtype=np.float64,
    )
    recommended_size_px = float(np.median(fused_candidates))

    # Nihai piksel boyutunu mm/pixel olcegi ile carparak milimetreye cevirir.
    recommended_size_mm = recommended_size_px * scale_mm_per_px

    # Kontur momentlerinden agirlik merkezini hesaplar.
    M = cv2.moments(contour)

    if abs(M["m00"]) > 1e-12:
        cx = float(M["m10"] / M["m00"])
        cy = float(M["m01"] / M["m00"])
    else:
        cx, cy = center

    # Konturu saran eksenlere paralel bounding box'i hesaplar.
    x, y, w, h = cv2.boundingRect(contour)

    return AppleMeasurement(
        apple_index=apple_index,
        contour_points=int(len(contour)),
        area_px=area_px,
        perimeter_px=perimeter_px,
        center_x_px=cx,
        center_y_px=cy,
        angle_deg=float(angle_deg),
        major_axis_px=float(pca_major_length_px),
        minor_axis_px=float(recommended_size_px),
        pca_major_length_px=float(pca_major_length_px),
        robust_caliper_diameter_px=float(robust_caliper_diameter_px),
        equivalent_diameter_px=float(equivalent_diameter_px),
        ellipse_minor_axis_px=float(ellipse_minor_axis_px),
        aspect_ratio=float(aspect_ratio),
        alpha_eq_weight=float(alpha_eq),
        alpha_rc_weight=float(alpha_rc),
        circularity=float(circularity),
        recommended_size_px=float(recommended_size_px),
        scale_mm_per_px=float(scale_mm_per_px),
        recommended_size_mm=float(recommended_size_mm),
        scale_source=scale_source,
        measurement_mode=measurement_mode,
        selected_scale_mode=normalize_scale_mode(config.scale_mode),
        selected_scale_mm_per_px=float(scale_mm_per_px),
        size_mm_long_scale=float(recommended_size_mm),
        size_mm_short_scale=float(recommended_size_mm),
        size_mm_avg_scale=float(recommended_size_mm),
        bbox_x1=int(x),
        bbox_y1=int(y),
        bbox_x2=int(x + w),
        bbox_y2=int(y + h),
    )


# ---------------------------------------------------------------------------
# Goruntu Isleme (Ana Pipeline)
# ---------------------------------------------------------------------------

def process_image_with_annotations(
    image: np.ndarray,
    annotations: Sequence[PolygonAnnotation],
    image_path: Optional[Union[str, Path]] = None,
    txt_path: Optional[Union[str, Path]] = None,
    config: Optional[MeasurementConfig] = None,
) -> MeasurementResult:
    """
    Goruntu ve annotation listesini kullanarak kasa olcegini, perspektif duzeltmeyi
    ve tum elma olcumlerini uretir.

    Args:
        image (np.ndarray): BGR formatinda goruntu.
        annotations (Sequence[PolygonAnnotation]): Annotation listesi.
        image_path (Optional): Goruntu dosya yolu.
        txt_path (Optional): TXT dosya yolu.
        config (Optional[MeasurementConfig]): Yapilandirma.

    Returns:
        MeasurementResult: Goruntuye ait genel olcum ozeti.
    """
    config = config or MeasurementConfig()
    config.scale_mode = normalize_scale_mode(config.scale_mode)

    h, w = image.shape[:2]

    # Annotation'lar icinden kasa sinifina ait en buyuk polygonu secer.
    box_ann = select_largest_annotation(annotations, config.box_class_id, w, h)

    box_scale_result: Optional[BoxScaleResult] = None

    if box_ann is not None:
        # Kasa polygonundan uzun, kisa ve ortalama olcekleri hesaplar.
        box_scale_result = compute_box_scale_from_annotation(box_ann, w, h, config)
        box_scale_result.selected_scale_mode = config.scale_mode

        # Her olcek modu icin ayri homography ve cikti boyutlarini tutacak sozluk olusturur.
        mode_rectification: Dict[str, Tuple[np.ndarray, int, int, float]] = {}

        for mode in ("long", "short", "avg"):
            mode_rectification[mode] = compute_rectification_for_scale_mode(
                box_annotation=box_ann,
                image_width=w,
                image_height=h,
                config=config,
                scale_mode=mode,
            )

        # Kullanicinin sectigi aktif moda ait homography ve olcek bilgisini alir.
        selected_H, selected_w, selected_h, selected_scale = mode_rectification[
            config.scale_mode
        ]

        box_scale_result.homography_matrix = (
            np.asarray(selected_H, dtype=np.float32).astype(float).tolist()
        )
        box_scale_result.rectified_width_px = int(selected_w)
        box_scale_result.rectified_height_px = int(selected_h)
        box_scale_result.rectified_scale_mm_per_px = float(selected_scale)

        scale_source = f"perspective_rectified_{config.scale_mode}_scale"
        measurement_mode = "homography_pca_robust_caliper_fusion"
    else:
        mode_rectification = {}
        selected_H = None
        selected_w = w
        selected_h = h
        selected_scale = float(config.fallback_scale_mm_per_px)
        scale_source = "fallback_scale_no_box"
        measurement_mode = "fallback_pca_robust_caliper_fusion"

    apple_measurements: List[AppleMeasurement] = []

    apple_annotations = [
        ann for ann in annotations if ann.class_id == config.apple_class_id
    ]

    for idx, ann in enumerate(apple_annotations, start=1):
        try:
            apple_polygon_px = denormalize_polygon_float(ann.points_norm, w, h)

            if box_ann is not None:
                mode_results: Dict[str, AppleMeasurement] = {}

                for mode in ("long", "short", "avg"):
                    H_mode, out_w_mode, out_h_mode, scale_mode_value = (
                        mode_rectification[mode]
                    )

                    if config.disable_apple_warp_for_debug:
                        test_polygon = apple_polygon_px
                        test_canvas_shape = image.shape
                        test_scale_source = f"box_scale_no_apple_warp_{mode}"
                        test_measurement_mode = "box_scale_no_apple_warp_test"
                    else:
                        test_polygon = warp_polygon(apple_polygon_px, H_mode)
                        test_canvas_shape = (out_h_mode, out_w_mode, 3)
                        test_scale_source = f"perspective_rectified_{mode}_scale"
                        test_measurement_mode = measurement_mode

                    mode_results[mode] = measure_single_apple_from_polygon(
                        apple_polygon_px=test_polygon,
                        apple_index=idx,
                        canvas_shape=test_canvas_shape,
                        scale_mm_per_px=scale_mode_value,
                        scale_source=test_scale_source,
                        config=config,
                        measurement_mode=test_measurement_mode,
                    )

                selected_measurement = mode_results[config.scale_mode]
                selected_measurement.selected_scale_mode = config.scale_mode
                selected_measurement.selected_scale_mm_per_px = float(selected_scale)
                selected_measurement.scale_mm_per_px = float(selected_scale)
                selected_measurement.scale_source = scale_source

                selected_measurement.recommended_size_mm = float(
                    mode_results[config.scale_mode].recommended_size_mm
                )
                selected_measurement.size_mm_long_scale = float(
                    mode_results["long"].recommended_size_mm
                )
                selected_measurement.size_mm_short_scale = float(
                    mode_results["short"].recommended_size_mm
                )
                selected_measurement.size_mm_avg_scale = float(
                    mode_results["avg"].recommended_size_mm
                )

                apple_measurements.append(selected_measurement)
            else:
                fallback_measurement = measure_single_apple_from_polygon(
                    apple_polygon_px=apple_polygon_px,
                    apple_index=idx,
                    canvas_shape=image.shape,
                    scale_mm_per_px=selected_scale,
                    scale_source=scale_source,
                    config=config,
                    measurement_mode=measurement_mode,
                )

                fallback_measurement.selected_scale_mode = config.scale_mode
                fallback_measurement.selected_scale_mm_per_px = float(selected_scale)
                fallback_measurement.size_mm_long_scale = float(
                    fallback_measurement.recommended_size_mm
                )
                fallback_measurement.size_mm_short_scale = float(
                    fallback_measurement.recommended_size_mm
                )
                fallback_measurement.size_mm_avg_scale = float(
                    fallback_measurement.recommended_size_mm
                )

                apple_measurements.append(fallback_measurement)

        except Exception:
            continue

    return MeasurementResult(
        image_path=str(image_path) if image_path is not None else None,
        txt_path=str(txt_path) if txt_path is not None else None,
        image_width=w,
        image_height=h,
        config=asdict(config),
        box_scale=asdict(box_scale_result) if box_scale_result is not None else None,
        apple_count=len(apple_measurements),
        apples=[asdict(m) for m in apple_measurements],
    )


# ---------------------------------------------------------------------------
# Arayuz Entegrasyonu (UI Predictions)
# ---------------------------------------------------------------------------

def build_annotations_from_ui_predictions(
    predictions: Sequence[Mapping[str, Any]],
    image_width: int,
    image_height: int,
) -> List[PolygonAnnotation]:
    """
    Arayuzden gelen polygon tahminlerini standart annotation yapisina donusturur.

    Args:
        predictions (Sequence): UI'dan gelen tahmin listesi.
        image_width (int): Goruntu genisligi.
        image_height (int): Goruntu yuksekligi.

    Returns:
        List[PolygonAnnotation]: Normalize polygon iceren annotation listesi.
    """
    annotations: List[PolygonAnnotation] = []

    for idx, pred in enumerate(predictions, start=1):
        if "class_id" not in pred or "points" not in pred:
            raise KeyError(f"Prediction #{idx} icinde gerekli alanlar yok.")

        class_id = int(pred["class_id"])
        points = np.asarray(pred["points"], dtype=np.float32)
        normalized = bool(pred.get("normalized", True))

        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError(
                f"Prediction #{idx} polygonu en az 3 noktadan olusmaludir."
            )

        if normalized:
            points_norm = points.copy()
            if np.any(points_norm < 0.0) or np.any(points_norm > 1.0):
                raise ValueError(
                    f"Prediction #{idx} normalize polygonu [0,1] araliginda degil."
                )
        else:
            if image_width <= 0 or image_height <= 0:
                raise ValueError(
                    "Pixel koordinatlarini normalize etmek icin goruntu boyutlari pozitif olmalidir."
                )
            points_norm = points.copy()
            points_norm[:, 0] /= float(image_width)
            points_norm[:, 1] /= float(image_height)

        annotations.append(
            PolygonAnnotation(class_id=class_id, points_norm=points_norm)
        )

    return annotations


def process_image_and_ui_predictions(
    image: np.ndarray,
    predictions: Sequence[Mapping[str, Any]],
    config: Optional[MeasurementConfig] = None,
) -> MeasurementResult:
    """
    Goruntu ve arayuzden gelen tahminleri kullanarak ana olcum surecini calistirir.

    Args:
        image (np.ndarray): BGR formatinda goruntu.
        predictions (Sequence): UI tahminleri.
        config (Optional[MeasurementConfig]): Yapilandirma.

    Returns:
        MeasurementResult: Olcum sonuclari.
    """
    config = config or MeasurementConfig()
    h, w = image.shape[:2]
    annotations = build_annotations_from_ui_predictions(predictions, w, h)
    return process_image_with_annotations(
        image, annotations, image_path=None, txt_path=None, config=config
    )


# ---------------------------------------------------------------------------
# Dosya Kaydediciler
# ---------------------------------------------------------------------------

def save_result_as_json(
    result: MeasurementResult, output_path: Union[str, Path]
) -> None:
    """
    Olcum sonucunu JSON dosyasi olarak kaydeder.

    Args:
        result (MeasurementResult): Olcum sonucu.
        output_path (Union[str, Path]): Cikti dosya yolu.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(result), f, ensure_ascii=False, indent=2)


def save_result_as_csv(
    result: MeasurementResult, output_path: Union[str, Path]
) -> None:
    """
    Olcum sonucunu goruntu ve elma bazli metriklerle CSV dosyasina kaydeder.

    Args:
        result (MeasurementResult): Olcum sonucu.
        output_path (Union[str, Path]): Cikti dosya yolu.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    box = result.box_scale or {}

    base = {
        "image_path": result.image_path,
        "txt_path": result.txt_path,
        "image_width": result.image_width,
        "image_height": result.image_height,
        "scale_source": box.get("scale_source"),
        "box_long_px": box.get("box_long_px"),
        "box_short_px": box.get("box_short_px"),
        "box_ar_true": box.get("box_ar_true"),
        "box_ar_measured": box.get("box_ar_measured"),
        "box_ar_error_pct": box.get("box_ar_error_pct"),
        "scale_long_mm_per_px": box.get("scale_long_mm_per_px"),
        "scale_short_mm_per_px": box.get("scale_short_mm_per_px"),
        "scale_avg_mm_per_px": box.get("scale_avg_mm_per_px"),
        "scale_discrepancy_pct": box.get("scale_discrepancy_pct"),
        "rectified_width_px": box.get("rectified_width_px"),
        "rectified_height_px": box.get("rectified_height_px"),
        "rectified_scale_mm_per_px": box.get("rectified_scale_mm_per_px"),
        "used_perspective_rectification": box.get("used_perspective_rectification"),
        "selected_scale_mode": box.get("selected_scale_mode"),
    }

    rows: List[Dict[str, Any]] = []
    for apple in result.apples:
        row = dict(base)
        row.update(
            {
                "apple_index": apple.get("apple_index"),
                "measurement_mode": apple.get("measurement_mode"),
                "center_x_px": apple.get("center_x_px"),
                "center_y_px": apple.get("center_y_px"),
                "angle_deg": apple.get("angle_deg"),
                "area_px": apple.get("area_px"),
                "perimeter_px": apple.get("perimeter_px"),
                "pca_major_length_px": apple.get("pca_major_length_px"),
                "robust_caliper_diameter_px": apple.get("robust_caliper_diameter_px"),
                "equivalent_diameter_px": apple.get("equivalent_diameter_px"),
                "ellipse_minor_axis_px": apple.get("ellipse_minor_axis_px"),
                "aspect_ratio": apple.get("aspect_ratio"),
                "alpha_eq_weight": apple.get("alpha_eq_weight"),
                "alpha_rc_weight": apple.get("alpha_rc_weight"),
                "recommended_size_px": apple.get("recommended_size_px"),
                "scale_mm_per_px": apple.get("scale_mm_per_px"),
                "selected_scale_mode": apple.get("selected_scale_mode"),
                "selected_scale_mm_per_px": apple.get("selected_scale_mm_per_px"),
                "recommended_size_mm": apple.get("recommended_size_mm"),
                "size_mm_long_scale": apple.get("size_mm_long_scale"),
                "size_mm_short_scale": apple.get("size_mm_short_scale"),
                "size_mm_avg_scale": apple.get("size_mm_avg_scale"),
                "bbox_x1": apple.get("bbox_x1"),
                "bbox_y1": apple.get("bbox_y1"),
                "bbox_x2": apple.get("bbox_x2"),
                "bbox_y2": apple.get("bbox_y2"),
            }
        )
        rows.append(row)

    if not rows:
        rows = [base]

    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Dogrulama Araclari
# ---------------------------------------------------------------------------

def validate_external_scales_on_box(
    box_annotation: PolygonAnnotation,
    image_width: int,
    image_height: int,
    config: MeasurementConfig,
    scale_avg_mm_per_px: Optional[float] = None,
    scale_short_mm_per_px: Optional[float] = None,
    scale_long_mm_per_px: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Disaridan verilen olcek degerlerinin kasa uzerinde ne kadar dogru calistigini dogrular.

    Args:
        box_annotation (PolygonAnnotation): Kasa annotation'i.
        image_width (int): Goruntu genisligi.
        image_height (int): Goruntu yuksekligi.
        config (MeasurementConfig): Yapilandirma.
        scale_avg_mm_per_px (Optional[float]): Dis ortalama olcek.
        scale_short_mm_per_px (Optional[float]): Dis kisa kenar olcegi.
        scale_long_mm_per_px (Optional[float]): Dis uzun kenar olcegi.

    Returns:
        Dict[str, Any]: Olcek, oran ve hata metriklerini iceren sozluk.
    """
    polygon_px = denormalize_polygon_float(
        box_annotation.points_norm, image_width, image_height
    )

    src, quad_source = extract_box_quad_from_polygon(polygon_px, config)

    width_top = float(np.linalg.norm(src[1] - src[0]))
    width_bottom = float(np.linalg.norm(src[2] - src[3]))
    height_right = float(np.linalg.norm(src[2] - src[1]))
    height_left = float(np.linalg.norm(src[3] - src[0]))

    mean_width = 0.5 * (width_top + width_bottom)
    mean_height = 0.5 * (height_right + height_left)

    long_px = float(max(mean_width, mean_height))
    short_px = float(min(mean_width, mean_height))

    if long_px <= 0 or short_px <= 0:
        raise ValueError("Kasa icin gecerli quad boyutu hesaplanamadi.")

    true_ratio = safe_divide(config.box_long_mm, config.box_short_mm, 0.0)
    box_ar_true = true_ratio
    box_ar_measured = safe_divide(long_px, short_px, 0.0)
    box_ar_error_pct = (
        safe_divide(abs(box_ar_measured - box_ar_true), box_ar_true, 0.0) * 100.0
    )

    intrinsic_scale_long = config.box_long_mm / long_px
    intrinsic_scale_short = config.box_short_mm / short_px
    intrinsic_scale_avg = (intrinsic_scale_long + intrinsic_scale_short) / 2.0

    intrinsic_scale_discrepancy_pct = (
        safe_divide(
            abs(intrinsic_scale_long - intrinsic_scale_short),
            intrinsic_scale_avg,
            0.0,
        )
        * 100.0
    )

    def build_scale_result(scale_value: Optional[float]) -> Dict[str, Any]:
        if scale_value is None:
            return {
                "scale_mm_per_px": None,
                "estimated_long_mm": None,
                "estimated_short_mm": None,
                "estimated_ratio": None,
                "true_ratio": float(true_ratio),
                "ratio_diff": None,
                "ratio_error_pct": None,
                "long_error_pct": None,
                "short_error_pct": None,
                "mean_edge_error_pct": None,
            }

        estimated_long_mm = long_px * scale_value
        estimated_short_mm = short_px * scale_value
        estimated_ratio = safe_divide(estimated_long_mm, estimated_short_mm, 0.0)
        ratio_diff = estimated_ratio - true_ratio
        ratio_error_pct = safe_divide(abs(ratio_diff), true_ratio, 0.0) * 100.0

        long_error_pct = (
            safe_divide(
                abs(estimated_long_mm - config.box_long_mm), config.box_long_mm, 0.0
            )
            * 100.0
        )
        short_error_pct = (
            safe_divide(
                abs(estimated_short_mm - config.box_short_mm), config.box_short_mm, 0.0
            )
            * 100.0
        )
        mean_edge_error_pct = 0.5 * (long_error_pct + short_error_pct)

        return {
            "scale_mm_per_px": float(scale_value),
            "estimated_long_mm": float(estimated_long_mm),
            "estimated_short_mm": float(estimated_short_mm),
            "estimated_ratio": float(estimated_ratio),
            "true_ratio": float(true_ratio),
            "ratio_diff": float(ratio_diff),
            "ratio_error_pct": float(ratio_error_pct),
            "long_error_pct": float(long_error_pct),
            "short_error_pct": float(short_error_pct),
            "mean_edge_error_pct": float(mean_edge_error_pct),
        }

    long_result = build_scale_result(scale_long_mm_per_px)
    short_result = build_scale_result(scale_short_mm_per_px)
    avg_result = build_scale_result(scale_avg_mm_per_px)

    def pct_diff(
        external_scale: Optional[float], intrinsic_scale: float
    ) -> Optional[float]:
        if external_scale is None:
            return None
        return (
            safe_divide(abs(external_scale - intrinsic_scale), intrinsic_scale, 0.0)
            * 100.0
        )

    if scale_long_mm_per_px is not None and scale_short_mm_per_px is not None:
        mixed_estimated_long_mm = long_px * scale_long_mm_per_px
        mixed_estimated_short_mm = short_px * scale_short_mm_per_px
        mixed_estimated_ratio = safe_divide(
            mixed_estimated_long_mm, mixed_estimated_short_mm, 0.0
        )
        mixed_ratio_diff = mixed_estimated_ratio - true_ratio
        mixed_ratio_error_pct = (
            safe_divide(abs(mixed_ratio_diff), true_ratio, 0.0) * 100.0
        )
        mixed_long_error_pct = (
            safe_divide(
                abs(mixed_estimated_long_mm - config.box_long_mm),
                config.box_long_mm,
                0.0,
            )
            * 100.0
        )
        mixed_short_error_pct = (
            safe_divide(
                abs(mixed_estimated_short_mm - config.box_short_mm),
                config.box_short_mm,
                0.0,
            )
            * 100.0
        )
        mixed_mean_edge_error_pct = 0.5 * (mixed_long_error_pct + mixed_short_error_pct)
    else:
        mixed_estimated_long_mm = None
        mixed_estimated_short_mm = None
        mixed_estimated_ratio = None
        mixed_ratio_diff = None
        mixed_ratio_error_pct = None
        mixed_long_error_pct = None
        mixed_short_error_pct = None
        mixed_mean_edge_error_pct = None

    return {
        "image_width": image_width,
        "image_height": image_height,
        "box_long_px": float(long_px),
        "box_short_px": float(short_px),
        "box_ar_true": float(box_ar_true),
        "box_ar_measured": float(box_ar_measured),
        "box_ar_error_pct": float(box_ar_error_pct),
        "quad_source": quad_source,
        "intrinsic_scale_long_mm_per_px": float(intrinsic_scale_long),
        "intrinsic_scale_short_mm_per_px": float(intrinsic_scale_short),
        "intrinsic_scale_avg_mm_per_px": float(intrinsic_scale_avg),
        "intrinsic_scale_discrepancy_pct": float(intrinsic_scale_discrepancy_pct),
        "input_scale_long_mm_per_px": (
            float(scale_long_mm_per_px) if scale_long_mm_per_px is not None else None
        ),
        "input_scale_short_mm_per_px": (
            float(scale_short_mm_per_px) if scale_short_mm_per_px is not None else None
        ),
        "input_scale_avg_mm_per_px": (
            float(scale_avg_mm_per_px) if scale_avg_mm_per_px is not None else None
        ),
        "long_scale_transfer_diff_pct": pct_diff(
            scale_long_mm_per_px, intrinsic_scale_long
        ),
        "short_scale_transfer_diff_pct": pct_diff(
            scale_short_mm_per_px, intrinsic_scale_short
        ),
        "avg_scale_transfer_diff_pct": pct_diff(
            scale_avg_mm_per_px, intrinsic_scale_avg
        ),
        "long_scale_result": long_result,
        "short_scale_result": short_result,
        "avg_scale_result": avg_result,
        "mixed_true_ratio": float(true_ratio),
        "mixed_estimated_long_mm_from_long_scale": (
            float(mixed_estimated_long_mm)
            if mixed_estimated_long_mm is not None
            else None
        ),
        "mixed_estimated_short_mm_from_short_scale": (
            float(mixed_estimated_short_mm)
            if mixed_estimated_short_mm is not None
            else None
        ),
        "mixed_estimated_ratio": (
            float(mixed_estimated_ratio) if mixed_estimated_ratio is not None else None
        ),
        "mixed_ratio_diff": (
            float(mixed_ratio_diff) if mixed_ratio_diff is not None else None
        ),
        "mixed_ratio_error_pct": (
            float(mixed_ratio_error_pct) if mixed_ratio_error_pct is not None else None
        ),
        "mixed_long_error_pct": (
            float(mixed_long_error_pct) if mixed_long_error_pct is not None else None
        ),
        "mixed_short_error_pct": (
            float(mixed_short_error_pct) if mixed_short_error_pct is not None else None
        ),
        "mixed_mean_edge_error_pct": (
            float(mixed_mean_edge_error_pct)
            if mixed_mean_edge_error_pct is not None
            else None
        ),
    }


def save_validation_result_as_json(
    validation_result: Mapping[str, Any], output_path: Union[str, Path]
) -> None:
    """
    Olcek dogrulama sonucunu JSON dosyasi olarak kaydeder.

    Args:
        validation_result (Mapping[str, Any]): Dogrulama sonucu.
        output_path (Union[str, Path]): Cikti dosya yolu.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(dict(validation_result), f, ensure_ascii=False, indent=2)


def save_validation_result_as_csv(
    validation_result: Mapping[str, Any], output_path: Union[str, Path]
) -> None:
    """
    Olcek dogrulama sonucunu tek satirlik CSV ozeti olarak kaydeder.

    Args:
        validation_result (Mapping[str, Any]): Dogrulama sonucu.
        output_path (Union[str, Path]): Cikti dosya yolu.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    long_result = validation_result.get("long_scale_result") or {}
    short_result = validation_result.get("short_scale_result") or {}
    avg_result = validation_result.get("avg_scale_result") or {}

    row = {
        "image_width": validation_result.get("image_width"),
        "image_height": validation_result.get("image_height"),
        "box_long_px": validation_result.get("box_long_px"),
        "box_short_px": validation_result.get("box_short_px"),
        "box_ar_true": validation_result.get("box_ar_true"),
        "box_ar_measured": validation_result.get("box_ar_measured"),
        "box_ar_error_pct": validation_result.get("box_ar_error_pct"),
        "intrinsic_scale_long_mm_per_px": validation_result.get("intrinsic_scale_long_mm_per_px"),
        "intrinsic_scale_short_mm_per_px": validation_result.get("intrinsic_scale_short_mm_per_px"),
        "intrinsic_scale_avg_mm_per_px": validation_result.get("intrinsic_scale_avg_mm_per_px"),
        "intrinsic_scale_discrepancy_pct": validation_result.get("intrinsic_scale_discrepancy_pct"),
        "input_scale_long_mm_per_px": validation_result.get("input_scale_long_mm_per_px"),
        "input_scale_short_mm_per_px": validation_result.get("input_scale_short_mm_per_px"),
        "input_scale_avg_mm_per_px": validation_result.get("input_scale_avg_mm_per_px"),
        "long_scale_transfer_diff_pct": validation_result.get("long_scale_transfer_diff_pct"),
        "short_scale_transfer_diff_pct": validation_result.get("short_scale_transfer_diff_pct"),
        "avg_scale_transfer_diff_pct": validation_result.get("avg_scale_transfer_diff_pct"),
        "true_ratio_mm": validation_result.get("box_ar_true"),
        "long_scale_estimated_long_mm": long_result.get("estimated_long_mm"),
        "long_scale_estimated_short_mm": long_result.get("estimated_short_mm"),
        "long_scale_estimated_ratio": long_result.get("estimated_ratio"),
        "long_scale_ratio_diff": long_result.get("ratio_diff"),
        "long_scale_ratio_error_pct": long_result.get("ratio_error_pct"),
        "long_scale_long_error_pct": long_result.get("long_error_pct"),
        "long_scale_short_error_pct": long_result.get("short_error_pct"),
        "long_scale_mean_edge_error_pct": long_result.get("mean_edge_error_pct"),
        "short_scale_estimated_long_mm": short_result.get("estimated_long_mm"),
        "short_scale_estimated_short_mm": short_result.get("estimated_short_mm"),
        "short_scale_estimated_ratio": short_result.get("estimated_ratio"),
        "short_scale_ratio_diff": short_result.get("ratio_diff"),
        "short_scale_ratio_error_pct": short_result.get("ratio_error_pct"),
        "short_scale_long_error_pct": short_result.get("long_error_pct"),
        "short_scale_short_error_pct": short_result.get("short_error_pct"),
        "short_scale_mean_edge_error_pct": short_result.get("mean_edge_error_pct"),
        "avg_scale_estimated_long_mm": avg_result.get("estimated_long_mm"),
        "avg_scale_estimated_short_mm": avg_result.get("estimated_short_mm"),
        "avg_scale_estimated_ratio": avg_result.get("estimated_ratio"),
        "avg_scale_ratio_diff": avg_result.get("ratio_diff"),
        "avg_scale_ratio_error_pct": avg_result.get("ratio_error_pct"),
        "avg_scale_long_error_pct": avg_result.get("long_error_pct"),
        "avg_scale_short_error_pct": avg_result.get("short_error_pct"),
        "avg_scale_mean_edge_error_pct": avg_result.get("mean_edge_error_pct"),
        "mixed_true_ratio": validation_result.get("mixed_true_ratio"),
        "mixed_estimated_long_mm_from_long_scale": validation_result.get("mixed_estimated_long_mm_from_long_scale"),
        "mixed_estimated_short_mm_from_short_scale": validation_result.get("mixed_estimated_short_mm_from_short_scale"),
        "mixed_estimated_ratio": validation_result.get("mixed_estimated_ratio"),
        "mixed_ratio_diff": validation_result.get("mixed_ratio_diff"),
        "mixed_ratio_error_pct": validation_result.get("mixed_ratio_error_pct"),
        "mixed_long_error_pct": validation_result.get("mixed_long_error_pct"),
        "mixed_short_error_pct": validation_result.get("mixed_short_error_pct"),
        "mixed_mean_edge_error_pct": validation_result.get("mixed_mean_edge_error_pct"),
    }

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Debug Overlay
# ---------------------------------------------------------------------------

def create_debug_overlay(
    image: np.ndarray,
    result: MeasurementResult,
    box_color: Tuple[int, int, int] = (0, 255, 255),
    apple_color: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """
    Olcum sonuclarini goruntu uzerine kutu, eksen, merkez ve metin olarak cizer.

    Args:
        image (np.ndarray): Giris goruntusu (BGR).
        result (MeasurementResult): Olcum sonucu.
        box_color (Tuple): Kasa bilgi rengi.
        apple_color (Tuple): Elma isaret rengi.

    Returns:
        np.ndarray: Debug cizimleri eklenmis goruntu.
    """
    box = result.box_scale or {}
    H = box.get("homography_matrix")
    out_w = box.get("rectified_width_px")
    out_h = box.get("rectified_height_px")

    if H is not None and out_w and out_h:
        H_np = np.asarray(H, dtype=np.float32)
        overlay = cv2.warpPerspective(image, H_np, (int(out_w), int(out_h)))
    else:
        overlay = image.copy()

    if box:
        text = (
            f"mode={('rectified' if box.get('used_perspective_rectification') else 'fallback')} | "
            f"scale_mode={box.get('selected_scale_mode', 'avg')} | "
            f"scale={box.get('rectified_scale_mm_per_px', box.get('scale_avg_mm_per_px')):.4f} mm/px"
        )
        cv2.putText(
            overlay, text, (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, box_color, 2, cv2.LINE_AA,
        )

    for apple in result.apples:
        x1, y1, x2, y2 = (
            int(apple["bbox_x1"]),
            int(apple["bbox_y1"]),
            int(apple["bbox_x2"]),
            int(apple["bbox_y2"]),
        )
        cx, cy = int(round(apple["center_x_px"])), int(round(apple["center_y_px"]))
        angle = float(apple["angle_deg"])
        major = float(apple["pca_major_length_px"])
        minor = float(apple["robust_caliper_diameter_px"])

        cv2.rectangle(overlay, (x1, y1), (x2, y2), apple_color, 2)

        angle_rad = math.radians(angle)
        ux = math.cos(angle_rad)
        uy = math.sin(angle_rad)
        vx = -math.sin(angle_rad)
        vy = math.cos(angle_rad)

        p1 = (int(round(cx - 0.5 * major * ux)), int(round(cy - 0.5 * major * uy)))
        p2 = (int(round(cx + 0.5 * major * ux)), int(round(cy + 0.5 * major * uy)))
        q1 = (int(round(cx - 0.5 * minor * vx)), int(round(cy - 0.5 * minor * vy)))
        q2 = (int(round(cx + 0.5 * minor * vx)), int(round(cy + 0.5 * minor * vy)))

        cv2.line(overlay, p1, p2, apple_color, 2, cv2.LINE_AA)
        cv2.line(overlay, q1, q2, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), 3, (0, 0, 255), -1)

        label = (
            f"id={apple['apple_index']} | mode={apple.get('selected_scale_mode', 'avg')} | "
            f"size={apple['recommended_size_mm']:.2f}mm | "
            f"L={apple.get('size_mm_long_scale', apple['recommended_size_mm']):.2f} "
            f"S={apple.get('size_mm_short_scale', apple['recommended_size_mm']):.2f} "
            f"A={apple.get('size_mm_avg_scale', apple['recommended_size_mm']):.2f}"
        )
        cv2.putText(
            overlay, label, (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, apple_color, 2, cv2.LINE_AA,
        )

    return overlay


def save_debug_overlay(
    image: np.ndarray, result: MeasurementResult, output_path: Union[str, Path]
) -> None:
    """
    Olusturulan debug overlay goruntusunu dosyaya kaydeder.

    Args:
        image (np.ndarray): Giris goruntusu.
        result (MeasurementResult): Olcum sonucu.
        output_path (Union[str, Path]): Cikti dosya yolu.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay = create_debug_overlay(image, result)
    ok = cv2.imwrite(str(output_path), overlay)
    if not ok:
        raise IOError(f"Overlay kaydedilemedi: {output_path}")


# ---------------------------------------------------------------------------
# SizeAnalyzer Sinifi (Public API -- main_window.py ile tam geri uyumluluk)
# ---------------------------------------------------------------------------

class SizeAnalyzer:
    """
    Elmalar icin boyut analizi ve gercek dunya birimlerine (mm) donusum saglar.

    Analiz, pikselleri milimetreye donusturmek icin referans olarak standart bir
    endustriyel plastik kasa (elma kasasi) kullanir. Bu yontem, kamera yuksekligi
    degisse bile dogru olcum yapilmasina olanak tanir.

    Gelismis yaklasimlar:
    - Perspektif duzeltme (homography) ile kasadan daha dogru olcek
    - PCA tabanli yonelim algilama ve dondurulmus maske
    - Robust caliper cap olcumu (merkez bant medyani)
    - 3-yontem medyan fuzyonu
    - Morfolojik maske temizleme
    """

    def __init__(self, settings: Optional[Dict[str, Any]] = None) -> None:
        """
        SizeAnalyzer'i belirtilen ayarlarla baslatir.

        Args:
            settings (dict, optional): Yapilandirma sozlugu.
        """
        self.config = MeasurementConfig()
        if settings:
            self.update_settings(settings)

    def update_settings(self, settings: Dict[str, Any]) -> None:
        """
        Analiz parametrelerini calisma zamaninda gunceller.

        Args:
            settings (dict): Yeni yapilandirma sozlugu (tum ayarlar veya 'analysis' bolumu).
        """
        analysis = (
            settings.get("analysis", settings)
            if "analysis" in settings or "hardware" in settings
            else settings
        )

        if not isinstance(analysis, dict):
            return

        # Mevcut yapilandirma degerleri
        if "box_long_mm" in analysis:
            self.config.box_long_mm = float(analysis["box_long_mm"])
        if "box_short_mm" in analysis:
            self.config.box_short_mm = float(analysis["box_short_mm"])
        if "apple_class_id" in analysis:
            self.config.apple_class_id = int(analysis["apple_class_id"])
        if "box_class_id" in analysis:
            self.config.box_class_id = int(analysis["box_class_id"])
        if "ar_threshold" in analysis:
            self.config.ar_threshold = float(analysis["ar_threshold"])
        if "min_mask_area_px" in analysis:
            self.config.min_mask_area_px = float(analysis["min_mask_area_px"])

        # Yeni yapilandirma degerleri
        if "rectified_px_per_mm" in analysis:
            self.config.rectified_px_per_mm = float(analysis["rectified_px_per_mm"])
        if "morph_kernel_size" in analysis:
            self.config.morph_kernel_size = int(analysis["morph_kernel_size"])
        if "morph_open_iterations" in analysis:
            self.config.morph_open_iterations = int(analysis["morph_open_iterations"])
        if "morph_close_iterations" in analysis:
            self.config.morph_close_iterations = int(analysis["morph_close_iterations"])
        if "central_band_ratio" in analysis:
            self.config.central_band_ratio = float(analysis["central_band_ratio"])
        if "min_central_columns" in analysis:
            self.config.min_central_columns = int(analysis["min_central_columns"])
        if "scale_mode" in analysis:
            self.config.scale_mode = str(analysis["scale_mode"])
        if "fallback_scale_mm_per_px" in analysis:
            self.config.fallback_scale_mm_per_px = float(analysis["fallback_scale_mm_per_px"])

    def get_scale_from_detections(
        self, image_width: int, image_height: int, detections: List[Dict]
    ) -> float:
        """
        Kasa iceren bir goruntuden fiziksel olcegi (mm/piksel) cikarir.

        Gelismis akis: Polygon quad kose cikarma -> ortalama kenar uzunluklari ->
        perspektif duzeltme destekli olcek hesabi.

        Args:
            image_width (int): Goruntu genisligi.
            image_height (int): Goruntu yuksekligi.
            detections (List[Dict]): Maskeli tespit edilen nesnelerin listesi.

        Returns:
            float: mm/piksel cinsinden fiziksel olcek. Kasa bulunamazsa varsayilani dondurur.
        """
        for det in detections:
            cls_name = det.get("name", "").lower()
            if "kasa" in cls_name or "crate" in cls_name:
                mask_points = det.get("mask")
                if mask_points is not None:
                    points_norm = mask_points.astype(np.float32).copy()
                    points_norm[:, 0] /= float(image_width)
                    points_norm[:, 1] /= float(image_height)

                    box_ann = PolygonAnnotation(class_id=1, points_norm=points_norm)
                    try:
                        box_scale_result = compute_box_scale_from_annotation(
                            box_ann, image_width, image_height, self.config
                        )
                        if box_scale_result.is_reliable:
                            return get_scale_value_by_mode(
                                box_scale_result, self.config.scale_mode
                            )
                    except (ValueError, Exception):
                        continue

        return self.config.fallback_scale_mm_per_px

    def measure_apple(
        self,
        mask_points: np.ndarray,
        image_shape: Tuple,
        scale_mm_per_px: float,
    ) -> float:
        """
        Tek bir elma segmentinin fiziksel capini (mm) hesaplar.

        Gelismis akis: Maske temizleme -> PCA yonelim -> dondurulmus maske ->
        robust caliper -> 3-yontem medyan fuzyonu -> mm donusum.

        Args:
            mask_points (np.ndarray): Elmanin poligon noktalari (piksel).
            image_shape (Tuple): Kaynak goruntunun Yukseklik, Genislik bilgisi.
            scale_mm_per_px (float): Donusturme faktoru.

        Returns:
            float: mm cinsinden fiziksel cap. Hata veya kucuk alanda 0.0 dondurur.
        """
        if mask_points is None or len(mask_points) < 3:
            return 0.0

        h, w = image_shape[:2]
        canvas_shape = (h, w, 3)

        try:
            # Polygon noktalarini float32 olarak hazirla
            apple_polygon_px = np.asarray(mask_points, dtype=np.float32)

            measurement = measure_single_apple_from_polygon(
                apple_polygon_px=apple_polygon_px,
                apple_index=0,
                canvas_shape=canvas_shape,
                scale_mm_per_px=scale_mm_per_px,
                scale_source="direct_api_call",
                config=self.config,
                measurement_mode="pca_robust_caliper_fusion",
            )

            return measurement.recommended_size_mm

        except Exception:
            return 0.0
