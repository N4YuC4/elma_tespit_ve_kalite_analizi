"""
# size_analyzer.py

Bu modül, yazılımdaki elmaları çevreleyen piksellerden fiziksel gerçek dünya boyutlarına (mm) 
dönüştürme işlemlerini gerçekleştirir. Algılanan standart bir plastik elma kasasını referans alır 
(örneğin kasanın uzunluğunu bilindiği için), kameranın uzaklığına göre mm piksel oranını hesaplar 
ve bu oranı kullanarak elmaları mm cinsinden ölçer (elips çapı vb. özelliklerini kullanarak).
"""

import cv2
import numpy as np
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

@dataclass
class MeasurementConfig:
    """
    Fiziksel boyut ölçümleri için yapılandırma parametreleri.
    
    Referans nesneler için endüstriyel standart boyutları ve güvenilmez 
    ölçümleri filtrelemek için kullanılan eşik değerlerini içerir.
    """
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
    """
    Normalleştirilmiş bir poligon tespitini temsil eder.
    
    Hem elma segmentleri hem de referans kasa segmentleri için kullanılır.
    """
    class_id: int
    points_norm: np.ndarray  # Şekil: (N, 2), normalleştirilmiş [0,1]

@dataclass
class BoxScaleResult:
    """
    Kamera-fiziksel ölçek hesaplama sonuçları için taşıyıcı sınıf.
    
    Referans bir nesnenin (kasa) ölçülen boyutlarını saklar ve 
    türetilen ölçeğin kullanım için yeterince güvenilir olup olmadığını belirler.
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

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Sıfır veya sıfıra yakın paydalar için kontrol içeren bölme işlemi yapar.
    
    Args:
        numerator (float): Pay.
        denominator (float): Payda.
        default (float): Payda çok küçükse döndürülecek varsayılan değer.
        
    Returns:
        float: Bölme sonucu veya varsayılan değer.
    """
    if abs(denominator) < 1e-12:
        return default
    return numerator / denominator

def denormalize_polygon(points_norm: np.ndarray, image_width: int, image_height: int) -> np.ndarray:
    """
    Normalleştirilmiş [0, 1] koordinatları mutlak piksel koordinatlarına dönüştürür.
    
    Args:
        points_norm (np.ndarray): Normalleştirilmiş noktalardan oluşan Nx2 dizisi.
        image_width (int): Hedef görüntü genişliği.
        image_height (int): Hedef görüntü yüksekliği.
        
    Returns:
        np.ndarray: Piksel koordinatlarından oluşan Nx2 dizisi (int32).
    """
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
    """
    Tespit edilen bir referans kasayı kullanarak mm/piksel ölçeğini hesaplar.
    
    Kasa segmentinin minimum alanlı dikdörtgenini kullanır ve ölçülen en-boy oranını 
    bilinen fiziksel standartlarla karşılaştırır.
    
    Args:
        box_annotation (PolygonAnnotation): Tespit edilen kasa segmenti.
        image_width (int): Mevcut görüntü genişliği.
        image_height (int): Mevcut görüntü yüksekliği.
        config (MeasurementConfig): Donanım ve fiziksel standartlar.
        
    Returns:
        BoxScaleResult: Ayrıntılı ölçek hesaplamaları ve güvenilirlik bayrağı.
    """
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
    """
    İkili maskeden en büyük dış konturu çıkarır.
    
    Args:
        mask (np.ndarray): İkili maske görüntüsü (8-bit).
        
    Returns:
        np.ndarray: Bulunan en büyük kontur.
        
    Raises:
        ValueError: Maskede kontur bulunamazsa.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Maskeden kontur çıkarılamadı.")
    contour = max(contours, key=cv2.contourArea)
    return contour

def fit_ellipse_or_minrect(contour: np.ndarray) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
    """
    Kontura bir elips veya minimum alanlı dikdörtgen uydurur.
    
    Elmalar gibi yuvarlak nesneler için elips uydurma tercih edilir. 
    Kontur yeterli noktaya sahip değilse, minimum sınırlayıcı dikdörtgene döner.
    
    Args:
        contour (np.ndarray): Nesne sınır noktaları.
        
    Returns:
        Tuple: ((merkez_x, merkez_y), (ana_eksen, yan_eksen), açı_derece)
    """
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
    """
    Şekil ile aynı alana sahip bir dairenin çapını hesaplar.
    
    Args:
        area_px (float): Piksel cinsinden alan.
        
    Returns:
        float: Piksel cinsinden eşdeğer çap.
    """
    if area_px <= 0:
        return 0.0
    return math.sqrt((4.0 * area_px) / math.pi)

def compute_circularity(area_px: float, perimeter_px: float) -> float:
    """
    Dairesellik metriğini hesaplar (1.0 mükemmel bir dairedir).
    
    Args:
        area_px (float): Piksel cinsinden alan.
        perimeter_px (float): Piksel cinsinden çevre.
        
    Returns:
        float: Dairesellik indeksi.
    """
    if area_px <= 0 or perimeter_px <= 0:
        return 0.0
    return (4.0 * math.pi * area_px) / (perimeter_px ** 2)

def choose_recommended_size_px(
    minor_axis_px: float,
    equivalent_diameter_px: float,
    aspect_ratio: float,
    ar_threshold: float,
) -> float:
    """
    Elma için en temsili piksel çapını seçer.
    
    Uzun elmalar için yan eksen, gerçek boyut sınıfını belirlemede alandan 
    daha temsilidir. Yuvarlak elmalar için ortalama kullanılır.
    
    Args:
        minor_axis_px (float): Elips uydurmadan gelen yan eksen.
        equivalent_diameter_px (float): Alan tabanlı çap.
        aspect_ratio (float): ana/yan oran.
        ar_threshold (float): Ölçüm mantığını değiştirmek için eşik.
        
    Returns:
        float: Önerilen piksel çapı.
    """
    if aspect_ratio > ar_threshold:
        return float(minor_axis_px)
    return float((minor_axis_px + equivalent_diameter_px) / 2.0)

class SizeAnalyzer:
    """
    Elmalar için boyut analizi ve gerçek dünya birimlerine (mm) dönüşüm sağlar.
    
    Analiz, pikselleri milimetreye dönüştürmek için referans olarak standart bir 
    endüstriyel plastik kasa (elma kasası) kullanır. Bu yöntem, kamera yüksekliği 
    değişse bile doğru ölçüm yapılmasına olanak tanır.
    """
    def __init__(self, settings: Optional[Dict[str, Any]] = None) -> None:
        """
        SizeAnalyzer'ı belirtilen ayarlarla başlatır.
        
        Args:
            settings (dict, optional): Yapılandırma sözlüğü.
        """
        self.config = MeasurementConfig()
        if settings:
            self.update_settings(settings)

    def update_settings(self, settings: Dict[str, Any]) -> None:
        """
        Analiz parametrelerini çalışma zamanında günceller.
        
        Args:
            settings (dict): Yeni yapılandırma sözlüğü (tüm ayarlar veya 'analysis' bölümü).
        """
        # Gelen sözlüğün yapısına göre 'analysis' bölümünü bul
        analysis = settings.get('analysis', settings) if 'analysis' in settings or 'hardware' in settings else settings
        
        if not isinstance(analysis, dict):
            return

        # Yapılandırma değerlerini güvenli bir şekilde aktar
        if 'box_long_mm' in analysis:
            self.config.box_long_mm = float(analysis['box_long_mm'])
        if 'box_short_mm' in analysis:
            self.config.box_short_mm = float(analysis['box_short_mm'])
        if 'apple_class_id' in analysis:
            self.config.apple_class_id = int(analysis['apple_class_id'])
        if 'box_class_id' in analysis:
            self.config.box_class_id = int(analysis['box_class_id'])
        if 'ar_threshold' in analysis:
            self.config.ar_threshold = float(analysis['ar_threshold'])
        if 'min_mask_area_px' in analysis:
            self.config.min_mask_area_px = float(analysis['min_mask_area_px'])

    def get_scale_from_detections(self, image_width: int, image_height: int, detections: List[Dict]) -> float:
        """
        Kasa içeren bir görüntüden fiziksel ölçeği (mm/piksel) çıkarır.
        
        Args:
            image_width (int): Görüntü genişliği.
            image_height (int): Görüntü yüksekliği.
            detections (List[Dict]): Maskeli tespit edilen nesnelerin listesi.
            
        Returns:
            float: mm/piksel cinsinden fiziksel ölçek. Kasa bulunamazsa varsayılanı döndürür.
        """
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

    def measure_apple(self, mask_points: np.ndarray, image_shape: Tuple, scale_mm_per_px: float) -> float:
        """
        Tek bir elma segmentinin fiziksel çapını (mm) hesaplar.
        
        Args:
            mask_points (np.ndarray): Elmanın poligon noktaları.
            image_shape (Tuple): Kaynak görüntünün Yükseklik, Genişlik bilgisi.
            scale_mm_per_px (float): Dönüştürme faktörü.
            
        Returns:
            float: mm cinsinden fiziksel çap. Hata veya küçük alanda 0.0 döndürür.
        """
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
