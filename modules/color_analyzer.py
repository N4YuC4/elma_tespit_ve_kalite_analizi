"""
# color_analyzer.py

Bu modül, elmaların renk analizini yapar. CIEDE2000 renk farkı formülünü kullanarak,
algılanan elmaların görüntülerini (ROI) alır ve referans olarak belirlenmiş "Yüksek", "Orta" ve "Düşük" 
kalite elmalar ile karşılaştırır. Temel amacı, insan gözüne en yakın sonuçları veren bilimsel bir renk mesafesi
hesaplaması ile (LAB renk uzayında) elmaları kalite renklerine göre doğru bir şekilde sınıflandırmaktır.

- extract_color_feature: Elmadan LAB renk ortalamasını çıkarır.
- compute_class_distance: İki elma arasındaki renk mesafesini hesaplar (CIEDE2000).
- ColorAnalyzer sınıfı: Referans elmaları hafızasında tutar ve yeni gelen elmaları sınıflandırır.
"""

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000
from typing import List, Dict, Tuple, Optional, Any

def extract_color_feature(roi: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Bir İlgi Bölgesinden (ROI) ortalama LAB renk özniteliğini çıkarır.
    
    Görüntüyü LAB renk uzayına dönüştürür ve isteğe bağlı olarak bir maske 
    kullanarak arka planı hariç tutarak piksellerin ortalama rengini hesaplar.
    
    Args:
        roi (np.ndarray): Giriş BGR görüntü segmenti (elma).
        mask (np.ndarray, opsiyonel): Elma bölgesini tanımlayan ikili maske (0-255).
        
    Returns:
        np.ndarray: Ortalama LAB rengini [L, a, b] içeren 1x3 dizi.
        
    Raises:
        ValueError: Maske içinde geçerli piksel bulunamazsa.
    """
    lab = cv2.cvtColor(roi.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    pixels = lab[mask > 0] if mask is not None else lab.reshape(-1, 3)

    if len(pixels) == 0:
        raise ValueError("Mask içinde geçerli piksel yok.")

    return np.mean(pixels, axis=0).astype(np.float32)


def compute_class_distance(sample_lab: np.ndarray, ref_labs: np.ndarray) -> float:
    """
    Bir örnek ile referans sınıf arasındaki bilimsel mesafeyi hesaplar.
    
    İnsan algısıyla basit Öklid mesafesinden daha uyumlu olan CIEDE2000 renk 
    farkı formülünü kullanır. Aykırı değerlere karşı kararlılık sağlamak için 
    tüm referans örneklere olan medyan mesafe kullanılır.
    
    Args:
        sample_lab (np.ndarray): Test elmasının LAB renk vektörü.
        ref_labs (np.ndarray): Referans elmalardan gelen LAB renklerinin Nx3 dizisi.
        
    Returns:
        float: Hesaplanan medyan CIEDE2000 mesafesi.
    """
    ref_labs = np.asarray(ref_labs, dtype=np.float32)
    # skimage kullanarak CIEDE2000 hesaplaması
    distances = deltaE_ciede2000(
        np.repeat(sample_lab.reshape(1, 1, 3), len(ref_labs), axis=0),
        ref_labs.reshape(-1, 1, 3)
    ).flatten()
    return float(np.median(distances))


def build_reference_dict(ref_list: List[Tuple[int, str]]) -> Dict[str, List[int]]:
    """
    Referans elma indekslerini kalite etiketlerine göre gruplandırır.
    
    Args:
        ref_list (List[Tuple[int, str]]): [(index, etiket), ...] formatında bir liste.
        
    Returns:
        Dict[str, List[int]]: Etiketleri indeks listeleriyle eşleyen bir sözlük.
    """
    ref_dict: Dict[str, List[int]] = {}
    for idx, label in ref_list:
        ref_dict.setdefault(label, []).append(idx)
    return ref_dict


def validate_inputs(apples: List[Tuple[int, np.ndarray]], ref_list: List[Tuple[int, str]], masks: Optional[List[np.ndarray]] = None) -> None:
    """
    Sınıflandırma girişleri üzerinde mantık kontrolleri gerçekleştirir.
    
    Args:
        apples (list): (id, image) demetlerinden oluşan liste.
        ref_list (list): (indeks, etiket) demetlerinden oluşan liste.
        masks (list, opsiyonel): Her elma için ikili maske listesi.
        
    Raises:
        ValueError: Geçersiz uzunluklar veya eksik parametreler için.
        TypeError: Yanlış veri tipleri için.
        IndexError: Referans indeksleri sınır dışındaysa.
    """
    if masks is not None and len(masks) != len(apples):
        raise ValueError("masks uzunluğu apples ile aynı olmalı.")
    if not ref_list:
        raise ValueError("En az bir referans elma verilmelidir.")

    valid_labels = {"Yüksek", "Orta", "Düşük", "premium", "orta", "dusuk"}
    used_indices = set()

    for idx, label in ref_list:
        if not isinstance(idx, int):
            raise TypeError(f"Referans index int olmalı: {idx}")
        if not (0 <= idx < len(apples)):
            raise IndexError(f"Referans index sınır dışında: {idx}")
        if label not in valid_labels:
            raise ValueError(f"Geçersiz sınıf etiketi: {label}")
        if idx in used_indices:
            raise ValueError(f"Aynı elma birden fazla kez referans verilmiş: {idx}")
        used_indices.add(idx)


def classify_apples_main(apples: List[Tuple[int, np.ndarray]], ref_list: List[Tuple[int, str]], masks: Optional[List[np.ndarray]] = None, keep_reference_label: bool = False) -> List[Tuple[int, str]]:
    """
    Toplu elma kalitesi sınıflandırması için ana giriş noktası.
    
    Algoritma Adımları:
    1. Tüm elmalar için renk özniteliklerini çıkarır.
    2. Referans özniteliklerini sınıfa göre gruplandırır.
    3. Her test elmasını tüm sınıflarla karşılaştırır.
    4. Minimum CIEDE2000 mesafesine sahip etiketi atar.
    
    Args:
        apples (list): İşlenecek (apple_id, roi_image) listesi.
        ref_list (list): Temel olarak kullanılacak (apples_icindeki_indeks, kalite_etiketi) listesi.
        masks (list, opsiyonel): Hassas renk çıkarımı için maske listesi.
        keep_reference_label (bool): True ise referans öğeler kendi etiketlerini korur. 
            False ise "referans" olarak etiketlenir.
            
    Returns:
        list: [(apple_id, kalite_etiketi), ...] formatında bir liste.
    """
    if not apples:
        return []

    validate_inputs(apples, ref_list, masks)
    ref_dict = build_reference_dict(ref_list)

    # Tespit edilen tüm elmalar için LAB özelliklerini çıkar
    apple_features = np.asarray([
        extract_color_feature(roi, masks[i] if masks is not None else None)
        for i, (_, roi) in enumerate(apples)
    ], dtype=np.float32)

    # Referans özelliklerini kalite sınıfına göre ayır
    class_refs = {label: apple_features[indices] for label, indices in ref_dict.items()}
    ref_index_to_label = dict(ref_list)

    results: List[Tuple[int, str]] = []
    for i, (apple_id, _) in enumerate(apples):

        # Referans Elmaları İşle
        if i in ref_index_to_label:
            label = ref_index_to_label[i] if keep_reference_label else "reference"

        # Test Elmaları Sınıflandır
        else:
            # Mevcut her sınıfa olan mesafeyi hesapla
            scores = {
                label: compute_class_distance(apple_features[i], ref_feats)
                for label, ref_feats in class_refs.items()
            }
            # En küçük görsel farka sahip sınıfı seç
            label = min(scores, key=lambda k: scores[k])

        results.append((apple_id, label))

    return results


def compute_color_statistics(roi: np.ndarray, mask: Optional[np.ndarray] = None) -> Optional[Dict[str, float]]:
    """
    Ortalama ve standart sapma dahil olmak üzere gelişmiş renk metriklerini hesaplar.
    
    Yüksek standart sapma genellikle leke, kusur veya homojen olmayan renk anlamına gelir 
    ve bu da endüstriyel kalite için bir gösterge olabilir.
    
    Args:
        roi (np.ndarray): Görüntü segmenti.
        mask (np.ndarray, opsiyonel): Bölge maskesi.
        
    Returns:
        dict: L, a ve b kanalları için ortalama ve standart sapma içeren sözlük.
    """
    lab = cv2.cvtColor(roi.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    pixels = lab[mask > 0] if mask is not None else lab.reshape(-1, 3)

    if len(pixels) == 0:
        return None

    mean = np.mean(pixels, axis=0)
    std = np.std(pixels, axis=0)

    return {
        "mean_L": float(mean[0]),
        "mean_a": float(mean[1]),
        "mean_b": float(mean[2]),
        "std_L": float(std[0]),
        "std_a": float(std[1]),
        "std_b": float(std[2]),
    }


def get_distance_scores(sample_lab: np.ndarray, class_refs: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Her kalite sınıfı için ham CIEDE2000 skorlarını döndürür.
    
    Hata ayıklama veya modelin neden belirli bir kararı verdiğini açıklamak için kullanışlıdır.
    
    Args:
        sample_lab (np.ndarray): Test elma öznitelikleri.
        class_refs (dict): Referans öznitelikleri sözlük yapısı {etiket: [öznitelikler]}.
        
    Returns:
        dict: Sınıf başına skorlar {etiket: mesafe}.
    """
    scores = {
        label: compute_class_distance(sample_lab, ref_feats)
        for label, ref_feats in class_refs.items()
    }
    return scores


class ColorAnalyzer:
    """
    CIEDE2000 Renk Analizi Çekirdeği için sarmalayıcı sınıf.
    
    Her kalite sınıfı için referans LAB öznitelikleri havuzunu yönetir.
    Karmaşık CIEDE2000 mesafe hesaplamalarını modül içindeki fonksiyonlarla gerçekleştirir.
    """
    def __init__(self) -> None:
        """Sınıflandırıcıyı boş referans havuzları ile başlatır."""
        # Özellikler LAB uzayında saklanıyor
        self.classes: Dict[str, List[np.ndarray]] = {
            'Yüksek': [], 
            'Orta': [],   
            'Düşük': []   
        }

    def extract_features(self, image: np.ndarray, box: List[float]) -> Optional[np.ndarray]:
        """
        Bir görüntü bölgesinden ortalama LAB özniteliklerini çıkarır.
        
        Belirtilen sınırlayıcı kutu içindeki nesnenin karakteristik LAB 
        vektörünü hesaplamak için CIEDE2000 mantığını kullanır.
        
        Args:
            image (np.ndarray): Kaynak BGR görüntüsü.
            box (List[float]): [x1, y1, x2, y2] formatında sınırlayıcı kutu.
            
        Returns:
            Optional[np.ndarray]: [L, a, b] formatında 1D dizi veya hata durumunda None.
        """
        try:
            x1, y1, x2, y2 = map(int, box)
            h, w = image.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            roi: np.ndarray = image[y1:y2, x1:x2]
            if roi.size == 0:
                return None
                
            return extract_color_feature(roi)
        except Exception:
            return None

    def add_reference(self, class_name: str, feature: np.ndarray) -> bool:
        """
        Küresel havuza bir LAB referans özniteliği ekler.
        
        Args:
            class_name (str): 'Yüksek', 'Orta' veya 'Düşük'.
            feature (np.ndarray): Referans olarak eklenecek LAB vektörü.
            
        Returns:
            bool: Başarıyla eklendiyse True.
        """
        if class_name in self.classes and feature is not None:
            self.classes[class_name].append(feature)
            return True
        return False

    def remove_reference(self, class_name: str, feature: np.ndarray) -> bool:
        """
        Havuzdan belirli bir LAB referans özniteliğini kaldırır.
        
        Args:
            class_name (str): Hedef kalite sınıfı.
            feature (np.ndarray): Kaldırılacak referans vektörü.
            
        Returns:
            bool: Bulunup kaldırıldıysa True.
        """
        if class_name in self.classes and feature is not None:
            new_list: List[np.ndarray] = []
            removed: bool = False
            for f in self.classes[class_name]:
                # LAB vektör karşılaştırması için np.allclose kullanılıyor
                if not removed and np.allclose(f, feature, atol=1e-5):
                    removed = True
                else:
                    new_list.append(f)
            self.classes[class_name] = new_list
            return removed
        return False

    def clear_all_references(self) -> None:
        """Tüm kalite sınıfı referans havuzlarını temizler."""
        for key in self.classes:
            self.classes[key] = []

    def classify(self, feature: np.ndarray) -> Tuple[str, float]:
        """
        CIEDE2000 mesafe mantığını kullanarak bir öznitelik vektörünü sınıflandırır.
        
        Her referans havuzuna olan bilimsel mesafeyi hesaplar ve minimum 
        mesafeye sahip sınıfı döndürür.
        
        Args:
            feature (np.ndarray): Sınıflandırılacak [L, a, b] vektörü.
            
        Returns:
            Tuple[str, float]: (En İyi Sınıf Adı, CIEDE2000 Mesafesi).
        """
        if not any(self.classes.values()):
            return 'unclassified', 0.0
            
        scores: Dict[str, float] = {}
        feature_np: np.ndarray = np.asarray(feature, dtype=np.float32)
        
        for class_name, ref_labs in self.classes.items():
            if not ref_labs:
                scores[class_name] = float('inf')
            else:
                refs_np: np.ndarray = np.asarray(ref_labs, dtype=np.float32)
                score: float = compute_class_distance(feature_np, refs_np)
                scores[class_name] = score
        
        # Minimum CIEDE2000 mesafesine sahip sınıfı seç
        best_class: str = min(scores, key=lambda k: scores[k])
        best_score: float = scores[best_class]
        
        if best_score == float('inf'):
            return 'unclassified', 0.0
            
        return best_class, float(best_score)

def get_analyzer() -> ColorAnalyzer:
    """
    ColorAnalyzer için fabrika fonksiyonu.
    
    Returns:
        ColorAnalyzer: Yeni bir örnek.
    """
    return ColorAnalyzer()
