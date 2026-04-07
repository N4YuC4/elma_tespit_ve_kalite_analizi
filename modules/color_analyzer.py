import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Any

# Yeni CIEDE2000 çekirdek analiz modülü kullanılıyor
from modules.color_analyzer_core import extract_color_feature, compute_class_distance

class ColorAnalyzer:
    """
    CIEDE2000 Renk Analizi Çekirdeği için köprü sarmalayıcı sınıf.
    
    Karmaşık bilimsel hesaplamaları color_analyzer_core modülüne devrederken 
    arayüz ile uyumluluğu korur. Her kalite sınıfı için referans LAB 
    öznitelikleri havuzunu yönetir.
    """
    def __init__(self) -> None:
        """Sınıflandırıcıyı boş referans havuzları ile başlatır."""
        # Özellikler artık LAB uzayında saklanıyor (yeni çekirdek tarafından sağlanır)
        self.classes: Dict[str, List[np.ndarray]] = {
            'Yüksek': [], 
            'Orta': [],   
            'Düşük': []   
        }

    def extract_features(self, image: np.ndarray, box: List[float]) -> Optional[np.ndarray]:
        """
        Bir görüntü bölgesinden ortalama LAB özniteliklerini çıkarır.
        
        Belirtilen sınırlayıcı kutu içindeki nesnenin karakteristik LAB 
        vektörünü hesaplamak için CIEDE2000 çekirdeğindeki mantığı kullanır.
        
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
                
            # Çekirdek fonksiyona köprü: extract_color_feature LAB ortalamasını döndürür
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
                # Çekirdek uyumluluğu için özellik listesini numpy dizisine dönüştür
                refs_np: np.ndarray = np.asarray(ref_labs, dtype=np.float32)
                # Çekirdek fonksiyona köprü: compute_class_distance medyan CIEDE2000 farkını hesaplar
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
