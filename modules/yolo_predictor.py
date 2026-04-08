"""
# yolo_predictor.py

Bu modül, elma ve kasaların görüntü üzerinde nerede olduklarını bulmak (tespit) 
ve sınırlarını çizmek (segmentasyon) için kullanılanapay zeka modelini (YOLOv8) yönetir. 
Görüntüyü veya resmi alır, sinir ağına sokar, nesnelerin koordinatlarını, 
güven skorlarını ve maskelerini çıkarıp ana sisteme iletir.
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO
from typing import Union, Tuple, List, Dict, Optional, Any

class YoloPredictor:
    """
    Ultralytics YOLO segmentasyon modeli için sarmalayıcı (wrapper) sınıfı.
    
    Model yükleme, donanım hızlandırma yapılandırması (CPU/GPU) ve 
    elma ile referans kasalar için tespit/maske çıkarma işlemlerini yönetir.
    """
    def __init__(self, model_path: Optional[str] = None, use_gpu: bool = False) -> None:
        """
        YOLO tahmincisini başlatır.
        
        Args:
            model_path (str, optional): .pt model dosyasının yolu. 
                Varsayılan: 'models/best.pt'.
            use_gpu (bool): CUDA hızlandırmasının kullanılıp kullanılmayacağı. 
                Varsayılan: False.
        """
        if model_path is None:
            # Proje kök dizinine göre varsayılan yol
            model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'best.pt')
        
        self.model_path = model_path
        self.use_gpu = use_gpu
        self.model = None
        
        if os.path.exists(self.model_path):
            try:
                self.model = YOLO(self.model_path)
                status = "Aktif" if self.use_gpu else "Pasif"
                print(f"YOLO Modeli Yüklendi: {self.model_path} (GPU: {status})")
            except Exception as e:
                print(f"Model yükleme hatası: {e}")
        else:
            print(f"Hata: Model dosyası bulunamadı: {self.model_path}")

    def detect_apples(self, image_data: Union[str, np.ndarray]) -> Tuple[Optional[np.ndarray], List[Dict[str, Any]]]:
        """
        Elmaları ve kasaları tespit etmek için AI çıkarımı yapar.
        
        Algoritma:
        1. Cihazı hazırlar (CPU veya CUDA).
        2. Görüntüyü yoldan yükler veya ham piksel verisini kullanır.
        3. 0.81 güven eşiği ile çıkarım yapar.
        4. Sınırlayıcı kutuları ve segmentasyon maskelerini çıkarır.
        
        Args:
            image_data (Union[str, np.ndarray]): Dosya yolu veya BGR görüntü dizisi.
            
        Returns:
            Tuple: (islenmis_goruntu, tespitler)
                islenmis_goruntu (np.ndarray): Yüklenen BGR görüntüsü.
                tespitler (List[Dict]): Tespit edilen nesne sözlükleri listesi.
        """
        if self.model is None:
            return None, []

        # İşleme cihazını belirle
        device = 'cuda' if self.use_gpu else 'cpu'
        
        # Yol sağlandıysa görüntüyü yükle, aksi takdirde ham kareyi kullan
        if isinstance(image_data, str):
            image = cv2.imread(image_data)
        else:
            image = image_data

        if image is None:
            return None, []

        try:
            # Endüstriyel hassasiyet için güven eşiğini 0.81 olarak ayarla
            results = self.model(image, device=device, conf=0.81)
        except Exception as e:
            if self.use_gpu:
                print(f"UYARI: GPU hızlandırma başarısız oldu, CPU moduna dönülüyor. Hata: {e}")
                self.use_gpu = False
                results = self.model(image, device='cpu', conf=0.81)
            else:
                print(f"Kritik tahmin hatası: {e}")
                return image, []
                
        result = results[0]
        
        detections = []
        if result.boxes:
            for i, box in enumerate(result.boxes):
                cls_id = int(box.cls)
                cls_name = self.model.names[cls_id].lower()
                
                # Hem elmaları hem de kasaları tespit et
                if any(kw in cls_name for kw in ['elma', 'apple', 'kasa', 'crate']) or cls_id in [0, 1]:
                    det_info = {
                        'box': box.xyxy[0].tolist(), # [x1, y1, x2, y2]
                        'conf': float(box.conf),
                        'cls': cls_id,
                        'name': cls_name
                    }
                    
                    # Varsa maskeyi ekle (segmentasyon modelleri için)
                    if result.masks is not None:
                        # Bu spesifik tespit için poligonu çıkar
                        det_info['mask'] = result.masks.xy[i].astype(np.int32)
                    
                    detections.append(det_info)
        
        return image, detections

def get_predictor() -> YoloPredictor:
    """
    Varsayılan bir YOLO tahminci örneği almak için fabrika fonksiyonu.
    
    Returns:
        YoloPredictor: Başlatılmış tahminci.
    """
    return YoloPredictor()
