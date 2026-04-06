import os
import cv2
import numpy as np
from ultralytics import YOLO

class YoloPredictor:
    def __init__(self, model_path=None, use_gpu=False):
        if model_path is None:
            # Default path relative to project root
            model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'best.pt')
        
        self.model_path = model_path
        self.use_gpu = use_gpu
        self.model = None
        
        if os.path.exists(self.model_path):
            try:
                self.model = YOLO(self.model_path)
                print(f"Model yüklendi: {self.model_path} (GPU: {self.use_gpu})")
            except Exception as e:
                print(f"Model yükleme hatası: {e}")
        else:
            print(f"Hata: Model dosyası bulunamadı: {self.model_path}")

    def detect_apples(self, image_data):
        """
        Perform inference and return original image + detection results.
        Supports both image paths (string) and numpy arrays (directly from camera).
        """
        if self.model is None:
            return None, []

        # Determine processing device
        device = 'cuda' if self.use_gpu else 'cpu'
        
        # Load image if a path is provided, else use the raw frame
        if isinstance(image_data, str):
            image = cv2.imread(image_data)
        else:
            image = image_data

        if image is None:
            return None, []

        try:
            # Set confidence threshold to 0.81 for industrial precision (v11.9)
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
                
                # Detect both apples and crates
                if any(kw in cls_name for kw in ['elma', 'apple', 'kasa', 'crate']) or cls_id in [0, 1]:
                    det_info = {
                        'box': box.xyxy[0].tolist(), # [x1, y1, x2, y2]
                        'conf': float(box.conf),
                        'cls': cls_id,
                        'name': cls_name
                    }
                    
                    # Add mask if available (segmentation models)
                    if result.masks is not None:
                        # Extract polygon for this specific detection
                        det_info['mask'] = result.masks.xy[i].astype(np.int32)
                    
                    detections.append(det_info)
        
        return image, detections

def get_predictor():
    return YoloPredictor()
