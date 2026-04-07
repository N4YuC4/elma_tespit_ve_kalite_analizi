"""
# opencv_camera.py

Bu modül, standart USB web kameraları veya dizüstü bilgisayarların yerleşik kameraları
üzerinden görüntü almak için kullanılır. Eğer sistemde endüstriyel HikRobot kamerası
yoksa (veya test ortamındaysak), uygulama otomatik/manual olarak bu sınıfa düşer ve 
OpenCV metotlarını (cv2.VideoCapture) kullanarak standart video akışı sağlar. 
Yüksek düzey pozlama veya renk ayarı gibi özellikleri simüle eder veya yok sayar.
"""

import cv2
import numpy as np
from typing import Tuple, Optional
try:
    from .camera_interface import CameraBase
except ImportError:
    # Modül doğrudan çalıştırıldığında (script olarak) üst paket bulunamazsa fallback
    from camera_interface import CameraBase

class OpenCVCamera(CameraBase):
    """
    Standart USB veya yerleşik kameralar için OpenCV tabanlı uygulama.
    
    Donanım çekirdeği olarak cv2.VideoCapture kullanır. Temel testler ve 
    standart web kameraları için uygundur.
    """
    def __init__(self, camera_index: int = 0) -> None:
        """
        OpenCVCamera'yı başlatır.
        
        Args:
            camera_index (int): Kamera aygıt indeksi. Varsayılan: 0.
        """
        super().__init__()
        self._camera_index: int = camera_index
        self._cap: Optional[cv2.VideoCapture] = None
        self._is_streaming: bool = False

    def open(self) -> bool:
        """Kamera bağlantısını başlatır."""
        if self._cap is not None:
            return True
        
        self._cap = cv2.VideoCapture(self._camera_index)
        if self._cap.isOpened():
            self._is_streaming = True
            return True
        return False

    def start_acquisition(self) -> bool:
        """Görüntü yakalamayı başlatır (OpenCV için open ile aynıdır)."""
        self._is_streaming = True
        return True

    def stop_acquisition(self) -> None:
        """Görüntü yakalamayı durdurur."""
        self._is_streaming = False

    def get_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Kameradan bir kare yakalar."""
        if self._cap is None:
            return False, None
        
        ret, frame = self._cap.read()
        return ret, frame

    def close(self) -> None:
        """Kamera kaynağını serbest bırakır."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._is_streaming = False

    def is_feature_supported(self, feature_name: str) -> bool:
        """
        Donanım özelliğinin OpenCV üzerinden erişilebilir olup olmadığını kontrol eder.
        
        OpenCV, endüstriyel özellikler üzerinde sınırlı kontrol sağlar.
        
        Args:
            feature_name (str): Özellik tanımlayıcı.
            
        Returns:
            bool: Standart web kameralarında çoğu gelişmiş özellik için False.
        """
        return False

    def get_exposure_info(self) -> Tuple[float, float, float]:
        """OpenCV standart kameralarda pozlama bilgisi sınırlıdır."""
        return 0, 0, 0

    def set_exposure(self, value: float) -> bool:
        """OpenCV üzerinden manuel pozlama ayarı genellikle desteklenmez."""
        return False

    def get_gain_info(self) -> Tuple[float, float, float]:
        """OpenCV standart kameralarda kazanç bilgisi sınırlıdır."""
        return 0, 0, 0

    def set_gain(self, value: float) -> bool:
        """OpenCV üzerinden manuel kazanç ayarı genellikle desteklenmez."""
        return False

    def get_white_balance_ratio(self, selector: int) -> float:
        """OpenCV standart kameralarda beyaz dengesi oranı okunamaz."""
        return 1.0

    def set_white_balance_ratio(self, selector: int, value: float) -> bool:
        """OpenCV üzerinden manuel beyaz dengesi oranı ayarlanamaz."""
        return False

    def save_settings(self) -> None:
        """OpenCV kamera ayarları kalıcı olarak kaydedilmez."""
        pass

    def optimize_image(self) -> bool:
        """OpenCV otomatik optimizasyonu dahili olarak yapar."""
        return False

    def is_opened(self) -> bool:
        """
        Kameranın bağlı ve yayında olup olmadığını kontrol eder.
        
        Returns:
            bool: Aktifse True.
        """
        return self._cap is not None and self._cap.isOpened()

if __name__ == "__main__":
    # Modül testi için örnek kullanım
    print("--- OpenCVCamera Modül Testi ---")
    
    cam = OpenCVCamera(camera_index=0)
    print("Kamera (Index 0) açılmaya çalışılıyor...")
    
    if cam.open():
        print("Kamera başarıyla açıldı.")
        ret, frame = cam.get_frame()
        if ret and frame is not None and hasattr(frame, 'shape'):
            print(f"Başarılı! Görüntü yakalandı. Boyut: {frame.shape}")
        
        cam.close()
        print("Kamera kapatıldı.")
    else:
        print("Kamera açılamadı (Index 0 bulunamadı veya meşgul).")
