"""
# camera_manager.py

Bu modül, uygulamada kullanılacak kameranın başlatılması ve kontrolünden sorumludur. 
Kullanıcının sistem ayarlarında (SettingsManager) seçtiği kamera türüne (Standart USB veya 
Endüstriyel HikRobot) göre ilgili kamera sınıfını (OpenCVCamera veya HikCamera) oluşturur 
ve uygulamanın kameraya tek bir ortak noktadan erişmesini sağlar.
"""

from typing import Optional, Tuple, TYPE_CHECKING
try:
    from .settings_manager import SettingsManager
    from .opencv_camera import OpenCVCamera
    from .hik_camera import HikCamera
    from .camera_interface import CameraBase
except ImportError:
    # Modül doğrudan çalıştırıldığında (script olarak) üst paket bulunamazsa fallback
    from settings_manager import SettingsManager
    from opencv_camera import OpenCVCamera
    from hik_camera import HikCamera
    from camera_interface import CameraBase

class CameraManager:
    """
    Kamera arka uçları (backend) için fabrika ve yaşam döngüsü yöneticisi.
    
    Uygulama yapılandırmasına bağlı olarak standart OpenCV tabanlı kameraların 
    veya endüstriyel HikRobot kameraların örneklendirilmesini koordine eder.
    """
    def __init__(self, settings_manager: Optional[SettingsManager] = None) -> None:
        """
        Kamera yöneticisini başlatır.
        
        Args:
            settings_manager (Optional[SettingsManager]): Donanım yapılandırmasını 
                almak için kullanılan yönetici.
        """
        self.settings_manager: SettingsManager = settings_manager or SettingsManager()
        self.current_camera: Optional[CameraBase] = None

    def get_camera(self) -> CameraBase:
        """
        Mevcut ayarlara göre bir kamera örneği oluşturur.
        
        HikRobot ve standart kamera uygulamaları arasında karar vermek için 
        'hardware.camera_type' ayarını okur.
        
        Returns:
            CameraBase: Henüz açılmamış (un-opened) bir kamera örneği.
        """
        camera_type: str = self.settings_manager.get('hardware', 'camera_type', 'standard')
        sdk_path: str = self.settings_manager.get('hardware', 'sdk_path', '')
        camera_serial: str = self.settings_manager.get('hardware', 'camera_serial', '')

        if camera_type == 'hikrobot':
            print(f"HikRobot kamerası başlatılıyor... (SDK: {sdk_path})")
            cam = HikCamera(sdk_path=sdk_path, target_serial=camera_serial)
            cam.settings_manager = self.settings_manager
            return cam
        else:
            print("Standart USB/Dahili kamera başlatılıyor...")
            index: int = self.settings_manager.get('hardware', 'camera_index', 0)
            return OpenCVCamera(camera_index=index)
            
    def open_camera(self) -> Tuple[bool, CameraBase]:
        """
        Tek bir çağrıda kamera bağlantısını oluşturur ve açar.
        
        Yeni bir bağlantı başlatmadan önce mevcut tüm kamera bağlantılarını kapatır.
        
        Returns:
            Tuple[bool, CameraBase]: (Başarı durumu, Kamera örneği).
        """
        if self.current_camera:
            self.current_camera.close()
            
        self.current_camera = self.get_camera()
        success: bool = self.current_camera.open()
        return success, self.current_camera

    def close_camera(self) -> None:
        """
        Mevcut kamera kaynağını derhal durdurur ve serbest bırakır.
        
        Hali hazırda açık bir kamera olmasa bile çağrılması güvenlidir.
        """
        if self.current_camera:
            self.current_camera.close()
            self.current_camera = None

if __name__ == "__main__":
    # Modül testi için örnek kullanım
    print("--- CameraManager Sistem Testi ---")
    
    manager = CameraManager()
    print("Sistem konfigürasyonuna göre kamera açılıyor...")
    
    success, cam = manager.open_camera()
    
    if success:
        print(f"Kamera başarıyla açıldı: {type(cam).__name__}")
        ret, frame = cam.get_frame()
        if ret and frame is not None and hasattr(frame, 'shape'):
            print(f"Başarılı! Görüntü yakalandı. Boyut: {frame.shape}")
        
        manager.close_camera()
        print("Kamera yöneticisi tarafından bağlantı kapatıldı.")
    else:
        print("Hata: Konfigüre edilen kamera başlatılamadı.")
