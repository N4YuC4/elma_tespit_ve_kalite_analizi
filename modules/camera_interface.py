"""
# camera_interface.py

Bu modül, donanımdan bağımsız bir Kamera (CameraBase) şablonu (soyut sınıf) tanımlar.
Yani hangi marka veya tip kamera eklenirse eklensin (örneğin sıradan bir webcam veya 
pahalı bir fabrika kamerası), hepsi bu modülde belirlenmiş olan standart fonksiyonları 
(açma, kapama, görüntü alma, pozlama ayarı vs.) mutlaka içermek zorundadır. Bu sayede 
sistem, bağlanan kameranın detayını bilmeden onunla standart bir şekilde çalışabilir.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple
import numpy as np

class CameraBase(ABC):
    """
    Tüm kamera donanım sürücüleri için temel soyut sınıf.
    
    Donanımdan bağımsız görüntü alımı ve parametre kontrolü (pozlama, kazanç vb.) 
    için standart bir arayüz tanımlar.
    """

    @abstractmethod
    def open(self) -> bool:
        """Kamera bağlantısını başlatır."""
        pass

    @abstractmethod
    def close(self) -> None:
        """Kamera bağlantısını kapatır ve kaynakları serbest bırakır."""
        pass

    @abstractmethod
    def start_acquisition(self) -> bool:
        """Görüntü yakalamayı başlatır."""
        pass

    @abstractmethod
    def stop_acquisition(self) -> None:
        """Görüntü yakalamayı durdurur."""
        pass

    @abstractmethod
    def get_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Kameradan bir görüntü karesi yakalar."""
        pass

    @abstractmethod
    def is_opened(self) -> bool:
        """Kameranın açık ve erişilebilir olup olmadığını kontrol eder."""
        pass

    @abstractmethod
    def is_feature_supported(self, feature_name: str) -> bool:
        """Belirli bir donanım özelliğinin desteklenip desteklenmediğini kontrol eder."""
        pass

    @abstractmethod
    def get_exposure_info(self) -> Tuple[float, float, float]:
        """Pozlama süresi bilgilerini (Mevcut, Min, Max) döndürür."""
        pass

    @abstractmethod
    def set_exposure(self, value: float) -> bool:
        """Pozlama süresini ayarlar."""
        pass

    @abstractmethod
    def get_gain_info(self) -> Tuple[float, float, float]:
        """Kazanç bilgilerini (Mevcut, Min, Max) döndürür."""
        pass

    @abstractmethod
    def set_gain(self, value: float) -> bool:
        """Kazanç değerini ayarlar."""
        pass

    @abstractmethod
    def get_white_balance_ratio(self, selector: int) -> float:
        """Kanal bazlı beyaz dengesi oranını döndürür."""
        pass

    @abstractmethod
    def set_white_balance_ratio(self, selector: int, value: float) -> bool:
        """Kanal bazlı beyaz dengesi oranını ayarlar."""
        pass

    @abstractmethod
    def save_settings(self) -> None:
        """Kamera ayarlarını kalıcı olarak kaydeder."""
        pass

    @abstractmethod
    def optimize_image(self) -> bool:
        """Otomatik görüntü optimizasyonunu tetikler."""
        pass
