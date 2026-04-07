"""
# settings_manager.py

Bu modül, projenin tüm kalıcı ayarlarının (settings.yaml) okunması ve yazılmasından 
sorumludur. Kamera modeli, YOLO'nun ağırlığı, son açılan klasörün yolu veya GPU hızlandırmasının
açık olup olmadığı gibi konfigürasyon bilgilerini saklar, yükler ve uygulamanın geneline sunar.
"""

import os
import yaml
from typing import Any, Optional, Dict

class SettingsManager:
    """
    Uygulama ayarlarını bir YAML dosyası kullanarak yönetir.
    
    Yapılandırma parametrelerine tüm uygulama genelinde yükleme, kaydetme 
    ve erişim için merkezi bir yol sağlar. Varsayılan değerleri ve 
    dosya kalıcılığını yönetir.
    """
    
    # Tüm yapılandırma bölümleri için varsayılan değerler
    DEFAULT_SETTINGS: Dict[str, Dict[str, Any]] = {
        'window': {
            'geometry': '',  # QByteArray'den gelen Hex dizisi (PyQt pencere durumu)
        },
        'paths': {
            'last_dir': ''   # Dosya iletişim kutularında kullanılan son dizin
        },
        'analysis': {
            'ref_count_per_class': 3,
            'mask_alpha': 0.4,
            'model_path': 'models/best.pt',
            'use_gpu': False
        },
        'hardware': {
            'camera_type': 'standard',  # Seçenekler: 'standard' (OpenCV) veya 'hikrobot'
            'sdk_path': '/opt/MVS' if os.name == 'posix' else r'C:\Program Files\MVS',
            'camera_serial': ''
        }
    }

    def __init__(self, filename: str = 'settings.yaml') -> None:
        """
        SettingsManager'ı başlatır.
        
        Args:
            filename (str): Ayar dosyasının adı. Varsayılan: 'settings.yaml'.
        """
        # Ayarları betik/çalıştırılabilir dosya ile aynı dizine kaydet
        base_path: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.filepath: str = os.path.join(base_path, filename)
        self.settings: Dict[str, Any] = self.load()

    @property
    def config(self) -> Dict[str, Any]:
        """Ayarlar sözlüğüne 'config' ismiyle erişim sağlar (Geriye dönük uyumluluk)."""
        return self.settings

    def load(self) -> Dict[str, Any]:
        """
        Ayar dosyasını YAML'dan yükler veya dosya yoksa varsayılanları döndürür.
        
        Dosya eksikse varsayılan değerlerle oluşturur. Dosyadaki değerler eksikse 
        varsayılanlarla birleştirilir.
        
        Returns:
            Dict[str, Any]: Yüklenen ayarlar sözlüğü.
        """
        if not os.path.exists(self.filepath):
            # Dosya yoksa varsayılanları kaydet ve döndür
            self.save(self.DEFAULT_SETTINGS)
            return self.DEFAULT_SETTINGS.copy()
        
        try:
            with open(self.filepath, 'r', encoding='utf-8') as f:
                loaded: Optional[Dict[str, Any]] = yaml.safe_load(f)
                # Tüm anahtarların mevcut olduğundan emin olmak için varsayılanlarla birleştir
                final_settings: Dict[str, Any] = self.DEFAULT_SETTINGS.copy()
                if loaded:
                    # Her bölüm için yüzeysel birleştirme yap
                    for key, value in loaded.items():
                        if isinstance(value, dict) and key in final_settings:
                           final_settings[key].update(value)
                        else:
                           final_settings[key] = value
                return final_settings
        except Exception as e:
            print(f"Ayarlar yüklenirken hata: {e}")
            return self.DEFAULT_SETTINGS.copy()

    def save(self, settings_to_save: Optional[Dict[str, Any]] = None) -> None:
        """
        Mevcut veya sağlanan ayarları YAML dosyasına kaydeder.
        
        Args:
            settings_to_save (Dict[str, Any], opsiyonel): Kaydedilecek ayarlar sözlüğü. 
                None ise self.settings kullanılır.
        """
        if settings_to_save is None:
            settings_to_save = self.settings
            
        try:
            with open(self.filepath, 'w', encoding='utf-8') as f:
                yaml.safe_dump(settings_to_save, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:
            print(f"Ayarlar kaydedilirken hata: {e}")

    def get(self, section: str, key: str, default: Any = None) -> Any:
        """
        İç içe geçmiş bir ayarı getirmek için yardımcı metot.
        
        Args:
            section (str): Üst seviye bölüm adı.
            key (str): Bölüm içindeki anahtar.
            default (Any, opsiyonel): Anahtar bulunamazsa döndürülecek değer.
            
        Returns:
            Any: Yapılandırma değeri veya varsayılan.
        """
        return self.settings.get(section, {}).get(key, default)

    def set(self, section: str, key: str, value: Any) -> None:
        """
        İç içe geçmiş bir ayarı bellekte güncellemek için yardımcı metot.
        
        Not: Bu işlem otomatik olarak diske kaydetmez. Güncellemeden sonra save() çağrılmalıdır.
        
        Args:
            section (str): Üst seviye bölüm adı.
            key (str): Bölüm içindeki anahtar.
            value (Any): Ayarlanacak yeni değer.
        """
        if section not in self.settings:
            self.settings[section] = {}
        self.settings[section][key] = value
