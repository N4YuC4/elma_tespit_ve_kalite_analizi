"""
# settings_manager.py

Bu modül, projenin tüm kalıcı ayarlarının (settings.yaml) okunması ve yazılmasından 
sorumludur. Kamera modeli, YOLO'nun ağırlığı, son açılan klasörün yolu veya GPU hızlandırmasının
açık olup olmadığı gibi konfigürasyon bilgilerini saklar, yükler ve uygulamanın geneline sunar.
"""

import os
import yaml
import copy
from typing import Any, Optional, Dict

class SettingsManager:
    """
    Uygulama ayarlarını bir YAML dosyası kullanarak yönetir.
    
    Yapılandırma parametrelerine tüm uygulama genelinde yükleme, kaydetme 
    ve erişim için merkezi bir yol sağlar. Varsayılan değerleri ve 
    dosya kalıcılığını yönetir.
    """
    
    # Kullanıcı tarafından arayüzden değiştirilebilen ayarlar
    DEFAULT_USER_SETTINGS: Dict[str, Dict[str, Any]] = {
        'paths': {
            'last_dir': ''
        },
        'analysis': {
            'use_gpu': False
        },
        'hardware': {
            'camera_type': 'standard',
            'sdk_path': '/opt/MVS' if os.name == 'posix' else r'C:\Program Files\MVS',
            'camera_serial': ''
        },
        'window': {
            'geometry': '',
        }
    }

    # Kod içine gömülü, dosya üzerinden değiştirilmeyen sabit ayarlar
    SYSTEM_CONSTANTS: Dict[str, Dict[str, Any]] = {
        'analysis': {
            'model_path': 'models/best.pt',
            'ref_count_per_class': 3,
            'mask_alpha': 0.4,
        }
    }

    def __init__(self, user_file: str = 'settings.yaml') -> None:
        """
        SettingsManager'ı başlatır.
        
        Args:
            user_file (str): Kullanıcı ayar dosyası.
        """
        base_path: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.user_filepath: str = os.path.join(base_path, user_file)
        
        # Geriye dönük uyumluluk için filepath değişkenini koru
        self.filepath = self.user_filepath
        
        self.settings: Dict[str, Any] = self.load()

    @property
    def config(self) -> Dict[str, Any]:
        """Ayarlar sözlüğüne 'config' ismiyle erişim sağlar (Geriye dönük uyumluluk)."""
        return self.settings

    def load(self) -> Dict[str, Any]:
        """
        Ayar dosyasını YAML'dan yükler. Sistem sabitleri ve kullanıcı ayarlarını birleştirir.
        
        Returns:
            Dict[str, Any]: Birleştirilmiş ayarlar sözlüğü.
        """
        # 1. Kullanıcı ayarlarını yükle
        user_settings = self._load_file(self.user_filepath, self.DEFAULT_USER_SETTINGS)
        
        # 2. Sistem sabitleri ile birleştir (Sistem sabitleri önceliklidir veya tabandır)
        final_settings = copy.deepcopy(self.SYSTEM_CONSTANTS)
        for section, content in user_settings.items():
            if section in final_settings:
                final_settings[section].update(content)
            else:
                final_settings[section] = content
                
        return final_settings

    def _load_file(self, filepath: str, defaults: Dict[str, Any]) -> Dict[str, Any]:
        """Belirtilen dosyayı yükler veya yoksa varsayılanları kaydeder."""
        if not os.path.exists(filepath):
            self._save_to_path(filepath, defaults)
            return copy.deepcopy(defaults)
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                loaded = yaml.safe_load(f) or {}
                final = copy.deepcopy(defaults)
                for key, value in loaded.items():
                    if isinstance(value, dict) and key in final:
                        final[key].update(value)
                    else:
                        final[key] = value
                return final
        except Exception as e:
            print(f"Hata ({filepath} yüklenirken): {e}")
            return copy.deepcopy(defaults)

    def save(self, settings_to_save: Optional[Dict[str, Any]] = None) -> None:
        """
        Ayarları settings.yaml dosyasına filtreleyerek kaydeder.
        """
        source = settings_to_save if settings_to_save is not None else self.settings
        
        # Sadece kullanıcı tarafından değiştirilebilir ayarları (window dahil) filtrele ve kaydet
        user_data = self._filter_settings(source, self.DEFAULT_USER_SETTINGS)
        self._save_to_path(self.user_filepath, user_data)

    def _filter_settings(self, source: Dict[str, Any], template: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Kaynak sözlüğü şablona göre filtreler."""
        filtered = {}
        for section, keys in template.items():
            if section in source:
                filtered[section] = {}
                for key in keys:
                    if key in source[section]:
                        filtered[section][key] = source[section][key]
        return filtered

    def _save_to_path(self, filepath: str, data: Dict[str, Any]) -> None:
        """Veriyi belirtilen dosyaya YAML olarak kaydeder."""
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                yaml.safe_dump(data, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:
            print(f"Hata ({filepath} kaydedilirken): {e}")

    def get(self, section: str, key: str, default: Any = None) -> Any:
        """İç içe geçmiş bir ayarı getirmek için yardımcı metot."""
        return self.settings.get(section, {}).get(key, default)

    def set(self, section: str, key: str, value: Any) -> None:
        """İç içe geçmiş bir ayarı bellekte güncellemek için yardımcı metot."""
        if section not in self.settings:
            self.settings[section] = {}
        self.settings[section][key] = value

