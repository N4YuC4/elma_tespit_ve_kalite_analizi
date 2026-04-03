import os
import yaml

class SettingsManager:
    # Hardcoded default values
    DEFAULT_SETTINGS = {
        'window': {
            'geometry': '', # Hex string from QByteArray
        },
        'paths': {
            'last_dir': ''
        },
        'analysis': {
            'ref_count_per_class': 3,
            'mask_alpha': 0.4,
            'model_path': 'models/best.pt',
            'use_gpu': False
        },
        'hardware': {
            'camera_type': 'standard', # 'standard' or 'hikrobot'
            'sdk_path': '/opt/MVS' if os.name == 'posix' else r'C:\Program Files\MVS',
            'camera_serial': ''
        }
    }

    def __init__(self, filename='settings.yaml'):
        # Save settings in the same directory as the script/executable
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.filepath = os.path.join(base_path, filename)
        self.settings = self.load()

    def load(self):
        """Load settings from YAML or return defaults."""
        if not os.path.exists(self.filepath):
            # If not exists, save defaults and return them
            self.save(self.DEFAULT_SETTINGS)
            return self.DEFAULT_SETTINGS.copy()
        
        try:
            with open(self.filepath, 'r', encoding='utf-8') as f:
                loaded = yaml.safe_load(f)
                # Merge with defaults to ensure all keys exist
                final_settings = self.DEFAULT_SETTINGS.copy()
                if loaded:
                    # Recursive merge could be better, but for this flat structure:
                    for key, value in loaded.items():
                        if isinstance(value, dict) and key in final_settings:
                           final_settings[key].update(value)
                        else:
                           final_settings[key] = value
                return final_settings
        except Exception as e:
            print(f"Ayarlar yüklenirken hata: {e}")
            return self.DEFAULT_SETTINGS.copy()

    def save(self, settings_to_save=None):
        """Save current or provided settings to YAML."""
        if settings_to_save is None:
            settings_to_save = self.settings
            
        try:
            with open(self.filepath, 'w', encoding='utf-8') as f:
                yaml.safe_dump(settings_to_save, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:
            print(f"Ayarlar kaydedilirken hata: {e}")

    def get(self, section, key, default=None):
        """Helper to get a nested setting."""
        return self.settings.get(section, {}).get(key, default)

    def set(self, section, key, value):
        """Helper to set a nested setting."""
        if section not in self.settings:
            self.settings[section] = {}
        self.settings[section][key] = value
