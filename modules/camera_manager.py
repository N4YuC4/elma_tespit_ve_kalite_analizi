from typing import Optional
from .settings_manager import SettingsManager
from .opencv_camera import CvCamera
from .hik_camera import HikCamera

class CameraManager:
    """Factory and manager for camera backends."""
    def __init__(self, settings_manager: Optional[SettingsManager] = None):
        self.settings_manager = settings_manager or SettingsManager()
        self.current_camera = None

    def get_camera(self):
        """Create and return the camera instance based on settings."""
        camera_type = self.settings_manager.get('hardware', 'camera_type', 'standard')
        sdk_path = self.settings_manager.get('hardware', 'sdk_path', '')
        camera_serial = self.settings_manager.get('hardware', 'camera_serial', '')

        if camera_type == 'hikrobot':
            print(f"HikRobot kamerası başlatılıyor... (SDK: {sdk_path})")
            cam = HikCamera(sdk_path=sdk_path, target_serial=camera_serial)
            cam.settings_manager = self.settings_manager
            return cam
        else:
            print("Standart USB/Dahili kamera başlatılıyor...")
            return CvCamera(camera_index=0)
            
    def open_camera(self):
        """Helper to create and open in one go."""
        if self.current_camera:
            self.current_camera.close()
            
        self.current_camera = self.get_camera()
        success = self.current_camera.open()
        return success, self.current_camera

    def close_camera(self):
        """Kill-switch for the current camera."""
        if self.current_camera:
            self.current_camera.close()
            self.current_camera = None
