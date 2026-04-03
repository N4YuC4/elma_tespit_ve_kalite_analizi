import sys
import os
import numpy as np
import cv2
import ctypes
from .camera_interface import CameraBase

class HikCamera(CameraBase):
    """
    Industrial camera implementation for Hikrobot (MVS SDK).
    Requires the official MVS SDK to be installed (includes MvImport).
    """
    def __init__(self, sdk_path=None, target_serial=None):
        self.sdk_path = sdk_path or ("/opt/MVS" if os.name == 'posix' else r'C:\Program Files\MVS')
        self.target_serial = target_serial
        self.handle = None
        self.device_list = None
        self.is_started = False
        self.MvCameraControl = None
        self.MvCameraControlModule = None
        self._initialized = False
        self.settings_manager = None # Will be set by manager
        
        # Software Color Balance Fallback
        self.sw_red_gain = 1.0
        self.sw_green_gain = 1.0
        self.sw_blue_gain = 1.0
        self._trigger_auto_wb_countdown = 0 # Count frames for adjustment

    def _setup_sdk(self):
        """Locate and import the MVS Python SDK with path fixes for Linux."""
        if self._initialized:
            return True
            
        # Linux specific library path fix
        if os.name == 'posix':
            lib_path = os.path.join(self.sdk_path, "lib", "64")
            if os.path.exists(lib_path):
                # Add to LD_LIBRARY_PATH dynamically for this process
                if 'LD_LIBRARY_PATH' in os.environ:
                    os.environ['LD_LIBRARY_PATH'] += f":{lib_path}"
                else:
                    os.environ['LD_LIBRARY_PATH'] = lib_path
            
            # Also add bin path just in case
            bin_path = os.path.join(self.sdk_path, "bin")
            if os.path.exists(bin_path):
                os.environ['PATH'] += f":{bin_path}"

        python_sdk_path = os.path.join(self.sdk_path, "Development", "Samples", "Python", "MvImport")
        if not os.path.exists(python_sdk_path):
            # Try Linux default path 1
            python_sdk_path = os.path.join(self.sdk_path, "Samples", "64", "Python", "MvImport")
        
        if not os.path.exists(python_sdk_path):
            # Try alternate path found in some SDK versions
            python_sdk_path = os.path.join(self.sdk_path, "Samples", "Python", "MvImport")
            
        if not os.path.exists(python_sdk_path):
            print(f"Hata: MvImport dizini bulunamadı. SDK yolu doğru mu? Checked: {python_sdk_path}")
            return False
            
        if python_sdk_path not in sys.path:
            sys.path.insert(0, python_sdk_path)
            
        try:
            import MvCameraControl_class
            self.MvCameraControlModule = MvCameraControl_class
            self.MvCameraControl = MvCameraControl_class.MvCamera
            self._initialized = True
            return True
        except Exception as e:
            print(f"Hata: MvCameraControl_class yüklenemedi. Bağımlılıklar eksik olabilir: {e}")
            return False

    def _parse_device_info(self, mvcc_dev_info):
        """Extract Model and Serial Number from pointer to device info structure."""
        try:
            # Dereference pointer
            dev = mvcc_dev_info.contents
            str_serial = ""
            str_model = "HikRobot Camera"
            
            if dev.nTLayerType == 0x00000001: # GigE
                # Serial
                for r in dev.SpecialInfo.stGigEInfo.chSerialNumber:
                    if r == 0: break
                    str_serial += chr(r)
                # Model
                model_name = ""
                for r in dev.SpecialInfo.stGigEInfo.chModelName:
                    if r == 0: break
                    model_name += chr(r)
                if model_name: str_model = model_name
                    
            elif dev.nTLayerType == 0x00000002 or dev.nTLayerType == 0x00000004: # USB / USB3V
                # Serial
                for r in dev.SpecialInfo.stUsb3VInfo.chSerialNumber:
                    if r == 0: break
                    str_serial += chr(r)
                # Model
                model_name = ""
                for r in dev.SpecialInfo.stUsb3VInfo.chModelName:
                    if r == 0: break
                    model_name += chr(r)
                if model_name: str_model = model_name
                
            return str_model.strip(), str_serial.strip()
        except Exception as e:
            print(f"Cihaz bilgisi okuma hatası: {e}")
            return "Bilinmeyen Cihaz", ""

    def list_devices(self):
        """Return a list of dicts with connected devices information."""
        if not self._setup_sdk():
            return []
            
        try:
            device_list = self.MvCameraControlModule.MV_CC_DEVICE_INFO_LIST()
            # 0x7FFFFFFF: All device types (GigE, USB, CameraLink, etc.)
            ret = self.MvCameraControl.MV_CC_EnumDevices(0x7FFFFFFF, device_list)
            
            devices = []
            if ret == 0:
                for i in range(0, device_list.nDeviceNum):
                    model, sn = self._parse_device_info(device_list.pDeviceInfo[i])
                    devices.append({'model': model, 'sn': sn})
            else:
                print(f"Uyarı: Cihaz tarama hatası (Kod: 0x{ret:08x})")
            return devices
        except Exception as e:
            print(f"Cihaz listeleme sırasında istisna: {e}")
            return []

    def open(self):
        """Enumerate devices and open the specified (or first) available one."""
        if not self._setup_sdk():
            return False
            
        try:
            # 1. Correctly instantiate the device list structure from the module
            device_list = self.MvCameraControlModule.MV_CC_DEVICE_INFO_LIST()
            
            # 2. Call EnumDevices with broad mask
            ret = self.MvCameraControl.MV_CC_EnumDevices(0x7FFFFFFF, device_list)
            if ret != 0:
                print(f"Hata: HikRobot cihaz tarama başarısız (Kod: 0x{ret:08x})")
                return False
                
            if device_list.nDeviceNum == 0:
                print("Hata: HikRobot cihazı bulunamadı.")
                return False

            self.device_list = device_list
            
            # 3. Find target device (by SN or fallback to first)
            selected_index = 0
            if self.target_serial:
                found = False
                for i in range(0, device_list.nDeviceNum):
                    _, sn = self._parse_device_info(device_list.pDeviceInfo[i])
                    if sn == self.target_serial:
                        selected_index = i
                        found = True
                        break
                if not found:
                    print(f"Uyarı: Seri No {self.target_serial} bulunamadı, ilk cihaza bağlanılıyor.")

            # 4. Create Handle and Open Device
            self.handle = self.MvCameraControl()
            # Passing .contents because MV_CC_CreateHandle takes byref(stDevInfo)
            ret = self.handle.MV_CC_CreateHandle(device_list.pDeviceInfo[selected_index].contents)
            if ret != 0:
                print(f"Hata: Cihaz handle oluşturulamadı (Kod: 0x{ret:08x})")
                return False
                
            # 3. Import SDK modules if not already
            self._setup_sdk()

            # 4. Initialize and Open
            ret = self.handle.MV_CC_OpenDevice()
            if ret != 0: return False

            # Explicitly turn OFF auto modes at boot to prevent them from overriding loaded settings
            self.set_auto_mode("ExposureAuto", 0)
            self.set_auto_mode("BalanceWhiteAuto", 0)
            
            # 💾 LOAD PERSISTENT SETTINGS
            self.load_settings()

            # 5. Start Grabbing
            ret = self.handle.MV_CC_StartGrabbing()
            if ret == 0:
                self.is_started = True
                print("HikRobot kamerası başarıyla başlatıldı.")
                return True
            else:
                print(f"Hata: Görüntü alımı başlatılamadı (Kod: 0x{ret:08x})")
                return False
        except Exception as e:
            print(f"HikRobot başlatılırken kritik hata: {e}")
            import traceback
            traceback.print_exc()
            return False

    def close(self):
        """Safe shutdown."""
        if self.handle:
            if self.is_started:
                self.handle.MV_CC_StopGrabbing()
            self.handle.MV_CC_CloseDevice()
            self.handle.MV_CC_DestroyHandle()
            self.handle = None
            self.is_started = False

    def is_feature_supported(self, feature_name):
        """Check if a GenICam feature/node exists and is accessible on this model."""
        if not self.handle: return False
        
        # We try to get the type or value to see if the node exists
        stFloatValue = self.MvCameraControlModule.MVCC_FLOATVALUE()
        ret = self.handle.MV_CC_GetFloatValue(feature_name, stFloatValue)
        if ret == 0: return True
        
        stEnumValue = self.MvCameraControlModule.MVCC_ENUMVALUE()
        ret = self.handle.MV_CC_GetEnumValue(feature_name, stEnumValue)
        if ret == 0: return True
        
        return False

    def get_exposure_info(self):
        """Get current exposure, min, and max values."""
        if not self.handle: return 0, 0, 0
        stFloatValue = self.MvCameraControlModule.MVCC_FLOATVALUE()
        ret = self.handle.MV_CC_GetFloatValue("ExposureTime", stFloatValue)
        if ret == 0:
            return stFloatValue.fCurValue, stFloatValue.fMin, stFloatValue.fMax
        return 0, 0, 0

    def set_exposure(self, value):
        """Set manual exposure time (microseconds)."""
        if not self.handle: return False
        # Disable auto exposure first if supported
        if self.is_feature_supported("ExposureAuto"):
            self.handle.MV_CC_SetEnumValue("ExposureAuto", 0)
        ret = self.handle.MV_CC_SetFloatValue("ExposureTime", float(value))
        return ret == 0

    def get_gain_info(self):
        """Get current gain, min, and max values."""
        if not self.handle: return 0, 0, 0
        stFloatValue = self.MvCameraControlModule.MVCC_FLOATVALUE()
        ret = self.handle.MV_CC_GetFloatValue("Gain", stFloatValue)
        if ret == 0:
            return stFloatValue.fCurValue, stFloatValue.fMin, stFloatValue.fMax
        return 0, 0, 0

    def set_gain(self, value):
        """Set manual gain (dB)."""
        if not self.handle: return False
        # Disable auto gain first if supported
        if self.is_feature_supported("GainAuto"):
            self.handle.MV_CC_SetEnumValue("GainAuto", 0)
        ret = self.handle.MV_CC_SetFloatValue("Gain", float(value))
        return ret == 0

    def apply_settings(self, exp=None, gain=None, r=None, b=None):
        """Save settings to software state and optionally hardware."""
        if exp is not None: self.set_exposure(exp)
        if gain is not None: self.set_gain(gain)
        if r is not None: self.sw_red_gain = float(r)
        if b is not None: self.sw_blue_gain = float(b)
        self.save_settings()

    def save_settings(self):
        """Persist current settings to settings_manager."""
        if self.settings_manager:
            # We use float to get current HW values to be sure
            cur_exp, _, _ = self.get_exposure_info()
            cur_gain, _, _ = self.get_gain_info()
            
            camera_settings = {
                'exposure': float(cur_exp) if cur_exp else 10000.0,
                'gain': float(cur_gain) if cur_gain else 0.0,
                'sw_red_gain': float(self.sw_red_gain),
                'sw_blue_gain': float(self.sw_blue_gain)
            }
            self.settings_manager.set('camera_params', 'config', camera_settings)
            self.settings_manager.save() # Call save() to persist to disk!
            
    def load_settings(self):
        """Load settings from settings_manager."""
        if self.settings_manager:
            params = self.settings_manager.get('camera_params', 'config', {})
            if params:
                print(f"DEBUG: Kamera ayarları yükleniyor: {params}")
                
                # Sanity Check: If exposure is too low (< 2000), it's likely a bad capture or dark boot.
                exp_val = params.get('exposure', 15000.0)
                if exp_val < 2000:
                    exp_val = 15000.0 # Standard indoor value
                    
                self.set_exposure(exp_val)
                self.set_gain(params.get('gain', 0.0))
                self.sw_red_gain = params.get('sw_red_gain', 1.0)
                self.sw_blue_gain = params.get('sw_blue_gain', 1.0)
                
                # If values were reset or it looks suspicious, trigger optimization
                if exp_val == 15000.0:
                    self.optimize_image()

    def set_white_balance_ratio(self, selector, value):
        """Set WB ratio. Tries hardware first, then falls back to software gain."""
        if not self.handle: return False
        
        # 🟢 Software Fallback (Always update these so it works even if HW fails)
        if selector == 0: self.sw_red_gain = float(value)
        elif selector == 1: self.sw_green_gain = float(value)
        elif selector == 2: self.sw_blue_gain = float(value)

        try:
            # Try to force Auto Balance to OFF
            self.handle.MV_CC_SetEnumValue("BalanceWhiteAuto", 0)
            self.handle.MV_CC_SetEnumValue("BalanceRatioSelector", selector)
            ret = self.handle.MV_CC_SetFloatValue("BalanceRatio", float(value))
            return ret == 0
        except Exception as e:
            # Silently fallback to software gain
            return True

    def get_white_balance_ratio(self, selector):
        """Return either hardware or software gain."""
        if selector == 0: return self.sw_red_gain
        if selector == 1: return self.sw_green_gain
        if selector == 2: return self.sw_blue_gain
        return 1.0

    def set_auto_mode(self, feature, mode):
        """Set Auto mode (0:Off, 1:Once, 2:Continuous) safely."""
        if not self.handle: return False
        if self.is_feature_supported(feature):
            return self.handle.MV_CC_SetEnumValue(feature, mode) == 0
        return False

    def optimize_image(self):
        """Hardware fails? Use software auto-white balance logic for multiple frames."""
        if not self.handle: return False
        
        # 1. Try hardware optimization (Exposure)
        self.set_auto_mode("ExposureAuto", 1)
        
        # 2. Trigger software white balance for the next N frames to account for hardware lag
        self._trigger_auto_wb_countdown = 15 # Approx 0.5s at 30fps
        return True

    def _apply_software_auto_wb(self, frame):
        """Grey World Algorithm with dark-frame rejection."""
        # Calculate average brightness to ensure we aren't balancing a black screen
        avg_brightness = np.mean(frame)
        if avg_brightness < 10: # Image is too dark to balance colors accurately
            return
            
        # Calculate average B, G, R
        avg_b = np.mean(frame[:, :, 0])
        avg_g = np.mean(frame[:, :, 1])
        avg_r = np.mean(frame[:, :, 2])
        
        # Avoid division by zero
        if avg_b < 1: avg_b = 1
        if avg_r < 1: avg_r = 1
        if avg_g < 1: avg_g = 1
        
        # Balance relative to Green
        target_r = avg_g / avg_r
        target_b = avg_g / avg_b
        
        # Smooth transition (Low-pass filter to prevent jitter during countdown)
        self.sw_red_gain = 0.7 * self.sw_red_gain + 0.3 * target_r
        self.sw_blue_gain = 0.7 * self.sw_blue_gain + 0.3 * target_b
        self.sw_green_gain = 1.0
        
        # Limit gains
        self.sw_red_gain = np.clip(self.sw_red_gain, 0.5, 5.0)
        self.sw_blue_gain = np.clip(self.sw_blue_gain, 0.5, 5.0)
        
        if self._trigger_auto_wb_countdown == 1:
            # Save final stable values
            self.save_settings()
            print(f"DEBUG: Renk Dengelendi - R: {self.sw_red_gain:.2f}, B: {self.sw_blue_gain:.2f}")

    def get_frame(self):
        """Read a frame and convert to BGR using SDK's internal conversion engine."""
        if not self.is_opened():
            return False, None
            
        # Define source buffer
        data_buf_size = 20 * 1024 * 1024 # 20MB Max
        pData = (ctypes.c_ubyte * data_buf_size)()
        stFrameInfo = self.MvCameraControlModule.MV_FRAME_OUT_INFO_EX()
        
        ret = self.handle.MV_CC_GetOneFrameTimeout(pData, data_buf_size, stFrameInfo, 1000)
        if ret == 0:
            w, h = stFrameInfo.nWidth, stFrameInfo.nHeight
            
            # Destination Format: PixelType_Gvsp_BGR8_Packed (standard OpenCV BGR)
            enDstPixelType = 0x02180015
            
            # Calculate destination buffer size (3 bytes per pixel for BGR)
            nDstBufferSize = w * h * 3
            pDstBuffer = (ctypes.c_ubyte * nDstBufferSize)()
            
            # Setup conversion parameter
            stConvertParam = self.MvCameraControlModule.MV_CC_PIXEL_CONVERT_PARAM()
            stConvertParam.nWidth = w
            stConvertParam.nHeight = h
            stConvertParam.pSrcData = pData
            stConvertParam.nSrcDataLen = stFrameInfo.nFrameLen
            stConvertParam.enSrcPixelType = stFrameInfo.enPixelType
            stConvertParam.enDstPixelType = enDstPixelType
            stConvertParam.pDstBuffer = pDstBuffer
            stConvertParam.nDstLen = nDstBufferSize
            stConvertParam.nDstBufferSize = nDstBufferSize
            
            # Perform conversion in SDK's C memory
            ret_conv = self.handle.MV_CC_ConvertPixelType(stConvertParam)
            if ret_conv == 0:
                frame_data = np.frombuffer(pDstBuffer, count=nDstBufferSize, dtype=np.uint8)
                frame = frame_data.reshape((h, w, 3))
                
                # 🛠️ SOFTWARE AUTO WB TRIGGER (Countdown mode)
                if self._trigger_auto_wb_countdown > 0:
                    self._apply_software_auto_wb(frame)
                    self._trigger_auto_wb_countdown -= 1

                # 🛠️ SOFTWARE COLOR CORRECTION (Guaranteed fix for greenish tint)
                if self.sw_red_gain != 1.0 or self.sw_blue_gain != 1.0 or self.sw_green_gain != 1.0:
                    # BGR order in frame
                    # Normalize gains (relative to green if needed, but here absolute is fine)
                    f_frame = frame.astype(np.float32)
                    f_frame[:, :, 0] *= self.sw_blue_gain   # B
                    f_frame[:, :, 1] *= self.sw_green_gain  # G
                    f_frame[:, :, 2] *= self.sw_red_gain    # R
                    frame = np.clip(f_frame, 0, 255).astype(np.uint8)
                
                return True, frame
            else:
                return False, None
        
        return False, None

    def is_opened(self):
        """Check status."""
        return self.handle is not None and self.is_started
