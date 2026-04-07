"""
# hik_camera.py

Bu modül, doğrudan HikRobot marka (ya da MVS SDK uyumlu) endüstriyel kameralarla 
iletişim kuran çekirdek donanım sürücüsüdür. Kameranın donanımsal renk dengesini, 
kazancını, pozlamasını asamble olarak yönetir, görüntüleri yüksek hızda RAW formatından 
yazılımın işleyebileceği (BGR) renklere dönüştürür.
"""

import sys
import os
from typing import TYPE_CHECKING, Optional, Tuple, Any
import numpy as np
import cv2
import ctypes

try:
    if TYPE_CHECKING:
        from .camera_interface import CameraBase
        from .settings_manager import SettingsManager
    else:
        from .camera_interface import CameraBase
        from .settings_manager import SettingsManager
except ImportError:
    # Modül doğrudan çalıştırıldığında (script olarak) üst paket bulunamazsa fallback
    from camera_interface import CameraBase
    from settings_manager import SettingsManager

class HikCamera(CameraBase):
    """
    HikRobot (MVS SDK) için endüstriyel kamera uygulaması.
    
    HikRobot endüstriyel kameraları için yüksek performanslı bir adaptör sağlar. 
    MVS SDK'sını asenkron uyumlu yöntemlerle ve otomatik görüntü optimizasyon 
    mantığıyla sarmalar.
    """
    def __init__(self, sdk_path: Optional[str] = None, target_serial: Optional[str] = None) -> None:
        """
        HikCamera adaptörünü başlatır.
        
        Args:
            sdk_path (str, opsiyonel): MVS SDK'nın kök dizini.
                Varsayılan: '/opt/MVS' (Linux) veya 'C:\\Program Files\\MVS' (Windows).
            target_serial (str, opsiyonel): Açılacak belirli kameranın seri numarası.
                None ise bulunan ilk kamera kullanılır.
        """
        super().__init__()
        self.sdk_path = sdk_path or ("/opt/MVS" if os.name == 'posix' else r'C:\Program Files\MVS')
        self.target_serial = target_serial
        # SDK tanıtıcıları ve durumu
        self.MvCameraControl: Any = None
        self.MvCameraControlModule: Any = None
        self._initialized: bool = False
        self.handle: Any = None
        self.device_list: Any = None
        self.is_started: bool = False
        self.settings_manager: Optional['SettingsManager'] = None

        # Yazılımsal Renk Dengesi Yedeği (Donanım WB başarısız olursa)
        self.sw_red_gain: float = 1.0
        self.sw_green_gain: float = 1.0
        self.sw_blue_gain: float = 1.0
        self._trigger_auto_wb_countdown: int = 0

        # Performans: Önceden ayrılmış tampon bellekler (Buffers)
        self._src_buf: Any = None
        self._src_buf_size: int = 0
        self._dst_buf: Any = None
        self._dst_buf_size: int = 0
        self._frame_info: Any = None
        self._last_resolution: Tuple[int, int] = (0, 0)
        self._color_lut: Optional[np.ndarray] = None
        self._lut_gains: Tuple[float, float, float] = (1.0, 1.0, 1.0)

    def _setup_sdk(self) -> bool:
        """
        Linux için yol düzeltmeleriyle birlikte MVS Python SDK'sını bulur ve içe aktarır.
        
        SDK'nın paylaşılan kütüphanelerine ve Python modüllerine erişilebilmesini 
        sağlamak için sys.path ve ortam değişkenlerini (LD_LIBRARY_PATH) dinamik olarak ayarlar.
        
        Returns:
            bool: SDK başarıyla yüklendiyse True.
        """
        if self._initialized:
            return True
            
        # Linux'a özgü kütüphane yolu düzeltmesi
        if os.name == 'posix':
            lib_path = os.path.join(self.sdk_path, "lib", "64")
            if os.path.exists(lib_path):
                # Bu işlem için LD_LIBRARY_PATH değişkenine dinamik olarak ekle
                if 'LD_LIBRARY_PATH' in os.environ:
                    os.environ['LD_LIBRARY_PATH'] += f":{lib_path}"
                else:
                    os.environ['LD_LIBRARY_PATH'] = lib_path
            
            # Her ihtimale karşı bin yolunu da ekle
            bin_path = os.path.join(self.sdk_path, "bin")
            if os.path.exists(bin_path):
                os.environ['PATH'] += f":{bin_path}"

        python_sdk_path = os.path.join(self.sdk_path, "Development", "Samples", "Python", "MvImport")
        if not os.path.exists(python_sdk_path):
            # Linux varsayılan yolu 1 dene
            python_sdk_path = os.path.join(self.sdk_path, "Samples", "64", "Python", "MvImport")
        
        if not os.path.exists(python_sdk_path):
            # Bazı SDK sürümlerinde bulunan alternatif yolu dene
            python_sdk_path = os.path.join(self.sdk_path, "Samples", "Python", "MvImport")
            
        if not os.path.exists(python_sdk_path):
            print(f"Hata: MvImport dizini bulunamadı. SDK yolu doğru mu? Checked: {python_sdk_path}")
            return False
            
        if python_sdk_path not in sys.path:
            sys.path.insert(0, python_sdk_path)
            
        try:
            # SDK standart arama yolunda olmadığı için dinamik içe aktarma kullanıyoruz.
            # pylint: disable=import-error
            import MvCameraControl_class # type: ignore
            self.MvCameraControlModule = MvCameraControl_class
            self.MvCameraControl = MvCameraControl_class.MvCamera
            self._initialized = True
            return True
        except ImportError as e:
            print(f"Hata: MvCameraControl_class yüklenemedi. Bağımlılıklar eksik olabilir: {e}")
            return False
        except Exception as e:
            print(f"Kritik hata: HikRobot SDK yükleme sırasında beklenmeyen bir sorun oluştu: {e}")
            return False

    def _parse_device_info(self, mvcc_dev_info: Any) -> Tuple[str, str]:
        """
        Ham SDK cihaz bilgisi yapısından Model ve Seri Numarasını çıkarır.
        
        Args:
            mvcc_dev_info: MV_CC_DEVICE_INFO yapısına C-stili işaretçi.
            
        Returns:
            Tuple[str, str]: (Model Adı, Seri Numarası).
        """
        # (Uygulama zaten düzgün çalışıyor, sadece dökümantasyon ve tip güncellendi)
        try:
            # İşaretçiyi dereferans et
            dev = mvcc_dev_info.contents
            str_serial = ""
            str_model = "HikRobot Kamera"
            
            if dev.nTLayerType == 0x00000001: # GigE
                # Seri No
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
                # Seri No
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

    def list_devices(self) -> list:
        """
        Bağlı tüm HikRobot kameralarını tarar ve döndürür.
        
        Returns:
            list: [{'model': str, 'sn': str}, ...] formatında sözlük listesi.
        """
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

    def open(self) -> bool:
        """
        Kamerayı başlatır ve bağlantı kurar.
        
        Adımlar:
        1. Cihazları listeler.
        2. Hedef seri numarasını eşleştirir (veya ilk bulunanı kullanır).
        3. SDK handle oluşturur ve iletişimi açar.
        4. Kalıcı kullanıcı ayarlarını yükler.
        5. Görüntü yakalama motorunu başlatır.
        
        Returns:
            bool: Başarılıysa True.
        """
        if not self._setup_sdk():
            return False
            
        try:
            # 1. Modülden cihaz listesi yapısını doğru şekilde oluştur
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
            
            # 3. Hedef cihazı bul (Seri No ile eşleştir veya ilkine dön)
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

            # 4. Tanıtıcı Oluştur ve Cihazı Aç
            self.handle = self.MvCameraControl()
            # .contents geçiliyor çünkü MV_CC_CreateHandle byref(stDevInfo) alır
            ret = self.handle.MV_CC_CreateHandle(device_list.pDeviceInfo[selected_index].contents)
            if ret != 0:
                print(f"Hata: Cihaz handle oluşturulamadı (Kod: 0x{ret:08x})")
                return False
                
            # Hazır değilse SDK modüllerini başlat
            self._setup_sdk()

            # Başlat ve Aç
            ret = self.handle.MV_CC_OpenDevice()
            if ret != 0: return False

            # Yüklenen ayarların üzerine yazılmasını önlemek için başlatma sırasında otomatik modları KAPALI konuma getir
            self.set_auto_mode("ExposureAuto", 0)
            self.set_auto_mode("BalanceWhiteAuto", 0)
            
            # LOAD PERSISTENT SETTINGS
            self.load_settings()

            # Start Grabbing (start_acquisition metodu üzerinden)
            if self.start_acquisition():
                print("HikRobot kamerası başarıyla başlatıldı.")
                return True
            else:
                return False
        except Exception as e:
            print(f"HikRobot başlatılırken kritik hata: {e}")
            return False

    def start_acquisition(self) -> bool:
        """Donanım seviyesinde görüntü akışını başlatır."""
        if not self.handle: return False
        ret = self.handle.MV_CC_StartGrabbing()
        if ret == 0:
            self.is_started = True
            return True
        return False

    def stop_acquisition(self) -> None:
        """Donanım seviyesinde görüntü akışını durdurur."""
        if self.handle and self.is_started:
            self.handle.MV_CC_StopGrabbing()
            self.is_started = False

    def close(self) -> None:
        """
        Kamerayı güvenli bir şekilde kapatır.
        
        Görüntü yakalamayı durdurur, iletişimi keser ve SDK handle'larını serbest bırakır.
        """
        if self.handle:
            self.stop_acquisition()
            self.handle.MV_CC_CloseDevice()
            self.handle.MV_CC_DestroyHandle()
            self.handle = None
            self.is_started = False

    def is_feature_supported(self, feature_name: str) -> bool:
        """
        Belirli bir GenICam özelliğinin bu kamera modelinde desteklenip desteklenmediğini kontrol eder.
        
        Args:
            feature_name (str): GenICam düğüm adı (ör. 'ExposureTime').
            
        Returns:
            bool: Destekleniyor ve erişilebilirse True.
        """
        if not self.handle: return False
        
        stFloatValue = self.MvCameraControlModule.MVCC_FLOATVALUE()
        ret = self.handle.MV_CC_GetFloatValue(feature_name, stFloatValue)
        if ret == 0: return True
        
        stEnumValue = self.MvCameraControlModule.MVCC_ENUMVALUE()
        ret = self.handle.MV_CC_GetEnumValue(feature_name, stEnumValue)
        if ret == 0: return True
        
        return False

    def get_exposure_info(self) -> Tuple[float, float, float]:
        """
        Mevcut pozlama ayarlarını donanımdan okur.
        
        Returns:
            Tuple[float, float, float]: (Mevcut, Min, Max) mikrosaniye cinsinden pozlama.
        """
        if not self.handle: return 0, 0, 0
        stFloatValue = self.MvCameraControlModule.MVCC_FLOATVALUE()
        ret = self.handle.MV_CC_GetFloatValue("ExposureTime", stFloatValue)
        if ret == 0:
            return stFloatValue.fCurValue, stFloatValue.fMin, stFloatValue.fMax
        return 0, 0, 0

    def set_exposure(self, value: float) -> bool:
        """
        Kamera pozlama süresini ayarlar.
        
        Manuel değerin etkinleşmesini sağlamak için Otomatik Pozlamayı devre dışı bırakır.
        
        Args:
            value (float): Mikrosaniye cinsinden pozlama süresi.
            
        Returns:
            bool: Donanım komutu başarılıysa True.
        """
        if not self.handle: return False
        # Destekleniyorsa önce otomatik pozlamayı kapat
        if self.is_feature_supported("ExposureAuto"):
            self.handle.MV_CC_SetEnumValue("ExposureAuto", 0)
        ret = self.handle.MV_CC_SetFloatValue("ExposureTime", float(value))
        return ret == 0

    def get_gain_info(self) -> Tuple[float, float, float]:
        """
        Mevcut kazanç ayarlarını donanımdan okur.
        
        Returns:
            Tuple[float, float, float]: (Mevcut, Min, Max) dB cinsinden kazanç.
        """
        if not self.handle: return 0, 0, 0
        stFloatValue = self.MvCameraControlModule.MVCC_FLOATVALUE()
        ret = self.handle.MV_CC_GetFloatValue("Gain", stFloatValue)
        if ret == 0:
            return stFloatValue.fCurValue, stFloatValue.fMin, stFloatValue.fMax
        return 0, 0, 0

    def set_gain(self, value: float) -> bool:
        """
        Analog kamera kazancını ayarlar.
        
        Manuel değerin etkinleşmesini sağlamak için Otomatik Kazancı devre dışı bırakır.
        
        Args:
            value (float): dB cinsinden kazanç değeri.
            
        Returns:
            bool: Donanım komutu başarılıysa True.
        """
        if not self.handle: return False
        # Destekleniyorsa önce otomatik kazancı kapat
        if self.is_feature_supported("GainAuto"):
            self.handle.MV_CC_SetEnumValue("GainAuto", 0)
        ret = self.handle.MV_CC_SetFloatValue("Gain", float(value))
        return ret == 0

    def apply_settings(self, exp: Optional[float] = None, gain: Optional[float] = None, r: Optional[float] = None, b: Optional[float] = None) -> None:
        """
        Kamera ayarlarını toplu olarak uygular ve kaydeder.
        
        Args:
            exp (float, opsiyonel): Pozlama süresi.
            gain (float, opsiyonel): Analog kazanç.
            r (float, opsiyonel): Yazılım kırmızı dengesi oranı.
            b (float, opsiyonel): Yazılım mavi dengesi oranı.
        """
        if exp is not None: self.set_exposure(exp)
        if gain is not None: self.set_gain(gain)
        if r is not None: self.sw_red_gain = float(r)
        if b is not None: self.sw_blue_gain = float(b)
        self.save_settings()

    def save_settings(self) -> None:
        """Mevcut donanım ve yazılım parametrelerini ayarlar dosyasına kaydeder."""
        if self.settings_manager:
            cur_exp, _, _ = self.get_exposure_info()
            cur_gain, _, _ = self.get_gain_info()
            
            camera_settings = {
                'exposure': float(cur_exp) if cur_exp else 10000.0,
                'gain': float(cur_gain) if cur_gain else 0.0,
                'sw_red_gain': float(self.sw_red_gain),
                'sw_blue_gain': float(self.sw_blue_gain)
            }
            self.settings_manager.set('camera_params', 'config', camera_settings)
            self.settings_manager.save()
            
    def load_settings(self) -> None:
        """Ayarlar dosyasından parametreleri yükler ve uygular."""
        if self.settings_manager:
            params = self.settings_manager.get('camera_params', 'config', {})
            if params:
                # Mantık Kontrolü: Açılışta siyah ekranı önle
                exp_val = params.get('exposure', 15000.0)
                if exp_val < 2000:
                    exp_val = 15000.0
                    
                self.set_exposure(exp_val)
                self.set_gain(params.get('gain', 0.0))
                self.sw_red_gain = params.get('sw_red_gain', 1.0)
                self.sw_blue_gain = params.get('sw_blue_gain', 1.0)
                
                # Varsayılanlar kullanıldıysa otomatik optimizasyonu tetikle
                if exp_val == 15000.0:
                    self.optimize_image()

    def set_white_balance_ratio(self, selector: int, value: float) -> bool:
        """
        Set White Balance ratio for a specific channel.
        
        Tries to set the value on hardware. Always updates software gain 
        state to ensure consistent fallback behavior.
        
        Args:
            selector (int): 0: Red, 1: Green, 2: Blue.
            value (float): Ratio value.
            
        Returns:
            bool: True if applied (successfully on HW or via SW fallback).
        """
        if not self.handle: return False
        
        # Update software state
        if selector == 0: self.sw_red_gain = float(value)
        elif selector == 1: self.sw_green_gain = float(value)
        elif selector == 2: self.sw_blue_gain = float(value)

        try:
            self.handle.MV_CC_SetEnumValue("BalanceWhiteAuto", 0)
            self.handle.MV_CC_SetEnumValue("BalanceRatioSelector", selector)
            ret = self.handle.MV_CC_SetFloatValue("BalanceRatio", float(value))
            return ret == 0
        except Exception:
            return True # Fallback to SW

    def get_white_balance_ratio(self, selector: int) -> float:
        """
        Bir kanal için mevcut beyaz dengesi oranını alır.
        
        Args:
            selector (int): 0: Kırmızı, 1: Yeşil, 2: Mavi.
            
        Returns:
            float: Mevcut oran.
        """
        if selector == 0: return self.sw_red_gain
        if selector == 1: return self.sw_green_gain
        if selector == 2: return self.sw_blue_gain
        return 1.0

    def set_auto_mode(self, feature: str, mode: int) -> bool:
        """
        Otomatik donanım modlarını (Pozlama, Kazanç, Beyaz Dengesi) değiştirir.
        
        Args:
            feature (str): GenICam düğümü (örneğin 'ExposureAuto').
            mode (int): 0: Kapalı, 1: Bir Kez, 2: Sürekli.
            
        Returns:
            bool: Donanım komutu kabul ettiyse True.
        """
        if not self.handle: return False
        if self.is_feature_supported(feature):
            return self.handle.MV_CC_SetEnumValue(feature, mode) == 0
        return False

    def optimize_image(self) -> bool:
        """
        Görüntü için otomatik optimizasyon dizisini tetikler.
        
        Donanım Otomatik Pozlamasını (Bir Kez modu) başlatır ve 15 karelik 
        yazılımsal Beyaz Dengesi ayarlama geri sayımını başlatır.
        
        Returns:
            bool: True if optimization started.
        """
        if not self.handle: return False
        self.set_auto_mode("ExposureAuto", 1)
        self._trigger_auto_wb_countdown = 15 
        return True

    def _apply_software_auto_wb(self, frame: np.ndarray):
        """
        Dahili: Yazılımsal beyaz dengesi için Gri Dünya (Grey World) Algoritması.
        
        Kanal ortalamalarını hesaplar ve yeşile göre nötr bir gri denge sağlamak 
        için sw_red_gain/sw_blue_gain değerlerini ayarlar.
        """
        channel_means = frame.mean(axis=(0, 1))
        avg_b, avg_g, avg_r = channel_means[0], channel_means[1], channel_means[2]
        
        if (avg_b + avg_g + avg_r) / 3 < 10:
            return
        
        if avg_b < 1: avg_b = 1
        if avg_r < 1: avg_r = 1
        
        target_r = avg_g / avg_r
        target_b = avg_g / avg_b
        
        # Low-pass filter for smooth transition
        self.sw_red_gain = 0.7 * self.sw_red_gain + 0.3 * target_r
        self.sw_blue_gain = 0.7 * self.sw_blue_gain + 0.3 * target_b
        self.sw_green_gain = 1.0
        
        self.sw_red_gain = np.clip(self.sw_red_gain, 0.5, 5.0)
        self.sw_blue_gain = np.clip(self.sw_blue_gain, 0.5, 5.0)
        
        if self._trigger_auto_wb_countdown == 1:
            self.save_settings()

    def _build_color_lut(self):
        """
        Dahili: Kanal bazlı kazanç düzeltmesi için önbelleğe alınmış Arama Tablosu (LUT) oluşturur.
        
        Kare işlemeyi O(W*H*3) karmaşıklığından O(256*3) seviyesine optimize eder.
        """
        gains = (self.sw_blue_gain, self.sw_green_gain, self.sw_red_gain)
        if self._color_lut is not None and self._lut_gains == gains:
            return 
        
        lut = np.zeros((256, 1, 3), dtype=np.uint8)
        for i in range(256):
            lut[i, 0, 0] = min(255, int(i * self.sw_blue_gain))   # B
            lut[i, 0, 1] = min(255, int(i * self.sw_green_gain))  # G
            lut[i, 0, 2] = min(255, int(i * self.sw_red_gain))    # R
        self._color_lut = lut
        self._lut_gains = gains

    def get_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Tek bir kare yakalar ve ön işlemeyi uygular.
        
        İşlem:
        1. MVS SDK ikili tamponu aracılığıyla RAW kareyi okur.
        2. SDK motorunu kullanarak RAW'ı BGR8_Packed'e dönüştürür.
        3. Yazılım Beyaz Dengesi uygular (ayarlama modundaysa).
        4. Yazılım kazancı için LUT tabanlı renk düzeltmesi uygular.
        
        Returns:
            Tuple[bool, Optional[np.ndarray]]: (Başarı durumu, BGR Görüntü Dizisi).
        """
        if not self.is_opened():
            return False, None
        
        if self._src_buf is None:
            data_buf_size = 20 * 1024 * 1024
            self._src_buf = (ctypes.c_ubyte * data_buf_size)()
            self._src_buf_size = data_buf_size
            self._frame_info = self.MvCameraControlModule.MV_FRAME_OUT_INFO_EX()
        
        if not self.handle:
            return False, None

        ret = self.handle.MV_CC_GetOneFrameTimeout(
            self._src_buf, self._src_buf_size, self._frame_info, 200) 
        
        if ret != 0 or self.handle is None or self._frame_info is None:
            return False, None
            
        w, h = self._frame_info.nWidth, self._frame_info.nHeight
        
        if self._last_resolution != (w, h):
            nDstBufferSize = w * h * 3
            self._dst_buf = (ctypes.c_ubyte * nDstBufferSize)()
            self._dst_buf_size = nDstBufferSize
            self._last_resolution = (w, h)
        
        stConvertParam = self.MvCameraControlModule.MV_CC_PIXEL_CONVERT_PARAM()
        stConvertParam.nWidth = w
        stConvertParam.nHeight = h
        stConvertParam.pSrcData = self._src_buf
        stConvertParam.nSrcDataLen = self._frame_info.nFrameLen
        stConvertParam.enSrcPixelType = self._frame_info.enPixelType
        stConvertParam.enDstPixelType = 0x02180015  # BGR8_Packed
        stConvertParam.pDstBuffer = self._dst_buf
        stConvertParam.nDstLen = self._dst_buf_size
        stConvertParam.nDstBufferSize = self._dst_buf_size
        
        ret_conv = self.handle.MV_CC_ConvertPixelType(stConvertParam)
        if ret_conv != 0:
            return False, None
            
        if self._dst_buf is None:
            return False, None
            
        frame_data = np.frombuffer(self._dst_buf, count=self._dst_buf_size, dtype=np.uint8)
        frame = frame_data.reshape((h, w, 3))
        
        if self._trigger_auto_wb_countdown > 0:
            self._apply_software_auto_wb(frame)
            self._trigger_auto_wb_countdown -= 1

        if self.sw_red_gain != 1.0 or self.sw_blue_gain != 1.0 or self.sw_green_gain != 1.0:
            self._build_color_lut()
            if self._color_lut is not None:
                frame = cv2.LUT(frame, self._color_lut)
        
        return True, frame

    def is_opened(self) -> bool:
        """
        Kameranın bağlı ve yayında olup olmadığını kontrol eder.
        
        Returns:
            bool: Aktifse True.
        """
        return self.handle is not None and self.is_started

if __name__ == "__main__":
    # Modül testi için örnek kullanım
    print("--- HikCamera Modül Testi ---")
    
    # Varsayılan SDK yolu (sisteme göre güncellenmelidir)
    test_sdk_path = "/opt/MVS/lib/64" # Linux varsayılan
    
    cam = HikCamera(sdk_path=test_sdk_path)
    print("Bağlı cihazlar listeleniyor...")
    devices = cam.list_devices()
    
    if not devices:
        print("Test başarısız: Herhangi bir HikRobot cihazı bulunamadı.")
    else:
        for idx, dev in enumerate(devices):
            print(f"[{idx}] Model: {dev['model']}, SN: {dev['sn']}")
        
        print(f"\nİlk kamera ({devices[0]['sn']}) açılmaya çalışılıyor...")
        cam.target_serial = devices[0]['sn']
        
        if cam.open():
            print(f"Kamera başarıyla açıldı: {type(cam).__name__}")
            if cam.start_acquisition():
                ret, frame = cam.get_frame()
                if ret and frame is not None and hasattr(frame, 'shape'):
                    print(f"Başarılı! Görüntü yakalandı. Boyut: {frame.shape}")
                cam.stop_acquisition()
            cam.close()
            print("Kamera kapatıldı.")
        else:
            print("Kamera açılamadı (Hata kodu için logları kontrol edin).")
