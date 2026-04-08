"""
# camera_control_dialog.py

Bu modül, fiziksel endüstriyel kameranın (özellikle HikRobot gibi gelişmiş donanımların) canlı
görüntü ayarlarının yapıldığı pencereyi barındırır. Pozlama süresi (exposure), kazanç (gain), 
kırmızı ve mavi kanal ayarı (white balance) gibi donanımsal ayarları, kullanıcının kaydırıcılarla 
oynadıkça anlık olarak cihazla senkronize formda ayarlamasını sağlar. Ayrıca "otomatik optimize et"
butonu da buradadır.
"""

import os
from PyQt5 import uic
from PyQt5.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QSlider, QDoubleSpinBox, QGroupBox, QFileDialog
from PyQt5.QtCore import Qt, QTimer
from typing import Optional, TYPE_CHECKING, Any

if TYPE_CHECKING:
    from modules.camera_interface import CameraBase

class CameraControlDialog(QDialog):
    """
    Kamera görüntüleme parametrelerinin gerçek zamanlı ayarlanması için diyalog penceresi.
    
    Pozlama, kazanç ve beyaz dengesi için sürgüler ve giriş kutuları sağlar. 
    Endüstriyel kamera SDK'sını hızlı donanım komutlarıyla zorlamamak için 
    yazılımsal bir gecikme (debounce) zamanlayıcısı uygular.
    """
    btnOptimize: QPushButton
    btnClose: QPushButton
    exp_group: QGroupBox
    slider_exp: QSlider
    spin_exp: QDoubleSpinBox
    gain_group: QGroupBox
    slider_gain: QSlider
    spin_gain: QDoubleSpinBox
    wb_group: QGroupBox
    slider_red: QSlider
    slider_blue: QSlider
    info_label: QLabel

    def __init__(self, camera: 'CameraBase', parent: Optional[Any] = None) -> None:
        """
        Kamera kontrol diyaloğunu başlatır.
        
        Args:
            camera (CameraBase): Kontrol edilecek aktif kamera örneği.
            parent (QWidget, opsiyonel): Modal davranış için üst bileşen.
        """
        super().__init__(parent)
        self.camera = camera
        
        # UI dosyasını yükle
        ui_path = os.path.join(os.path.dirname(__file__), 'camera_control_dialog.ui')
        uic.loadUi(ui_path, self)
        
        # Performans: SDK'nın arayüzü yavaşlatmasını önlemek için zamanlayıcı (debounce)
        self.debounce_timer = QTimer()
        self.debounce_timer.setSingleShot(True)
        self.debounce_timer.timeout.connect(self.apply_hardware_settings)
        
        self.init_logic()
        self.load_initial_values()

    def init_logic(self) -> None:
        """Bileşenlerin mantıksal bağlantılarını kurar."""
        self.btnOptimize.clicked.connect(self.optimize_now)
        self.btnClose.clicked.connect(self.accept)
        
        # Özellik desteğini kontrol et ve UI'da gizle/göster
        has_exposure = self.camera.is_feature_supported("ExposureTime")
        has_gain = self.camera.is_feature_supported("Gain")
        has_wb = self.camera.is_feature_supported("BalanceWhiteAuto")
        
        self.exp_group.setVisible(has_exposure)
        self.gain_group.setVisible(has_gain)
        self.wb_group.setVisible(has_wb)
        self.info_label.setVisible(not has_wb)

        if has_exposure:
            self.slider_exp.valueChanged.connect(self.on_exp_slider_changed)
            self.spin_exp.valueChanged.connect(self.on_exp_spin_changed)
        
        if has_gain:
            self.slider_gain.valueChanged.connect(self.on_gain_slider_changed)
            self.spin_gain.valueChanged.connect(self.on_gain_spin_changed)
            
        if has_wb:
            self.slider_red.valueChanged.connect(self.on_wb_changed)
            self.slider_blue.valueChanged.connect(self.on_wb_changed)

    def load_initial_values(self) -> None:
        """Donanımdan mevcut durumları sorgular ve arayüz alanlarını günceller."""
        if not self.camera: return
        
        # Exposure
        if self.camera.is_feature_supported("ExposureTime"):
            cur_exp, min_exp, max_exp = self.camera.get_exposure_info()
            if min_exp < max_exp:
                self.spin_exp.setRange(min_exp, max_exp)
                self.slider_exp.setRange(int(min_exp), int(max_exp))
                self.spin_exp.setValue(cur_exp)
                self.slider_exp.setValue(int(cur_exp))
        
        # Gain
        if self.camera.is_feature_supported("Gain"):
            cur_gain, min_gain, max_gain = self.camera.get_gain_info()
            if min_gain < max_gain:
                self.spin_gain.setRange(min_gain, max_gain)
                self.slider_gain.setRange(int(min_gain * 100), int(max_gain * 100))
                self.spin_gain.setValue(cur_gain)
                self.slider_gain.setValue(int(cur_gain * 100))

        # White Balance Ratios
        if self.camera.is_feature_supported("BalanceRatioSelector"):
            self.slider_red.blockSignals(True)
            self.slider_blue.blockSignals(True)
            self.slider_red.setValue(int(self.camera.get_white_balance_ratio(0) * 100))
            self.slider_blue.setValue(int(self.camera.get_white_balance_ratio(2) * 100))
            self.slider_red.blockSignals(False)
            self.slider_blue.blockSignals(False)

    def on_exp_slider_changed(self, value: int) -> None:
        """Sürgü değerini giriş kutusuyla eşitler ve zamanlayıcıyı başlatır."""
        self.spin_exp.blockSignals(True)
        self.spin_exp.setValue(float(value))
        self.spin_exp.blockSignals(False)
        self.debounce_timer.start(100)

    def on_exp_spin_changed(self, value: float) -> None:
        """Pozlama için sürgüyü senkronize eder ve gecikme zamanlayıcısını başlatır."""
        self.slider_exp.blockSignals(True)
        self.slider_exp.setValue(int(value))
        self.slider_exp.blockSignals(False)
        self.debounce_timer.start(100)

    def on_gain_slider_changed(self, value: int) -> None:
        """Giriş kutusunu senkronize eder ve kazanç için gecikme zamanlayıcısını başlatır."""
        f_value = value / 100.0
        self.spin_gain.blockSignals(True)
        self.spin_gain.setValue(f_value)
        self.spin_gain.blockSignals(False)
        self.debounce_timer.start(100)

    def on_gain_spin_changed(self, value: float) -> None:
        """Sürgüyü senkronize eder ve kazanç için gecikme zamanlayıcısını başlatır."""
        self.slider_gain.blockSignals(True)
        self.slider_gain.setValue(int(value * 100))
        self.slider_gain.blockSignals(False)
        self.debounce_timer.start(100)

    def apply_hardware_settings(self) -> None:
        """Mevcut arayüz değerlerini donanıma gönderir."""
        if not self.camera: return
        
        if self.exp_group.isVisible():
            self.camera.set_exposure(self.spin_exp.value())
        if self.gain_group.isVisible():
            self.camera.set_gain(self.spin_gain.value())
        if self.wb_group.isVisible():
            self.camera.set_white_balance_ratio(0, self.slider_red.value() / 100.0)
            self.camera.set_white_balance_ratio(2, self.slider_blue.value() / 100.0)
            
        self.camera.save_settings()

    def on_wb_changed(self, value: int) -> None:
        """Beyaz dengesi kanal değişiklikleri için gecikmeyi tetikler."""
        self.debounce_timer.start(100)

    def optimize_now(self) -> None:
        """Otomatik donanım optimizasyon dizisini tetikler."""
        self.btnOptimize.setText("Optimize Ediliyor...")
        self.btnOptimize.setEnabled(False)
        
        if self.camera.optimize_image():
            QTimer.singleShot(1000, self.load_initial_values)
            QTimer.singleShot(1000, lambda: self.btnOptimize.setText("Optimize Edildi!"))
            QTimer.singleShot(2000, lambda: self.btnOptimize.setText("Otomatik Optimize Et"))
            QTimer.singleShot(2000, lambda: self.btnOptimize.setEnabled(True))
        else:
            self.btnOptimize.setText("Hata oluştu!")
            QTimer.singleShot(2000, lambda: self.btnOptimize.setEnabled(True))
