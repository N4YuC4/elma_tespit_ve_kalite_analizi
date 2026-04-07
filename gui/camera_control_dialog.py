"""
# camera_control_dialog.py

Bu modül, fiziksel endüstriyel kameranın (özellikle HikRobot gibi gelişmiş donanımların) canlı
görüntü ayarlarının yapıldığı pencereyi barındırır. Pozlama süresi (exposure), kazanç (gain), 
kırmızı ve mavi kanal ayarı (white balance) gibi donanımsal ayarları, kullanıcının kaydırıcılarla 
oynadıkça anlık olarak cihazla senkronize formda ayarlamasını sağlar. Ayrıca "otomatik optimize et"
butonu da buradadır.
"""

from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
                             QPushButton, QSlider, QDoubleSpinBox, QGroupBox)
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
    def __init__(self, camera: 'CameraBase', parent: Optional[Any] = None) -> None:
        """
        Kamera kontrol diyaloğunu başlatır.
        
        Args:
            camera (CameraBase): Kontrol edilecek aktif kamera örneği.
            parent (QWidget, opsiyonel): Modal davranış için üst bileşen.
        """
        super().__init__(parent)
        self.camera = camera
        self.setWindowTitle("Kamera Görüntü Ayarları")
        self.setFixedWidth(450)
        
        # Performans: SDK'nın arayüzü yavaşlatmasını önlemek için zamanlayıcı (debounce)
        self.debounce_timer = QTimer()
        self.debounce_timer.setSingleShot(True)
        self.debounce_timer.timeout.connect(self.apply_hardware_settings)
        
        self.setStyleSheet("""
            QDialog {
                background-color: #1e1e2e;
                color: #ffffff;
            }
            QLabel {
                color: #b0b0b0;
                font-size: 13px;
            }
            QGroupBox {
                border: 2px solid #313244;
                border-radius: 10px;
                margin-top: 15px;
                padding-top: 20px;
                color: #f5c2e7;
                font-weight: bold;
            }
            QPushButton {
                background-color: #313244;
                color: white;
                border-radius: 8px;
                padding: 10px;
                font-weight: bold;
                border: none;
            }
            QPushButton:hover {
                background-color: #45475a;
            }
            QPushButton#btnOptimize {
                background-color: #a6e3a1;
                color: #11111b;
            }
            QPushButton#btnOptimize:hover {
                background-color: #94e2d5;
            }
            QSlider::handle:horizontal {
                background: #f5c2e7;
                border: 1px solid #f5c2e7;
                width: 18px;
                margin: -2px 0;
                border-radius: 9px;
            }
        """)

        self.init_ui()
        self.load_initial_values()

    def init_ui(self) -> None:
        """Donanım desteğine göre dinamik olarak kontrol arayüzünü oluşturur."""
        layout = QVBoxLayout(self)
        layout.setSpacing(20)

        # Optimizasyon Bölümü
        self.btnOptimize = QPushButton("Otomatik Optimize Et")
        self.btnOptimize.setObjectName("btnOptimize")
        self.btnOptimize.clicked.connect(self.optimize_now)
        layout.addWidget(self.btnOptimize)
        
        # Özellik desteğini kontrol et
        has_exposure = self.camera.is_feature_supported("ExposureTime")
        has_gain = self.camera.is_feature_supported("Gain")
        has_wb = self.camera.is_feature_supported("BalanceWhiteAuto")

        # Exposure Group
        if has_exposure:
            exp_group = QGroupBox("Pozlama (Exposure)")
            exp_layout = QVBoxLayout()
            self.lbl_exp = QLabel("Süre (ms):")
            self.slider_exp = QSlider(Qt.Horizontal)
            self.spin_exp = QDoubleSpinBox()
            self.spin_exp.setDecimals(1)
            self.spin_exp.setSuffix(" us")
            self.slider_exp.valueChanged.connect(self.on_exp_slider_changed)
            self.spin_exp.valueChanged.connect(self.on_exp_spin_changed)
            h_layout = QHBoxLayout()
            h_layout.addWidget(self.slider_exp)
            h_layout.addWidget(self.spin_exp)
            exp_layout.addWidget(self.lbl_exp)
            exp_layout.addLayout(h_layout)
            exp_group.setLayout(exp_layout)
            layout.addWidget(exp_group)

        # Gain Group
        if has_gain:
            gain_group = QGroupBox("Kazanç (Gain)")
            gain_layout = QVBoxLayout()
            self.lbl_gain = QLabel("Değer (dB):")
            self.slider_gain = QSlider(Qt.Horizontal)
            self.spin_gain = QDoubleSpinBox()
            self.spin_gain.setDecimals(2)
            self.spin_gain.setSuffix(" dB")
            self.slider_gain.valueChanged.connect(self.on_gain_slider_changed)
            self.spin_gain.valueChanged.connect(self.on_gain_spin_changed)
            h_layout_gain = QHBoxLayout()
            h_layout_gain.addWidget(self.slider_gain)
            h_layout_gain.addWidget(self.spin_gain)
            gain_layout.addWidget(self.lbl_gain)
            gain_layout.addLayout(h_layout_gain)
            gain_group.setLayout(gain_layout)
            layout.addWidget(gain_group)

        # White Balance Group
        if has_wb:
            wb_group = QGroupBox("Renk Dengesi (White Balance)")
            wb_layout = QVBoxLayout()
            
            # Red
            self.lbl_red = QLabel("Kırmızı Kanal:")
            self.slider_red = QSlider(Qt.Horizontal)
            self.slider_red.setRange(0, 400) # 0.0 to 4.0
            self.slider_red.valueChanged.connect(self.on_wb_changed)
            wb_layout.addWidget(self.lbl_red)
            wb_layout.addWidget(self.slider_red)
            
            # Blue
            self.lbl_blue = QLabel("Mavi Kanal:")
            self.slider_blue = QSlider(Qt.Horizontal)
            self.slider_blue.setRange(0, 400)
            self.slider_blue.valueChanged.connect(self.on_wb_changed)
            wb_layout.addWidget(self.lbl_blue)
            wb_layout.addWidget(self.slider_blue)
            
            wb_group.setLayout(wb_layout)
            layout.addWidget(wb_group)
        else:
            info_label = QLabel("Bilgi: Bu kamera modeli renk ayarlarını desteklemiyor (Siyah-Beyaz).")
            info_label.setStyleSheet("color: #fab387; font-style: italic;")
            layout.addWidget(info_label)

        # Close
        self.btnClose = QPushButton("Kapat")
        self.btnClose.clicked.connect(self.accept)
        layout.addWidget(self.btnClose)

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
        self.debounce_timer.start(100) # Donanıma göndermeden önce 100ms bekle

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
        """
        Mevcut arayüz değerlerini donanıma gönderir.
        
        Bu metot, hızlı kullanıcı etkileşimi sırasında SDK içinde 
        kaynak çekişmesini önlemek için gecikme zamanlayıcısı tarafından çağrılır.
        """
        if not self.camera: return
        
        if hasattr(self, 'spin_exp'):
            self.camera.set_exposure(self.spin_exp.value())
        if hasattr(self, 'spin_gain'):
            self.camera.set_gain(self.spin_gain.value())
        
        if hasattr(self, 'slider_red'):
            self.camera.set_white_balance_ratio(0, self.slider_red.value() / 100.0)
            self.camera.set_white_balance_ratio(2, self.slider_blue.value() / 100.0)
            
        # SAVE FOR NEXT TIME
        self.camera.save_settings()

    def on_wb_changed(self, value: int) -> None:
        """Beyaz dengesi kanal değişiklikleri için gecikmeyi tetikler."""
        self.debounce_timer.start(100)

    def optimize_now(self) -> None:
        """Otomatik donanım optimizasyon dizisini tetikler."""
        self.btnOptimize.setText("Optimize Ediliyor...")
        self.btnOptimize.setEnabled(False)
        
        if self.camera.optimize_image():
            # Kameranın stabilize olması için kısa bir gecikmeden sonra değerleri yenile
            QTimer.singleShot(1000, self.load_initial_values)
            QTimer.singleShot(1000, lambda: self.btnOptimize.setText("Optimize Edildi!"))
            QTimer.singleShot(2000, lambda: self.btnOptimize.setText("Otomatik Optimize Et"))
            QTimer.singleShot(2000, lambda: self.btnOptimize.setEnabled(True))
        else:
            self.btnOptimize.setText("Hata oluştu!")
            QTimer.singleShot(2000, lambda: self.btnOptimize.setEnabled(True))
