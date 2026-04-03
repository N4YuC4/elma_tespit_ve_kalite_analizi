from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QRadioButton, 
                             QLabel, QLineEdit, QPushButton, QFileDialog, QButtonGroup)
from PyQt6.QtCore import Qt

class SettingsDialog(QDialog):
    """Dialog for configuring camera and application settings."""
    def __init__(self, settings_manager, parent=None):
        super().__init__(parent)
        self.settings_manager = settings_manager
        self.setWindowTitle("Kamera Ayarları")
        self.setFixedWidth(500)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        
        # 1. Camera Type Selection
        type_label = QLabel("<b>Kamera Tipi Seçin:</b>")
        layout.addWidget(type_label)
        
        self.radio_standard = QRadioButton("Standart USB / Dahili Kamera (OpenCV)")
        self.radio_hik = QRadioButton("Endüstriyel Kamera (HikRobot MVS SDK)")
        
        self.type_group = QButtonGroup(self)
        self.type_group.addButton(self.radio_standard)
        self.type_group.addButton(self.radio_hik)
        
        layout.addWidget(self.radio_standard)
        layout.addWidget(self.radio_hik)
        
        # 2. SDK Path Selection
        sdk_label = QLabel("<br><b>HikRobot (MVS) SDK Dizin Yolu:</b>")
        layout.addWidget(sdk_label)
        
        sdk_layout = QHBoxLayout()
        self.edit_sdk_path = QLineEdit()
        self.btn_browse = QPushButton("Gözat...")
        self.btn_browse.clicked.connect(self.browse_sdk_path)
        sdk_layout.addWidget(self.edit_sdk_path)
        sdk_layout.addWidget(self.btn_browse)
        layout.addLayout(sdk_layout)

        # 2b. Camera Serial Number Identification
        sn_label = QLabel("<b>Kamera Seri No (Spesifik Bağlantı İçin):</b>")
        layout.addWidget(sn_label)
        
        sn_layout = QHBoxLayout()
        self.edit_serial_no = QLineEdit()
        self.edit_serial_no.setPlaceholderText("Boş bırakılırsa ilk kamera kullanılır")
        self.btn_scan = QPushButton("Kameraları Tara")
        self.btn_scan.clicked.connect(self.scan_cameras)
        
        sn_layout.addWidget(self.edit_serial_no)
        sn_layout.addWidget(self.btn_scan)
        layout.addLayout(sn_layout)
        
        # 3. General Settings
        gen_label = QLabel("<br><b>Genel Ayarlar:</b>")
        layout.addWidget(gen_label)
        
        # Actually a Checkbox is better for a toggle
        from PyQt6.QtWidgets import QCheckBox
        self.check_gpu = QCheckBox("YOLO için Donanım Hızlandırıcı Kullan (GPU)")
        layout.addWidget(self.check_gpu)
        
        # 4. Action Buttons
        btn_layout = QHBoxLayout()
        self.btn_save = QPushButton("Kaydet")
        self.btn_cancel = QPushButton("İptal")
        
        self.btn_save.clicked.connect(self.save_settings)
        self.btn_cancel.clicked.connect(self.reject)
        
        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_cancel)
        btn_layout.addWidget(self.btn_save)
        layout.addLayout(btn_layout)
        
        # Load current values
        self.load_settings()

    def load_settings(self):
        camera_type = self.settings_manager.get('hardware', 'camera_type', 'standard')
        sdk_path = self.settings_manager.get('hardware', 'sdk_path', '')
        camera_serial = self.settings_manager.get('hardware', 'camera_serial', '')
        use_gpu = self.settings_manager.get('analysis', 'use_gpu', False)
        
        if camera_type == 'hikrobot':
            self.radio_hik.setChecked(True)
        else:
            self.radio_standard.setChecked(True)
            
        self.edit_sdk_path.setText(sdk_path)
        self.edit_serial_no.setText(camera_serial)
        self.check_gpu.setChecked(use_gpu)

    def scan_cameras(self):
        """Scan for connected Hikrobot cameras and show them."""
        from modules.hik_camera import HikCamera
        from PyQt6.QtWidgets import QMessageBox, QMenu
        
        sdk_path = self.edit_sdk_path.text()
        temp_cam = HikCamera(sdk_path=sdk_path)
        devices = temp_cam.list_devices()
        
        if not devices:
            QMessageBox.warning(self, "Kamera Bulunamadı", 
                                "Bağlı HikRobot kamerası bulunamadı.\nLütfen bağlantıları ve SDK yolunu kontrol edin.")
            return

        # Create a small popup menu to select SN
        menu = QMenu(self)
        for dev in devices:
            action = menu.addAction(f"{dev['model']} (SN: {dev['sn']})")
            action.setData(dev['sn'])
            
        action = menu.exec(self.btn_scan.mapToGlobal(self.btn_scan.rect().bottomLeft()))
        if action:
            self.edit_serial_no.setText(action.data())

    def browse_sdk_path(self):
        current = self.edit_sdk_path.text()
        path = QFileDialog.getExistingDirectory(self, "MVS SDK Dizini Seç", current)
        if path:
            self.edit_sdk_path.setText(path)

    def save_settings(self):
        camera_type = 'hikrobot' if self.radio_hik.isChecked() else 'standard'
        sdk_path = self.edit_sdk_path.text()
        camera_serial = self.edit_serial_no.text()
        use_gpu = self.check_gpu.isChecked()
        
        self.settings_manager.set('hardware', 'camera_type', camera_type)
        self.settings_manager.set('hardware', 'sdk_path', sdk_path)
        self.settings_manager.set('hardware', 'camera_serial', camera_serial)
        self.settings_manager.set('analysis', 'use_gpu', use_gpu)
        self.settings_manager.save()
        
        self.accept()
