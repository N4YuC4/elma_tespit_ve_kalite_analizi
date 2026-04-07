"""
# main_window.py

Bu modül, uygulamanın ana kullanıcı arayüzünü (GUI) oluşturan dosyadır.
Kullanıcının gördüğü butonlar, resim galerisi, ayarlar ve sonuçların gösterildiği ekranları içerir.
Ayrıca kamera işlemleri, YOLOv8 ile görüntü analizi veya boyut işleme gibi diğer çekirdek alt 
modüllerin birbirleriyle nasıl konuşacağını ve UI bileşenlerini nasıl güncelleyeceğini kontrol eder.
Oturum takibini ve çoklu işlemleri (threads) koordine eder.
"""

import os
import sys
import time
from typing import List, Dict, Tuple, Optional, Union, Any, TYPE_CHECKING
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QMainWindow, QFileDialog, QMessageBox, QTableWidgetItem, 
    QWidget, QHBoxLayout, QToolButton, QPushButton, QLabel, 
    QTableWidget, QHeaderView, QRadioButton, QMenu, QButtonGroup,
    QScrollArea, QVBoxLayout, QComboBox, QFrame, QStatusBar, QDialog, QTextEdit,
    QAction
)
from PyQt5.QtGui import QImage, QPixmap, QIcon, QPaintEvent
from PyQt5.QtCore import Qt, QByteArray, QTimer, pyqtSignal, QThread, QSize
from PyQt5 import uic
from datetime import datetime

if TYPE_CHECKING:
    from modules.camera_interface import CameraBase

from modules.yolo_predictor import YoloPredictor
from modules.color_analyzer import ColorAnalyzer
from modules.stats_manager import StatsManager
from modules.settings_manager import SettingsManager
from modules.size_analyzer import SizeAnalyzer
from modules.camera_manager import CameraManager
from gui.settings_dialog import SettingsDialog
from PyQt5.QtWidgets import QDialog, QTextEdit

class LogDialog(QDialog):
    """
    Sistem günlüklerini ve olaylarını görüntülemek için bağımsız açılır pencere.
    
    StatsManager tarafından oluşturulan zaman damgalı günlüklerin, hata mesajlarının 
    ve sistem durumu değişikliklerinin kaydırılabilir bir görünümünü sağlar.
    """
    def __init__(self, stats_manager: StatsManager, parent: Optional[QWidget] = None) -> None:
        """
        Günlük diyaloğunu başlatır.
        
        Args:
            stats_manager (StatsManager): Günlük girişlerini sağlayan yönetici.
            parent (Optional[QWidget]): Modal görüntüleme için ebeveyn bileşen.
        """
        super().__init__(parent)
        self.setWindowTitle("Sistem Günlüğü")
        self.setMinimumSize(700, 500)
        self.stats_manager = stats_manager
        layout = QVBoxLayout(self)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setStyleSheet("background-color: #0D0D0D; color: #00FF88; font-family: 'Consolas', monospace; font-size: 11pt; border: 1px solid #333;")
        layout.addWidget(self.log_view)
        
        btn_close = QPushButton("Kapat")
        btn_close.clicked.connect(self.accept)
        layout.addWidget(btn_close)
        
        self.refresh_log()

    def refresh_log(self) -> None:
        """HTML günlük içeriğini StatsManager'dan yeniden yükler ve en alta kaydırır."""
        self.log_view.setHtml(self.stats_manager.get_log_html())
        self.log_view.verticalScrollBar().setValue(self.log_view.verticalScrollBar().maximum())

class YoloWorker(QThread):
    """
    YOLOv8 nesne tespiti işlemlerini ana iş parçacığından ayırmak için kullanılan işçi sınıfı.
    
    Derin öğrenme çıkarımını arka planda yürüterek kullanıcı arayüzünün (UI) 
    donmasını önler.
    """
    finished = pyqtSignal(int, object, list)  # (session_idx, np.ndarray, List[Dict])
    error = pyqtSignal(str)

    def __init__(self, predictor: YoloPredictor, source: Union[str, np.ndarray], session_idx: int) -> None:
        """
        YOLO işçisini başlatır.
        
        Args:
            predictor (YoloPredictor): YOLO modeli için sarmalayıcı sınıf.
            source (Union[str, np.ndarray]): Görüntü yolu veya BGR dizisi.
            session_idx (int): Hangi oturuma ait olduğunu tutan kimlik.
        """
        super().__init__()
        self.predictor = predictor
        self.source = source
        self.session_idx = session_idx

    def run(self) -> None:
        """Tespit hattını yürütür ve sonuç sinyalini yayınlar."""
        try:
            image, detections = self.predictor.detect_apples(self.source)
            self.finished.emit(self.session_idx, image, detections)
        except Exception as e:
            self.error.emit(str(e))

class CameraWorker(QThread):
    """
    Kameradan sürekli görüntü yakalamak için kullanılan arka plan işçisi.
    
    CameraManager'dan kareleri akıtır ve UI'ı güncellemesi için sinyal gönderir.
    UI işleme veya analiz yakalama hızından yavaşsa karelerin birikmesini önlemek 
    için '_processing' bayrağını kullanır.
    """
    frame_ready = pyqtSignal(np.ndarray)
    error = pyqtSignal(str)

    def __init__(self, camera: 'CameraBase') -> None:
        """
        Kamera işçisini başlatır.
        
        Args:
            camera (CameraBase): Halihazırda açılmış bir CameraBase uygulaması.
        """
        super().__init__()
        self.camera = camera
        self.running = False
        self._processing = False

    def run(self) -> None:
        """Sürekli yakalama döngüsü. '_processing' bayrağına göre sınırlanır."""
        self.running = True
        while self.running:
            if self.camera and self.camera.is_opened():
                if not self._processing:
                    ret, frame = self.camera.get_frame()
                    if ret:
                        self._processing = True
                        self.frame_ready.emit(frame)
                    else:
                        self.msleep(10)
                else:
                    self.msleep(1)
            else:
                self.msleep(100)
    
    def set_processed(self) -> None:
        """İşçiye önceki karenin geri dönüşüm için hazır olduğunu bildirir."""
        self._processing = False
                
    def stop(self) -> None:
        """Döngüyü durdurur ve iş parçacığının sonlanmasını bekler."""
        self.running = False
        self.wait()

class MainWindow(QMainWindow):
    """
    Elma Tespit ve Kalite Analiz sisteminin ana kontrol merkezi.
    
    YOLOv8 segmentasyonu, CIEDE2000 renk analizi, donanım kamera kontrolü ve
    endüstriyel raporlama modüllerini entegre eder. Oturum durumunu, görüntü galerisini
    ve asenkron iş parçacığı hattını yönetir.
    """
    
    # --- UI Elemanları (main_window.ui dosyasından dinamik olarak yüklenir) ---
    btn_load: QPushButton
    btn_yolo: QPushButton
    btn_analyze: QPushButton
    btn_reset: QPushButton
    btn_camera_control: QPushButton
    radio_source_file: QRadioButton
    radio_source_cam: QRadioButton
    radio_high: QRadioButton
    radio_mid: QRadioButton
    radio_low: QRadioButton
    label_ref_status: QLabel
    label_stats_content: QLabel
    label_high: QLabel
    label_mid: QLabel
    label_low: QLabel
    label_log_header: QLabel
    right_title: QLabel
    image_display: QLabel
    table_apples: QTableWidget
    log_view: QTextEdit
    menuAyarlar: QMenu
    actionKameraAyarlari: QAction
    actionSistemGunlugu: QAction
    right_layout: QVBoxLayout
    verticalLayout_scroll: QVBoxLayout
    main_area_layout: QVBoxLayout
    group_source: QWidget
    ref_group: QWidget

    def __init__(self):
        """Uygulama durumunu başlatır, ayarları yükler ve işçileri hazırlar."""
        super().__init__()
        self.setWindowTitle("Elma Tespit ve Kalite Analizi")
        self.setMinimumSize(1200, 800)
        
        self.settings_manager = SettingsManager()
        self.last_dir: str = self.settings_manager.get('paths', 'last_dir', '')
        
        style_path = os.path.join(os.path.dirname(__file__), 'style.qss')
        if os.path.exists(style_path):
            with open(style_path, 'r') as f:
                self.setStyleSheet(f.read())
        
        model_path = self.settings_manager.get('analysis', 'model_path', 'models/best.pt')
        use_gpu = self.settings_manager.get('analysis', 'use_gpu', False)
        
        self.predictor = YoloPredictor(model_path=model_path, use_gpu=use_gpu)
        self.analyzer = ColorAnalyzer()
        self.size_analyzer = SizeAnalyzer(self.settings_manager.settings)
        self.stats_manager = StatsManager()
        self.camera_manager = CameraManager(self.settings_manager)
        
        self.image_sessions: List[Dict[str, Any]] = []     
        self.current_session_index: int = -1
        self._gallery_widgets: List[QWidget] = []   
        self._showing_live: bool = True    
        
        self.selected_refs: Dict[str, List[np.ndarray]] = {'Yüksek': [], 'Orta': [], 'Düşük': []} 
        self._batch_queue: List[int] = []
        self._is_batch_active: bool = False
        self.raw_image: Optional[np.ndarray] = None
        self.detections: List[Dict[str, Any]] = []
        
        self.active_camera: Optional[CameraBase] = None 
        self._is_toggling_source: bool = False 
        self._camera_busy: bool = False 
        self.camera_worker: Optional[CameraWorker] = None 
        self._current_export_dir: Optional[str] = None
        
        self.setAcceptDrops(True)
        
        self.init_ui()
        print(f"Model yüklendi: {model_path} (Hızlandırıcı: {'Aktif' if use_gpu else 'Pasif'})")

    def init_ui(self) -> None:
        """UI bileşenlerini yükler ve sinyal-slot bağlantılarını kurar."""
        ui_path = os.path.join(os.path.dirname(__file__), 'main_window.ui')
        uic.loadUi(ui_path, self)
        
        # --- Giriş Ekranı Temizliği ---
        # UI yüklendikten hemen sonra etiketi temizle
        self.label_ref_status.setText("Referanslar: 0 Seçildi")
        
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("Hazır")
        
        geometry_hex = self.settings_manager.get('window', 'geometry', '')
        if geometry_hex:
            self.restoreGeometry(QByteArray.fromHex(geometry_hex.encode()))
        
        self.btn_load.clicked.connect(self.open_image)
        self.btn_yolo.clicked.connect(self.run_yolo)
        self.btn_analyze.clicked.connect(self.run_analysis)
        self.btn_reset.clicked.connect(self.reset_analysis)
        
        # Sistem Günlüğü Menü Entegrasyonu
        self.actionSistemGunlugu = self.menuAyarlar.addAction("Sistem Günlüğü")
        self.actionSistemGunlugu.triggered.connect(self.show_log_dialog)
        self.actionKameraAyarlari.triggered.connect(self.open_camera_settings)
        
        # Gelişmiş Rapor UI Kurulumu
        # Maksimum görünürlük için konumlandırma ve stil verme
        self.right_title.setText("ANALİZ MERKEZİ")
        self.right_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #3498DB; margin-bottom: 10px;")
        
        self.label_log_header.setVisible(False)
        self.log_view.setVisible(False)
        
        # Rapor etiketinin genişleyebildiğinden ve zengin metin kullanabildiğinden emin ol
        self.label_stats_content.setWordWrap(True)
        self.label_stats_content.setTextFormat(Qt.RichText)
        self.label_stats_content.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
        
        # Sağ Panele Elma Boyut Tablosu Ekle
        self.table_apples = QTableWidget()
        self.table_apples.setColumnCount(3)
        self.table_apples.setHorizontalHeaderLabels(["ID", "Kalite", "Boyut (mm)"])
        self.table_apples.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_apples.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table_apples.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table_apples.setStyleSheet("""
            QTableWidget { background-color: #1A1A1A; color: #FFFFFF; border: 1px solid #333; gridline-color: #444; }
            QHeaderView::section { background-color: #2D2D2D; color: #3498DB; font-weight: bold; padding: 4px; border: 1px solid #333; }
        """)
        
        self.right_layout.insertWidget(self.right_layout.indexOf(self.label_stats_content) + 1, self.table_apples)
        
        # Esneklik faktörlerini ayarla
        self.right_layout.setStretchFactor(self.label_stats_content, 0)
        self.right_layout.setStretchFactor(self.table_apples, 1)
        self.right_layout.setContentsMargins(15, 25, 15, 15)
        self.right_layout.setSpacing(20)
        
        self.btn_camera_control = QPushButton("Kamera Görüntü Ayarları")
        self.btn_camera_control.setObjectName("btn_camera_control")
        self.btn_camera_control.clicked.connect(self.show_camera_control_dialog)
        self.btn_camera_control.setVisible(False)
        self.verticalLayout_scroll.insertWidget(self.verticalLayout_scroll.indexOf(self.btn_yolo), self.btn_camera_control)
        
        self.gallery_scroll = QScrollArea()
        self.gallery_scroll.setFixedHeight(120)
        self.gallery_scroll.setWidgetResizable(True)
        self.gallery_scroll.setStyleSheet("background-color: #1A1A1A; border: none; border-top: 1px solid #333333;")
        
        self.gallery_widget = QWidget()
        self.gallery_layout = QHBoxLayout(self.gallery_widget)
        self.gallery_layout.setContentsMargins(10, 5, 10, 5)
        self.gallery_layout.setSpacing(10)
        self.gallery_layout.addStretch() # Esneklik ekle
        
        self.gallery_scroll.setWidget(self.gallery_widget)
        self.main_area_layout.addWidget(self.gallery_scroll)
        self.gallery_scroll.setVisible(False) # Başlangıçta gizle
        
        self.radio_source_file.toggled.connect(self.toggle_source_mode)
        self.radio_source_cam.toggled.connect(self.toggle_source_mode)
        
        # btn_load'u Hibrit Yükleyiciye Dönüştür
        from PyQt5.QtWidgets import QMenu
        self.load_menu = QMenu(self)
        action_files = self.load_menu.addAction("Dosya(ları) Ekle")
        action_folder = self.load_menu.addAction("Klasör Ekle")
        action_files.triggered.connect(self._open_files_dialog)
        action_folder.triggered.connect(self._open_folder_dialog)
        self.btn_load.setMenu(self.load_menu)
        self.btn_load.setStyleSheet("QPushButton::menu-indicator { image: none; }") # Temiz, premium görünüm
        
        from PyQt5.QtWidgets import QStyle
        self.icon_open = self.style().standardIcon(QStyle.SP_DialogOpenButton)
        self.icon_cam = self.style().standardIcon(QStyle.SP_DialogOkButton)
        
        self.btn_load.setIcon(self.icon_open)
        self.btn_yolo.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.btn_analyze.setIcon(self.style().standardIcon(QStyle.SP_FileDialogContentsView))
        self.btn_reset.setIcon(self.style().standardIcon(QStyle.SP_BrowserReload))
        
        self.class_group = QButtonGroup(self)
        self.class_group.addButton(self.radio_high, 0)
        self.class_group.addButton(self.radio_mid, 1)
        self.class_group.addButton(self.radio_low, 2)
        
        self.reset_analysis()

    def toggle_source_mode(self, checked: bool = True) -> None:
        """
        Yerel dosya modu ile canlı kamera modu arasında geçiş yapar.
        
        UI durum geçişlerini, kamera bağlantısını/kesilmesini ve kaynak değişimi
        sırasında analiz verilerinin temizlenmesi için kullanıcı onayını yönetir.
        
        Args:
            checked (bool): Radyo düğmesi AÇIK konuma getirildiyse True.
        """
        if not checked or self._is_toggling_source or self._camera_busy:
             return
        
        self._camera_busy = True
        self.group_source.setEnabled(False)
        self.btn_load.setEnabled(False)
        
        try:
            is_cam_active = hasattr(self, 'camera_worker') and self.camera_worker and self.camera_worker.isRunning()
            
            if (self.detections or self.raw_image is not None) and not is_cam_active:
                 reply = QMessageBox.question(self, "Kaynak Değiştirme Onayı", 
                                           "Mevcut analiz verileri temizlendikten sonra devam edilecek.\nDevam etmek istiyor musunuz?",
                                           QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                 
                 if reply == QMessageBox.StandardButton.No:
                      self.radio_source_file.blockSignals(True)
                      self.radio_source_cam.blockSignals(True)
                      if self.radio_source_cam.isChecked():
                           self.radio_source_file.setChecked(True)
                           self.radio_source_cam.setChecked(False)
                      else:
                           self.radio_source_cam.setChecked(True)
                           self.radio_source_file.setChecked(False)
                      self.radio_source_file.blockSignals(False)
                      self.radio_source_cam.blockSignals(False)
                      return
                 else:
                      self.reset_analysis()

            self._is_toggling_source = True
            
            if self.radio_source_cam.isChecked():
                self.btn_load.setText("Görüntü Yakala")
                self.btn_load.setIcon(self.icon_cam)
                self.btn_load.setMenu(None) 
                self.start_camera()
                self.btn_camera_control.setVisible(True)
                self.current_image_path = None
                self.add_log("Kamera modu aktif.")
            else:
                self.stop_camera()
                self.btn_camera_control.setVisible(False)
                self.btn_load.setText("Resim Seç")
                self.btn_load.setIcon(self.icon_open)
                self.btn_load.setMenu(self.load_menu) 
                self.current_image_path = None
                self.add_log("Dosya modu aktif.")
                self.image_display.setText("Resim Seçmek İçin Butonu Kullanın")
                self.image_display.setStyleSheet("border: 2px dashed #333333; background-color: #1E1E1E;")
        finally:
            self.group_source.setEnabled(True)
            self.btn_load.setEnabled(True)
            self._is_toggling_source = False
            self._camera_busy = False

    def open_camera_settings(self) -> None:
        """Donanım yapılandırması için modal ayarlar iletişim kutusunu açar."""
        dialog = SettingsDialog(self.settings_manager, self)
        if dialog.exec():
            use_gpu = self.settings_manager.get('analysis', 'use_gpu', False)
            self.predictor.use_gpu = use_gpu
            if not self._camera_busy and hasattr(self, 'camera_worker') and self.camera_worker and self.camera_worker.isRunning():
                self.start_camera()

    def show_camera_control_dialog(self) -> None:
        """Gerçek zamanlı kamera görüntüleme kontrol konsolunu açar."""
        if not self.active_camera:
            QMessageBox.warning(self, "Hata", "Kamera aktif değil!")
            return
        if not hasattr(self.active_camera, 'is_feature_supported'):
            QMessageBox.information(self, "Bilgi", "Gelişmiş ayarlar sadece HikRobot kameralar içindir.")
            return
        from gui.camera_control_dialog import CameraControlDialog
        dialog = CameraControlDialog(self.active_camera, self)
        dialog.exec()

    def show_log_dialog(self) -> None:
        """Arşivsel rapor görüntüleyici ve veritabanı istatistikleri dışa aktarma diyaloğunu açar."""
        dialog = LogDialog(self.stats_manager, self)
        dialog.exec()

    def start_camera(self) -> None:
        """
        Canlı kamera akışını başlatır.
        
        CameraManager aracılığıyla arka uç seçimini, işçi iş parçacığı kurulumunu
        ve UI senkronizasyonunu yönetir.
        """
        if self._camera_busy and not self._is_toggling_source:
            return
        self._camera_busy = True
        self.statusBar().showMessage("Kamera başlatılıyor...")
        try:
            self.stop_camera(reentry=True)
            success, cam = self.camera_manager.open_camera()
            if success:
                 self.active_camera = cam
                 self.camera_worker = CameraWorker(cam)
                 self.camera_worker.frame_ready.connect(self.update_camera_display)
                 self.camera_worker.error.connect(lambda err: self.add_log(f"Kamera Hatası: {err}"))
                 self.camera_worker.start()
                 self.btn_yolo.setEnabled(False)
                 self.add_log("Kamera akışı başlatıldı.")
            else:
                 QMessageBox.critical(self, "Kamera Hatası", "Kamera başlatılamadı.")
                 self.radio_source_file.setChecked(True)
        finally:
            if not self._is_toggling_source:
                self._camera_busy = False

    def stop_camera(self, reentry: bool = False) -> None:
        """
        Canlı akışı durdurur ve kamera kaynaklarını serbest bırakır.
        
        Args:
            reentry (bool): Rekürsif kilit kontrollerini önlemek için dahili bayrak.
        """
        if self._camera_busy and not self._is_toggling_source and not reentry:
            return
        if not reentry: self._camera_busy = True
        try:
            if hasattr(self, 'camera_worker') and self.camera_worker:
                try: self.camera_worker.frame_ready.disconnect()
                except: pass
                self.camera_worker.stop()
                self.camera_worker = None
            self.camera_manager.close_camera()
            self.active_camera = None
            # Donanım Soğuma Süresi: SDK/Sürücüye yerleşmesi için zaman tanı
            QThread.msleep(300) 
        finally:
            if not self._is_toggling_source and not reentry:
                self._camera_busy = False

    def update_camera_display(self, frame: np.ndarray) -> None:
        """
        Ham kamera karesini dönüştürür ve UI'da görüntüler.
        
        Args:
            frame (np.ndarray): Kamera işçisinden gelen ham BGR karesi.
        """
        if not self._showing_live:
             self.raw_image = frame
             if self.camera_worker: self.camera_worker.set_processed()
             return
        try:
            frame_disp = cv2.flip(frame, 1)
            h, w, ch = frame_disp.shape
            # memoryview tipini bytes'a çevirerek Pyright uyarısını gideriyoruz
            q_img = QImage(bytes(frame_disp.data), w, h, ch * w, QImage.Format.Format_BGR888)
            pixmap = QPixmap.fromImage(q_img).scaled(self.image_display.size(), Qt.KeepAspectRatio)
            self.image_display.setPixmap(pixmap)
            self.raw_image = frame 
        finally:
            if self.camera_worker: self.camera_worker.set_processed()

    def open_image(self) -> None:
        """Standart dosya seçici (geriye dönük uyumluluk)."""
        self._open_files_dialog()

    def _open_files_dialog(self) -> None:
        """
        Belirli görüntü dosyalarını seçmek için bir dosya diyaloğu açar.
        
        Kamera modundaysa, bunun yerine mevcut canlı kareyi yakalar.
        Çoklu seçimi destekler.
        """
        if self.radio_source_cam.isChecked():
            if self.raw_image is not None:
                self._create_session(f"captured_{len(self.image_sessions)+1}.png", self.raw_image.copy())
            return
            
        files, _ = QFileDialog.getOpenFileNames(
            self, "Resim(leri) Seç", self.last_dir, 
            "Resim Dosyaları (*.png *.jpg *.jpeg *.bmp *.tiff)"
        )
        if files:
            self.last_dir = os.path.dirname(files[0])
            self.process_paths(files)

    def _open_folder_dialog(self) -> None:
        """Bir klasördeki tüm görüntüleri yüklemek için bir dizin seçici açar."""
        folder = QFileDialog.getExistingDirectory(self, "Klasör Seç", self.last_dir)
        if folder:
            self.last_dir = folder
            self.process_paths([folder])

    def dragEnterEvent(self, event) -> None:
        """
        Dosya veya klasör URL'lerini içeren sürükleme olaylarını kabul eder.
        
        Args:
            event (QDragEnterEvent): Sürükleme olayı.
        """
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:
        """
        Sürükleyip bırakılan dosyaları veya klasörleri işler.
        
        Args:
            event (QDropEvent): Bırakma olayı.
        """
        paths = [url.toLocalFile() for url in event.mimeData().urls()]
        if paths:
            self.process_paths(paths)

    def process_paths(self, paths: List[str]) -> None:
        """
        Merkezi Görüntü Yükleyici: Dosya ve klasörlerin karma listesini işler.
        
        Args:
            paths (List[str]): Mutlak dosya sistemi yollarının listesi.
        """
        valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
        files_to_load = []
        
        for p in paths:
            if os.path.isdir(p):
                # Hedef dizin: İçindeki tüm desteklenen görüntüleri al
                for f in os.listdir(p):
                    if f.lower().endswith(valid_exts):
                        files_to_load.append(os.path.join(p, f))
            elif os.path.isfile(p) and p.lower().endswith(valid_exts):
                files_to_load.append(p)
        
        if not files_to_load:
            self.statusBar().showMessage("Desteklenen resim bulunamadı!", 3000)
            return

        # Galeriye yükle
        start_index = len(self.image_sessions)
        for f_path in sorted(files_to_load):
            img = cv2.imread(f_path)
            if img is not None:
                self._create_session(f_path, img)
        
        self.add_log(f"{len(files_to_load)} yeni görsel galeriye eklendi.")
        if start_index < len(self.image_sessions):
            self.switch_session(start_index)

    def _create_session(self, file_path: str, img: np.ndarray) -> None:
        """
        Yeni bir görüntü oturumu nesnesi başlatır ve galeriye ekler.
        
        Args:
            file_path (str): Görüntü için yol veya tanımlayıcı.
            img (np.ndarray): Ham BGR görüntü verisi.
        """
        session = {
            'file_path': file_path, 
            'raw_image': img, 
            'detections': [], 
            'quality_results': None, 
            'selected_refs': {'Yüksek': [], 'Orta': [], 'Düşük': []}
        }
        self.image_sessions.append(session)
        self._add_thumbnail(img, len(self.image_sessions) - 1)
        self.gallery_scroll.setVisible(True)

    def _add_thumbnail(self, img: np.ndarray, index: int) -> None:
        """
        Yatay galeriye tıklanabilir bir küçük resim oluşturur ve ekler.
        
        Args:
            img (np.ndarray): Kaynak BGR görüntüsü.
            index (int): Oturum indeksi.
        """
        h, w = img.shape[:2]
        thumb_size = 90
        q_img = QImage(bytes(img.data), w, h, 3 * w, QImage.Format.Format_BGR888)
        pixmap = QPixmap.fromImage(q_img).scaled(thumb_size, thumb_size, Qt.KeepAspectRatio)
        btn = QToolButton()
        btn.setIcon(QIcon(pixmap))
        btn.setIconSize(QSize(thumb_size, thumb_size))
        btn.setFixedSize(thumb_size + 10, thumb_size + 10)
        btn.clicked.connect(lambda chk=False, i=index: self.switch_session(i))
        self.gallery_layout.insertWidget(self.gallery_layout.count() - 1, btn)
        self._gallery_widgets.append(btn)

    def switch_session(self, index: int) -> None:
        """
        Aktif analiz bağlamını farklı bir görüntü oturumuna değiştirir.
        
        UI bileşenlerini, görselleştirmeleri ve analizör durumunu senkronize eder.
        
        Args:
            index (int): Hedef oturum indeksi.
        """
        if index < 0 or index >= len(self.image_sessions) or self._camera_busy:
            return
        if index == self.current_session_index and not self._showing_live:
             if self.radio_source_cam.isChecked():
                  self._showing_live = True
                  for w in self._gallery_widgets: w.setStyleSheet("")
                  return
        self._showing_live = False
        self.current_session_index = index
        session = self.image_sessions[index]
        self.raw_image, self.detections = session['raw_image'], session['detections']
        # file_path her zaman mevcut olmayabilir (yakalanan görüntüler için)
        self.current_image_path = session.get('file_path')
        
        if 'selected_refs' not in session:
            session['selected_refs'] = {'Yüksek': [], 'Orta': [], 'Düşük': []}
        self.selected_refs = session['selected_refs']
        
        self.update_visualization()
        self._sync_analyzer_from_session()
        for i, w in enumerate(self._gallery_widgets):
            w.setStyleSheet("border: 2px solid #00DD88;" if i == index else "")
        self.btn_yolo.setEnabled(True)
        self.btn_analyze.setEnabled(len(self.detections) > 0)
        self._update_apple_table()
        if session.get('quality_results'): self._update_stats_ui(session['quality_results'])
        else: self._clear_stats_ui()
        self._update_size_stats_ui()

    def _update_stats_ui(self, results: Dict[str, int]) -> None:
        """
        Kalite özet etiketlerini günceller.
        
        Args:
            results (Dict[str, int]): Kalite sınıflarının adetleri ile eşleşmesi.
        """
        self.label_high.setText(f"Yüksek Kalite: {results.get('Yüksek', 0)}")
        self.label_mid.setText(f"Orta Kalite: {results.get('Orta', 0)}")
        self.label_low.setText(f"Düşük Kalite: {results.get('Düşük', 0)}")
        self.update_stats_ui()

    def on_table_click(self, row: int, column: int) -> None:
        """
        Tablodan bir elma seçildiğinde tetiklenir.
        
        Seçilen elmayı görselleştirme üzerinde vurgular.
        
        Args:
            row (int): Tıklanan satır indeksi.
            column (int): Tıklanan sütun indeksi.
        """
        self.add_log(f"Elma {row+1} seçildi.")
        self.update_visualization()

    def paintEvent(self, event: QPaintEvent) -> None:
        """
        Standart Qt boyama olayı. 
        Donanım hızlandırmalı UI üzerinde katmanların doğru çizilmesini sağlar.
        """
        super().paintEvent(event)

    def _clear_stats_ui(self) -> None:
        """İstatistik paneli metinlerini ve sayaçlarını varsayılana döndürür."""
        self.label_high.setText("Yüksek Kalite: -")
        self.label_mid.setText("Orta Kalite: -")
        self.label_low.setText("Düşük Kalite: -")
        self.label_stats_content.setText("Bekleniyor...")
        self.update_stats_ui()

    def _update_size_stats_ui(self):
        stats = self._get_size_stats_data(self.detections)
        if not stats: return
        
        size_html = f"<div style='margin-top:10px; padding-top:10px; border-top:1px solid #555;'><h3 style='color:#E67E22; margin-bottom:5px;'>Boyut İstatistikleri (Mevcut Görsel)</h3>"
        size_html += f"<p style='margin:0;'>Toplam Adet: {stats['count']}</p>"
        size_html += f"<p style='margin:0; color:#BDC3C7;'>Min: {stats['min']:.1f} mm | Max: {stats['max']:.1f} mm</p>"
        size_html += f"<p style='margin:0; color:#3498DB;'>Q1 (%25): {stats['q1']:.1f} mm</p>"
        size_html += f"<p style='margin:0; color:#2ECC71;'>Medyan (Q2): {stats['q2']:.1f} mm</p>"
        size_html += f"<p style='margin:0; color:#E74C3C;'>Q3 (%75): {stats['q3']:.1f} mm</p>"
        size_html += f"<p style='margin:0; font-weight:bold;'>Ortalama: {stats['avg']:.1f} mm</p>"
        size_html += "</div>"
        
        current_text = self.label_stats_content.text()
        self.label_stats_content.setText(current_text + size_html)

    def _get_size_stats_data(self, detections: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        sizes = []
        for det in detections:
            if 'size_mm' in det and det['size_mm'] > 0:
                sizes.append(det['size_mm'])
        
        if not sizes: return None
        
        sizes_arr = np.array(sizes)
        return {
            'count': len(sizes_arr),
            'min': np.min(sizes_arr),
            'max': np.max(sizes_arr),
            'q1': np.percentile(sizes_arr, 25),
            'q2': np.percentile(sizes_arr, 50),
            'q3': np.percentile(sizes_arr, 75),
            'avg': np.mean(sizes_arr)
        }

    def _export_to_txt(self, session_idx: int, detections: List[Dict[str, Any]], counts: Dict[str, int]) -> None:
        if not self._current_export_dir: return
        
        if session_idx < 0 or session_idx >= len(self.image_sessions): return
        session = self.image_sessions[session_idx]
        file_path = session['file_path']
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        
        export_path = os.path.join(self._current_export_dir, f"{base_name}_analiz.txt")
        
        size_stats = self._get_size_stats_data(detections)
        
        lines = []
        # --- BAŞLIK BLOKU (Makine Tarafından Okunabilir) ---
        lines.append(f"Gorsel: {base_name}")
        lines.append(f"Tam_Yol: {file_path}")
        lines.append(f"Analiz_Tarihi: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"Toplam_Elma: {len([d for d in detections if 'id' in d])}")
        lines.append("-" * 40)
        
        # --- VERİ TABLOSU (İnsan ve Makine Tarafından Okunabilir) ---
        lines.append(f"{'ID':<5} | {'Kalite':<10} | {'Boyut_mm':<10}")
        lines.append("-" * 30)
        for det in sorted([d for d in detections if 'id' in d], key=lambda x: x['id']):
            q_val = det.get('quality', 'N/A')
            is_ref = det.get('is_ref', False)
            display_q = f"{q_val} (Ref)" if is_ref else q_val
            lines.append(f"{det['id']:<5} | {display_q:<10} | {det.get('size_mm', 0.0):<10.2f}")
        lines.append("-" * 40)
        
        # --- ÖZET İSTATİSTİK BLOKU (Makine Tarafından Okunabilir) ---
        lines.append(f"Yuksek_Kalite: {counts.get('Yüksek', 0)}")
        lines.append(f"Orta_Kalite: {counts.get('Orta', 0)}")
        lines.append(f"Dusuk_Kalite: {counts.get('Düşük', 0)}")
        
        if size_stats:
            lines.append(f"Boyut_Min: {size_stats['min']:.2f}")
            lines.append(f"Boyut_Max: {size_stats['max']:.2f}")
            lines.append(f"Q1_Yuzde25: {size_stats['q1']:.2f}")
            lines.append(f"Q2_Medyan: {size_stats['q2']:.2f}")
            lines.append(f"Q3_Yuzde75: {size_stats['q3']:.2f}")
            lines.append(f"Boyut_Ortalama: {size_stats['avg']:.2f}")
        
        try:
            with open(export_path, 'w', encoding='utf-8') as f:
                f.write("\n".join(lines))
        except Exception as e:
            self.add_log(f"Rapor Kayıt Hatası ({base_name}): {e}")

    def _sync_analyzer_from_session(self) -> None:
        """Sıfırlama sonrası analiz mantığına yerel referansları geri yükler."""
        self.analyzer.clear_all_references()
        for class_name, features in self.selected_refs.items():
            for feat in features:
                self.analyzer.add_reference(class_name, feat)
        
        total = sum(len(v) for v in self.selected_refs.values())
        self.label_ref_status.setText(f"Referanslar: {total} Seçildi")
        if total > 0: self.add_log(f"Görsel referansları ({total}) yüklendi.")

    def run_yolo(self) -> None:
        if not self.image_sessions:
            if self.raw_image is not None: self._create_session("snap.png", self.raw_image)
            else: return
        self._is_batch_active = True
        self._batch_queue = list(range(len(self.image_sessions)))
        self._process_next_batch_yolo()

    def _process_next_batch_yolo(self) -> None:
        if not self._batch_queue:
            self._is_batch_active = False
            self.btn_yolo.setEnabled(True)
            self.ref_group.setEnabled(True)
            self.add_log("Tüm görsellerin segmentasyonu tamamlandı.")
            return
        next_idx = self._batch_queue.pop(0)
        source = self.image_sessions[next_idx]['file_path']
        if "captured_" in source: source = self.image_sessions[next_idx]['raw_image']
        self.yolo_worker = YoloWorker(self.predictor, source, next_idx)
        self.yolo_worker.finished.connect(self.on_yolo_finished)
        self.yolo_worker.error.connect(lambda err: self.add_log(f"<span style='color: #E74C3C;'>YOLO Hatası: {err}</span>"))
        self.yolo_worker.start()

    def on_yolo_finished(self, session_idx: int, image: np.ndarray, detections: List[Dict[str, Any]]) -> None:
        apple_id_counter = 1
        for det in detections:
            det['quality'] = 'unclassified'
            det['is_ref'] = False
            cls_name = det.get('name', '').lower()
            if any(kw in cls_name for kw in ['elma', 'apple']):
                det['id'] = apple_id_counter
                apple_id_counter += 1
                
        if 0 <= session_idx < len(self.image_sessions):
            self.image_sessions[session_idx]['detections'] = detections
            
        # Sadece güncel görüntülenen resmi analiz ediyorsa UI'ı güncelle
        if session_idx == self.current_session_index:
            self.raw_image = image
            self.detections = detections
            self.update_visualization()
            self.update_stats_ui()
            
        if self._is_batch_active: QTimer.singleShot(100, self._process_next_batch_yolo)

    def update_visualization(self) -> None:
        if self.raw_image is None: return
        img_draw = self.raw_image.copy()
        COLOR_MAP = {'unclassified': (219, 152, 52), 'Yüksek': (113, 204, 46), 'Orta': (15, 196, 241), 'Düşük': (60, 76, 231), 'kasa': (166, 165, 149)}
        
        mask_overlay = img_draw.copy()
        has_mask = False
        for det in self.detections:
            mask = det.get('mask')
            if mask is not None:
                has_mask = True
                # Görselleştirme için güvenli erişim
                q = det.get('quality', 'unclassified')
                is_kasa = 'kasa' in det.get('name', '').lower()
                color = COLOR_MAP['kasa'] if is_kasa else COLOR_MAP.get(q, COLOR_MAP['unclassified'])
                cv2.fillPoly(mask_overlay, [mask], color)
        if has_mask: cv2.addWeighted(mask_overlay, 0.4, img_draw, 0.6, 0, img_draw)

        for det in self.detections:
            x1, y1, x2, y2 = map(int, det['box'])
            q = det.get('quality', 'unclassified')
            is_kasa = 'kasa' in det.get('name', '').lower()
            color = COLOR_MAP['kasa'] if is_kasa else COLOR_MAP.get(q, COLOR_MAP['unclassified'])
            cv2.rectangle(img_draw, (x1, y1), (x2, y2), color, 3)
            if det.get('is_ref'): cv2.circle(img_draw, (x1+15, y1+15), 10, color, -1)
            
            # Varsa Elma ID'sini çiz
            if 'id' in det:
                cv2.putText(img_draw, f"ID: {det['id']}", (x1, max(20, y1 - 10)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

        img_rgb = cv2.cvtColor(img_draw, cv2.COLOR_BGR2RGB)
        q_img = QImage(img_rgb.data, img_rgb.shape[1], img_rgb.shape[0], img_rgb.shape[1]*3, QImage.Format.Format_RGB888)
        self.image_display.setPixmap(QPixmap.fromImage(q_img).scaled(self.image_display.size(), Qt.KeepAspectRatio))

    def run_analysis(self) -> None:
        if not self.image_sessions: return
        
        # Dışa Aktarma Oturumu Oluştur
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._current_export_dir = os.path.join(os.getcwd(), "exports", f"analiz_{timestamp}")
        os.makedirs(self._current_export_dir, exist_ok=True)
        self.add_log(f"Analiz başlatıldı. Sonuçlar şuraya kaydedilecek: {os.path.basename(self._current_export_dir)}")

        self._is_batch_active = True
        self._batch_queue = list(range(len(self.image_sessions)))
        self._process_image_for_analysis()

    def _process_image_for_analysis(self) -> None:
        if not self._batch_queue:
            self._is_batch_active = False
            self.add_log("Tüm analizler tamamlandı.")
            return
            
        session_idx = self._batch_queue.pop(0)
        session = self.image_sessions[session_idx]
        
        # Analiz hazırlık kontrolü (min 2 per class)
        if not self._check_session_readiness(session):
            self.add_log(f"Atlanıyor: Görsel {session_idx+1} için yeterli referans yok (Sınıf başı min 2).")
            # Bir sonrakine geç
            QTimer.singleShot(10, self._process_image_for_analysis)
            return

        self._processing_session_idx = session_idx
        
        # Analizör referanslarını bu görsele göre ayarla
        self.analyzer.clear_all_references()
        for cls, features in session.get('selected_refs', {}).items():
            for feat in features:
                self.analyzer.add_reference(cls, feat)
        
        self._process_next_batch_analysis()

    def _process_next_batch_analysis(self) -> None:
        """
        Analiz işlemini kuyruktaki elmalar için toplu iş parçacıkları halinde yürütür.
        
        Sistem kaynaklarını verimli kullanmak için batch (toplu) işleme yapar.
        """
        if not self._is_batch_active:
            return
            
        idx = self._processing_session_idx
        if getattr(self, '_processing_session_idx', None) is None or idx >= len(self.image_sessions) or idx < 0:
            self._process_image_for_analysis()
            return
            
        session = self.image_sessions[idx]
        session_dets = session.get('detections', [])
        
        if not session_dets:
            self.on_analysis_finished(idx, session_dets)
            return
            
        # İşlenmemişleri bul: (Sınıfı belli değilse VEYA (Referans olup henüz ID/Boyut atanmamışsa))
        unprocessed = [d for d in session_dets if d.get('quality') == 'unclassified' or (d.get('is_ref') and 'id' not in d)]
        
        if not unprocessed:
            self.on_analysis_finished(idx, session_dets)
            return

        batch_size = 5
        current_batch = unprocessed[:batch_size]
        
        # Görüntü boyutları ve ölçeklendirme
        raw_img = session['raw_image']
        h, w = raw_img.shape[:2]
        scale_mm_per_px = self.size_analyzer.get_scale_from_detections(w, h, session_dets)
        
        # Batch analizi başlat
        apple_counter = 1
        # Mevcut ID'leri bul
        existing_ids = [d['id'] for d in session_dets if 'id' in d]
        if existing_ids: apple_counter = max(existing_ids) + 1

        for det in current_batch:
            # 1. Kimlik Ata (Eğer yoksa)
            cls_name = det.get('name', '').lower()
            if any(kw in cls_name for kw in ['elma', 'apple']):
                if 'id' not in det:
                    det['id'] = apple_counter
                    apple_counter += 1
                
                # 2. Boyut Analizi
                if 'mask' in det:
                    det['size_mm'] = self.size_analyzer.measure_apple(det['mask'], (h, w), scale_mm_per_px)
                else:
                    det['size_mm'] = 0.0

            # 3. Renk ve Kalite Analizi (Referans değilse)
            if not det.get('is_ref', False):
                feature = self.analyzer.extract_features(raw_img, det['box'])
                if feature is not None:
                    quality, score = self.analyzer.classify(feature)
                    det['quality'], det['feature'], det['score'] = quality, feature, score
                else:
                    det['quality'] = 'hata'
                
        # Bir sonraki batch için devam et
        QTimer.singleShot(10, self._process_next_batch_analysis)

    def _update_apple_table(self) -> None:
        self.table_apples.setRowCount(0)
        
        valid_apples = [d for d in self.detections if 'id' in d]
        if not valid_apples:
            return
            
        self.table_apples.setRowCount(len(valid_apples))
        
        for row, det in enumerate(valid_apples):
            item_id = QTableWidgetItem(str(det['id']))
            item_id.setTextAlignment(Qt.AlignCenter)
            
            q_val = det.get('quality', 'unclassified')
            is_ref = det.get('is_ref', False)
            display_q = f"{q_val} (Ref)" if is_ref else q_val
            
            item_q = QTableWidgetItem(display_q)
            item_q.setTextAlignment(Qt.AlignCenter)
            
            size_val = det.get('size_mm', 0.0)
            item_size = QTableWidgetItem(f"{size_val:.1f}")
            item_size.setTextAlignment(Qt.AlignCenter)
            
            # isteğe bağlı renklendirme
            if q_val == 'Yüksek': item_q.setForeground(Qt.green)
            elif q_val == 'Düşük': item_q.setForeground(Qt.red)
            elif q_val == 'Orta': item_q.setForeground(Qt.cyan)
            
            self.table_apples.setItem(row, 0, item_id)
            self.table_apples.setItem(row, 1, item_q)
            self.table_apples.setItem(row, 2, item_size)
            
    def on_analysis_finished(self, session_idx: int, detections: List[Dict[str, Any]]) -> None:
        counts = {'Yüksek': 0, 'Orta': 0, 'Düşük': 0}
        
        for det in detections:
            q = det.get('quality', 'unclassified')
            if q in counts: counts[q] += 1
                
        if 0 <= session_idx < len(self.image_sessions):
            self.image_sessions[session_idx]['quality_results'] = counts
            
        self._export_to_txt(session_idx, detections, counts)
        
        # Eğer aktif görsel ise anlık ui'yi güncelle
        if session_idx == self.current_session_index:
            self.detections = detections
            self.update_visualization()
            self._update_apple_table()
            self._update_stats_ui(counts)
            self._update_size_stats_ui()

        if self._is_batch_active: QTimer.singleShot(100, self._process_image_for_analysis)

    def _get_image_render_data(self) -> Optional[Dict[str, Any]]:
        """Görüntüleme alanındaki görüntünün ölçeğini ve ofsetini hesaplar."""
        if self.raw_image is None: return None
        img_h, img_w = self.raw_image.shape[:2]
        label_w, label_h = self.image_display.width(), self.image_display.height()
        if label_w == 0 or label_h == 0: return None
        
        scale = min(label_w / img_w, label_h / img_h)
        display_w, display_h = int(img_w * scale), int(img_h * scale)
        offset_x = (label_w - display_w) // 2
        offset_y = (label_h - display_h) // 2
        
        return {'scale': scale, 'offset_x': offset_x, 'offset_y': offset_y, 
                'display_w': display_w, 'display_h': display_h}

    def mousePressEvent(self, event: Any) -> None:
        """Tıklamayı en yakın elma ile eşleştirir ve seçilen sınıfa atar."""
        if not self.detections or self.raw_image is None: return
        
        # Küresel koordinatları Yerel (image_display) koordinatlara dönüştür
        pos = self.image_display.mapFromGlobal(event.globalPos())
        render = self._get_image_render_data()
        if not render: return

        # Görüntü içinde olup olmadığını kontrol et
        lx, ly = pos.x(), pos.y()
        if not (render['offset_x'] <= lx <= render['offset_x'] + render['display_w'] and
                render['offset_y'] <= ly <= render['offset_y'] + render['display_h']):
            return

        click_x = (lx - render['offset_x']) / render['scale']
        click_y = (ly - render['offset_y']) / render['scale']
        
        # Tespiti bul
        for det in self.detections:
            cls_name = det.get('name', 'elma').lower()
            if 'elma' not in cls_name and 'apple' not in cls_name: continue
            
            x1, y1, x2, y2 = det['box']
            if x1 <= click_x <= x2 and y1 <= click_y <= y2:
                self.add_reference_to_class(det)
                break

    def reset_analysis(self) -> None:
        """Tam sistem sıfırlaması: tüm oturumları, galeriyi ve metrikleri temizler."""
        # 1. Küresel Havuzları Temizle
        self.analyzer.clear_all_references()
        self.selected_refs = {'Yüksek': [], 'Orta': [], 'Düşük': []}
        
        # 2. Tüm Görüntü Oturumlarını ve Galeri Verilerini Sil
        self.image_sessions = []
        self.current_session_index = -1
        self.raw_image = None
        self.detections = []
        
        # 3. Galeri Bileşenlerini Fiziksel Olarak Temizle
        for i in reversed(range(self.gallery_layout.count())):
            item = self.gallery_layout.itemAt(i)
            if item and item.widget():
                item.widget().deleteLater()
        self._gallery_widgets = []
        self.gallery_scroll.setVisible(False)
        
        # 4. UI ve İstatistikleri Senkronize Et
        self.stats_manager.reset_stats()
        self._clear_stats_ui()
        self.label_ref_status.setText("Referanslar: 0 Seçildi")
        self.btn_analyze.setEnabled(False)
        if not self.radio_source_cam.isChecked():
            self.image_display.clear()
            self.image_display.setText("Resim Seçmek İçin Butonu Kullanın")
            self.image_display.setStyleSheet("border: 2px dashed #333333; background-color: #1E1E1E;")
        self.add_log("Sistem sıfırlandı.")

    def add_reference_to_class(self, det: Dict[str, Any]) -> None:
        """Bir nesneyi kalite referansı olarak işaretler veya işareti kaldırır."""
        if det.get('is_ref'):
            cls = det.get('quality', 'unclassified')
            feat = det.get('feature')
            if feat is not None:
                self.selected_refs[cls] = [f for f in self.selected_refs[cls] if not np.allclose(f, feat)]
                self.analyzer.remove_reference(cls, feat)
                det['is_ref'], det['quality'] = False, 'unclassified'
                self.update_after_ref_change()
                return
        
        sel_class = "Yüksek"
        if self.radio_mid.isChecked(): sel_class = "Orta"
        elif self.radio_low.isChecked(): sel_class = "Düşük"
        if len(self.selected_refs[sel_class]) >= 3: 
            self.add_log(f"Uyarı: '{sel_class}' sınıfı için maksimum 3 referans seçilebilir.")
            return
        
        if self.raw_image is not None:
            feature = self.analyzer.extract_features(self.raw_image, det['box'])
            if feature is not None:
                self.selected_refs[sel_class].append(feature)
                self.analyzer.add_reference(sel_class, feature)
                det['quality'], det['is_ref'], det['feature'] = sel_class, True, feature
                self.update_after_ref_change()

    def update_after_ref_change(self) -> None:
        """Referans değişimi sonrası UI etiketlerini ve durumunu senkronize eder."""
        total = sum(len(v) for v in self.selected_refs.values())
        self.label_ref_status.setText(f"Referanslar: {total} Seçildi")
        
        # Her sınıf için en az 2 referans kontrolü
        is_ready = self._check_session_readiness(self.image_sessions[self.current_session_index] if self.current_session_index >= 0 else {})
        self.btn_analyze.setEnabled(is_ready)
        
        self.update_visualization()
        self.update_stats_ui()

    def _check_session_readiness(self, session: Dict[str, Any]) -> bool:
        """
        Bir oturumun analiz için gerekli minimum referans kriterlerini sağlayıp sağlamadığını kontrol eder.
        Kriter: Yüksek, Orta ve Düşük sınıflarının her biri için en az 2 referans.
        """
        refs = session.get('selected_refs', {})
        if not refs: return False
        
        for cls in ['Yüksek', 'Orta', 'Düşük']:
            if len(refs.get(cls, [])) < 2:
                return False
        return True

    def resizeEvent(self, event: Any) -> None:
        """Pencere yeniden boyutlandırmayı mevcut görselleştirmeyi ölçeklendirerek yönetir."""
        if self.raw_image is not None: self.update_visualization()
        super().resizeEvent(event)

    def closeEvent(self, event: Any) -> None:
        """Uygulama çıkışında donanımı serbest bırakır ve durumu kaydeder."""
        if self.camera_worker: self.camera_worker.stop()
        self.camera_manager.close_camera()
        geometry = self.saveGeometry().toHex().data().decode()
        self.settings_manager.set('window', 'geometry', geometry)
        super().closeEvent(event)

    def add_log(self, message: str) -> None:
        """Durum çubuğuna ve sistem günlüğüne bir ileti yayınlar."""
        self.stats_manager.add_log(f"<span style='color: #AAA;'>{message}</span>")
        self.statusBar().showMessage(message, 3000)

    def update_stats_ui(self) -> None:
        """İstatistik raporu içeriğini yeniler."""
        ref_counts = {k: len(v) for k, v in self.selected_refs.items()}
        self.stats_manager.update_detections(self.detections, ref_counts=ref_counts)
        self.label_stats_content.setText(self.stats_manager.get_detailed_report_html())
