import os
import cv2
import numpy as np
from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QLabel, QPushButton, QFileDialog, QRadioButton, 
                             QButtonGroup, QGroupBox, QComboBox, QFrame, QScrollArea, QStatusBar, QMessageBox, QSizePolicy, QToolButton, QTableWidget, QTableWidgetItem, QHeaderView)
from PyQt6.QtGui import QPixmap, QImage, QIcon
from PyQt6.QtCore import Qt, QByteArray, QTimer, pyqtSignal, QThread, QSize
from PyQt6 import uic
from datetime import datetime

from modules.yolo_predictor import YoloPredictor
from modules.color_analyzer import ColorAnalyzer
from modules.stats_manager import StatsManager
from modules.settings_manager import SettingsManager
from modules.size_analyzer import SizeAnalyzer
from modules.camera_manager import CameraManager
from gui.settings_dialog import SettingsDialog
from PyQt6.QtWidgets import QDialog, QTextEdit

class LogDialog(QDialog):
    """
    Independent pop-up window for system logs (v7.9).
    """
    def __init__(self, stats_manager, parent=None):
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

    def refresh_log(self):
        self.log_view.setHtml(self.stats_manager.get_log_html())
        self.log_view.verticalScrollBar().setValue(self.log_view.verticalScrollBar().maximum())

class YoloWorker(QThread):
    finished = pyqtSignal(object, list)
    error = pyqtSignal(str)

    def __init__(self, predictor, source):
        super().__init__()
        self.predictor = predictor
        self.source = source

    def run(self):
        try:
            image, detections = self.predictor.detect_apples(self.source)
            self.finished.emit(image, detections)
        except Exception as e:
            self.error.emit(str(e))

class AnalysisWorker(QThread):
    finished = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(self, analyzer, size_analyzer, image, detections):
        super().__init__()
        self.analyzer = analyzer
        self.size_analyzer = size_analyzer
        self.image = image
        self.detections = detections

    def run(self):
        try:
            h, w = self.image.shape[:2]
            scale_mm_per_px = self.size_analyzer.get_scale_from_detections(w, h, self.detections)
            
            apple_counter = 1
            for det in self.detections:
                cls_name = det.get('name', '').lower()
                is_apple = any(kw in cls_name for kw in ['elma', 'apple'])
                
                if is_apple:
                    # Assign ID
                    if 'id' not in det:
                        det['id'] = apple_counter
                        apple_counter += 1
                    
                    # Calculate Size
                    if 'size_mm' not in det:
                        if 'mask' in det:
                            det['size_mm'] = self.size_analyzer.measure_apple(det['mask'], self.image.shape, scale_mm_per_px)
                        else:
                            det['size_mm'] = 0.0

                    if not det.get('is_ref', False):
                        feature = self.analyzer.extract_features(self.image, det['box'])
                        if feature is not None:
                            quality, score = self.analyzer.classify(feature)
                            det['quality'] = quality
                            det['score'] = score
                            det['feature'] = feature # Store raw LAB [L, a, b] values
            self.finished.emit(self.detections)
        except Exception as e:
            self.error.emit(str(e))

class CameraWorker(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    error = pyqtSignal(str)

    def __init__(self, camera):
        super().__init__()
        self.camera = camera
        self.running = False
        self._processing = False

    def run(self):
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
    
    def set_processed(self):
        self._processing = False
                
    def stop(self):
        self.running = False
        self.wait()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Elma Tespit ve Kalite Analizi")
        self.setMinimumSize(1200, 800)
        
        self.settings_manager = SettingsManager()
        self.last_dir = self.settings_manager.get('paths', 'last_dir', '')
        
        style_path = os.path.join(os.path.dirname(__file__), 'style.qss')
        if os.path.exists(style_path):
            with open(style_path, 'r') as f:
                self.setStyleSheet(f.read())
        
        model_path = self.settings_manager.get('analysis', 'model_path', 'models/best.pt')
        use_gpu = self.settings_manager.get('analysis', 'use_gpu', False)
        
        self.predictor = YoloPredictor(model_path=model_path, use_gpu=use_gpu)
        self.analyzer = ColorAnalyzer()
        self.size_analyzer = SizeAnalyzer()
        self.stats_manager = StatsManager()
        self.camera_manager = CameraManager(self.settings_manager)
        
        self.image_sessions = []     
        self.current_session_index = -1
        self._gallery_widgets = []   
        self._showing_live = True    
        
        # 🧪 Analysis State (v7.3)
        self.selected_refs = {'Yüksek': [], 'Orta': [], 'Düşük': []} 
        self._batch_queue = []
        self._is_batch_active = False
        self.raw_image = None
        self.detections = []
        
        self.active_camera = None 
        self._is_toggling_source = False 
        self._camera_busy = False 
        self.camera_worker = None 
        self._current_export_dir = None
        
        # 📂 Enable Drag & Drop (v7.7)
        self.setAcceptDrops(True)
        
        self.init_ui()
        print(f"Model yüklendi: {model_path} (Hızlandırıcı: {'Aktif' if use_gpu else 'Pasif'})")

    def init_ui(self):
        ui_path = os.path.join(os.path.dirname(__file__), 'main_window.ui')
        uic.loadUi(ui_path, self)
        
        # 🍏 Startup UI Shield (v8.4.2)
        # Force the label to be clean immediately after loading UI to hide the /9 ghost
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
        
        # 📜 Log Menu Integration (v7.9)
        self.actionSistemGunlugu = self.menuAyarlar.addAction("📜 Sistem Günlüğü")
        self.actionSistemGunlugu.triggered.connect(self.show_log_dialog)
        self.actionKameraAyarlari.triggered.connect(self.open_camera_settings)
        
        # 🍏 Advanced Report UI Setup (v8.0.2)
        # Repositioning and styling for maximum prominence
        self.right_title.setText("📊 ANALİZ MERKEZİ")
        self.right_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #3498DB; margin-bottom: 10px;")
        
        self.label_log_header.setVisible(False)
        self.log_view.setVisible(False)
        
        # Ensure the report label can expand and use rich text
        self.label_stats_content.setWordWrap(True)
        self.label_stats_content.setTextFormat(Qt.TextFormat.RichText)
        self.label_stats_content.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        
        # Add Apple Size Table to Right Panel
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
        
        # Adjust stretch factors
        self.right_layout.setStretchFactor(self.label_stats_content, 0)
        self.right_layout.setStretchFactor(self.table_apples, 1)
        self.right_layout.setContentsMargins(15, 25, 15, 15)
        self.right_layout.setSpacing(20)
        
        self.btn_camera_control = QPushButton("📸 Kamera Görüntü Ayarları")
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
        self.gallery_layout.addStretch() 
        
        self.gallery_scroll.setWidget(self.gallery_widget)
        self.main_area_layout.addWidget(self.gallery_scroll)
        self.gallery_scroll.setVisible(False) 
        
        self.radio_source_file.toggled.connect(self.toggle_source_mode)
        self.radio_source_cam.toggled.connect(self.toggle_source_mode)
        
        # ⚙️ Convert btn_load to Hybrid Loader (v7.7)
        from PyQt6.QtWidgets import QMenu
        self.load_menu = QMenu(self)
        action_files = self.load_menu.addAction("📁 Dosya(ları) Ekle")
        action_folder = self.load_menu.addAction("📂 Klasör Ekle")
        action_files.triggered.connect(self._open_files_dialog)
        action_folder.triggered.connect(self._open_folder_dialog)
        self.btn_load.setMenu(self.load_menu)
        self.btn_load.setStyleSheet("QPushButton::menu-indicator { image: none; }") # Clean premium look
        
        from PyQt6.QtWidgets import QStyle
        self.icon_open = self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton)
        self.icon_cam = self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOkButton)
        
        self.btn_load.setIcon(self.icon_open)
        self.btn_yolo.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self.btn_analyze.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogContentsView))
        self.btn_reset.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload))
        
        self.class_group = QButtonGroup(self)
        self.class_group.addButton(self.radio_high, 0)
        self.class_group.addButton(self.radio_mid, 1)
        self.class_group.addButton(self.radio_low, 2)
        
        self.reset_analysis()

    def toggle_source_mode(self, checked=True):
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
                self.btn_load.setMenu(None) # Remove menu for direct capture (v10.1)
                self.start_camera()
                self.btn_camera_control.setVisible(True)
                self.current_image_path = None
                self.add_log("Kamera modu aktif.")
            else:
                self.stop_camera()
                self.btn_camera_control.setVisible(False)
                self.btn_load.setText("Resim Seç")
                self.btn_load.setIcon(self.icon_open)
                self.btn_load.setMenu(self.load_menu) # Restore menu for file loading (v10.1)
                self.current_image_path = None
                self.add_log("Dosya modu aktif.")
                self.image_display.setText("Resim Seçmek İçin Butonu Kullanın")
                self.image_display.setStyleSheet("border: 2px dashed #333333; background-color: #1E1E1E;")
        finally:
            self.group_source.setEnabled(True)
            self.btn_load.setEnabled(True)
            self._is_toggling_source = False
            self._camera_busy = False

    def open_camera_settings(self):
        dialog = SettingsDialog(self.settings_manager, self)
        if dialog.exec():
            use_gpu = self.settings_manager.get('analysis', 'use_gpu', False)
            self.predictor.use_gpu = use_gpu
            if not self._camera_busy and hasattr(self, 'camera_worker') and self.camera_worker and self.camera_worker.isRunning():
                self.start_camera()

    def show_camera_control_dialog(self):
        if not self.active_camera:
            QMessageBox.warning(self, "Hata", "Kamera aktif değil!")
            return
        if not hasattr(self.active_camera, 'is_feature_supported'):
            QMessageBox.information(self, "Bilgi", "Gelişmiş ayarlar sadece HikRobot kameralar içindir.")
            return
        from gui.camera_control_dialog import CameraControlDialog
        dialog = CameraControlDialog(self.active_camera, self)
        dialog.exec()

    def show_log_dialog(self):
        dialog = LogDialog(self.stats_manager, self)
        dialog.exec()

    def start_camera(self):
        if self._camera_busy and not self._is_toggling_source:
            return
        self._camera_busy = True
        self.status_bar.showMessage("Kamera başlatılıyor...")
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

    def stop_camera(self, reentry=False):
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
            # ❄️ Hardware Cooldown: Give SDK/Driver time to settle (v7.2)
            QThread.msleep(300) 
        finally:
            if not self._is_toggling_source and not reentry:
                self._camera_busy = False

    def update_camera_display(self, frame):
        if not self._showing_live:
             self.raw_image = frame
             if self.camera_worker: self.camera_worker.set_processed()
             return
        try:
            frame_disp = cv2.flip(frame, 1)
            h, w, ch = frame_disp.shape
            q_img = QImage(frame_disp.data, w, h, ch * w, QImage.Format.Format_BGR888)
            pixmap = QPixmap.fromImage(q_img).scaled(self.image_display.size(), Qt.AspectRatioMode.KeepAspectRatio)
            self.image_display.setPixmap(pixmap)
            self.raw_image = frame 
        finally:
            if self.camera_worker: self.camera_worker.set_processed()

    def open_image(self):
        """Standard file selector (backward compatibility)."""
        self._open_files_dialog()

    def _open_files_dialog(self):
        """Open dialog for specific files (v7.7)."""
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

    def _open_folder_dialog(self):
        """Open dialog for entire directory (v7.7)."""
        folder = QFileDialog.getExistingDirectory(self, "Klasör Seç", self.last_dir)
        if folder:
            self.last_dir = folder
            self.process_paths([folder])

    def dragEnterEvent(self, event):
        """Accept file/folder drops (v7.7)."""
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        """Process dropped paths (v7.7)."""
        paths = [url.toLocalFile() for url in event.mimeData().urls()]
        if paths:
            self.process_paths(paths)

    def process_paths(self, paths):
        """Central Image Loader: Handles mixed list of files and folders (v7.7)."""
        valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
        files_to_load = []
        
        for p in paths:
            if os.path.isdir(p):
                # Target directory: Get all supported images inside
                for f in os.listdir(p):
                    if f.lower().endswith(valid_exts):
                        files_to_load.append(os.path.join(p, f))
            elif os.path.isfile(p) and p.lower().endswith(valid_exts):
                files_to_load.append(p)
        
        if not files_to_load:
            self.status_bar.showMessage("Desteklenen resim bulunamadı!", 3000)
            return

        # Load into gallery
        start_index = len(self.image_sessions)
        for f_path in sorted(files_to_load):
            img = cv2.imread(f_path)
            if img is not None:
                self._create_session(f_path, img)
        
        self.add_log(f"{len(files_to_load)} yeni görsel galeriye eklendi.")
        if start_index < len(self.image_sessions):
            self.switch_session(start_index)

    def _create_session(self, file_path, img):
        session = {'file_path': file_path, 'raw_image': img, 'detections': [], 'quality_results': None, 'selected_refs': {'Yüksek': [], 'Orta': [], 'Düşük': []}}
        self.image_sessions.append(session)
        self._add_thumbnail(img, len(self.image_sessions) - 1)
        self.gallery_scroll.setVisible(True)

    def _add_thumbnail(self, img, index):
        h, w = img.shape[:2]
        thumb_size = 90
        q_img = QImage(img.data, w, h, 3 * w, QImage.Format.Format_BGR888)
        pixmap = QPixmap.fromImage(q_img).scaled(thumb_size, thumb_size, Qt.AspectRatioMode.KeepAspectRatio)
        btn = QToolButton()
        btn.setIcon(QIcon(pixmap))
        btn.setIconSize(QSize(thumb_size, thumb_size))
        btn.setFixedSize(thumb_size + 10, thumb_size + 10)
        btn.clicked.connect(lambda chk=False, i=index: self.switch_session(i))
        self.gallery_layout.insertWidget(self.gallery_layout.count() - 1, btn)
        self._gallery_widgets.append(btn)

    def switch_session(self, index):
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
        self.raw_image, self.detections, self.current_image_path = session['raw_image'], session['detections'], session['file_path']
        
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
        if session['quality_results']: self._update_stats_ui(session['quality_results'])
        else: self._clear_stats_ui()
        self._update_size_stats_ui()

    def _update_stats_ui(self, results):
        self.label_high.setText(f"Yüksek Kalite: {results.get('Yüksek', 0)}")
        self.label_mid.setText(f"Orta Kalite: {results.get('Orta', 0)}")
        self.label_low.setText(f"Düşük Kalite: {results.get('Düşük', 0)}")
        self.update_stats_ui()

    def _clear_stats_ui(self):
        self.label_high.setText("Yüksek Kalite: -")
        self.label_mid.setText("Orta Kalite: -")
        self.label_low.setText("Düşük Kalite: -")
        self.label_stats_content.setText("Bekleniyor...")
        self.update_stats_ui()

    def _update_size_stats_ui(self):
        stats = self._get_size_stats_data()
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

    def _get_size_stats_data(self):
        sizes = []
        for det in self.detections:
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

    def _export_to_txt(self, detections, counts):
        if not self._current_export_dir: return
        
        if self.current_session_index < 0 or self.current_session_index >= len(self.image_sessions): return
        session = self.image_sessions[self.current_session_index]
        file_path = session['file_path']
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        
        export_path = os.path.join(self._current_export_dir, f"{base_name}_analiz.txt")
        
        size_stats = self._get_size_stats_data()
        
        lines = []
        # --- HEADER BLOCK (Machine Readable) ---
        lines.append(f"Gorsel: {base_name}")
        lines.append(f"Tam_Yol: {file_path}")
        lines.append(f"Analiz_Tarihi: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"Toplam_Elma: {len([d for d in detections if 'id' in d])}")
        lines.append("-" * 40)
        
        # --- DATA TABLE (Human & Machine Readable) ---
        lines.append(f"{'ID':<5} | {'Kalite':<10} | {'Boyut_mm':<10}")
        lines.append("-" * 30)
        for det in sorted([d for d in detections if 'id' in d], key=lambda x: x['id']):
            lines.append(f"{det['id']:<5} | {det.get('quality', 'N/A'):<10} | {det.get('size_mm', 0.0):<10.2f}")
        lines.append("-" * 40)
        
        # --- SUMMARY STATS BLOCK (Machine Readable) ---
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

    def _sync_analyzer_from_session(self):
        """Restore local references to analyzer logic after clear (v8.2.5)."""
        self.analyzer.clear_all_references()
        for class_name, features in self.selected_refs.items():
            for feat in features:
                self.analyzer.add_reference(class_name, feat)
        
        total = sum(len(v) for v in self.selected_refs.values())
        self.label_ref_status.setText(f"Referanslar: {total} Seçildi")
        if total > 0: self.add_log(f"Görsel referansları ({total}) yüklendi.")

    def run_yolo(self):
        if not self.image_sessions:
            if self.raw_image is not None: self._create_session("snap.png", self.raw_image)
            else: return
        self._is_batch_active = True
        self._batch_queue = list(range(len(self.image_sessions)))
        self._process_next_batch_yolo()

    def _process_next_batch_yolo(self):
        if not self._batch_queue:
            self._is_batch_active = False
            self.btn_yolo.setEnabled(True)
            self.ref_group.setEnabled(True)
            return
        next_idx = self._batch_queue.pop(0)
        self.switch_session(next_idx)
        source = self.image_sessions[next_idx]['file_path']
        if "captured_" in source: source = self.image_sessions[next_idx]['raw_image']
        self.yolo_worker = YoloWorker(self.predictor, source)
        self.yolo_worker.finished.connect(self.on_yolo_finished)
        self.yolo_worker.error.connect(lambda err: self.add_log(f"<span style='color: #E74C3C;'>YOLO Hatası: {err}</span>"))
        self.yolo_worker.start()

    def on_yolo_finished(self, image, detections):
        self.raw_image, self.detections = image, detections
        for det in self.detections:
            det['quality'] = 'unclassified'
            det['is_ref'] = False
        if 0 <= self.current_session_index < len(self.image_sessions):
            self.image_sessions[self.current_session_index]['detections'] = self.detections
        self.update_visualization()
        self.update_stats_ui()
        if self._is_batch_active: QTimer.singleShot(100, self._process_next_batch_yolo)

    def update_visualization(self):
        if self.raw_image is None: return
        img_draw = self.raw_image.copy()
        COLOR_MAP = {'unclassified': (219, 152, 52), 'Yüksek': (113, 204, 46), 'Orta': (15, 196, 241), 'Düşük': (60, 76, 231), 'kasa': (166, 165, 149)}
        
        mask_overlay = img_draw.copy()
        has_mask = False
        for det in self.detections:
            mask = det.get('mask')
            if mask is not None:
                has_mask = True
                # Safe access for visualization (v8.3.1)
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
            
            # Draw Apple ID if present
            if 'id' in det:
                cv2.putText(img_draw, f"ID: {det['id']}", (x1, max(20, y1 - 10)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

        img_rgb = cv2.cvtColor(img_draw, cv2.COLOR_BGR2RGB)
        q_img = QImage(img_rgb.data, img_rgb.shape[1], img_rgb.shape[0], img_rgb.shape[1]*3, QImage.Format.Format_RGB888)
        self.image_display.setPixmap(QPixmap.fromImage(q_img).scaled(self.image_display.size(), Qt.AspectRatioMode.KeepAspectRatio))

    def run_analysis(self):
        if not self.image_sessions: return
        
        # 📂 Create Export Session (v8.3)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._current_export_dir = os.path.join(os.getcwd(), "exports", f"analiz_{timestamp}")
        os.makedirs(self._current_export_dir, exist_ok=True)
        self.add_log(f"Analiz başlatıldı. Sonuçlar şuraya kaydedilecek: {os.path.basename(self._current_export_dir)}")

        self._is_batch_active = True
        self._batch_queue = list(range(len(self.image_sessions)))
        self._process_next_batch_analysis()

    def _process_next_batch_analysis(self):
        if not self._batch_queue:
            self._is_batch_active = False
            self.btn_analyze.setEnabled(True)
            return
        next_idx = self._batch_queue.pop(0)
        self.switch_session(next_idx)
        if not self.detections: QTimer.singleShot(50, self._process_next_batch_analysis); return
        self.analysis_worker = AnalysisWorker(self.analyzer, self.size_analyzer, self.raw_image, self.detections)
        self.analysis_worker.finished.connect(self.on_analysis_finished)
        self.analysis_worker.error.connect(lambda err: (
            self.add_log(f"<span style='color: #E74C3C;'>Analiz Hatası: {err}</span>"),
            QTimer.singleShot(100, self._process_next_batch_analysis) if self._is_batch_active else None
        ))
        self.analysis_worker.start()

    def _update_apple_table(self):
        self.table_apples.setRowCount(0)
        
        valid_apples = [d for d in self.detections if 'id' in d]
        if not valid_apples:
            return
            
        self.table_apples.setRowCount(len(valid_apples))
        
        for row, det in enumerate(valid_apples):
            item_id = QTableWidgetItem(str(det['id']))
            item_id.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            
            q_val = det.get('quality', 'unclassified')
            item_q = QTableWidgetItem(q_val)
            item_q.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            
            size_val = det.get('size_mm', 0.0)
            item_size = QTableWidgetItem(f"{size_val:.1f}")
            item_size.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            
            # optional coloring
            if q_val == 'Yüksek': item_q.setForeground(Qt.GlobalColor.green)
            elif q_val == 'Düşük': item_q.setForeground(Qt.GlobalColor.red)
            elif q_val == 'Orta': item_q.setForeground(Qt.GlobalColor.cyan)
            
            self.table_apples.setItem(row, 0, item_id)
            self.table_apples.setItem(row, 1, item_q)
            self.table_apples.setItem(row, 2, item_size)
            
    def on_analysis_finished(self, detections):
        self.detections = detections
        counts = {'Yüksek': 0, 'Orta': 0, 'Düşük': 0}
        
        for det in self.detections:
            q = det.get('quality', 'unclassified')
            if q in counts: counts[q] += 1
                
        if 0 <= self.current_session_index < len(self.image_sessions):
            self.image_sessions[self.current_session_index]['quality_results'] = counts
            
        self.update_visualization()
        self._update_apple_table()
        self._update_stats_ui(counts)
        self._update_size_stats_ui()
        self._export_to_txt(detections, counts)

        if self._is_batch_active: QTimer.singleShot(100, self._process_next_batch_analysis)

    def _get_image_render_data(self):
        """Calculate display rect and scale of pixmap within image_display (v7.4)."""
        if self.raw_image is None: return None
        img_h, img_w = self.raw_image.shape[:2]
        label_w, label_h = self.image_display.width(), self.image_display.height()
        if label_w == 0 or label_h == 0: return None
        
        scale = min(label_w / img_w, label_h / img_h)
        display_w, display_h = int(img_w * scale), int(img_h * scale)
        offset_x, offset_y = (label_w - display_w) // 2, (label_h - display_h) // 2
        
        return {'scale': scale, 'offset_x': offset_x, 'offset_y': offset_y, 
                'display_w': display_w, 'display_h': display_h}

    def mousePressEvent(self, event):
        """Map click to closest apple and assign to selected class (v7.4)."""
        if not self.detections or self.raw_image is None: return
        
        # Translate Global to Local (image_display)
        pos = self.image_display.mapFromGlobal(event.globalPosition().toPoint())
        render = self._get_image_render_data()
        if not render: return

        # Check if inside image
        lx, ly = pos.x(), pos.y()
        if not (render['offset_x'] <= lx <= render['offset_x'] + render['display_w'] and
                render['offset_y'] <= ly <= render['offset_y'] + render['display_h']):
            return

        click_x = (lx - render['offset_x']) / render['scale']
        click_y = (ly - render['offset_y']) / render['scale']
        
        # Find detection
        for det in self.detections:
            cls_name = det.get('name', 'elma').lower()
            if 'elma' not in cls_name and 'apple' not in cls_name: continue
            
            x1, y1, x2, y2 = det['box']
            if x1 <= click_x <= x2 and y1 <= click_y <= y2:
                self.add_reference_to_class(det)
                break

    def reset_analysis(self):
        """Perform a full system reset: clear all sessions, gallery, and metrics (v10.2)."""
        # 1. Clear Global Pools
        self.analyzer.clear_all_references()
        self.selected_refs = {'Yüksek': [], 'Orta': [], 'Düşük': []}
        
        # 2. Wipe All Image Sessions and Gallery Data
        self.image_sessions = []
        self.current_session_index = -1
        self.raw_image = None
        self.detections = []
        
        # 3. Physically Clear Gallery Widgets
        for i in reversed(range(self.gallery_layout.count())):
            item = self.gallery_layout.itemAt(i)
            if item and item.widget():
                item.widget().deleteLater()
        self._gallery_widgets = []
        self.gallery_scroll.setVisible(False)
        
        # 4. Sync UI and Stats
        self.stats_manager.reset_stats()
        self._clear_stats_ui()
        self.label_ref_status.setText("Referanslar: 0 Seçildi")
        self.btn_analyze.setEnabled(False)
        
        if not self.radio_source_cam.isChecked():
            self.image_display.clear()
            self.image_display.setText("Resim Seçmek İçin Butonu Kullanın")
            self.image_display.setStyleSheet("border: 2px dashed #333333; background-color: #1E1E1E;")
            
        self.add_log("Tüm galeri, analiz verileri ve referanslar sıfırlandı.")

    def add_reference_to_class(self, det):
        if det.get('is_ref'):
            # TOGGLE OFF: Remove from global pool (v7.5)
            cls = det.get('quality', 'unclassified')
            feature = det.get('feature')
            if feature is not None and cls in self.selected_refs:
                # Remove from local list
                self.selected_refs[cls] = [f for f in self.selected_refs[cls] if not np.allclose(f, feature, atol=1e-5)]
                # Remove from analyzer
                self.analyzer.remove_reference(cls, feature)
                det['is_ref'] = False
                det['quality'] = 'unclassified'
                self.add_log(f"Yerel {cls} referansı kaldırıldı.")
                self.update_after_ref_change()
                return

        # TOGGLE ON: Add to global pool
        sel_class = "Yüksek"
        if self.radio_mid.isChecked(): sel_class = "Orta"
        elif self.radio_low.isChecked(): sel_class = "Düşük"

        if len(self.selected_refs[sel_class]) >= 3:
            self.add_log(f"<span style='color: #E74C3C;'>Uyarı: {sel_class} sınıfı için en fazla 3 referans seçebilirsiniz!</span>")
            return

        feature = self.analyzer.extract_features(self.raw_image, det['box'])
        if feature is not None:
            self.selected_refs[sel_class].append(feature)
            self.analyzer.add_reference(sel_class, feature)
            det['quality'] = sel_class
            det['is_ref'] = True
            det['feature'] = feature # Store for later removal
            self.add_log(f"Yerel {sel_class} referansı eklendi.")
            self.update_after_ref_change()

    def update_after_ref_change(self):
        total = sum(len(v) for v in self.selected_refs.values())
        self.label_ref_status.setText(f"Referanslar: {total} Seçildi")
        
        # Enable analysis if at least 2 references are selected (overall)
        self.btn_analyze.setEnabled(total >= 2)
        self.update_visualization()
        self.update_stats_ui()

    def resizeEvent(self, event):
        if self.raw_image is not None: self.update_visualization()
        super().resizeEvent(event)

    def closeEvent(self, event):
        if self.camera_worker: 
            self.camera_worker.stop()
        self.camera_manager.close_camera()
        QThread.msleep(300) # Safety cooldown on exit
        super().closeEvent(event)

    def add_log(self, message):
        self.stats_manager.add_log(f"<span style='color: #AAA;'>{message}</span>")
        self.status_bar.showMessage(message, 3000)

    def update_stats_ui(self):
        # Calculate reference counts for the industrial report (v8.5.2)
        ref_counts = {k: len(v) for k, v in self.selected_refs.items()}
        self.stats_manager.update_detections(self.detections, ref_counts=ref_counts)
        self.label_stats_content.setText(self.stats_manager.get_detailed_report_html())
