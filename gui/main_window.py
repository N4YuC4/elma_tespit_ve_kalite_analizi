import os
import cv2
import numpy as np
import datetime
from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QLabel, QPushButton, QFileDialog, QRadioButton, 
                             QButtonGroup, QGroupBox, QComboBox, QFrame, QScrollArea, QStatusBar, QMessageBox, QSizePolicy)
from PyQt6.QtGui import QPixmap, QImage, QIcon
from PyQt6.QtCore import Qt, QByteArray, QTimer, pyqtSignal, QThread
from PyQt6 import uic

from modules.yolo_predictor import YoloPredictor
from modules.color_analyzer import ColorAnalyzer
from modules.stats_manager import StatsManager
from modules.settings_manager import SettingsManager
from modules.camera_manager import CameraManager
from gui.settings_dialog import SettingsDialog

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

    def __init__(self, analyzer, image, detections):
        super().__init__()
        self.analyzer = analyzer
        self.image = image
        self.detections = detections

    def run(self):
        try:
            for det in self.detections:
                cls_name = det.get('name', '').lower()
                is_apple = any(kw in cls_name for kw in ['elma', 'apple'])
                
                if is_apple and not det.get('is_ref', False):
                    feature = self.analyzer.extract_features(self.image, det['box'])
                    if feature:
                        quality = self.analyzer.classify(feature)
                        det['quality'] = quality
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

    def run(self):
        self.running = True
        while self.running:
            if self.camera and self.camera.is_opened():
                ret, frame = self.camera.get_frame()
                if ret:
                    self.frame_ready.emit(frame)
                else:
                    # Small sleep to prevent tight loop on failure
                    self.msleep(10)
            else:
                self.msleep(100)
                
    def stop(self):
        self.running = False
        self.wait()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Elma Tespit ve Kalite Analizi")
        self.setMinimumSize(1200, 800)
        
        # Load Settings (YAML Persistence)
        self.settings_manager = SettingsManager()
        self.last_dir = self.settings_manager.get('paths', 'last_dir', '')
        
        # Load Stylesheet
        style_path = os.path.join(os.path.dirname(__file__), 'style.qss')
        if os.path.exists(style_path):
            with open(style_path, 'r') as f:
                self.setStyleSheet(f.read())
        
        # Initialize YOLO Predictor, Color Analyzer, Stats Manager & Camera Manager
        model_path = self.settings_manager.get('analysis', 'model_path', 'models/best.pt')
        use_gpu = self.settings_manager.get('analysis', 'use_gpu', False)
        
        self.predictor = YoloPredictor(model_path=model_path, use_gpu=use_gpu)
        self.analyzer = ColorAnalyzer()
        self.stats_manager = StatsManager()
        self.camera_manager = CameraManager(self.settings_manager)
        
        # State Management
        self.raw_image = None
        self.detections = []
        self.selected_refs = {'Yüksek': [], 'Orta': [], 'Düşük': []}
        self.active_camera = None # Store the current camera instance
        self._is_toggling_source = False 
        self.camera_worker = None # Worker thread for background capture
        
        self.init_ui()
        
        # Model Status Report
        print(f"Model yüklendi: {model_path} (Hızlandırıcı: {'Aktif' if use_gpu else 'Pasif'})")

    def init_ui(self):
        """Load UI from .ui file and connect signals."""
        ui_path = os.path.join(os.path.dirname(__file__), 'main_window.ui')
        uic.loadUi(ui_path, self)
        
        # Setup Status Bar
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("Hazır")
        
        # 0. Restore Geometry AFTER loadUi
        geometry_hex = self.settings_manager.get('window', 'geometry', '')
        if geometry_hex:
            self.restoreGeometry(QByteArray.fromHex(geometry_hex.encode()))
        
        # Connect Buttons
        self.btn_load.clicked.connect(self.open_image)
        self.btn_yolo.clicked.connect(self.run_yolo)
        self.btn_analyze.clicked.connect(self.run_analysis)
        self.btn_reset.clicked.connect(self.reset_analysis)
        
        # Connect Menu Actions
        self.actionKameraAyarlari.triggered.connect(self.open_camera_settings)
        
        # 📸 Add Camera Control Button Programmatically (Live adjustments)
        self.btn_camera_control = QPushButton("📸 Kamera Görüntü Ayarları")
        self.btn_camera_control.setObjectName("btn_camera_control")
        self.btn_camera_control.clicked.connect(self.show_camera_control_dialog)
        self.btn_camera_control.setVisible(False)
        self.verticalLayout_scroll.insertWidget(self.verticalLayout_scroll.indexOf(self.btn_yolo), self.btn_camera_control)
        
        # Connect Source Selection
        self.radio_source_file.toggled.connect(self.toggle_source_mode)
        self.radio_source_cam.toggled.connect(self.toggle_source_mode)
        
        # Set Cross-Platform Qt Standard Icons
        from PyQt6.QtWidgets import QStyle
        self.btn_load.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton))
        self.btn_yolo.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self.btn_analyze.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogContentsView))
        self.btn_reset.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload))
        
        # Keep references to standard icons
        self.icon_open = self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton)
        self.icon_cam = self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOkButton)
        
        # Create Button Group for Radio Buttons (if not done in Designer)
        self.class_group = QButtonGroup(self)
        self.class_group.addButton(self.radio_high, 0)
        self.class_group.addButton(self.radio_mid, 1)
        self.class_group.addButton(self.radio_low, 2)
        
        # Apply initial modern state
        self.reset_analysis()

    def toggle_source_mode(self, checked=True):
        """Switch between File and Camera modes. Triggered only when a radio button is CHECKED."""
        if not checked or self._is_toggling_source:
             return
        
        # Confirmation logic if an analysis is active
        from PyQt6.QtWidgets import QMessageBox
        is_cam_active = hasattr(self, 'camera_worker') and self.camera_worker and self.camera_worker.isRunning()
        if (self.detections or self.raw_image is not None) and not is_cam_active:
             # We are in captured or analyzed state
             reply = QMessageBox.question(self, "Kaynak Değiştirme Onayı", 
                                       "Mevcut analiz verileri ve yakalanan görüntü temizlendikten sonra devam edilecek.\nDevam etmek istiyor musunuz?",
                                       QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
             
             if reply == QMessageBox.StandardButton.No:
                  # Revert the radio button state without triggering this method again
                  self._is_toggling_source = True
                  if self.radio_source_cam.isChecked():
                       self.radio_source_file.setChecked(True)
                  else:
                       self.radio_source_cam.setChecked(True)
                  self._is_toggling_source = False
                  return
             else:
                  # User said Yes, reset first
                  self.reset_analysis()

        self._is_toggling_source = True
        
        try:
            if self.radio_source_cam.isChecked():
                # ENTER CAMERA MODE
                self.btn_load.setText("Görüntü Yakala")
                self.btn_load.setIcon(self.icon_cam)
                self.start_camera()
                self.btn_camera_control.setVisible(True) # Show settings button
                self.current_image_path = None
                self.add_log("Kamera modu aktif.")
            else:
                # ENTER FILE MODE
                self.stop_camera()
                self.btn_camera_control.setVisible(False) # Hide settings button
                self.btn_load.setText("Resim Seç")
                self.btn_load.setIcon(self.icon_open)
                self.current_image_path = None
                self.add_log("Dosya modu aktif.")
                # Clear visual placeholders if needed
                if not hasattr(self, 'current_image_path') or not self.current_image_path:
                    self.image_display.setText("Resim Seçmek İçin Butonu Kullanın")
                    self.image_display.setStyleSheet("border: 2px dashed #333333; background-color: #1E1E1E;")
        finally:
            self._is_toggling_source = False

    def open_camera_settings(self):
        """Hardware settings (Serial No, SDK Path)."""
        dialog = SettingsDialog(self.settings_manager, self)
        if dialog.exec():
            # Apply GPU setting to predictor
            use_gpu = self.settings_manager.get('analysis', 'use_gpu', False)
            self.predictor.use_gpu = use_gpu
            self.add_log(f"Donanım hızlandırıcı: {'Aktif' if use_gpu else 'Pasif'}")
            
            # 🛡️ Only restart the camera if it was already active or we are in Camera mode
            # This prevents the camera from "popping up" unexpectedly when only settings were changed.
            if hasattr(self, 'camera_worker') and self.camera_worker and self.camera_worker.isRunning():
                self.add_log("Kamera ayarları güncellendi, akış yeniden başlatılıyor...")
                self.start_camera()
            else:
                self.add_log("Kamera ayarları güncellendi.")

    def show_camera_control_dialog(self):
        """Image settings (Exposure, Gain, Auto-Optimize)."""
        if not self.active_camera:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.warning(self, "Hata", "Kamera aktif değil!")
            return
            
        # 🧪 Check if the camera is an industrial one (supports our control API)
        if not hasattr(self.active_camera, 'is_feature_supported'):
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.information(self, "Bilgi", 
                "Gelişmiş görüntü ayarları (Pozlama, Kazanç, RGB) sadece HikRobot "
                "endüstriyel kameraları için geçerlidir.\n\nStandart USB/Dahili kameralar "
                "işletim sistemi tarafından otomatik yönetilir.")
            return

        from gui.camera_control_dialog import CameraControlDialog
        dialog = CameraControlDialog(self.active_camera, self)
        dialog.exec()

    def start_camera(self):
        """Open camera and start the background capture thread."""
        from PyQt6.QtWidgets import QMessageBox
        
        # Close previous camera if any
        self.stop_camera()
        
        success, cam = self.camera_manager.open_camera()
        if success:
             self.active_camera = cam
             # Initialize and start the background thread
             self.camera_worker = CameraWorker(cam)
             self.camera_worker.frame_ready.connect(self.update_camera_display)
             self.camera_worker.error.connect(lambda err: self.add_log(f"Kamera Hatası: {err}"))
             self.camera_worker.start()
             
             self.btn_yolo.setEnabled(False)
             cam_type = self.settings_manager.get('hardware', 'camera_type', 'standard').capitalize()
             self.add_log(f"{cam_type} kamera başlatıldı (Asenkron).")
        else:
             self.status_bar.showMessage("Hata: Kamera başlatılamadı!")
             QMessageBox.critical(self, "Kamera Hatası", 
                                "Kamera başlatılamadı. Lütfen bağlantıları ve ayarları kontrol edin.\n\n"
                                "HikRobot kullanıyorsanız SDK yolunun doğru olduğundan emin olun.")
             self.radio_source_file.setChecked(True)

    def stop_camera(self):
        """Stop background thread and release camera."""
        if hasattr(self, 'camera_worker') and self.camera_worker:
            self.camera_worker.stop()
            self.camera_worker = None
            
        self.camera_manager.close_camera()
        self.active_camera = None

    def update_camera_display(self, frame):
        """Show frame from background thread in image_display (optimized)."""
        # Mirror for intuitive view
        frame = cv2.flip(frame, 1)
        
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        
        # Use BGR format directly — avoids expensive cvtColor on every frame
        # Convert BGR→RGB via QImage channel swap (GPU-accelerated on Qt6)
        q_img = QImage(frame.data, w, h, bytes_per_line, QImage.Format.Format_BGR888)
        pixmap = QPixmap.fromImage(q_img)

        # Scale properly (FastTransformation for live feed)
        scaled_pixmap = pixmap.scaled(
            self.image_display.size(), 
            Qt.AspectRatioMode.KeepAspectRatio, 
            Qt.TransformationMode.FastTransformation
        )
        self.image_display.setPixmap(scaled_pixmap)
        # Store this as 'raw_image' temporarily so _get_image_render_data works
        self.raw_image = frame 

    def open_image(self):
        """Handle either file opening or camera frame capture."""
        if self.radio_source_cam.isChecked():
            # CAPTURE MODE - Use the latest frame from background thread
            if self.raw_image is not None:
                self.stop_camera() # Stop the background capture
                self.status_bar.showMessage("Görüntü yakalandı. Analiz edebilirsiniz.")
                self.add_log("Kameradan görüntüler yakalandı (Anlık).")
                self.btn_yolo.setEnabled(True)
            else:
                 self.status_bar.showMessage("Hata: Henüz kamera görüntüsü alınamadı!")
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self, "Resim Seç", self.last_dir, "Resim Dosyaları (*.png *.jpg *.jpeg *.bmp)"
        )
        
        if file_path:
            # Save the directory for next time
            self.last_dir = os.path.dirname(file_path)
            self.current_image_path = file_path
            
            # Reset before loading
            self.reset_analysis()
            
            # Load with OpenCV for processing
            self.raw_image = cv2.imread(file_path)
            
            pixmap = QPixmap(file_path)
            if not pixmap.isNull():
                # Scale the image to fit the container while keeping aspect ratio
                scaled_pixmap = pixmap.scaled(
                    self.image_display.size(), 
                    Qt.AspectRatioMode.KeepAspectRatio, 
                    Qt.TransformationMode.SmoothTransformation
                )
                self.image_display.setPixmap(scaled_pixmap)
                self.image_display.setText("") # Clear placeholder text
                self.image_display.setStyleSheet("border: 1px solid #333333; background-color: #000000;")
                
                # Fix: Prevent growth loop by setting size policy to Ignored
                from PyQt6.QtWidgets import QSizePolicy
                self.image_display.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
                self.image_display.setScaledContents(False)
                
                self.status_bar.showMessage(f"Görüntü: {pixmap.width()}x{pixmap.height()} | {os.path.basename(file_path)}")
                self.add_log(f"Resim yüklendi: {os.path.basename(file_path)}")
                self.btn_yolo.setEnabled(True)
                self.image_display.setStyleSheet("border: 1px solid #333333; background-color: #000000;")
                # Store original path
                self.current_image_path = file_path
            else:
                self.status_bar.showMessage("Hata: Resim yüklenemedi.")

    def run_yolo(self):
        """Perform YOLO detection in a background thread."""
        source = None
        if self.radio_source_cam.isChecked():
            source = self.raw_image
        else:
            source = self.current_image_path
            
        if source is None:
            self.status_bar.showMessage("Hata: İşlenecek görüntü bulunamadı!")
            return

        self.status_bar.showMessage("YOLO tespiti yapılıyor (arka planda)...")
        self.btn_yolo.setEnabled(False)
        self.btn_analyze.setEnabled(False)
        self.ref_group.setEnabled(False)

        # Create and start worker
        self.yolo_worker = YoloWorker(self.predictor, source)
        self.yolo_worker.finished.connect(self.on_yolo_finished)
        self.yolo_worker.error.connect(lambda err: self.add_log(f"YOLO Hatası: {err}"))
        self.yolo_worker.start()

    def on_yolo_finished(self, image, detections):
        """Handle YOLO results from thread."""
        self.raw_image = image
        self.detections = detections
        
        # Sync GPU setting
        if not self.predictor.use_gpu and self.settings_manager.get('analysis', 'use_gpu', False):
            self.settings_manager.set('analysis', 'use_gpu', False)
            self.settings_manager.save()
            self.add_log("UYARI: Donanım hızlandırıcı uyumsuz veya kapalı. CPU modunda çalışılıyor.")

        self.selected_refs = {'Yüksek': [], 'Orta': [], 'Düşük': []}
        self.analyzer.clear_references()
        
        for det in self.detections:
            det['quality'] = 'unclassified'
            
        self.update_visualization()
        
        apple_count = sum(1 for d in self.detections if any(kw in d.get('name','').lower() for kw in ['elma', 'apple']))
        crate_count = sum(1 for d in self.detections if any(kw in d.get('name','').lower() for kw in ['kasa', 'crate']))
        
        self.status_bar.showMessage(f"Arama Tamam: {apple_count} elma, {crate_count} kasa bulundu.")
        self.add_log(f"YOLO Tespiti: {apple_count} elma, {crate_count} kasa bulundu.")
        
        self.btn_yolo.setEnabled(True)
        self.ref_group.setEnabled(True)
        self.update_stats_ui()

    def update_visualization(self):
        """Optimized visualization with pre-defined colors and efficient blending."""
        if self.raw_image is None:
            return

        img_draw = self.raw_image.copy()
        
        # Pre-defined Color Map to avoid lookups in loop
        COLOR_MAP = {
            'unclassified': (219, 152, 52), # Blue
            'Yüksek': (113, 204, 46),       # Green
            'Orta': (15, 196, 241),         # Yellow
            'Düşük': (60, 76, 231),          # Red
            'kasa': (166, 165, 149)         # Grey
        }
        
        # 1. SEGMENTATION MASKS (POLYGONS)
        mask_overlay = img_draw.copy()
        has_masks = False
        
        for det in self.detections:
            mask = det.get('mask')
            if mask is not None:
                has_masks = True
                cls_name = det.get('name', 'elma').lower()
                if 'kasa' in cls_name or 'crate' in cls_name:
                    color = COLOR_MAP['kasa']
                else:
                    color = COLOR_MAP.get(det['quality'], COLOR_MAP['unclassified'])
                
                cv2.fillPoly(mask_overlay, [mask], color)
        
        # Blend the overlay ONLY if masks were drawn
        if has_masks:
            alpha = 0.4
            cv2.addWeighted(mask_overlay, alpha, img_draw, 1 - alpha, 0, img_draw)

        # 2. BOXES AND INDICATORS
        for det in self.detections:
            x1, y1, x2, y2 = map(int, det['box'])
            cls_name = det.get('name', 'elma').lower()
            
            if 'kasa' in cls_name or 'crate' in cls_name:
                color = COLOR_MAP['kasa']
            else:
                color = COLOR_MAP.get(det['quality'], COLOR_MAP['unclassified'])
            
            # Draw box
            cv2.rectangle(img_draw, (x1, y1), (x2, y2), color, 3)
            # Add reference indicator
            if det.get('is_ref', False):
                 cv2.circle(img_draw, (x1+15, y1+15), 10, color, -1)

        # Final Display Update
        img_draw = cv2.cvtColor(img_draw, cv2.COLOR_BGR2RGB)
        h, w, ch = img_draw.shape
        q_img = QImage(img_draw.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        
        scaled_pixmap = pixmap.scaled(
            self.image_display.size(), 
            Qt.AspectRatioMode.KeepAspectRatio, 
            Qt.TransformationMode.SmoothTransformation # High quality for final static results
        )
        self.image_display.setPixmap(scaled_pixmap)

    def run_analysis(self):
        """Perform Color Analysis in a background thread."""
        self.status_bar.showMessage("Renk analizi yapılıyor (arka planda)...")
        self.btn_analyze.setEnabled(False)
        self.ref_group.setEnabled(False)
        
        self.analysis_worker = AnalysisWorker(self.analyzer, self.raw_image, self.detections)
        self.analysis_worker.finished.connect(self.on_analysis_finished)
        self.analysis_worker.error.connect(lambda err: self.add_log(f"Analiz Hatası: {err}"))
        self.analysis_worker.start()

    def on_analysis_finished(self, detections):
        """Handle analysis results from thread."""
        self.detections = detections
        self.update_visualization()
        self.update_counts()
        self.add_log("Renk Analizi tamamlandı.")
        self.status_bar.showMessage("Analiz Tamamlandı.")
        self.update_stats_ui()
        self.ref_group.setEnabled(True)

    def update_counts(self):
        """Update results in the sidebar."""
        counts = {'Yüksek': 0, 'Orta': 0, 'Düşük': 0}
        for det in self.detections:
            cls_name = det.get('name', '').lower()
            is_apple = any(kw in cls_name for kw in ['elma', 'apple'])
            
            if is_apple and det['quality'] in counts:
                counts[det['quality']] += 1
        
        self.label_high.setText(f"Yüksek Kalite: {counts['Yüksek']}")
        self.label_mid.setText(f"Orta Kalite: {counts['Orta']}")
        self.label_low.setText(f"Düşük Kalite: {counts['Düşük']}")

    def _get_image_render_data(self):
        """Calculate the actual display rect and scale of the pixmap within image_display."""
        if not self.raw_image is not None:
             return None
             
        # Original image size
        img_h, img_w = self.raw_image.shape[:2]
        # Label size
        label_w = self.image_display.width()
        label_h = self.image_display.height()
        
        if label_w == 0 or label_h == 0:
            return None
            
        # Scaling calculation (KeepAspectRatio)
        scale = min(label_w / img_w, label_h / img_h)
        
        display_w = int(img_w * scale)
        display_h = int(img_h * scale)
        
        # Offsets (AlignCenter)
        offset_x = (label_w - display_w) // 2
        offset_y = (label_h - display_h) // 2
        
        return {
            'scale': scale,
            'offset_x': offset_x,
            'offset_y': offset_y,
            'display_w': display_w,
            'display_h': display_h
        }

    def mousePressEvent(self, event):
        """Map click to closest apple and assign to selected class."""
        if not self.detections or self.raw_image is None or not self.ref_group.isEnabled():
            return
            
        # Get relative position on the QLabel image_display
        pos = self.image_display.mapFromGlobal(event.globalPosition().toPoint())
        
        render_data = self._get_image_render_data()
        if not render_data:
            return

        # Check if click is inside the actual image area
        lx, ly = pos.x(), pos.y()
        if not (render_data['offset_x'] <= lx <= render_data['offset_x'] + render_data['display_w'] and
                render_data['offset_y'] <= ly <= render_data['offset_y'] + render_data['display_h']):
            return

        # Translate to image coordinates
        click_x = (lx - render_data['offset_x']) / render_data['scale']
        click_y = (ly - render_data['offset_y']) / render_data['scale']
        
        # Find the detection that contains the click
        target_det = None
        for det in self.detections:
            # ONLY allow interaction with apples
            cls_name = det.get('name', 'elma')
            if 'elma' not in cls_name and 'apple' not in cls_name:
                continue
                
            x1, y1, x2, y2 = det['box']
            if x1 <= click_x <= x2 and y1 <= click_y <= y2:
                target_det = det
                break
        
        if target_det:
            self.add_reference_to_class(target_det)

    def reset_analysis(self):
        """Reset all detections, references, and results."""
        self.detections = []
        self.selected_refs = {'Yüksek': [], 'Orta': [], 'Düşük': []}
        self.analyzer.clear_references()
        self.ref_group.setEnabled(False)
        self.btn_analyze.setEnabled(False)
        self.label_ref_status.setText("Referanslar: 0/9 Seçildi")
        self.label_ref_status.setStyleSheet("color: #E67E22; font-weight: bold;")
        self.label_high.setText("Yüksek Kalite: -")
        self.label_mid.setText("Orta Kalite: -")
        self.label_low.setText("Düşük Kalite: -")
        self.label_stats_content.setText("Sıfırlandı. Bekleniyor...")
        
        # Reset placeholder with modern style
        self.image_display.setText("<div style='text-align: center; color: #444444;'>"
                                  "<div style='font-size: 64px;'>📁</div>"
                                  "<div style='font-size: 20px; font-weight: bold; margin-top: 10px;'>Görüntü Bekleniyor</div>"
                                  "<div style='font-size: 14px; margin-top: 5px;'>Analiz için bir resim yükleyin veya kamerayı başlatın</div>"
                                  "</div>")
        self.image_display.setStyleSheet("background-color: #121212; border: 2px dashed #262626; border-radius: 20px;")
        
        self.add_log("Sistem sıfırlandı.")
        self.status_bar.showMessage("Hazır (Sıfırlandı)")
        # Re-enable source group
        self.group_source.setEnabled(True)
        # Handle camera reset
        if self.radio_source_cam.isChecked():
             self.start_camera()
             return
             
        # Re-show the original image if available
        if hasattr(self, 'current_image_path') and self.current_image_path:
             pixmap = QPixmap(self.current_image_path)
             if not pixmap.isNull():
                 scaled_pixmap = pixmap.scaled(
                     self.image_display.size(), 
                     Qt.AspectRatioMode.KeepAspectRatio, 
                     Qt.TransformationMode.SmoothTransformation
                 )
                 self.image_display.setPixmap(scaled_pixmap)

    def add_reference_to_class(self, det):
        """Add or remove the clicked apple as a reference for the selected class."""
        # 1. TOGGLE: If already a reference, remove it
        if det.get('is_ref', False):
            old_class = det['quality']
            self.selected_refs[old_class].remove(det)
            det['is_ref'] = False
            det['quality'] = 'unclassified'
            
            # Re-sync analyzer (clear and re-add all remaining)
            self.analyzer.clear_references()
            for q_label, refs in self.selected_refs.items():
                for r_det in refs:
                    feat = self.analyzer.extract_features(self.raw_image, r_det['box'])
                    self.analyzer.add_reference(q_label, feat)
            
            self.add_log(f"{old_class} referansı kaldırıldı.")
            self.update_after_ref_change()
            return

        # 2. ADD: Assign to currently selected radio class
        selected_class = "Yüksek"
        if self.radio_mid.isChecked(): selected_class = "Orta"
        elif self.radio_low.isChecked(): selected_class = "Düşük"
        
        # Limit to 3 references per class
        if len(self.selected_refs[selected_class]) >= 3:
            self.status_bar.showMessage(f"{selected_class} için zaten 3 referans seçildi!")
            return
            
        # Extract features and add to analyzer
        feature = self.analyzer.extract_features(self.raw_image, det['box'])
        if self.analyzer.add_reference(selected_class, feature):
            det['quality'] = selected_class
            det['is_ref'] = True
            self.selected_refs[selected_class].append(det)
            self.add_log(f"{selected_class} için referans seçildi.")
            self.update_after_ref_change()

    def update_after_ref_change(self):
        """Update UI elements after a reference is added or removed."""
        total_refs = sum(len(v) for v in self.selected_refs.values())
        self.label_ref_status.setText(f"Referanslar: {total_refs}/9 Seçildi")
        
        if total_refs == 9:
            self.label_ref_status.setStyleSheet("color: #2ECC71; font-weight: bold;")
            self.btn_analyze.setEnabled(True)
            self.status_bar.showMessage("9 Referans seçildi. Analiz için butona basabilirsiniz.")
        else:
            self.label_ref_status.setStyleSheet("color: #E67E22; font-weight: bold;")
            self.btn_analyze.setEnabled(False)
            
        self.update_visualization()
        self.update_stats_ui()

    def resizeEvent(self, event):
        """Handle window resizing by scaling the image dynamically."""
        if hasattr(self, 'current_image_path') and self.current_image_path:
            if self.raw_image is not None:
                self.update_visualization()
            else:
                # If YOLO not run yet, just re-scale the original image
                pixmap = QPixmap(self.current_image_path)
                if not pixmap.isNull():
                    scaled_pixmap = pixmap.scaled(
                        self.image_display.size(), 
                        Qt.AspectRatioMode.KeepAspectRatio, 
                        Qt.TransformationMode.SmoothTransformation
                    )
                    self.image_display.setPixmap(scaled_pixmap)
        super().resizeEvent(event)

    def closeEvent(self, event):
        """Safely stop all threads and release resources on exit."""
        # 1. Stop Camera
        if hasattr(self, 'camera_worker') and self.camera_worker:
            self.add_log("Kamera kapatılıyor...")
            self.camera_worker.stop()
            self.camera_worker = None
        self.camera_manager.close_camera()
        
        # 2. Stop Background Workers (YOLO and Analysis)
        if hasattr(self, 'yolo_worker') and self.yolo_worker and self.yolo_worker.isRunning():
            self.add_log("YOLO tespiti bekleniyor...")
            self.yolo_worker.wait()
            
        if hasattr(self, 'analysis_worker') and self.analysis_worker and self.analysis_worker.isRunning():
            self.add_log("Analiz bekleniyor...")
            self.analysis_worker.wait()

        # 3. Save Window State
        geometry_hex = bytes(self.saveGeometry()).hex()
        self.settings_manager.set('window', 'geometry', geometry_hex)
        self.settings_manager.set('paths', 'last_dir', self.last_dir)
        self.settings_manager.save()
        
        super().closeEvent(event)

    def add_log(self, message):
        """Add log entry to UI via StatsManager."""
        # StatsManager adds the [HH:MM:SS] timestamp automatically.
        # We just need to wrap the message in premium colors here.
        formatted_message = f"<span style='color: #E0E0E0;'>{message}</span>"
        self.stats_manager.add_log(formatted_message)
        self.log_view.setHtml(self.stats_manager.get_log_html())
        
        # Scroll to bottom
        scrollbar = self.log_view.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def update_stats_ui(self):
        """Refresh the statistics display."""
        self.stats_manager.update_detections(self.detections)
        self.label_stats_content.setText(self.stats_manager.get_stats_report())
