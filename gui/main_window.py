import os
import cv2
import numpy as np
import datetime
from PyQt6.QtWidgets import QMainWindow, QFileDialog, QStatusBar, QButtonGroup, QTextEdit
from PyQt6.QtGui import QPixmap, QImage, QIcon
from PyQt6.QtCore import Qt, QByteArray, QTimer
from PyQt6 import uic

from modules.yolo_predictor import YoloPredictor
from modules.color_analyzer import ColorAnalyzer
from modules.stats_manager import StatsManager
from modules.settings_manager import SettingsManager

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
        
        # Initialize YOLO Predictor, Color Analyzer & Stats Manager
        model_path = self.settings_manager.get('analysis', 'model_path', 'models/best.pt')
        self.predictor = YoloPredictor(model_path=model_path)
        self.analyzer = ColorAnalyzer()
        self.stats_manager = StatsManager()
        
        # State Management
        self.raw_image = None
        self.detections = []
        self.selected_refs = {'Yüksek': [], 'Orta': [], 'Düşük': []}
        
        self.init_ui()
        
        # Camera Support
        self.cap = None
        self.camera_timer = QTimer()
        self.camera_timer.timeout.connect(self.update_camera_frame)
        self._is_toggling_source = False 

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
        if (self.detections or self.raw_image is not None) and not self.camera_timer.isActive():
             # We are in captured or analyzed state
             reply = QMessageBox.question(self, "Kaynak Değiştirme Onayı", 
                                       "Mevcut analiz verileri ve yakalanan görüntü temizlenecek.\nDevam etmek istiyor musunuz?",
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
                self.add_log("Kamera modu aktif.")
            else:
                # ENTER FILE MODE
                self.stop_camera()
                self.btn_load.setText("Resim Seç")
                self.btn_load.setIcon(self.icon_open)
                self.add_log("Dosya modu aktif.")
                # Clear visual placeholders if needed
                if not hasattr(self, 'current_image_path') or not self.current_image_path:
                    self.image_display.setText("Resim Seçmek İçin Butonu Kullanın")
                    self.image_display.setStyleSheet("border: 2px dashed #333333; background-color: #1E1E1E;")
        finally:
            self._is_toggling_source = False

    def start_camera(self):
        """Open camera and start the timer."""
        from PyQt6.QtWidgets import QMessageBox
        if self.cap is None:
             self.cap = cv2.VideoCapture(0)
             if not self.cap or not self.cap.isOpened():
                  self.status_bar.showMessage("Hata: Kamera bulunamadı!")
                  QMessageBox.critical(self, "Kamera Hatası", "Sistemde aktif bir kamera bulunamadı veya erişim reddedildi.\n\nLütfen bağlantıyı kontrol edin.")
                  
                  # Revert to file mode programmatically
                  self.radio_source_file.setChecked(True)
                  
                  self.stop_camera() # Cleanup
                  return
        
        self.camera_timer.start(30) # ~33 FPS
        self.btn_yolo.setEnabled(False)

    def stop_camera(self):
        """Stop timer and release camera."""
        self.camera_timer.stop()
        if self.cap is not None:
             self.cap.release()
             self.cap = None

    def update_camera_frame(self):
        """Capture frame from camera and show in image_display."""
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # Mirror for intuitive view
                frame = cv2.flip(frame, 1)
                
                # Convert to RGB for visualization
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_frame.shape
                q_img = QImage(rgb_frame.data, w, h, ch * w, QImage.Format.Format_RGB888)
                pixmap = QPixmap.fromImage(q_img)
                
                # Update status bar info periodically or once? Once is fine for format.
                if self.camera_timer.isActive():
                     self.status_bar.showMessage(f"Canlı Kamera: {w}x{h} @ ~30 FPS")

                # Scale properly
                scaled_pixmap = pixmap.scaled(
                    self.image_display.size(), 
                    Qt.AspectRatioMode.KeepAspectRatio, 
                    Qt.TransformationMode.SmoothTransformation
                )
                self.image_display.setPixmap(scaled_pixmap)
                # Store this as 'raw_image' temporarily so _get_image_render_data works
                self.raw_image = frame 

    def open_image(self):
        """Handle either file opening or camera frame capture."""
        if self.radio_source_cam.isChecked():
            # CAPTURE MODE
            if self.cap is not None and self.cap.isOpened():
                self.camera_timer.stop()
                self.status_bar.showMessage("Görüntü yakalandı. Analiz edebilirsiniz.")
                self.add_log("Kameradan görüntü yakalandı.")
                self.btn_yolo.setEnabled(True)
                # Ensure raw_image is set from the last frame (already done in update_camera_frame)
                # But let's re-read once to be sure it's the exact capture
                ret, frame = self.cap.read()
                if ret:
                    self.raw_image = cv2.flip(frame, 1) # Keep mirror if that's what was shown
                
                # Keep source group enabled, toggle_source_mode will handle confirmation
                # self.group_source.setEnabled(False) <- Removed for flexibility
            return

        # FILE MODE (ORIGINAL LOGIC)
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Resim Seç", self.last_dir, "Resim Dosyaları (*.png *.jpg *.jpeg *.bmp)"
        )
        
        if file_path:
            # Save the directory for next time
            self.last_dir = os.path.dirname(file_path)
            
            # AUTO RESET on new image load
            self.reset_analysis()
            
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
                
                self.status_bar.showMessage(f"Görüntü: {w}x{h} | {os.path.basename(file_path)}")
                self.add_log(f"Resim yüklendi: {os.path.basename(file_path)}")
                self.btn_yolo.setEnabled(True)
                self.image_display.setStyleSheet("border: 1px solid #333333; background-color: #000000;")
                # Store original path
                self.current_image_path = file_path
            else:
                self.status_bar.showMessage("Hata: Resim yüklenemedi.")

    def run_yolo(self):
        """Perform real YOLO detection and show results in Blue."""
        if not hasattr(self, 'current_image_path'):
            return

        self.status_bar.showMessage("YOLO tespiti yapılıyor...")
        self.raw_image, self.detections = self.predictor.detect_apples(self.current_image_path)
        
        # Reset references
        self.selected_refs = {'Yüksek': [], 'Orta': [], 'Düşük': []}
        self.analyzer.clear_references()
        
        # Initial visualization: All set to 'unclassified' (Blue)
        for det in self.detections:
            det['quality'] = 'unclassified'
            
        self.update_visualization()
        
        apple_count = sum(1 for d in self.detections if any(kw in d.get('name','').lower() for kw in ['elma', 'apple']))
        crate_count = sum(1 for d in self.detections if any(kw in d.get('name','').lower() for kw in ['kasa', 'crate']))
        
        self.status_bar.showMessage(f"Arama Tamam: {apple_count} elma, {crate_count} kasa bulundu.")
        self.add_log(f"YOLO Tespiti: {apple_count} elma, {crate_count} kasa bulundu.")
        self.ref_group.setEnabled(True)
        self.btn_analyze.setEnabled(False)
        self.update_stats_ui()

    def update_visualization(self):
        if self.raw_image is None:
            return

        img_copy = self.raw_image.copy()
        
        # 1. SEGMENTATION MASKS (POLYGONS)
        # Separate mask layer
        mask_overlay = img_copy.copy()
        
        for det in self.detections:
            mask = det.get('mask')
            if mask is not None:
                cls_name = det.get('name', 'elma')
                if 'kasa' in cls_name or 'crate' in cls_name:
                    color = (166, 165, 149) # Grey
                else:
                    color_map = {
                        'unclassified': (219, 152, 52), # Blue
                        'Yüksek': (113, 204, 46),       # Green
                        'Orta': (15, 196, 241),         # Yellow
                        'Düşük': (60, 76, 231)          # Red
                    }
                    color = color_map.get(det['quality'], (219, 152, 52))
                
                cv2.fillPoly(mask_overlay, [mask.astype(np.int32)], color)
        
        # Blend the overlay with the original image
        alpha = 0.4
        cv2.addWeighted(mask_overlay, alpha, img_copy, 1 - alpha, 0, img_copy)

        # 2. Second Pass: Draw ALL Boxes and Indicators (on top of masks)
        for det in self.detections:
            x1, y1, x2, y2 = map(int, det['box'])
            cls_name = det.get('name', 'elma')
            
            if 'kasa' in cls_name or 'crate' in cls_name:
                color = (166, 165, 149)
            else:
                color_map = {
                    'unclassified': (219, 152, 52),
                    'Yüksek': (113, 204, 46),
                    'Orta': (15, 196, 241),
                    'Düşük': (60, 76, 231)
                }
                color = color_map.get(det['quality'], (219, 152, 52))
            
            # Draw box
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 3)
            # Add a small dot if it's a reference
            if 'is_ref' in det and det['is_ref']:
                 cv2.circle(img_copy, (x1+15, y1+15), 10, color, -1)

        # Convert to RGB for Qt
        img_copy = cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB)
        
        # Update Display
        h, w, ch = img_copy.shape
        q_img = QImage(img_copy.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        scaled_pixmap = pixmap.scaled(self.image_display.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.image_display.setPixmap(scaled_pixmap)

    def run_analysis(self):
        """Classify remaining apples based on extracted color features."""
        self.status_bar.showMessage("Renk analizi yapılıyor...")
        
        for det in self.detections:
            # ONLY classify apples that are not references
            cls_name = det.get('name', '').lower()
            is_apple = any(kw in cls_name for kw in ['elma', 'apple'])
            
            if is_apple and not det.get('is_ref', False):
                feature = self.analyzer.extract_features(self.raw_image, det['box'])
                if feature:
                    quality = self.analyzer.classify(feature)
                    det['quality'] = quality
        
        self.update_visualization()
        self.update_counts()
        self.add_log("Renk Analizi tamamlandı.")
        self.status_bar.showMessage("Analiz Tamamlandı.")
        self.update_stats_ui()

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
        """Save application state to YAML and release resources on close."""
        self.stop_camera()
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
