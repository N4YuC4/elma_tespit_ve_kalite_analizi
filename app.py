"""
Endüstriyel Elma Tespit ve Kalite Analiz Sistemi - Ana Giriş Noktası.

Bu modül, fiziksel veya emüle edilmiş donanım ortamını başlatır ve ana GUI 
uygulamasını çalıştırır. Proje yollarının doğru ayarlanmasını sağlar ve 
uygulama yaşam döngüsünü yönetir.
"""

import sys
import os
from PyQt6.QtWidgets import QApplication

# Proje kök dizinini yola ekle
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from gui.main_window import MainWindow
except ImportError as e:
    print(f"Hata: Gerekli modüller yüklenemedi. ({e})")
    sys.exit(1)

def main() -> None:
    """
    Uygulamayı başlatır.
    
    1. Küresel uygulama stilini ayarlar.
    2. Ana analiz penceresini (MainWindow) başlatır.
    3. Olay döngüsünü başlatır.
    """
    app = QApplication(sys.argv)
    
    # Modern görünüm (Bazı işletim sistemleri için Fusion stili tercih edilir)
    app.setStyle("Fusion")
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()