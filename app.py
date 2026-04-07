"""
# app.py

Bu modül, uygulamanın (Endüstriyel Elma Tespit ve Kalite Analiz Sistemi) ana dosyasidir.
Program ilk çalıştırıldığında bu dosya çalışır (entry point). 
Arayüzü (GUI) başlatır, ekranın boyutlanması, gerekli sistem yollarının(path) eklenmesi
ve asıl ana pencerenin (MainWindow) ekranda gösterilmesini sağlar.
"""

import sys
import os
from PyQt5.QtWidgets import QApplication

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
    
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()