import sys
import os
from PyQt6.QtWidgets import QApplication

# Add Project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from gui.main_window import MainWindow
except ImportError as e:
    print(f"Hata: Gerekli modüller yüklenemedi. ({e})")
    sys.exit(1)

def main():
    app = QApplication(sys.argv)
    
    # Modern look (some OS might need this)
    app.setStyle("Fusion")
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()