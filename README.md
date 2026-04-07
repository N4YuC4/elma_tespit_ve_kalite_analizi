# Elma Tespit ve Kalite Analiz Sistemi

Bu proje, endüstriyel bantlarda elma görüntüleri üzerinde YOLOv8 tabanlı segmentasyon yaparak elmaları tespit eden, fiziksel boyut ölçümü yapan ve CIEDE2000 standartlarında renk analizi ile kalite sınıflandırması gerçekleştiren profesyonel bir masaüstü uygulamasıdır.

## Proje Özellikleri

- **Endüstriyel Arayüz**: PyQt6 ile geliştirilmiş, yüksek performanslı ve modern karanlık tema arayüzü.
- **Donanım Desteği**: Standart USB/Dahili kameraların (OpenCV) yanı sıra HikRobot endüstriyel kameralar (MVS SDK) için tam entegrasyon.
- **YOLOv8 Segmentasyonu**: Yapay zeka destekli nesne tespiti ve maskeleme ile milimetrik hassasiyette konum belirleme.
- **Fiziksel Boyut Analizi**: Referans kasa boyutları kullanılarak elmaların çap ve hacim ölçümlerinin gerçek dünya birimlerine (mm) dönüştürülmesi.
- **CIEDE2000 Renk Analizi**: Elmaların renk profillerinin Lab renk uzayında referanslarla karşılaştırılarak algısal renk farkı (Delta E) hesaplanması.
- **İstatistik ve Raporlama**: Analiz edilen her parti için detaylı istatistiksel özetlerin tutulması ve loglanması.

## Kurulum ve Çalıştırma

Uygulamayı çalıştırmak için Python 3.8+ ve gerekli donanım sürücülerinin (HikRobot kullanılacaksa MVS SDK) yüklü olması gerekmektedir.

### 1. Bağımlılıkların Yüklenmesi

```bash
# Gerekli Python kütüphanelerini yükleyin
pip install -r requirements.txt
```

### 2. Uygulamanın Başlatılması

```bash
python3 app.py
```

## Proje Yapısı

```text
.
├── app.py                      # Uygulama ana giriş noktası
├── gui/
│   ├── main_window.py          # Ana pencere ve iş akışı yönetimi
│   ├── settings_dialog.py      # Donanım yapılandırma arayüzü
│   ├── camera_control_dialog.py # Gerçek zamanlı kamera parametre kontrolü
│   └── style.qss               # Kurumsal görsel tasarım tanımları
├── modules/
│   ├── yolo_predictor.py       # YOLOv8 çıkarım motoru
│   ├── size_analyzer.py        # Geometrik ve fiziksel ölçüm modülü
│   ├── color_analyzer.py       # Renk analiz mantığı ve karşılaştırma
│   ├── hik_camera.py           # HikRobot SDK adaptörü
│   ├── camera_manager.py       # Çoklu kamera arka uç yöneticisi
│   └── settings_manager.py     # Kalıcı yapılandırma sistemi
├── models/                     # Eğitilmiş AI model ağırlıkları (.pt)
└── README.md                   # Teknik dokümantasyon
```

## Teknik Detaylar

- **AI Model**: YOLOv8-seg (Özelleştirilmiş elma veri seti ile eğitilmiştir)
- **Renk Uzayı**: sRGB -> CIELAB dönüşümü
- **Karşılaştırma Algoritması**: CIEDE2000 (ISO/CIE 11664-6:2014)
- **GUI Framework**: PyQt6
- **Görüntü İşleme**: OpenCV 4.x
- **Veri Saklama**: YAML yapılandırma ve CSV loglama sistemi

---