# Elma Tespit ve Kalite Analizi

Bu proje, elma görüntüleri üzerinde YOLO tabanlı segmentasyon yaparak elmaları tespit eden ve ardından renk analizi ile kalite sınıflandırması gerçekleştiren bir masaüstü uygulamasıdır.

## 🍎 Proje Özellikleri

- **Modern Kullanıcı Arayüzü**: PyQt5 ile geliştirilmiş, kullanıcı dostu ve "Premium Dark" temalı arayüz.
- **Resim Seçimi**: Analiz edilmek istenen elma resimlerini kolayca içe aktarma ve önizleme.
- **YOLO Segmentasyonu (Gelecek)**: Tespit edilen elmaların maskelenmesi ve koordinatlarının belirlenmesi.
- **Renk Analizi (Gelecek)**: YOLO ile tespit edilen elmalar arasından her kalite sınıfı (3 sınıf) için 3'er adet referans elma seçilerek kalan elmaların bu referanslara göre sınıflandırılması.

## 🛠️ Kurulum

Uygulamayı çalıştırmak için sisteminizde Python ve gerekli kütüphanelerin yüklü olması gerekmektedir.

### 1. Bağımlılıkları Yükleyin

```bash
# Sanal ortamı aktif edin (varsa)
source .venv/bin/activate

# Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt
```

### 2. Uygulamayı Başlatın

```bash
python3 app.py
```

## 📂 Proje Yapısı

```text
.
├── app.py                      # Uygulama giriş noktası
├── gui/
│   ├── main_window.py          # Arayüz mantığı ve bileşenleri
│   └── style.qss               # Görsel stil tanımları
├── modules/
│   └── yolo_predictor.py       # YOLO entegrasyon taslağı
├── models/                     # Eğitilmiş model dosyaları (ileride)
└── README.md                   # Proje dokümantasyonu
```

## 🚀 Yol Haritası

- [x] Temel PyQt5 Arayüz Tasarımı
- [x] Resim Seçme ve Görüntüleme Mantığı
- [ ] YOLO Segmentasyon Modülü Entegrasyonu
- [ ] 3x3 Referans Tabanlı Kalite Analiz Algoritması
- [ ] Analiz Sonuçlarının Raporlanması (PDF/Excel)

---