# Basit Nesne Sayma Sistemi

Bu proje, kamera, video dosyası veya IP kamera üzerinden nesne tespiti, takibi ve sayımı yapan grafiksel arayüzlü bir uygulamadır.  
Her nesne yalnızca bir kez sayılır ve sonuçlar CSV formatında kaydedilebilir.

## 🚀 Özellikler
- **YOLOv8 tabanlı nesne tespiti** (person, bicycle, car, motorcycle, airplane, bus, train, truck)
- **Grafik arayüzü** (Tkinter tabanlı)
- **Gerçek zamanlı görselleştirme** ve istatistikler
- **CSV formatında veri kaydetme** özelliği
- **Canlı grafik** ve sayım tablosu
- **Çoklu video kaynağı desteği** (kamera, video dosyası, IP kamera)

## 🔧 Kurulum

1. **Gerekli kütüphaneleri yükleyin:**
   ```bash
   pip install ultralytics opencv-python tkinter matplotlib numpy
   ```

2. **Programı çalıştırın:**
   ```bash
   python live_counter.py
   ```

## 🖥️ Kullanım

### Ana Arayüz
- **Kamera Başlat**: Varsayılan kamerayı başlatır
- **Video Dosyası**: Bilgisayarınızdan video dosyası seçer (.mp4, .avi, .mov, .mkv)
- **IP Kamera**: RTSP/HTTP URL'si ile IP kamera bağlantısı
- **Durdur**: Video işlemeyi durdurur
- **Sıfırla**: Tüm sayım verilerini sıfırlar
- **CSV'ye Kaydet**: Sonuçları CSV dosyasına kaydeder

### Görsel Göstergeler
- 🔄 **Kırmızı kutu**: Henüz sayılmamış nesne (takip aşamasında)
- ✅ **Yeşil kutu**: Sayılmış nesne
- **Nesne ID'si**: Her nesne için benzersiz kimlik numarası

## 📊 CSV Çıktı Formatı

Kaydedilen CSV dosyası iki bölümden oluşur:

### 1. Özet Rapor
```csv
=== NESNE SAYMA SİSTEMİ RAPORU ===
Tarih: 2024-01-15 14:30:22
Oturum Başlangıç: 2024-01-15 14:25:10
Toplam Frame: 1250
Toplam Tespit: 45

=== SINIF BAZLI SAYILAR ===
person,23
car,15
bicycle,7
```

### 2. Detaylı Tespit Geçmişi
```csv
timestamp,frame_number,object_id,object_class,bbox_x1,bbox_y1,bbox_x2,bbox_y2,center_x,center_y
2024-01-15 14:25:15,125,1,person,150.2,200.1,220.5,350.8,185.35,275.45
2024-01-15 14:25:16,126,2,car,300.5,180.2,450.8,280.9,375.65,230.55
```

## 🎯 Desteklenen Nesne Sınıfları

- **person** - İnsan
- **bicycle** - Bisiklet  
- **car** - Araba
- **motorcycle** - Motosiklet
- **airplane** - Uçak
- **bus** - Otobüs
- **train** - Tren
- **truck** - Kamyon

## ⚙️ Teknik Detaylar

### Nesne Takip Algoritması
- **Mesafe tabanlı takip**: Nesneler frame'ler arası pozisyon benzerliğine göre eşleştirilir
- **Minimum yaş kontrolü**: 5 frame boyunca görünen nesneler sayılır (yanlış tespitleri önler)
- **Maksimum hareket mesafesi**: 100 piksel (aynı nesnenin çok uzakta eşleşmesini önler)

### Performans
- **Real-time işleme**: ~30 FPS
- **Hafıza dostu**: Basit takip algoritması kullanır
- **CPU optimized**: YOLOv8n modeli (hızlı tespit)

## 🔧 Gelişmiş Ayarlar

Kod içinde değiştirilebilir parametreler:

```python
# SimpleObjectTracker sınıfında
self.max_distance = 100        # Maksimum hareket mesafesi
self.min_age_to_count = 5      # Sayım için minimum yaş

# YOLO model ayarları
self.model = YOLO('yolov8n.pt')  # Model boyutu (n/s/m/l/x)
conf=0.5                         # Güven eşiği
```

## 📝 Notlar

- **Model indirme**: İlk çalıştırmada YOLOv8 modeli otomatik indirilir
- **Performans**: Daha yüksek doğruluk için farklı yolo modellerini kullanabilirsiniz
- **Veri güvenliği**: CSV dosyaları manuel olarak seçilen konuma kaydedilir
- **Çoklu session**: Her çalıştırmada yeni session başlar, veriler birbirini etkilemez

## 🚨 Gereksinimler

- **Python 3.8+**
- **OpenCV 4.0+**  
- **YOLOv8 (Ultralytics)**
- **Tkinter**
- **Matplotlib**
- **NumPy**