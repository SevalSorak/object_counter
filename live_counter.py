import cv2
import numpy as np
from ultralytics import YOLO
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import time
import json
import os
import csv
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from collections import defaultdict

class SimpleObjectTracker:
    """Basit ve etkili nesne takip sistemi"""
    def __init__(self):
        self.next_id = 0
        self.tracked_objects = {}  # {id: {'bbox': [x1,y1,x2,y2], 'center': (x,y), 'class': cls, 'age': int, 'counted': bool}}
        self.max_distance = 100  # Maksimum hareket mesafesi
        self.min_age_to_count = 5  # 5 frame göründükten sonra say
        
    def calculate_distance(self, center1, center2):
        """İki nokta arası mesafe"""
        return np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
    
    def update(self, detections):
        """Basit güncelleme - sadece yeni nesneleri döndür"""
        newly_counted = []
        
        if not detections:
            # Tespiti olmayan nesneleri sil
            to_remove = []
            for obj_id, obj_data in self.tracked_objects.items():
                obj_data['age'] -= 1
                if obj_data['age'] <= 0:
                    to_remove.append(obj_id)
            
            for obj_id in to_remove:
                del self.tracked_objects[obj_id]
            
            return newly_counted
        
        # Mevcut nesnelerle eşleştir
        matched_detections = set()
        
        for det_idx, detection in enumerate(detections):
            x1, y1, x2, y2, conf, cls = detection
            det_center = ((x1 + x2) / 2, (y1 + y2) / 2)
            
            # En yakın nesneyi bul
            best_match = None
            min_distance = float('inf')
            
            for obj_id, obj_data in self.tracked_objects.items():
                if obj_data['class'] == cls:
                    distance = self.calculate_distance(det_center, obj_data['center'])
                    if distance < min_distance and distance < self.max_distance:
                        min_distance = distance
                        best_match = obj_id
            
            if best_match is not None:
                # Mevcut nesneyi güncelle
                self.tracked_objects[best_match]['bbox'] = [x1, y1, x2, y2]
                self.tracked_objects[best_match]['center'] = det_center
                self.tracked_objects[best_match]['age'] = 10  # Yaşını uzat
                matched_detections.add(det_idx)
                
                # Sayma koşulu
                if (self.tracked_objects[best_match]['age'] >= self.min_age_to_count and 
                    not self.tracked_objects[best_match]['counted']):
                    
                    self.tracked_objects[best_match]['counted'] = True
                    newly_counted.append(best_match)
        
        # Yeni nesneler
        for det_idx, detection in enumerate(detections):
            if det_idx not in matched_detections:
                x1, y1, x2, y2, conf, cls = detection
                
                new_id = self.next_id
                self.tracked_objects[new_id] = {
                    'bbox': [x1, y1, x2, y2],
                    'center': ((x1 + x2) / 2, (y1 + y2) / 2),
                    'class': cls,
                    'age': 10,
                    'counted': False
                }
                self.next_id += 1
        
        return newly_counted

class ObjectCountingSystem:
    def __init__(self, root):
        self.root = root
        self.root.title("Basit Nesne Sayma Sistemi")
        self.root.geometry("1200x800")
        
        # YOLOv8 modelini yükle
        try:
            print("YOLOv8 modeli yükleniyor...")
            self.model = YOLO('yolov8n.pt')
            print("✅ Model yüklendi!")
        except Exception as e:
            messagebox.showerror("Hata", f"YOLOv8 modeli yüklenemedi: {str(e)}")
            return
        
        # Tespit edilecek sınıflar
        self.target_classes = {
            0: 'person',
            1: 'bicycle', 
            2: 'car',
            3: 'motorcycle',
            4: 'airplane',
            5: 'bus',
            6: 'train',
            7: 'truck'
        }
        
        # Sistem değişkenleri
        self.cap = None
        self.is_running = False
        self.tracker = SimpleObjectTracker()
        self.total_counts = defaultdict(int)
        self.frame_count = 0
        
        # CSV kaydetme için değişkenler
        self.session_start_time = None
        self.detection_history = []  # Her tespit için zaman damgası ve bilgi
        
        # Veri kaydetme
        self.data_file = "nesne_sayim_verileri.json"
        
        self.setup_ui()
        
    def setup_ui(self):
        """Basit arayüz"""
        # Kontrol butonları
        control_frame = ttk.Frame(self.root)
        control_frame.pack(pady=10, fill='x')
        
        ttk.Button(control_frame, text="Kamera Başlat", 
                  command=self.start_camera).pack(side='left', padx=5)
        ttk.Button(control_frame, text="Video Dosyası", 
                  command=self.open_video_file).pack(side='left', padx=5)
        ttk.Button(control_frame, text="IP Kamera", 
                  command=self.connect_ip_camera).pack(side='left', padx=5)
        ttk.Button(control_frame, text="Durdur", 
                  command=self.stop_processing).pack(side='left', padx=5)
        ttk.Button(control_frame, text="Sıfırla", 
                  command=self.reset_counts).pack(side='left', padx=5)
        
        # CSV kaydetme butonu ekle
        ttk.Button(control_frame, text="CSV'ye Kaydet", 
                  command=self.save_to_csv).pack(side='left', padx=5)
        
        # Ana içerik
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Video alanı
        video_frame = ttk.LabelFrame(main_frame, text="Video")
        video_frame.pack(side='left', fill='both', expand=True, padx=5)
        
        self.video_canvas = tk.Canvas(video_frame, width=640, height=480, bg='black')
        self.video_canvas.pack(pady=10)
        
        # İstatistikler
        stats_frame = ttk.LabelFrame(main_frame, text="İstatistikler")
        stats_frame.pack(side='right', fill='y', padx=5)
        
        # Toplam sayı
        self.total_label = ttk.Label(stats_frame, text="TOPLAM: 0", 
                                    font=('Arial', 18, 'bold'))
        self.total_label.pack(pady=10)
        
        # Detay tablosu
        self.stats_text = tk.Text(stats_frame, width=25, height=15)
        self.stats_text.pack(pady=10)
        
        # Grafik
        self.fig, self.ax = plt.subplots(figsize=(4, 3))
        self.canvas_graph = FigureCanvasTkAgg(self.fig, stats_frame)
        self.canvas_graph.get_tk_widget().pack(pady=10)
        
        # Durum çubuğu
        self.status_var = tk.StringVar()
        self.status_var.set("Hazır")
        status_bar = ttk.Label(self.root, textvariable=self.status_var)
        status_bar.pack(side='bottom', fill='x')
        
    def start_camera(self):
        """Kamera başlat"""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Hata", "Kamera açılamadı!")
                return
            self.start_processing()
        except Exception as e:
            messagebox.showerror("Hata", f"Kamera hatası: {str(e)}")
    
    def open_video_file(self):
        """Video dosyası aç"""
        file_path = filedialog.askopenfilename(
            title="Video Dosyası Seçin",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
        )
        if file_path:
            try:
                self.cap = cv2.VideoCapture(file_path)
                if not self.cap.isOpened():
                    messagebox.showerror("Hata", "Video açılamadı!")
                    return
                print(f"Video açıldı: {file_path}")
                self.start_processing()
            except Exception as e:
                messagebox.showerror("Hata", f"Video hatası: {str(e)}")
    
    def connect_ip_camera(self):
        """IP kamera"""
        url = tk.simpledialog.askstring("IP Kamera", "URL girin:")
        if url:
            try:
                self.cap = cv2.VideoCapture(url)
                if not self.cap.isOpened():
                    messagebox.showerror("Hata", "IP kamera bağlanamadı!")
                    return
                self.start_processing()
            except Exception as e:
                messagebox.showerror("Hata", f"IP kamera hatası: {str(e)}")
    
    def start_processing(self):
        """İşlemeyi başlat"""
        self.is_running = True
        self.session_start_time = datetime.now()
        self.status_var.set("İşleniyor...")
        self.processing_thread = threading.Thread(target=self.process_video, daemon=True)
        self.processing_thread.start()
    
    def process_video(self):
        """Video işleme"""
        print("Video işleme başladı")
        
        while self.is_running and self.cap is not None:
            ret, frame = self.cap.read()
            if not ret:
                print("Video bitti veya hata")
                break
            
            self.frame_count += 1
            frame = cv2.resize(frame, (640, 480))
            
            # YOLO tespiti
            results = self.model(frame, verbose=False, conf=0.5)
            
            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        cls = int(box.cls[0])
                        if cls in self.target_classes:
                            conf = float(box.conf[0])
                            if conf > 0.5:
                                x1, y1, x2, y2 = box.xyxy[0].tolist()
                                detections.append([x1, y1, x2, y2, conf, cls])
            
            # Tracker güncelle
            newly_counted = self.tracker.update(detections)
            
            # Yeni sayılanları işle
            for obj_id in newly_counted:
                obj_data = self.tracker.tracked_objects[obj_id]
                class_name = self.target_classes[obj_data['class']]
                self.total_counts[class_name] += 1
                
                # CSV için tespit geçmişine ekle
                detection_record = {
                    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'frame_number': self.frame_count,
                    'object_id': obj_id,
                    'object_class': class_name,
                    'bbox_x1': obj_data['bbox'][0],
                    'bbox_y1': obj_data['bbox'][1],
                    'bbox_x2': obj_data['bbox'][2],
                    'bbox_y2': obj_data['bbox'][3],
                    'center_x': obj_data['center'][0],
                    'center_y': obj_data['center'][1]
                }
                self.detection_history.append(detection_record)
                
                print(f"✅ {class_name} sayıldı - Toplam: {sum(self.total_counts.values())}")
            
            # Görselleştir
            self.draw_detections(frame)
            
            # GUI güncelle
            self.root.after(0, self.update_display, frame.copy())
            
            time.sleep(0.03)
    
    def draw_detections(self, frame):
        """Basit çizim"""
        for obj_id, obj_data in self.tracker.tracked_objects.items():
            x1, y1, x2, y2 = obj_data['bbox']
            class_name = self.target_classes[obj_data['class']]
            
            # Renk
            if obj_data['counted']:
                color = (0, 255, 0)  # Yeşil - sayıldı
                status = "✅"
            else:
                color = (0, 0, 255)  # Kırmızı - henüz sayılmadı
                status = "🔄"
            
            # Kutu çiz
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            
            # Etiket
            label = f"{status} {class_name} #{obj_id}"
            cv2.putText(frame, label, (int(x1), int(y1-10)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Toplam sayı
        total = sum(self.total_counts.values())
        cv2.putText(frame, f"TOPLAM: {total}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    
    def update_display(self, frame):
        """Görüntüyü güncelle"""
        try:
            # Video göster
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_bytes = cv2.imencode('.ppm', frame_rgb)[1].tobytes()
            self.photo = tk.PhotoImage(data=frame_bytes)
            
            self.video_canvas.delete("all")
            self.video_canvas.create_image(320, 240, image=self.photo)
            
            # İstatistikleri güncelle
            total = sum(self.total_counts.values())
            self.total_label.config(text=f"TOPLAM: {total}")
            
            # Detay tablosu
            self.stats_text.delete(1.0, tk.END)
            for class_name, count in self.total_counts.items():
                self.stats_text.insert(tk.END, f"{class_name}: {count}\n")
            
            # Grafik
            self.update_graph()
            
        except Exception as e:
            print(f"Display hatası: {e}")
    
    def update_graph(self):
        """Grafiği güncelle"""
        try:
            self.ax.clear()
            if self.total_counts:
                classes = list(self.total_counts.keys())
                counts = list(self.total_counts.values())
                self.ax.bar(classes, counts)
                self.ax.set_title('Nesne Sayıları')
            self.canvas_graph.draw()
        except Exception as e:
            print(f"Grafik hatası: {e}")
    
    def save_to_csv(self):
        """Sonuçları CSV dosyasına kaydet"""
        try:
            # Dosya konumunu kullanıcıdan iste
            file_path = filedialog.asksaveasfilename(
                title="CSV Dosyasını Kaydet",
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
                initialfile=f"nesne_sayim_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            )
            
            if not file_path:
                return
            
            with open(file_path, 'w', newline='', encoding='utf-8') as csvfile:
                # Özet rapor yazma
                csvfile.write("=== NESNE SAYMA SİSTEMİ RAPORU ===\n")
                csvfile.write(f"Tarih: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                if self.session_start_time:
                    csvfile.write(f"Oturum Başlangıç: {self.session_start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                csvfile.write(f"Toplam Frame: {self.frame_count}\n")
                csvfile.write(f"Toplam Tespit: {sum(self.total_counts.values())}\n")
                csvfile.write("\n=== SINIF BAZLI SAYILAR ===\n")
                
                # Sınıf bazlı özet
                for class_name, count in self.total_counts.items():
                    csvfile.write(f"{class_name},{count}\n")
                
                csvfile.write("\n=== DETAYLI TESPİT GEÇMİŞİ ===\n")
                
                # CSV başlıkları
                fieldnames = [
                    'timestamp', 'frame_number', 'object_id', 'object_class',
                    'bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2', 'center_x', 'center_y'
                ]
                
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                
                # Tespit verilerini yaz
                for record in self.detection_history:
                    writer.writerow(record)
            
            messagebox.showinfo("Başarılı", f"Veriler başarıyla kaydedildi:\n{file_path}")
            print(f"✅ CSV kaydedildi: {file_path}")
            
        except Exception as e:
            messagebox.showerror("Hata", f"CSV kaydetme hatası: {str(e)}")
            print(f"❌ CSV kaydetme hatası: {e}")
    
    def stop_processing(self):
        """Durdur"""
        self.is_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.status_var.set("Durduruldu")
    
    def reset_counts(self):
        """Sıfırla"""
        self.total_counts.clear()
        self.tracker = SimpleObjectTracker()
        self.detection_history.clear()  # Tespit geçmişini de temizle
        self.frame_count = 0
        self.session_start_time = None
        self.total_label.config(text="TOPLAM: 0")
        self.stats_text.delete(1.0, tk.END)
        self.update_graph()
        print("Veriler sıfırlandı")

def main():
    # Gerekli modülleri kontrol et
    try:
        import tkinter.simpledialog
    except ImportError:
        pass
    
    root = tk.Tk()
    app = ObjectCountingSystem(root)
    
    def on_closing():
        app.stop_processing()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()

if __name__ == "__main__":
    print("🎯 Basit Nesne Sayma Sistemi")
    print("Desteklenen: person, bicycle, car, motorcycle, airplane, bus, train, truck")
    main()