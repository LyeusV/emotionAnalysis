import cv2
import sys
import time
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFileDialog
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QFont
from PyQt5.QtCore import Qt, QThread, pyqtSignal
import tensorflow as tf

print("GPU Kullanılıyor mu?", tf.config.list_physical_devices('GPU'))


class VideoAnalysisThread(QThread):
    frame_signal = pyqtSignal(QImage)
    result_signal = pyqtSignal(list)
    error_signal = pyqtSignal(str)
    finished_signal = pyqtSignal()

    def __init__(self, video_path):
        super().__init__()
        self.video_path = video_path
        self.running = False
        self.paused = False
        self.detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.frame_pos = 0
        self.cap = None

    def run(self):
        self.running = True
        self.paused = False
        self.cap = cv2.VideoCapture(self.video_path)

        if not self.cap.isOpened():
            self.error_signal.emit("Videoyu açarken hata oluştu.")
            return

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        frame_delay = 1 / fps if fps > 0 else 1 / 30  # Normal hız için gecikme

        if self.frame_pos > 0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_pos)

        while self.running:
            if self.paused:
                time.sleep(0.1)
                continue

            start_time = time.time()

            ret, frame = self.cap.read()
            if not ret:
                break

            self.frame_pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES)

            # Yüzleri algıla ve soldan sağa sırala
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.detector.detectMultiScale(gray, 1.1, 4)
            faces = sorted(faces, key=lambda x: x[0])  # X koordinatına göre sırala

            # Frame'i QT formatına çevir
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)

            # Yüzleri işaretle (sadece numara)
            painter = QPainter(qt_image)
            pen = QPen(Qt.green, 2)
            painter.setPen(pen)
            font = QFont('Arial', 24, QFont.Bold)  # Numaraları büyüttük (12 -> 18)
            painter.setFont(font)


            results = []
            for i, (x, y, w, h) in enumerate(faces):
                painter.drawRect(x, y, w, h)
                painter.drawText(x + 5, y + 25, str(i + 1))  # Sadece numara (y+20 -> y+25)


                # Yüz analizi (her 5 karede bir yaparak performansı artır)
                if self.frame_pos % 5 == 0:
                    face_img = frame[y:y + h, x:x + w]
                    try:
                        from deepface import DeepFace
                        analysis = DeepFace.analyze(face_img, actions=['age', 'gender', 'emotion'],
                                                    enforce_detection=False)
                        results.append({
                            'id': i + 1,
                            'gender': analysis[0]['dominant_gender'],
                            'age': analysis[0]['age'],
                            'emotion': analysis[0]['dominant_emotion']
                        })
                    except Exception as e:
                        print(f"Yüz analiz hatası: {e}")


            painter.end()

            self.frame_signal.emit(qt_image)
            if results:
                self.result_signal.emit(results)

            # Video hızını kontrol et (normal hızda oynat)
            processing_time = time.time() - start_time
            sleep_time = max(0, frame_delay - processing_time)
            time.sleep(sleep_time)

        if self.cap:
            self.cap.release()
        self.finished_signal.emit()

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def stop(self):
        self.running = False
        self.paused = False
        if self.cap:
            self.cap.release()
        self.quit()
        self.wait()


class VideoAnalyzer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Duygu, Yaş ve Cinsiyet Analizi - Video")
        self.setGeometry(100, 100, 900, 750)
        self.setStyleSheet("""
            background-color: #F5F5FF;
            font-family: Arial;
        """)
        self.video_path = None
        self.analysis_thread = None

        # Ana layout
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)

        # Başlık
        self.label = QLabel("Video Yükleyin ve Analiz Edin", self)
        self.label.setStyleSheet("font-size: 20pt; font-weight: bold; color: #6A0DAD;")
        self.label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.label)

        # Video görüntüleme alanı (ortalanmış)
        video_container = QWidget()
        video_layout = QHBoxLayout()
        video_layout.setAlignment(Qt.AlignCenter)

        self.video_label = QLabel(self)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setFixedSize(640, 360)
        self.video_label.setStyleSheet("""
            border: 2px solid #6A0DAD;
            background-color: black;
        """)
        video_layout.addWidget(self.video_label)
        video_container.setLayout(video_layout)
        main_layout.addWidget(video_container)

        # Butonlar
        button_layout = QHBoxLayout()
        button_layout.setSpacing(20)

        self.btn_select = QPushButton("Video Seç", self)
        self.btn_select.setStyleSheet("""
            background-color: #6A0DAD; 
            color: white; 
            font-size: 12pt; 
            padding: 10px 20px; 
            border-radius: 5px;
            min-width: 120px;
        """)
        self.btn_select.clicked.connect(self.open_file_dialog)

        self.btn_analyze = QPushButton("Analiz Başlat", self)
        self.btn_analyze.setStyleSheet("""
            background-color: #4CAF50; 
            color: white; 
            font-size: 12pt; 
            padding: 10px 20px; 
            border-radius: 5px;
            min-width: 120px;
        """)
        self.btn_analyze.clicked.connect(self.start_analysis)

        self.btn_pause = QPushButton("Durdur", self)
        self.btn_pause.setStyleSheet("""
            background-color: #FF9800; 
            color: white; 
            font-size: 12pt; 
            padding: 10px 20px; 
            border-radius: 5px;
            min-width: 120px;
        """)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_pause.setEnabled(False)

        button_layout.addWidget(self.btn_select)
        button_layout.addWidget(self.btn_analyze)
        button_layout.addWidget(self.btn_pause)
        button_layout.setAlignment(Qt.AlignCenter)
        main_layout.addLayout(button_layout)

        # Sonuçlar
        self.result_label = QLabel("", self)
        self.result_label.setStyleSheet("""
            font-size: 11pt; 
            color: #333333;
            padding: 10px;
            border: 1px solid #DDDDDD;
            border-radius: 5px;
            background-color: #FFFFFF;
        """)
        self.result_label.setAlignment(Qt.AlignLeft)
        self.result_label.setWordWrap(False)  # WordWrap özelliğini kapatıyoruz
        self.result_label.setMinimumHeight(100)  # Sabit yükseklik
        main_layout.addWidget(self.result_label)

        self.setLayout(main_layout)

    def open_file_dialog(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Video Seç", "", "Video Dosyaları (*.mp4 *.avi *.mov)")
        if file_path:
            self.video_path = file_path
            self.result_label.setText(f"Seçilen video: {file_path}")

    def start_analysis(self):
        if not self.video_path:
            self.result_label.setText("Lütfen önce video seçin.")
            return

        if self.analysis_thread and self.analysis_thread.isRunning():
            self.analysis_thread.stop()

        self.analysis_thread = VideoAnalysisThread(self.video_path)
        self.analysis_thread.frame_signal.connect(self.update_frame)
        self.analysis_thread.result_signal.connect(self.update_result)
        self.analysis_thread.error_signal.connect(self.show_error)
        self.analysis_thread.finished_signal.connect(self.analysis_finished)
        self.analysis_thread.start()

        self.btn_analyze.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_pause.setText("Durdur")
        self.result_label.setText("Analiz başlatıldı...")

    def toggle_pause(self):
        if self.analysis_thread and self.analysis_thread.isRunning():
            if self.analysis_thread.paused:
                self.analysis_thread.resume()
                self.btn_pause.setText("Durdur")
                self.result_label.setText("Analiz devam ediyor...")
            else:
                self.analysis_thread.pause()
                self.btn_pause.setText("Devam Et")
                self.result_label.setText("Analiz duraklatıldı...")

    def analysis_finished(self):
        self.btn_analyze.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.result_label.setText("Analiz tamamlandı.")

    def update_frame(self, image):
        pixmap = QPixmap.fromImage(image)
        self.video_label.setPixmap(pixmap.scaled(
            self.video_label.width(),
            self.video_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        ))


    def update_result(self, results):
        result_text = "Analiz Sonuçları:\n"
        for result in results:
            gender_tr = "Erkek" if result['gender'].lower() == 'man' else "Kadın"
            emotion_map = {
                'happy': 'Mutlu',
                'sad': 'Üzgün',
                'angry': 'Kızgın',
                'surprise': 'Şaşırmış',
                'fear': 'Korkmuş',
                'neutral': 'Nötr',
                'disgust': 'İğrenmiş'
            }
            emotion_tr = emotion_map.get(result['emotion'].lower(), result['emotion'])

            result_text += (
                f"\n👤 Yüz #{result['id']}:"
                f"   • Cinsiyet: {gender_tr}"
                f"   • Yaş: {result['age']}"
                f"   • Duygu: {emotion_tr}"
            )
        self.result_label.setText(result_text)

    def show_error(self, error_message):
        self.result_label.setText("Hata: " + error_message)
        self.btn_analyze.setEnabled(True)
        self.btn_pause.setEnabled(False)

    def closeEvent(self, event):
        if self.analysis_thread and self.analysis_thread.isRunning():
            self.analysis_thread.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = VideoAnalyzer()
    window.show()
    sys.exit(app.exec_())