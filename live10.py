import cv2
import sys
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QMessageBox, QComboBox)
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QFont
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from deepface import DeepFace
import time


class FaceAnalysisThread(QThread):
    analysis_result_signal = pyqtSignal(str, int)

    def __init__(self, face_image, face_index):
        super().__init__()
        self.face_image = face_image
        self.face_index = face_index

    def run(self):
        try:
            analysis = DeepFace.analyze(self.face_image, actions=['age', 'gender', 'emotion'],
                                        enforce_detection=False, detector_backend='opencv')

            # Cinsiyet çevirisi
            if analysis[0]['dominant_gender'] == "Man":
                analysis[0]['dominant_gender'] = "Erkek"
            elif analysis[0]['dominant_gender'] == "Woman":
                analysis[0]['dominant_gender'] = "Kadın"

            # Duygu çevirisi
            def translate_emotion(emotion):
                translations = {
                    "angry": "Sinirli",
                    "happy": "Mutlu",
                    "sad": "Üzgün",
                    "surprise": "Şaşkın",
                    "fear": "Korkmuş",
                    "neutral": "Nötr",
                    "disgust": "Tiksinme"
                }
                return translations.get(emotion, emotion)

            analysis[0]['dominant_emotion'] = translate_emotion(analysis[0]['dominant_emotion'])

            result = f"Yüz {self.face_index + 1}: Cinsiyet: {analysis[0]['dominant_gender']}, Yaş: {analysis[0]['age']}, Duygu: {analysis[0]['dominant_emotion']}"
            self.analysis_result_signal.emit(result, self.face_index)

        except Exception as e:
            self.analysis_result_signal.emit(f"Yüz {self.face_index + 1}: Analiz hatası: {e}", self.face_index)


class LiveAnalysisThread(QThread):
    frame_signal = pyqtSignal(QImage)
    result_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(self, camera_index=0):
        super().__init__()
        self.running = False
        self.cap = None
        self.previous_faces = []
        self.analysis_interval = 5  # Analiz sıklığı (kare sayısı)
        self.frame_count = 0
        self.face_results = {}
        self.last_frame = None
        self.camera_index = camera_index
        self.max_faces = 4  # Maksimum analiz edilecek yüz sayısı

    def run(self):
        self.running = True
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            self.error_signal.emit(f"Kamera {self.camera_index} açılırken hata oluştu.")
            return

        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # Aynalama işlemi
            self.last_frame = frame.copy()

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

            # Yüzleri soldan sağa sırala
            sorted_faces = sorted(faces, key=lambda face: face[0])

            if len(sorted_faces) > 0 and self.frame_count % self.analysis_interval == 0:
                detected_faces = []
                threads = []

                # Maksimum yüz sayısı kadar analiz yap
                for i, (x, y, w, h) in enumerate(sorted_faces[:self.max_faces]):
                    detected_faces.append((x, y, w, h))
                    face_img = frame[y:y + h, x:x + w]
                    thread = FaceAnalysisThread(face_img, i)
                    thread.analysis_result_signal.connect(self.update_face_result)
                    threads.append(thread)
                    thread.start()

                # Artık görünmeyen yüzleri temizle
                for face_num in list(self.face_results.keys()):
                    if face_num >= len(detected_faces):
                        del self.face_results[face_num]

                self.previous_faces = detected_faces

                for thread in threads:
                    thread.wait()

                self.update_results_text()

            # Yüzleri işaretle
            for i, (x, y, w, h) in enumerate(self.previous_faces):
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"{i + 1}", (x + 5, y + 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (0, 255, 0), 2, cv2.LINE_AA)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            qt_image = QImage(rgb_frame.data, rgb_frame.shape[1], rgb_frame.shape[0],
                              rgb_frame.strides[0], QImage.Format_RGB888)
            self.frame_signal.emit(qt_image)

            self.frame_count += 1

        self.cap.release()

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.quit()
        self.wait()

    def update_face_result(self, result, face_index):
        self.face_results[face_index] = result
        self.update_results_text()

    def update_results_text(self):
        result_text = " | ".join([self.face_results[i] for i in sorted(self.face_results.keys())])
        self.result_signal.emit(result_text)


class LiveVideoAnalyzer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Canlı Yüz Analizi")
        self.setGeometry(100, 100, 800, 700)
        self.setStyleSheet("""
            #background-color: #F5F5FF;
            font-family: Arial;
        """)

        self.analysis_thread = None
        self.available_cameras = self.detect_cameras()

        self.init_ui()

    def detect_cameras(self, max_test=5):
        """Mevcut kameraları tespit et"""
        cameras = []
        for i in range(max_test):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                cameras.append(f"Kamera {i}")
                cap.release()
            else:
                cap.release()
        return cameras if cameras else ["Kamera 0"]

    def init_ui(self):
        # Ana layout
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)

        # Başlık
        self.title_label = QLabel("CANLI YÜZ ANALİZİ", self)
        self.title_label.setStyleSheet("""
            font-size: 24pt; 
            font-weight: bold; 
            color: #6A0DAD;
            margin-bottom: 20px;
        """)
        self.title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.title_label)

        # Kamera seçimi
        camera_layout = QHBoxLayout()
        camera_layout.addWidget(QLabel("Kamera Seçin:"))

        self.camera_combo = QComboBox()
        self.camera_combo.addItems(self.available_cameras)
        self.camera_combo.setStyleSheet("padding: 5px; font-size: 11pt;")

        camera_layout.addWidget(self.camera_combo)
        main_layout.addLayout(camera_layout)

        # Video görüntüleme alanı
        self.video_label = QLabel(self)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setFixedSize(640, 480)
        self.video_label.setStyleSheet("""
            border: 2px solid #6A0DAD;
            background-color: black;
        """)
        main_layout.addWidget(self.video_label, alignment=Qt.AlignCenter)

        # Sonuçlar alanı
        self.result_label = QLabel("Analiz sonuçları burada görünecek...", self)
        self.result_label.setStyleSheet("""
            font-size: 12pt; 
            color: #333333;
            padding: 12px;
            border: 1px solid #DDDDDD;
            border-radius: 5px;
            background-color: #FFFFFF;
            min-height: 60px;
        """)
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setWordWrap(True)
        main_layout.addWidget(self.result_label)

        # Butonlar
        button_layout = QHBoxLayout()
        button_layout.setSpacing(20)

        self.btn_start = QPushButton("BAŞLAT", self)
        self.btn_start.setStyleSheet("""
            QPushButton {
                background-color: #6A0DAD; 
                color: white; 
                font-size: 14pt; 
                padding: 12px 24px; 
                border-radius: 8px;
                min-width: 150px;
            }
            QPushButton:hover {
                background-color: #7D26CD;
            }
        """)
        self.btn_start.clicked.connect(self.start_analysis)

        self.btn_stop = QPushButton("DURDUR", self)
        self.btn_stop.setStyleSheet("""
            QPushButton {
                background-color: #8B0000; 
                color: white; 
                font-size: 14pt; 
                padding: 12px 24px; 
                border-radius: 8px;
                min-width: 150px;
            }
            QPushButton:hover {
                background-color: #A52A2A;
            }
            QPushButton:disabled {
                background-color: #CCCCCC;
            }
        """)
        self.btn_stop.clicked.connect(self.stop_analysis)
        self.btn_stop.setEnabled(False)

        button_layout.addWidget(self.btn_start)
        button_layout.addWidget(self.btn_stop)
        button_layout.setAlignment(Qt.AlignCenter)
        main_layout.addLayout(button_layout)

        # Durum göstergesi
        self.status_label = QLabel("Hazır", self)
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("""
            font-size: 12pt; 
            padding: 8px;
            border-radius: 5px;
            background-color: #E0E0E0;
        """)
        main_layout.addWidget(self.status_label)

        self.setLayout(main_layout)

    def start_analysis(self):
        if self.analysis_thread and self.analysis_thread.isRunning():
            self.show_message("Uyarı", "Analiz zaten devam ediyor.")
            return

        camera_index = self.camera_combo.currentIndex()
        self.analysis_thread = LiveAnalysisThread(camera_index)
        self.analysis_thread.frame_signal.connect(self.update_frame)
        self.analysis_thread.result_signal.connect(self.update_result)
        self.analysis_thread.error_signal.connect(self.show_error)
        self.analysis_thread.start()

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.status_label.setText("Çalışıyor")
        self.status_label.setStyleSheet("""
            font-size: 12pt; 
            color: green; 
            padding: 8px;
            border-radius: 5px;
            background-color: #E0FFE0;
        """)

    def stop_analysis(self):
        if self.analysis_thread:
            self.analysis_thread.stop()
            self.analysis_thread.wait()

        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.status_label.setText("Durduruldu")
        self.status_label.setStyleSheet("""
            font-size: 12pt; 
            color: red; 
            padding: 8px;
            border-radius: 5px;
            background-color: #FFE0E0;
        """)

    def update_frame(self, image):
        self.video_label.setPixmap(QPixmap.fromImage(image).scaled(
            self.video_label.width(),
            self.video_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        ))

    def update_result(self, result):
        self.result_label.setText(result)

    def show_error(self, message):
        QMessageBox.critical(self, "Hata", message)
        self.stop_analysis()

    def closeEvent(self, event):
        self.stop_analysis()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = LiveVideoAnalyzer()
    window.show()
    sys.exit(app.exec_())