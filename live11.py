import cv2
import sys
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QPushButton, QLabel,
    QMessageBox, QComboBox, QHBoxLayout, QFrame
)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from deepface import DeepFace


class FaceAnalysisThread(QThread):
    analysis_result_signal = pyqtSignal(str, int)

    def __init__(self, face_image, face_index):
        super().__init__()
        self.face_image = face_image
        self.face_index = face_index

    def run(self):
        try:
            result = DeepFace.analyze(self.face_image, actions=['age', 'gender', 'emotion'],
                                      enforce_detection=False, detector_backend='opencv')[0]

            gender_map = {"Man": "Erkek", "Woman": "Kadın"}
            emotion_map = {
                "angry": "Sinirli", "happy": "Mutlu", "sad": "Üzgün",
                "surprise": "Şaşkın", "fear": "Korkmuş", "neutral": "Nötr"
            }

            gender = gender_map.get(result['dominant_gender'], "Bilinmiyor")
            emotion = emotion_map.get(result['dominant_emotion'], "Bilinmiyor")
            age = result['age']

            formatted = f"Cinsiyet: {gender}, Yaş: {age}, Duygu: {emotion}"
            self.analysis_result_signal.emit(formatted, self.face_index)

        except Exception as e:
            self.analysis_result_signal.emit(f"Analiz hatası: {e}", self.face_index)


class LiveAnalysisThread(QThread):
    frame_signal = pyqtSignal(QImage)
    result_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(self, cam_index=0):
        super().__init__()
        self.cam_index = cam_index
        self.running = False
        self.cap = None
        self.analysis_interval = 5
        self.frame_count = 0
        self.face_results = {}
        self.previous_faces = []

    def run(self):
        self.running = True
        self.cap = cv2.VideoCapture(self.cam_index)
        if not self.cap.isOpened():
            self.error_signal.emit("Kamera açılamadı.")
            return

        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = sorted(face_cascade.detectMultiScale(gray, 1.1, 4), key=lambda f: f[0])

            if len(faces) > 0 and self.frame_count % self.analysis_interval == 0:
                threads = []
                for i, (x, y, w, h) in enumerate(faces[:4]):
                    face = frame[y:y + h, x:x + w]
                    thread = FaceAnalysisThread(face, i)
                    thread.analysis_result_signal.connect(self.update_face_result)
                    thread.start()
                    threads.append(thread)
                for thread in threads:
                    thread.wait()
                self.update_results_text()
                self.previous_faces = faces

            for i, (x, y, w, h) in enumerate(self.previous_faces):
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"{i + 1}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            qt_image = QImage(rgb_frame.data, rgb_frame.shape[1], rgb_frame.shape[0],
                              rgb_frame.shape[1] * 3, QImage.Format_RGB888)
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

    def update_results_text(self):
        results = "\n".join([f"Yüz {i + 1}: {res}" for i, res in sorted(self.face_results.items())])
        self.result_signal.emit(results)


class LiveVideoAnalyzer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Canlı Yüz Analizi")
        self.setGeometry(200, 100, 720, 620)
        self.setStyleSheet("""
            QWidget {
                font-family: 'Segoe UI', sans-serif;
            }
            QPushButton {
                padding: 8px 20px;
                font-size: 12pt;
                border-radius: 8px;
                background-color: #4CAF50;
                color: white;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QLabel#Title {
                font-size: 22pt;
                font-weight: bold;
                color: #333;
            }
            QLabel#Status {
                font-size: 12pt;
                border-radius: 6px;
                padding: 4px 10px;
            }
            QLabel#ResultLabel {
                background-color: #ffffff;
                border: 1px solid #ccc;
                border-radius: 8px;
                padding: 10px;
                font-size: 12pt;
            }
        """)

        self.analysis_thread = None

        self.title_label = QLabel("Canlı Yüz Analizi", objectName="Title")
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet("font-size: 18pt; font-weight: bold; color: #6A0DAD;")

        self.video_label = QLabel()
        self.video_label.setFixedSize(640, 360)
        self.video_label.setFrameShape(QFrame.Box)
        self.video_label.setStyleSheet("border-radius: 8px; border: 2px solid #666;")

        self.status_label = QLabel("Durdu", objectName="Status")
        self.set_status("Durdu", "gray")

        self.result_label = QLabel("Analiz Sonuçları", objectName="ResultLabel")
        self.result_label.setWordWrap(True)

        self.camera_selector = QComboBox()
        self.camera_selector.addItems(["Kamera 1", "Kamera 2", "Kamera 3"])
        self.camera_selector.setStyleSheet("padding: 5px; font-size: 11pt;")

        self.btn_start = QPushButton("Başlat")
        self.btn_start.clicked.connect(self.start_analysis)
        self.btn_start.setStyleSheet(
            "font-size: 14pt; border-radius: 8px;")

        self.btn_stop = QPushButton("Durdur")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_analysis)
        self.btn_stop.setStyleSheet(
            "background-color: #8B0000; color: white; font-size: 14pt; border-radius: 8px;")

        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.btn_start)
        btn_layout.addWidget(self.btn_stop)
        btn_layout.addWidget(self.camera_selector)

        layout = QVBoxLayout()
        layout.addWidget(self.title_label)
        layout.addWidget(self.video_label, alignment=Qt.AlignCenter)
        layout.addWidget(self.status_label, alignment=Qt.AlignRight)
        layout.addLayout(btn_layout)
        layout.addWidget(self.result_label)

        self.setLayout(layout)

    def set_status(self, text, color):
        self.status_label.setText(text)
        self.status_label.setStyleSheet(f"font-size: 12pt; color: {color}; background-color: #EEE;")

    def start_analysis(self):
        if self.analysis_thread and self.analysis_thread.isRunning():
            self.show_message("Analiz zaten başlatıldı.")
            return

        cam_index = self.camera_selector.currentIndex()
        self.analysis_thread = LiveAnalysisThread(cam_index)
        self.analysis_thread.frame_signal.connect(self.update_frame)
        self.analysis_thread.result_signal.connect(self.update_result)
        self.analysis_thread.error_signal.connect(self.show_message)
        self.analysis_thread.start()

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.set_status("Çalışıyor", "green")

    def stop_analysis(self):
        if self.analysis_thread:
            self.analysis_thread.stop()
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.set_status("Durdu", "gray")

    def update_frame(self, image):
        self.video_label.setPixmap(QPixmap.fromImage(image))

    def update_result(self, text):
        self.result_label.setText(text)

    def show_message(self, message):
        QMessageBox.warning(self, "Uyarı", message)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    analyzer = LiveVideoAnalyzer()
    analyzer.show()
    sys.exit(app.exec_())
