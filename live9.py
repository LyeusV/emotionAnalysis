import cv2
import sys
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QLabel, QMessageBox, QComboBox, QHBoxLayout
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
            analysis = DeepFace.analyze(self.face_image, actions=['age', 'gender', 'emotion'],
                                        enforce_detection=False, detector_backend='opencv')
            if analysis[0]['dominant_gender'] == "Man":
                analysis[0]['dominant_gender'] = "Erkek"
            elif analysis[0]['dominant_gender'] == "Woman":
                analysis[0]['dominant_gender'] = "Kadın"

            emotion_map = {
                "angry": "Sinirli", "happy": "Mutlu", "sad": "Üzgün",
                "surprise": "Şaşkın", "fear": "Korkmuş", "neutral": "Nötr"
            }

            analysis[0]['dominant_emotion'] = emotion_map.get(analysis[0]['dominant_emotion'], "Bilinmiyor")
            result = f"Cinsiyet: {analysis[0]['dominant_gender']}, Yaş: {analysis[0]['age']}, Duygu: {analysis[0]['dominant_emotion']}"
            self.analysis_result_signal.emit(result, self.face_index)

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

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)

            sorted_faces = sorted(faces, key=lambda f: f[0])

            if len(sorted_faces) > 0 and self.frame_count % self.analysis_interval == 0:
                threads = []
                for i, (x, y, w, h) in enumerate(sorted_faces[:4]):
                    face = frame[y:y + h, x:x + w]
                    thread = FaceAnalysisThread(face, i)
                    thread.analysis_result_signal.connect(self.update_face_result)
                    thread.start()
                    threads.append(thread)
                for thread in threads:
                    thread.wait()
                self.update_results_text()
                self.previous_faces = sorted_faces

            for i, (x, y, w, h) in enumerate(self.previous_faces):
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"Yuz {i + 1}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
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
        result_text = ""
        for face_num, result in sorted(self.face_results.items()):
            result_text += f"Yüz {face_num + 1}: {result}\n"
        self.result_signal.emit(result_text)


class LiveVideoAnalyzer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Canlı Yüz Analizi")
        self.setGeometry(100, 100, 700, 600)

        self.analysis_thread = None

        self.title_label = QLabel("Canlı Video Analizi")
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet("font-size: 20pt; font-weight: bold;")

        self.video_label = QLabel()
        self.video_label.setFixedSize(640, 480)
        self.video_label.setStyleSheet("border: 2px solid #888;")
        self.video_label.setAlignment(Qt.AlignCenter)

        self.result_label = QLabel("Analiz Sonuçları")
        self.result_label.setWordWrap(True)
        self.result_label.setStyleSheet("font-size: 12pt; background-color: #EEE; padding: 8px; border-radius: 6px;")

        self.status_label = QLabel("Durdu")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setFixedHeight(30)
        self.status_label.setStyleSheet("font-size: 12pt; color: gray; background-color: #EEE; border-radius: 6px;")

        self.camera_selector = QComboBox()
        self.camera_selector.addItems(["Kamera 0", "Kamera 1"])
        self.camera_selector.setStyleSheet("padding: 5px; font-size: 11pt;")

        self.btn_start = QPushButton("Başlat")
        self.btn_start.clicked.connect(self.start_analysis)

        self.btn_stop = QPushButton("Durdur")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_analysis)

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

    def start_analysis(self):
        if self.analysis_thread and self.analysis_thread.isRunning():
            self.show_message("Zaten çalışıyor.")
            return
        cam_index = self.camera_selector.currentIndex()
        self.analysis_thread = LiveAnalysisThread(cam_index)
        self.analysis_thread.frame_signal.connect(self.update_frame)
        self.analysis_thread.result_signal.connect(self.update_result)
        self.analysis_thread.error_signal.connect(self.show_message)
        self.analysis_thread.start()

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.status_label.setText("Çalışıyor")
        self.status_label.setStyleSheet("font-size: 12pt; color: green; background-color: #E0FFE0; border-radius: 6px;")

    def stop_analysis(self):
        if self.analysis_thread:
            self.analysis_thread.stop()
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.status_label.setText("Durdu")
        self.status_label.setStyleSheet("font-size: 12pt; color: gray; background-color: #EEE; border-radius: 6px;")

    def update_frame(self, image):
        self.video_label.setPixmap(QPixmap.fromImage(image))

    def update_result(self, text):
        self.result_label.setText(text)

    def show_message(self, message):
        QMessageBox.warning(self, "Uyarı", message)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = LiveVideoAnalyzer()
    win.show()
    sys.exit(app.exec_())
