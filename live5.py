import cv2
import sys
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QLabel, QMessageBox
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from deepface import DeepFace
import time


class LiveAnalysisThread(QThread):
    frame_signal = pyqtSignal(QImage)
    result_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.running = False
        self.cap = None

    def run(self):
        self.running = True
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.error_signal.emit("Kamera açılırken hata oluştu.")
            return

        # Yüz algılama için haarcascade
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        # Performansı artırmak için düşük çözünürlük kullanımı
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        analyzed_faces = []  # Analiz sonuçlarını saklamak için
        face_counter = 0
        last_analysis_time = time.time()  # Analiz sıklığını kontrol etmek için

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            # Yüz tespiti için gri resim oluşturuluyor
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

            if len(faces) > 0:
                analyzed_faces.clear()  # Önceki yüz analizlerini temizleyelim
                for i, (x, y, w, h) in enumerate(faces):
                    # Yüzün etrafına kare çizelim
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, f"Yüz {i+1}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

                    # Yüz için DeepFace analizi sadece 2 saniyede bir yapılacak
                    if time.time() - last_analysis_time > 2:  # 2 saniyede bir analiz yap
                        face = frame[y:y + h, x:x + w]
                        try:
                            analysis = DeepFace.analyze(face, actions=['age', 'gender', 'emotion'], enforce_detection=False)
                            result = f"Yüz {i + 1}: Cinsiyet: {analysis[0]['dominant_gender']}, Yaş: {analysis[0]['age']}, Duygu: {analysis[0]['dominant_emotion']}"
                            analyzed_faces.append(result)
                            last_analysis_time = time.time()  # Analiz zamanını güncelle
                        except Exception as e:
                            analyzed_faces.append(f"Analiz hatası: {e}")

            # Sadece en son kareyi göstermek için
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.frame_signal.emit(qt_image)

            if analyzed_faces:
                self.result_signal.emit("\n".join(analyzed_faces))

        self.cap.release()

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.quit()
        self.wait()


class LiveVideoAnalyzer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Canlı Video Analizi")
        self.setGeometry(100, 100, 600, 500)
        self.setStyleSheet("background-color: #F5F5FF;")

        self.analysis_thread = None

        self.title_label = QLabel("Canlı Video Analizi", self)
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet("font-size: 18pt; font-weight: bold; color: #6A0DAD;")

        self.video_label = QLabel(self)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setFixedSize(640, 360)
        self.video_label.setStyleSheet("border: 2px dashed #6A0DAD;")

        self.btn_start = QPushButton("Analizi Başlat", self)
        self.btn_start.setStyleSheet(
            "background-color: #6A0DAD; color: white; font-size: 14pt; padding: 10px; border-radius: 8px;")
        self.btn_start.clicked.connect(self.start_analysis)

        self.btn_stop = QPushButton("Durdur", self)
        self.btn_stop.setStyleSheet(
            "background-color: #8B0000; color: white; font-size: 14pt; padding: 10px; border-radius: 8px;")
        self.btn_stop.clicked.connect(self.stop_analysis)
        self.btn_stop.setEnabled(False)

        self.result_label = QLabel("", self)
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet("font-size: 14pt; color: #6A0DAD;")

        layout = QVBoxLayout()
        layout.addWidget(self.title_label)
        layout.addWidget(self.video_label)
        layout.addWidget(self.btn_start)
        layout.addWidget(self.btn_stop)
        layout.addWidget(self.result_label)
        self.setLayout(layout)

    def start_analysis(self):
        if self.analysis_thread and self.analysis_thread.isRunning():
            self.show_message("Uyarı", "Analiz zaten yapılıyor.")
            return

        self.analysis_thread = LiveAnalysisThread()
        self.analysis_thread.frame_signal.connect(self.update_frame)
        self.analysis_thread.result_signal.connect(self.update_result)
        self.analysis_thread.error_signal.connect(self.show_error)
        self.analysis_thread.start()
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)

    def stop_analysis(self):
        if self.analysis_thread:
            self.analysis_thread.stop()
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def update_frame(self, image):
        pixmap = QPixmap.fromImage(image)
        self.video_label.setPixmap(pixmap)

    def update_result(self, result):
        self.result_label.setText(result)

    def show_error(self, error_message):
        self.result_label.setText(error_message)

    def show_message(self, title, message):
        msg_box = QMessageBox()
        msg_box.setIcon(QMessageBox.Information)
        msg_box.setWindowTitle(title)
        msg_box.setText(message)
        msg_box.exec_()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = LiveVideoAnalyzer()
    window.show()
    sys.exit(app.exec_())
