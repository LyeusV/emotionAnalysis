import cv2
import sys
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QLabel, QFileDialog
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from deepface import DeepFace


class VideoAnalysisThread(QThread):
    frame_signal = pyqtSignal(QImage)
    result_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(self, video_path):
        super().__init__()
        self.video_path = video_path
        self.running = True

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.error_signal.emit("Videoyu açarken hata oluştu.")
            return

        while self.running:
            ret, frame = cap.read()
            if not ret:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.frame_signal.emit(qt_image)

            try:
                analysis = DeepFace.analyze(frame, actions=['age', 'gender', 'emotion'])
                result = f"Cinsiyet: {analysis[0]['dominant_gender']}, Yaş: {analysis[0]['age']}, Duygu: {analysis[0]['dominant_emotion']}"
                self.result_signal.emit(result)
            except Exception as e:
                self.error_signal.emit(f"Analiz hatası: {e}")
                break

        cap.release()

    def stop(self):
        self.running = False
        self.quit()
        self.wait()


class VideoAnalyzer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Video Analizi")
        self.setGeometry(100, 100, 700, 600)
        self.setStyleSheet("background-color: #F5F5FF;")
        self.video_path = None
        self.analysis_thread = None

        self.label = QLabel("Video seç ve analiz et", self)
        self.label.setStyleSheet("font-size: 18pt; font-weight: bold; color: #6A0DAD;")
        self.label.setAlignment(Qt.AlignCenter)

        self.video_label = QLabel(self)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setFixedSize(500, 350)
        self.video_label.setStyleSheet("border: 2px dashed #6A0DAD;")

        self.btn_select = QPushButton("Video Seç", self)
        self.btn_select.setStyleSheet(
            "background-color: #6A0DAD; color: white; font-size: 14pt; padding: 10px; border-radius: 8px;")
        self.btn_select.clicked.connect(self.open_file_dialog)

        self.btn_analyze = QPushButton("Analiz Et", self)
        self.btn_analyze.setStyleSheet(
            "background-color: #6A0DAD; color: white; font-size: 14pt; padding: 10px; border-radius: 8px;")
        self.btn_analyze.clicked.connect(self.start_analysis)

        self.result_label = QLabel("", self)
        self.result_label.setStyleSheet("font-size: 14pt; color: #6A0DAD;")
        self.result_label.setAlignment(Qt.AlignCenter)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.video_label)
        layout.addWidget(self.btn_select)
        layout.addWidget(self.btn_analyze)
        layout.addWidget(self.result_label)
        self.setLayout(layout)

    def open_file_dialog(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Video Seç", "", "Video Files (*.mp4 *.avi *.mov)")
        if file_path:
            self.video_path = file_path

    def start_analysis(self):
        if not self.video_path:
            self.result_label.setText("Lütfen önce video seçin.")
            return

        self.analysis_thread = VideoAnalysisThread(self.video_path)
        self.analysis_thread.frame_signal.connect(self.update_frame)
        self.analysis_thread.result_signal.connect(self.update_result)
        self.analysis_thread.error_signal.connect(self.show_error)
        self.analysis_thread.start()

    def update_frame(self, image):
        pixmap = QPixmap.fromImage(image)
        self.video_label.setPixmap(pixmap)

    def update_result(self, result):
        self.result_label.setText(result)

    def show_error(self, error_message):
        self.result_label.setText(error_message)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = VideoAnalyzer()
    window.show()
    sys.exit(app.exec_())
