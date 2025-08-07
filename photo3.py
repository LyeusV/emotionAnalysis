import sys
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QFileDialog,
    QProgressBar, QMessageBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen, QFont
from deepface import DeepFace
import cv2
import numpy as np


class AnalyzeThread(QThread):
    #result_signal = pyqtSignal(str)
    result_signal = pyqtSignal(list)

    error_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int)
    image_with_boxes_signal = pyqtSignal(QPixmap)

    def __init__(self, file_path):
        super().__init__()
        self.file_path = file_path


    def run(self):
        try:
            self.progress_signal.emit(10)

            faces_analysis = DeepFace.analyze(
                img_path=self.file_path,
                actions=['age', 'gender', 'emotion'],
                enforce_detection=True,
                detector_backend='retinaface'  # retinaface is testing;  detector_backend='opencv',

            )

            if isinstance(faces_analysis, dict):
                faces_analysis = [faces_analysis]

            faces_analysis.sort(key=lambda face: face.get('region', {}).get('x', 0))

            gender_translation = {"Man": "Erkek", "Woman": "Kadın"}
            emotion_translation = {
                "angry": "Sinirli", "neutral": "Nötr", "sad": "Üzgün", "happy": "Mutlu",
                "fear": "Korkmuş", "disgust": "Tiksinmiş", "surprise": "Şaşırmış"
            }

            results = []
            for i, face in enumerate(faces_analysis, 1):
                gender = gender_translation.get(face['dominant_gender'], face['dominant_gender'])
                age = face['age']
                emotion = emotion_translation.get(face['dominant_emotion'], face['dominant_emotion'])
                results.append({
                    'index': i,
                    'gender': gender,
                    'age': age,
                    'emotion': emotion,
                    'region': face.get('region', {})
                })

            # Resmi OpenCV ile yükle
            img_cv = cv2.imread(self.file_path)
            if img_cv is None:
                raise ValueError("Resim dosyası açılamadı.")

            img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)

            for face in results:
                region = face['region']
                x, y = region.get('x', 0), region.get('y', 0)
                w, h = region.get('w', 0), region.get('h', 0)

                cv2.rectangle(img_rgb, (x, y), (x + w, y + h), (0, 255, 0), 2)

                font_scale = 0.8
                thickness = 2
                text = str(face['index'])
                (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                                                                      thickness)
                cv2.rectangle(img_rgb, (x, y - text_height - baseline), (x + text_width, y), (0, 255, 0), -1)
                cv2.putText(img_rgb, text, (x, y - baseline), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0),
                            thickness, cv2.LINE_AA)

            height, width, channel = img_rgb.shape
            bytes_per_line = 3 * width
            q_img = QImage(img_rgb.data, width, height, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img)

            self.progress_signal.emit(100)
            self.result_signal.emit(results)  # Listeyi yolluyoruz
            self.image_with_boxes_signal.emit(pixmap)

        except Exception as e:
            self.error_signal.emit(f"Hata oluştu: {e}")




class SimpleWindow(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Duygu, Yaş ve Cinsiyet Analizi - Fotoğraf")
        self.setGeometry(100, 100, 650, 650)
        self.setStyleSheet("background-color: #F5F5FF;")

        self.file_path = None
        self.analyze_thread = None

        self.title_label = QLabel("Fotoğraf Yükleyin ve Analiz Edin", self)
        self.title_label.setStyleSheet("font-size: 18pt; font-weight: bold; color: #6A0DAD;")
        self.title_label.setAlignment(Qt.AlignCenter)

        self.img_label = QLabel(self)
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setFixedSize(640, 360)
        self.img_label.setStyleSheet("border: 1px solid #6A0DAD; background-color: white;")

        self.btn_select = QPushButton("Fotoğraf Seç", self)
        self.btn_select.setStyleSheet(
            "background-color: #6A0DAD; color: white; font-size: 14pt; padding: 10px; border-radius: 8px;")
        self.btn_select.clicked.connect(self.open_file_dialog)

        self.btn_analyze = QPushButton("Analiz Et", self)
        self.btn_analyze.setStyleSheet(
            "background-color: #6A0DAD; color: white; font-size: 14pt; padding: 10px; border-radius: 8px;")
        self.btn_analyze.clicked.connect(self.analyze_image)

        self.result_label = QLabel("", self)
        self.result_label.setStyleSheet("font-size: 14pt; color: #6A0DAD;")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setWordWrap(True)

        self.progress = QProgressBar(self)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)

        layout = QVBoxLayout()
        layout.addWidget(self.title_label)
        layout.addWidget(self.img_label, alignment=Qt.AlignCenter)
        layout.addWidget(self.btn_select)
        layout.addWidget(self.btn_analyze)
        layout.addWidget(self.result_label)
        layout.addWidget(self.progress)

        self.setLayout(layout)

    def open_file_dialog(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Fotoğraf Seç", "", "Image Files (*.jpg *.jpeg *.png)", options=options
        )
        if file_path:
            self.file_path = file_path
            pixmap = QPixmap(file_path)
            self.img_label.setPixmap(pixmap.scaled(self.img_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
            self.result_label.setText("")
            self.progress.setValue(0)

    def analyze_image(self):
        if not self.file_path:
            self.show_message("Hata", "Lütfen önce fotoğraf seçin.")
            return

        if self.analyze_thread and self.analyze_thread.isRunning():
            self.show_message("Uyarı", "Analiz zaten yapılıyor, lütfen bekleyin.")
            return

        self.progress.setValue(0)
        self.result_label.setText("Analiz yapılıyor...")

        self.analyze_thread = AnalyzeThread(self.file_path)
        self.analyze_thread.result_signal.connect(self.display_result)
        self.analyze_thread.error_signal.connect(self.display_error)
        self.analyze_thread.progress_signal.connect(self.update_progress)
        self.analyze_thread.image_with_boxes_signal.connect(self.display_image_with_boxes)
        self.analyze_thread.start()

    def display_result(self, results):
        lines = []
        for idx, res in enumerate(results, 1):
            line = (f"Yüz {idx}: "
                    f"Cinsiyet: {res['gender']}  |  "
                    f"Yaş: {res['age']}  |  "
                    f"Baskın Duygu: {res['emotion']}")
            lines.append(line)
        full_text = "\n".join(lines)
        self.result_label.setText(full_text)

    def display_error(self, error_message):
        self.result_label.setText(error_message)

    def update_progress(self, value):
        self.progress.setValue(value)

    def display_image_with_boxes(self, pixmap):
        self.img_label.setPixmap(pixmap.scaled(self.img_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def show_message(self, title, message):
        msg_box = QMessageBox()
        msg_box.setIcon(QMessageBox.Information)
        msg_box.setWindowTitle(title)
        msg_box.setText(message)
        msg_box.exec_()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SimpleWindow()
    window.show()
    sys.exit(app.exec_())
