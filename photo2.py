import sys
from PyQt5.QtWidgets import QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QFileDialog, QProgressBar, QMessageBox
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap
from deepface import DeepFace


class AnalyzeThread(QThread):
    result_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int)

    def __init__(self, file_path):
        super().__init__()
        self.file_path = file_path

    def run(self):
        try:
            self.progress_signal.emit(10)  # Başlangıçta %10
            # DeepFace analizi
            img_analysis = DeepFace.analyze(self.file_path, actions=['age', 'gender', 'emotion'])

            gender = img_analysis[0]['dominant_gender']
            age = img_analysis[0]['age']
            emotion = img_analysis[0]['dominant_emotion']

            # Çeviriler
            gender_translation = {"Man": "Erkek", "Woman": "Kadın"}
            gender = gender_translation.get(gender, gender)

            emotion_translation = {
                "angry": "Sinirli", "neutral": "Nötr", "sad": "Üzgün", "happy": "Mutlu",
                "fear": "Korkmuş", "disgust": "Tiksinmiş", "surprise": "Şaşırmış"
            }
            emotion = emotion_translation.get(emotion, emotion)

            result = f"Cinsiyet: {gender}\nYaş: {age}\nBaskın Duygu: {emotion}"

            self.progress_signal.emit(100)  # Yükleme tamamlandı
            self.result_signal.emit(result)

        except Exception as e:
            self.error_signal.emit(f"Hata oluştu: {e}")


class SimpleWindow(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Duygu ve Yaş Analiz Uygulaması")
        self.setGeometry(100, 100, 600, 500)
        self.setStyleSheet("background-color: #F5F5FF;")

        self.file_path = None
        self.analyze_thread = None

        # Başlık etiketi
        self.title_label = QLabel("Fotoğraf Yükleyin ve Analiz Edin", self)
        self.title_label.setStyleSheet("font-size: 18pt; font-weight: bold; color: #6A0DAD;")
        self.title_label.setAlignment(Qt.AlignCenter)

        # Resmi gösterecek etiket
        self.img_label = QLabel(self)
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setFixedSize(640, 360)

        # "Fotoğraf Seç" butonu
        self.btn_select = QPushButton("Fotoğraf Seç", self)
        self.btn_select.setStyleSheet(
            "background-color: #6A0DAD; color: white; font-size: 14pt; padding: 10px; border-radius: 8px;")
        self.btn_select.clicked.connect(self.open_file_dialog)

        # "Analiz Et" butonu
        self.btn_analyze = QPushButton("Analiz Et", self)
        self.btn_analyze.setStyleSheet(
            "background-color: #6A0DAD; color: white; font-size: 14pt; padding: 10px; border-radius: 8px;")
        self.btn_analyze.clicked.connect(self.analyze_image)

        # Sonuç etiketi
        self.result_label = QLabel("", self)
        self.result_label.setStyleSheet("font-size: 14pt; color: #6A0DAD; text-align: center;")
        self.result_label.setAlignment(Qt.AlignCenter)

        # Yükleme çubuğu
        self.progress = QProgressBar(self)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)

        # Arayüzü düzenle
        layout = QVBoxLayout()
        layout.addWidget(self.title_label)
        layout.addWidget(self.btn_select)
        layout.addWidget(self.img_label)
        layout.addWidget(self.btn_analyze)
        layout.addWidget(self.result_label)
        layout.addWidget(self.progress)

        self.setLayout(layout)

    def open_file_dialog(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Fotoğraf Seç", "", "Image Files (*.jpg *.jpeg *.png)",
                                                   options=options)

        if file_path:
            self.file_path = file_path
            pixmap = QPixmap(file_path)
            self.img_label.setPixmap(pixmap.scaled(300, 300, Qt.KeepAspectRatio))

    def analyze_image(self):
        if not self.file_path:
            self.show_message("Hata", "Lütfen önce fotoğraf seçin.")
            return

        if self.analyze_thread and self.analyze_thread.isRunning():
            self.show_message("Uyarı", "Analiz zaten yapılıyor, lütfen bekleyin.")
            return

        self.progress.setValue(0)
        self.result_label.setText("Analiz yapılıyor...")

        # Yeni bir thread başlat
        self.analyze_thread = AnalyzeThread(self.file_path)
        self.analyze_thread.result_signal.connect(self.display_result)
        self.analyze_thread.error_signal.connect(self.display_error)
        self.analyze_thread.progress_signal.connect(self.update_progress)
        self.analyze_thread.start()

    def display_result(self, result):
        self.result_label.setText(result)

    def display_error(self, error_message):
        self.result_label.setText(error_message)

    def update_progress(self, value):
        self.progress.setValue(value)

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
