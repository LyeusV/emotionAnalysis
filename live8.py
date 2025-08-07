import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import sys
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QLabel, QMessageBox, QHBoxLayout, QComboBox
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QThread, pyqtSignal


from deepface import DeepFace
import time


class FaceAnalysisThread(QThread):
    analysis_result_signal = pyqtSignal(str, int)


    def __init__(self, face_image, face_index):
        super().__init__()
        self.thread_pool = ThreadPoolExecutor(max_workers=4)  # Maks 4 paralel işlem

        self.face_image = face_image
        self.face_index = face_index


    def run(self):
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # GPU 0'ı kullan for optimization GPU

            analysis = DeepFace.analyze(self.face_image, actions=['age', 'gender', 'emotion'],
                                        enforce_detection=False, detector_backend='opencv')
            if (analysis[0]['dominant_gender'] == "Man"):
                analysis[0]['dominant_gender'] = "Erkek"
            elif(analysis[0]['dominant_gender'] == "Woman"):
                analysis[0]['dominant_gender'] = "Kadın"


            def switch_case(emotion):
                match emotion:
                    case "angry":
                        return "Sinirli"
                    case "happy":
                        return "Mutlu"
                    case "sad":
                        return "Üzgün"
                    case "surprise":
                        return "Şaşkın"
                    case "fear":
                        return "Korkmuş"
                    case "neutral":
                        return "Nötr"


            analysis[0]['dominant_emotion'] = switch_case(analysis[0]['dominant_emotion'])



            result = f"Cinsiyet: {analysis[0]['dominant_gender']}, Yaş: {analysis[0]['age']}, Duygu: {analysis[0]['dominant_emotion']}"
            self.analysis_result_signal.emit(result, self.face_index)

        except Exception as e:
            self.analysis_result_signal.emit(f"Analiz hatası: {e}", self.face_index)


class LiveAnalysisThread(QThread):
    frame_signal = pyqtSignal(QImage)
    result_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.running = False
        self.cap = None
        self.previous_faces = []
        self.analysis_interval = 5
        self.frame_count = 0
        self.face_results = {}
        self.last_frame = None
        self.last_detected_faces = []  # Son algılanan yüzleri sakla

    def run(self):
        self.running = True
        self.cap = cv2.VideoCapture(0) # Harici kamera için (1, cv2.CAP_DSHOW) default (0)
        if not self.cap.isOpened():
            self.error_signal.emit("Kamera açılırken hata oluştu.")
            return

        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            #time.sleep(0.1) # for optimization 33fps limiter
            frame = cv2.flip(frame, 1)  # Aynalama işlemi

            self.last_frame = frame.copy()

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

            # Yüzlerin x koordinatına göre sıralanması
            sorted_faces = sorted(faces, key=lambda face: face[0])

            if len(sorted_faces) > 0 and self.frame_count % self.analysis_interval == 0: # for optimization limiter default 0
                detected_faces = []
                threads = []
                for i, (x, y, w, h) in enumerate(sorted_faces[:4]): # Yüz algılayabilme sınırı ort 4 default sonsuz
                    detected_faces.append((x, y, w, h))
                    face = frame[y:y + h, x:x + w]
                    thread = FaceAnalysisThread(face, i)
                    thread.analysis_result_signal.connect(self.update_face_result)
                    threads.append(thread)
                    thread.start()

                for face_num in list(self.face_results.keys()):
                    if face_num not in [i for i, _, _, _ in sorted_faces]:
                        del self.face_results[face_num]

                self.previous_faces = detected_faces

                for thread in threads:
                    thread.wait()

                self.update_results_text()

            # Kareleri sadece yüz algılandığında çiz
            if len(self.previous_faces) > 0:
                for i, (x, y, w, h) in enumerate(self.previous_faces):
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, f"{i + 1}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888) # copy for optimization
            self.frame_signal.emit(qt_image)

            self.frame_count += 1

        self.cap.release()

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.quit()
        self.wait()
        self.show_last_frame() # Son kareyi göster

    def update_face_result(self, result, face_index):
        self.face_results[face_index] = result
        self.update_results_text()

    def update_results_text(self):
        result_text = ""
        for face_num, result in sorted(self.face_results.items()):
            result_text += f"Yüz {face_num + 1}: {result}\n"
        self.result_signal.emit(result_text)

    def show_last_frame(self):
        if self.last_frame is not None:
            rgb_frame = cv2.cvtColor(self.last_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.frame_signal.emit(qt_image)




class LiveVideoAnalyzer(QWidget):

    def __init__(self):

        super().__init__()
        self.setWindowTitle("Canlı Video Analizi")
        self.setGeometry(100, 100, 750, 500)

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

        self.title_label = QLabel("Canlı Video Analizi", self)
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet("font-size: 18pt; font-weight: bold; color: #6A0DAD;")

        self.video_label = QLabel(self)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setFixedSize(640, 360)#
        self.video_label.setStyleSheet("border: 2px dashed #6A0DAD; margin-bottom:20px; border-radius:8px;")

        self.btn_start = QPushButton("Analizi Başlat", self)
        self.btn_start.setStyleSheet(
            "background-color: #6A0DAD; color: white; font-size: 14pt; padding: 10px; border-radius: 8px;")
        self.btn_start.clicked.connect(self.start_analysis)

        self.btn_stop = QPushButton("Durdur", self)
        self.btn_stop.setStyleSheet(
            "background-color: #8B0000; color: white; font-size: 14pt; padding: 10px; border-radius: 8px;")
        self.btn_stop.clicked.connect(self.stop_analysis)
        self.btn_stop.setEnabled(False)


        # Kamera seçimi
        camera_layout = QHBoxLayout()
        camera_layout.addWidget(QLabel("Kamera Seçin:"))

        self.camera_selector = QComboBox()
        self.camera_selector.addItems(self.available_cameras)
        self.camera_selector.setStyleSheet("padding: 5px; font-size: 11pt;")



        self.result_label = QLabel("Analiz Sonuçları", self)
        self.result_label.setAlignment(Qt.AlignTop)
        self.result_label.setStyleSheet("font-size: 14pt; color: #6A0DAD;")



        layout = QVBoxLayout()
        layout.addWidget(self.title_label, alignment=Qt.AlignCenter)

        # Analiz sonuçlarını video üstüne yerleştirmek için
        self.result_label.setWordWrap(True)
        self.result_label.setFixedHeight(100)  # 5-6 satıra yetecek yükseklik
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet(
            #"font-size: 14pt; color: #6A0DAD; background-color: #EFEFFF; padding: 8px; border-radius: 6px;")
            "color: #6A0DAD; border: 1px solid #ccc; border-radius: 8px; padding: 8px; font-size: 14pt; margin: 0px 40px 0px 40px")

        layout.addWidget(self.result_label)



        # Video etiketi ortalanmış şekilde eklendi
        layout.addWidget(self.video_label, alignment=Qt.AlignCenter)


        # Durum etiketi (sağ üstte)
        self.status_label = QLabel("Durdu", self)
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet(
            "font-size: 12pt; color: gray; padding: 4px; background-color: #EEE; border-radius: 6px;"
        )
        self.status_label.setFixedWidth(100)
        self.status_label.setFixedHeight(30)
        layout.addWidget(self.status_label, alignment=Qt.AlignRight)

        # Butonlar
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.btn_start)
        button_layout.addWidget(self.btn_stop)
        button_layout.addWidget(self.camera_selector)
        layout.addLayout(button_layout)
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

        self.status_label.setText("Çalışıyor")
        self.status_label.setStyleSheet(
            "font-size: 12pt; color: green; padding: 4px; background-color: #E0FFE0; border-radius: 6px;"
        )

    def stop_analysis(self):
        if self.analysis_thread:
            self.analysis_thread.stop()
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)

        self.status_label.setText("Durdu")
        self.status_label.setStyleSheet(
            "font-size: 12pt; color: red; padding: 4px; background-color: #FFE0E0; border-radius: 6px;"
        )

        self.result_label.setText("Analiz Sonuçları")

    def update_frame(self, image):
        self.video_label.setPixmap(QPixmap.fromImage(image))

    def update_result(self, result):
        self.result_label.setText(result)

    def show_error(self, message):
        self.show_message("Hata", message)

    def show_message(self, title, message):
        msg_box = QMessageBox()
        msg_box.setIcon(QMessageBox.Critical)
        msg_box.setWindowTitle(title)
        msg_box.setText(message)
        msg_box.exec_()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = LiveVideoAnalyzer()
    window.show()
    sys.exit(app.exec_())
