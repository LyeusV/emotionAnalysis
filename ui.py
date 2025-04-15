import sys
import subprocess
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QHBoxLayout, QLabel, QSizePolicy, QFrame, \
    QSpacerItem
from PyQt5.QtGui import QFont
from PyQt5.QtCore import Qt, QSize




class AnalyzerApp(QWidget):
    def __init__(self):
        super().__init__()
        self.initUI()

    def initUI(self):
        mainLayout = QHBoxLayout()
        sidebarLayout = QVBoxLayout()
        buttonLayout = QVBoxLayout()



        self.setStyleSheet("""
            QWidget {
                background-color: #3E1E68;
            }
            QPushButton {
                background-color: #6A0DAD;
                color: white;
                font-size: 16px;
                font-weight: bold;
                border-radius: 12px;
                padding: 12px;
                margin: 8px;
                min-height: 50px;

            }
            QPushButton:hover {
                background-color: #8A2BE2;
            }
            QLabel {
                color: white;
                font-size: 14px;
                padding: 4px;
            }
            QFrame#line {
                background-color: white;
                max-height: 0.001px;
                min-height: 0.001px;
            }
        """)

        # Sidebar Alanı
        # Sidebar (Responsive hale getirildi)
        self.sidebar = QFrame()
        self.sidebar.setMinimumWidth(150)
        self.sidebar.setMaximumWidth(300)
        self.sidebar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.sidebar.setLayout(sidebarLayout)



        # En alta yazı

        label_tubitak = QLabel("Tübitak 2209-A")
        label_tubitak.setAlignment(Qt.AlignCenter)
        label_tubitak.setStyleSheet("font-size: 18px;")  # Burada 18px ayarlandı
        sidebarLayout.addWidget(label_tubitak)
        sidebarLayout.addStretch()


        # Alt hizalama için küçük boşluk + isimler
        sidebarLayout.addStretch(1)
        sidebarLayout.addWidget(QLabel("Ömer Faruk Çağdaş"), alignment=Qt.AlignCenter)
        sidebarLayout.addWidget(QLabel("Emin Mert Doğan"), alignment=Qt.AlignCenter)
        sidebarLayout.addWidget(QLabel("Mehmet Türkkan"), alignment=Qt.AlignCenter)

        # İnce çizgi
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        line.setObjectName("line")
        sidebarLayout.addWidget(line)


        # Butonlar
        buttonLayout.addStretch()
        self.photoButton = QPushButton("📷 Fotoğraf Analiz", self)
        self.videoButton = QPushButton("🎥 Video Analiz", self)
        self.liveButton = QPushButton("🔴 Canlı Analiz", self)

        for btn in [self.photoButton, self.videoButton, self.liveButton]:
            btn.setFont(QFont("Arial", 12))
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            btn.setMinimumSize(QSize(0, 50))
            btn.setMaximumWidth(900)  # 🔧 Maksimum genişlik eklendi



        self.photoButton.clicked.connect(self.openPhotoAnalysis)
        self.videoButton.clicked.connect(self.openVideoAnalysis)
        self.liveButton.clicked.connect(self.openLiveAnalysis)

        buttonLayout.addWidget(self.photoButton)
        buttonLayout.addWidget(self.videoButton)
        buttonLayout.addWidget(self.liveButton)
        buttonLayout.addSpacerItem(QSpacerItem(20, 40, QSizePolicy.Minimum, QSizePolicy.Expanding))

        buttonLayout.setAlignment(Qt.AlignCenter)

        # Ana layouta ekleme (responsive için stretch oranları eklendi)
        mainLayout.addWidget(self.sidebar, stretch=1, alignment=Qt.AlignLeft)  # Sidebar %20 gibi davranır
        mainLayout.addLayout(buttonLayout, stretch=4)  # İçerik alanı %80 gibi davranır


        self.setLayout(mainLayout)
        self.setWindowTitle("Yapay Zeka ile Yüz Analizi")
        self.resize(800, 500)

    def openPhotoAnalysis(self):
        subprocess.run([sys.executable, "photo2.py"])

    def openVideoAnalysis(self):
        subprocess.run([sys.executable, "video2.py"])

    def openLiveAnalysis(self):
        subprocess.run([sys.executable, "live8.py"])


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AnalyzerApp()
    window.show()
    sys.exit(app.exec_())
