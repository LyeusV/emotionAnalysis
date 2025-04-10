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
                padding: 6px;
            }
        """)

        # Sidebar Alanı
        self.sidebar = QFrame()
        self.sidebar.setFixedWidth(180)
        self.sidebar.setLayout(sidebarLayout)
        sidebarLayout.addWidget(QLabel("📌 Not 1"))
        sidebarLayout.addWidget(QLabel("📌 Not 2"))
        sidebarLayout.addWidget(QLabel("📌 Not 3"))
        sidebarLayout.addStretch()

        # Butonlar
        self.photoButton = QPushButton("📷 Fotoğraf Analiz", self)
        self.videoButton = QPushButton("🎥 Video Analiz", self)
        self.liveButton = QPushButton("🔴 Canlı Analiz", self)

        self.photoButton.setFont(QFont("Arial", 12))
        self.videoButton.setFont(QFont("Arial", 12))
        self.liveButton.setFont(QFont("Arial", 12))

        self.photoButton.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.videoButton.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.liveButton.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Buton yüksekliklerini otomatik ayarla
        self.photoButton.setMinimumSize(QSize(0, 50))
        self.videoButton.setMinimumSize(QSize(0, 50))
        self.liveButton.setMinimumSize(QSize(0, 50))

        # Fotoğraf butonuna tıklanınca photo.py dosyasını çalıştır
        self.photoButton.clicked.connect(self.openPhotoAnalysis)
        self.videoButton.clicked.connect(self.openVideoAnalysis)
        self.liveButton.clicked.connect(self.openLiveAnalysis)

        buttonLayout.addWidget(self.photoButton)
        buttonLayout.addWidget(self.videoButton)
        buttonLayout.addWidget(self.liveButton)
        buttonLayout.addSpacerItem(QSpacerItem(20, 40, QSizePolicy.Minimum, QSizePolicy.Expanding))

        # Ana layouta ekleme
        mainLayout.addWidget(self.sidebar)
        mainLayout.addLayout(buttonLayout)

        self.setLayout(mainLayout)
        self.setWindowTitle("Analiz Uygulaması")
        self.resize(800, 500)

    def openPhotoAnalysis(self):
        subprocess.run([sys.executable, "photo2.py"])

    def openVideoAnalysis(self):
        subprocess.run([sys.executable, "video2.py"])

    def openLiveAnalysis(self):
        subprocess.run([sys.executable, "live7.py"])


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AnalyzerApp()
    window.show()
    sys.exit(app.exec_())
