from cProfile import label
from contextlib import nullcontext
from tkinter import *
#from tkinter.tix import IMAGE

import deepface
from PIL import ImageTk, Image

from tkinter import filedialog
import cv2
import matplotlib.pyplot as plt
import cmake
import dlib
import pandas as pd
from deepface import DeepFace
import cv2
import matplotlib.pyplot as pltFFF
import tensorflow as tf
from matplotlib.pyplot import margins
#from tests.overlay import img_path
from tqdm import tqdm
import gdown
import psycopg2
import json

#import sys
#sys.path.append('deepface/')

#from deepface import DeepFace

root = Tk()
root.title("Duygu Analizi | ©2024 Tubitak")
root.geometry('800x800')


def open_image():
    global img_path, img, img_label
    img_path = filedialog.askopenfilename(initialdir="/home/slyeus/try",
                                          title="Select Image",
                                          filetypes=(("Image files", "*.jpg *.jpeg *.png"), ("All files", "*.*")))
    img = Image.open(img_path)
    img = img.resize((200,200))
    img = ImageTk.PhotoImage(img)
    img_label.configure(image=img)
    img_label.image = img



def analyze_images():

    if img_path is None:
        print("Please select both image first.")
        return

    img_analysis = deepface.DeepFace.analyze(img_path, actions=['age', 'gender', 'emotion'])
    gender = img_analysis[0]['dominant_gender']
    age = img_analysis[0]['age']
    emotion = img_analysis[0]['dominant_emotion']

    if gender == "Man":
        gender = "Erkek"
    if gender == "Woman":
        gender = "Kadın"

    if emotion == "angry":
        emotion = "Sinirli"
    if emotion == "neutral":
        emotion = "Nötr"
    if emotion == "sad":
        emotion = "Üzgün"
    if emotion == "happy":
        emotion = "Mutlu"

    result = f"\nCinsiyet: {gender}\nYaş: {age}\nBaskın Duygu: {emotion}"


    result_label = Label(root,text=result,font=("Arial", 15))
    result_label.pack()



# Frame 1 - Fotoğraf
frame1 = Frame(root, padx=20, pady=20)
frame1.pack()

btn_first_image = Button(frame1, text="Fotoğraf Seç", command=open_image)
btn_first_image.pack(side=LEFT)

img_label = Label(frame1)
img_label.pack(side=LEFT)


# Analiz Butonu
btn_analyze = Button(root, text="Analiz Et", command=analyze_images)
btn_analyze.pack()

root.mainloop()






