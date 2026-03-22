import tkinter as tk
import os
import sys

def start_detection():
    os.system(f"{sys.executable} brain_tumor_eye_ml.py")

window = tk.Tk()
window.title("Brain Tumor Detection System")
window.geometry("400x250")

tk.Label(window,
text="Brain Tumor Detection Using Eye Movement",
font=("Arial",14)).pack(pady=30)

tk.Button(window,
text="Start Webcam Detection",
command=start_detection,
width=25,height=2).pack()

tk.Button(window,
text="Exit",
command=window.quit,
width=25,height=2).pack(pady=15)

window.mainloop()