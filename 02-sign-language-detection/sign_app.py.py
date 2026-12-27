import os
import pickle
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageTk

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sign_model_v2.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
image_hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1)
video_hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
camera = None


def is_active():
    if 18 <= datetime.now().hour < 22:
        return True
    messagebox.showwarning("Time Restriction", "The system works only between 6 PM and 10 PM")
    return False


def predict(image, hands):
    results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not results.multi_hand_landmarks:
        return "No hand detected"
    hand = results.multi_hand_landmarks[0]
    # Same normalisation as in training (train_sign.py)
    h, w = image.shape[:2]
    points = np.array([(p.x * w, p.y * h, p.z * w) for p in hand.landmark])
    points -= points[0]
    features = (points / (np.abs(points).max() or 1)).flatten()
    mp_draw.draw_landmarks(image, hand, mp_hands.HAND_CONNECTIONS)
    return str(model.predict([features])[0])


def show(image, text):
    picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    picture.thumbnail((700, 450))
    photo = ImageTk.PhotoImage(picture)
    image_label.config(image=photo)
    image_label.image = photo
    result_label.config(text=f"Prediction: {text}")


def stop_webcam():
    global camera
    if camera is not None:
        camera.release()
        camera = None


def upload_image():
    if not is_active():
        return
    stop_webcam()
    path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png")])
    if not path:
        return
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        messagebox.showerror("Error", "Could not open the image")
        return
    text = predict(image, image_hands)
    show(image, text)


def update_frame(current):
    if camera is not current:  # Webcam was stopped or restarted
        return
    if not is_active():
        stop_webcam()
        return
    ok, frame = current.read()
    if not ok:
        stop_webcam()
        messagebox.showerror("Error", "Could not read a frame from the webcam")
        return
    # Frame is not flipped, so it matches the training images
    text = predict(frame, video_hands)
    show(frame, text)
    root.after(30, update_frame, current)


def start_webcam():
    global camera
    if camera is not None or not is_active():
        return
    camera = cv2.VideoCapture(0)
    update_frame(camera)


def close():
    stop_webcam()
    root.destroy()


root = tk.Tk()
root.title("Sign Language Detection System")
root.geometry("800x700")

tk.Label(root, text="Sign Language Detection System", font=("Arial", 18, "bold")).pack(pady=10)
for label, action in (("Upload Image", upload_image),
                      ("Start Webcam", start_webcam),
                      ("Stop Webcam", stop_webcam)):
    tk.Button(root, text=label, command=action, width=20).pack(pady=3)
result_label = tk.Label(root, text="Prediction: ", font=("Arial", 16))
result_label.pack(pady=5)
image_label = tk.Label(root)
image_label.pack()

root.protocol("WM_DELETE_WINDOW", close)
root.mainloop()
