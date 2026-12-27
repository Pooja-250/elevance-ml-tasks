import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO

model = YOLO("yolov8n.pt")


def is_blue(crop):
    # Check only the centre to leave out the road and surroundings
    h, w = crop.shape[:2]
    centre = crop[h // 4: 3 * h // 4, w // 5: 4 * w // 5]
    if centre.size == 0:
        return False
    hsv = cv2.cvtColor(centre, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([95, 100, 50]), np.array([130, 255, 255]))
    return cv2.countNonZero(mask) / mask.size > 0.20


def detect(image):
    output = image.copy()  # Read colour from the original, draw boxes on a copy
    cars = others = people = 0

    for box in model(image)[0].boxes:
        label = model.names[int(box.cls[0])]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if label == "person":
            people += 1
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        elif label in ("car", "bus", "truck"):
            if label == "car":
                cars += 1
            else:
                others += 1
            blue = is_blue(image[y1:y2, x1:x2])
            colour = (0, 0, 255) if blue else (255, 0, 0)  # Blue vehicle = red box
            cv2.rectangle(output, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(output, "Blue" if blue else "Other", (x1, max(y1 - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)

    return output, cars, others, people


def show(image):
    picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    picture.thumbnail((900, 550))
    photo = ImageTk.PhotoImage(picture)
    image_label.config(image=photo)
    image_label.image = photo


def browse():
    path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png")])
    if not path:
        return
    # imdecode also handles non-English file paths
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        messagebox.showerror("Error", "Could not open the image")
        return
    output, cars, others, people = detect(image)
    show(output)
    result_label.config(text=f"Cars: {cars}   Bus/Truck: {others}   People: {people}")


root = tk.Tk()
root.title("Car Colour Detection System")
root.geometry("950x700")

tk.Label(root, text="Car Colour Detection System", font=("Arial", 18, "bold")).pack(pady=10)
tk.Button(root, text="Browse Image", command=browse, font=("Arial", 12)).pack()
result_label = tk.Label(root, font=("Arial", 14))
result_label.pack(pady=5)
image_label = tk.Label(root)
image_label.pack()

root.mainloop()
