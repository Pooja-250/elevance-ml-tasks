import os
import pickle
import string

import cv2
import mediapipe as mp
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

DATASET = r"C:\Users\hp\Downloads\archive (1)\asl_alphabet_train\asl_alphabet_train"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sign_model_v2.pkl")


def normalize(hand, width, height):
    # Move the wrist to (0,0,0) and scale by hand size
    points = np.array([(p.x * width, p.y * height, p.z * width) for p in hand.landmark])
    points -= points[0]
    return (points / (np.abs(points).max() or 1)).flatten()


X_train, y_train, X_test, y_test = [], [], [], []

with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1) as hands:
    for letter in string.ascii_uppercase:
        folder = os.path.join(DATASET, letter)
        # Numeric order: A1, A2, A3 ...
        names = sorted(os.listdir(folder), key=lambda n: (len(n), n))
        cut = int(len(names) * 0.8)
        # Train on the first 80%, test on the last 20%
        for part, X, y, count in ((names[:cut], X_train, y_train, 400),
                                  (names[cut:], X_test, y_test, 100)):
            for name in part[::max(1, len(part) // count)]:
                image = cv2.imread(os.path.join(folder, name))
                if image is None:
                    continue
                result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                if result.multi_hand_landmarks:
                    h, w = image.shape[:2]
                    X.append(normalize(result.multi_hand_landmarks[0], w, h))
                    y.append(letter)
        print("Done:", letter)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
predicted = model.predict(X_test)

print("Train samples:", len(X_train), " Test samples:", len(X_test))
print("Test accuracy:", round(accuracy_score(y_test, predicted), 4))
print(classification_report(y_test, predicted))

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)
print("Saved:", MODEL_PATH)
