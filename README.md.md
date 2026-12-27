# Computer Vision Projects

Two desktop applications built with Python and Tkinter.

## 1. Car Colour Detection

Detects vehicles and people in a traffic image with a pretrained YOLOv8 model. Blue vehicles (found with an HSV colour filter) get a red box, other vehicles get a blue box, and people get a green box. The app shows the counts.

### Run (Anaconda Prompt)

```bash
cd path\to\elevance-ml-tasks\01-car-colour-detection
pip install ultralytics opencv-python pillow numpy
python car_app.py
```

Click **Browse Image** and select a traffic photo. `yolov8n.pt` downloads automatically on the first run.

**Limitation:** colour detection can be wrong for small, distant or shadowed vehicles.

![Car detection output](01-car-colour-detection/screenshots/car-output.png)

## 2. Sign Language Detection (A–Z)

Recognises A–Z hand signs from an image or webcam, using MediaPipe hand landmarks and a Random Forest classifier. Predictions work only from 6 PM to 10 PM.

### Setup (first time only)

```bash
conda create -n sign python=3.10 -y
conda activate sign
python -m pip install mediapipe==0.10.21 scikit-learn pillow
```

### Train the model (first time only)

The model and dataset are not included. Download an ASL alphabet image dataset with one folder per letter, then set `DATASET` in `train_sign.py` to its location.

```bash
conda activate sign
cd path\to\elevance-ml-tasks\02-sign-language-detection
python train_sign.py
```

This creates `sign_model_v2.pkl`.

### Run

```bash
conda activate sign
cd path\to\elevance-ml-tasks\02-sign-language-detection
python sign_app.py
```

Click **Upload Image** or **Start Webcam**.

### Results

94% accuracy on 1,015 test images from the dataset (9,038 training samples). Webcam accuracy can be lower.

**Limitations:** J and Z involve movement, but the app reads single frames. Word recognition is not added yet.

![Sign J](02-sign-language-detection/screenshots/sign-j.png)
![Sign B](02-sign-language-detection/screenshots/sign-b.png)

## Note

Built with help from an AI assistant.
