import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data = pd.read_csv("eye_movement_dataset.csv")
data.columns = data.columns.str.strip()

# Features and label
X = data[["blink_rate","pupil_size","eye_movement"]]
y = data["tumor"]

# Train Random Forest model
model = RandomForestClassifier(n_estimators=100)
model.fit(X,y)

# Webcam capture
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

cap = cv2.VideoCapture(0)

movement_values = []

print("Press Q to stop webcam")

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    eyes = eye_cascade.detectMultiScale(gray,1.3,5)

    for (x,y,w,h) in eyes:
        eye_region = gray[y:y+h, x:x+w]
        pupil_size = np.mean(eye_region)
        movement_values.append(pupil_size)
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

    cv2.imshow("Eye Detection",frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Feature extraction
if len(movement_values) > 5:

    blink_rate = len(movement_values)/10
    pupil_size = np.mean(movement_values)
    eye_movement = np.std(movement_values)

    sample = pd.DataFrame([[blink_rate,pupil_size,eye_movement]],
    columns=["blink_rate","pupil_size","eye_movement"])

    prediction = model.predict(sample)

    print("\n===== RESULT =====")

    if prediction[0]==1:
        print("Prediction: No Brain Tumor Detected")
    else:
        print("Prediction: Brain Tumor Detected")