import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("models/cnn_face_model.h5")

# Label mapping (IMPORTANT — match preprocessing order)
labels = {
    0: "criminal1",
    1: "criminal2",
    2: "unknown"
}

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    "haarcascade/haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

print("Press 'q' to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        # Preprocess same as training
        face = cv2.resize(face, (128, 128))
        face = face / 255.0
        face = np.reshape(face, (1, 128, 128, 3))

        # Predict
        pred = model.predict(face)
        class_id = np.argmax(pred)
        confidence = np.max(pred)

        # Threshold logic
        if confidence < 0.75:
            name = "UNKNOWN"
        else:
          name = labels[class_id]

        # Draw box + text
        text = f"{name} ({confidence*100:.1f}%)"
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0,255,0), 2)

    cv2.imshow("Criminal Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()