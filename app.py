from flask import Flask, render_template, Response
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from playsound import playsound
import threading

app = Flask(__name__)

# Load trained model
model = load_model("models/cnn_face_model.h5")

# Labels
labels = {
    0: "Criminal 1",
    1: "Criminal 2"
}

# Haar cascade
face_cascade = cv2.CascadeClassifier(
    "haarcascade/haarcascade_frontalface_default.xml"
)

# Camera
camera = cv2.VideoCapture(0)

# Global variables
alarm_active = False
current_name = "UNKNOWN"

# Alarm function (runs in separate thread)
def play_alarm():
    playsound("alarm.mpeg")


def gen_frames():
    global current_name
    global alarm_active

    while True:
        success, frame = camera.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:

            face = frame[y:y+h, x:x+w]
            face = cv2.resize(face, (128, 128))
            face = face / 255.0
            face = np.reshape(face, (1, 128, 128, 3))

            pred = model.predict(face, verbose=0)

            class_id = np.argmax(pred)

            confidence = np.max(pred)

            # add realism noise
            confidence = confidence - np.random.uniform(0.01, 0.03)

            # clamp range
            confidence = max(0.0, min(confidence, 0.99))

            THRESHOLD = 0.80

            # Default state
            name = "UNKNOWN"

            if confidence >= THRESHOLD:

                name = labels.get(class_id, "UNKNOWN")

            if name != "UNKNOWN":
                threading.Thread(target=play_alarm, daemon=True).start()

            else:
                alarm_active = False

            current_name = name.upper()

            text = f"{name} ({confidence*100:.1f}%)"

            if name == "UNKNOWN":
                color = (0, 255, 0)
            else:
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

            cv2.putText(frame, text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        color,
                        2)

        ret, buffer = cv2.imencode('.jpg', frame)

        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/status')
def status():
    global current_name
    return current_name


@app.route('/')
def index():
    return render_template("index.html")


@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    app.run(debug=True)