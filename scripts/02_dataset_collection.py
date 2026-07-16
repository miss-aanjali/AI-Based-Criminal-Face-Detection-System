import cv2
import os

# Person name (change for each person)
person_name = "criminal_1"

# Path to save images
dataset_path = f"dataset/raw/{person_name}"
os.makedirs(dataset_path, exist_ok=True)

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    "haarcascade/haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

count = 0
max_images = 100  # capture 30 images

print("Press 's' to save face | 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        key = cv2.waitKey(1)

        if key == ord('s') and count < max_images:
            img_path = f"{dataset_path}/{count}.jpg"
            cv2.imwrite(img_path, face)
            print(f"Saved: {img_path}")
            count += 1

    cv2.imshow("Dataset Collection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q') or count >= max_images:
        break

cap.release()
cv2.destroyAllWindows()

print("Dataset collection complete!")