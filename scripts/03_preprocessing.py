import os
import cv2
import numpy as np

dataset_path = "dataset/raw"
image_size = 128

X = []
y = []
labels = {}

label_id = 0

for person in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person)

    if not os.path.isdir(person_path):
        continue

    labels[label_id] = person

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.resize(img, (image_size, image_size))
        img = img / 255.0  # normalize

        X.append(img)
        y.append(label_id)

    label_id += 1

X = np.array(X)
y = np.array(y)

print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)
print("Label mapping:", labels)

# Save processed data
np.save("X.npy", X)
np.save("y.npy", y)

print("Preprocessing complete!")