import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Layer
from tensorflow.keras.models import Model

# ---------------- PATHS ---------------- #
BASE_DIR = r"C:\Users\Rugvedh\OneDrive\Desktop\facerecog"
WEIGHTS_PATH = os.path.join(BASE_DIR, "siamese.weights.h5")
VERIFY_PATH = os.path.join(BASE_DIR, "application_data", "verification_images")
CASCADE_PATH = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")

THRESHOLD = 0.6

# ---------------- FACE DETECTOR ---------------- #
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

# ---------------- PREPROCESS ---------------- #
def preprocess(img):
    img = cv2.resize(img, (100, 100))
    img = img / 255.0
    return img

# ---------------- CUSTOM LAYER ---------------- #
class L1Dist(Layer):
    def call(self, inputs):
        a, b = inputs
        return tf.math.abs(a - b)

# ---------------- EMBEDDING MODEL ---------------- #
def make_embedding():
    inp = Input(shape=(100, 100, 3))

    x = Conv2D(64, (10,10), activation='relu')(inp)
    x = MaxPooling2D(padding='same')(x)

    x = Conv2D(128, (7,7), activation='relu')(x)
    x = MaxPooling2D(padding='same')(x)

    x = Conv2D(128, (4,4), activation='relu')(x)
    x = MaxPooling2D(padding='same')(x)

    x = Conv2D(256, (4,4), activation='relu')(x)
    x = Flatten()(x)

    out = Dense(4096, activation='sigmoid')(x)
    return Model(inp, out, name="embedding")

# ---------------- SIAMESE MODEL ---------------- #
def make_siamese():
    embedding = make_embedding()

    img1 = Input(shape=(100,100,3), name="input_img")
    img2 = Input(shape=(100,100,3), name="val_img")

    dist = L1Dist()([embedding(img1), embedding(img2)])
    output = Dense(1, activation='sigmoid')(dist)

    return Model([img1, img2], output, name="SiameseNetwork")

# ---------------- LOAD MODEL ---------------- #
print("[INFO] Building model...")
model = make_siamese()

print("[INFO] Loading weights...")
model.load_weights(WEIGHTS_PATH)
print("[INFO] Weights loaded successfully")

# ---------------- REAL-TIME RECOGNITION ---------------- #
cap = cv2.VideoCapture(0)
print("Press V to recognize | Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = face_cascade.detectMultiScale(frame, 1.3, 5)
    face = None

    for (x,y,w,h) in faces:
        face = frame[y:y+h, x:x+w]
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

    cv2.imshow("Face Recognition", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('v') and face is not None:
        input_face = preprocess(face)
        scores = {}

        for file in os.listdir(VERIFY_PATH):
            person = file.split(" (")[0]
            path = os.path.join(VERIFY_PATH, file)

            db_img = cv2.imread(path)
            if db_img is None:
                continue

            db_img = preprocess(db_img)

            score = model.predict(
                [np.expand_dims(input_face,0),
                 np.expand_dims(db_img,0)],
                verbose=0
            )[0][0]

            scores.setdefault(person, []).append(score)

        mean_scores = {p: np.mean(s) for p,s in scores.items()}
        best_person = max(mean_scores, key=mean_scores.get)
        best_score = mean_scores[best_person]

        if best_score > THRESHOLD:
            print(f"Recognized Person: {best_person} ({best_score:.2f})")
        else:
            print("Recognized Person: Unknown")

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

