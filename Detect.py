import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input

# Load trained model
model = load_model("model/emotion_detection_model.h5")

# Manual mapping (MUST match training exactly)
index_to_emotion = {
    0: "angry",
    1: "disgusted",
    2: "fearful",
    3: "happy",
    4: "sad",
    5: "surprised",
    6: "neutral"
}

# Load face detection model
face_model = cv2.dnn.readNet(
    "face_detector/res10_300x300_ssd_iter_140000.caffemodel",
    "face_detector/deploy.prototxt"
)

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    # Face detection
    blob = cv2.dnn.blobFromImage(
        frame, 1.0, (300, 300),
        (104.0, 177.0, 123.0)
    )

    face_model.setInput(blob)
    detections = face_model.forward()

    for i in range(detections.shape[2]):
        confidence_face = detections[0, 0, i, 2]

        # 🔥 Increased threshold (better detection)
        if confidence_face > 0.6:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            # Fix bounding box limits
            startX, startY = max(0, startX), max(0, startY)
            endX, endY = min(w, endX), min(h, endY)

            face = frame[startY:endY, startX:endX]

            if face.size == 0:
                continue

            # ✅ Correct preprocessing (MUST match training)
            face = cv2.resize(face, (224, 224))
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = preprocess_input(face)
            face = np.reshape(face, (1, 224, 224, 3))

            # Prediction
            pred = model.predict(face, verbose=0)

            confidence = np.max(pred)
            class_index = np.argmax(pred)

            label = index_to_emotion[class_index]

            # Confidence filter
            if confidence < 0.4:
                label_text = "Uncertain"
                color = (0, 255, 255)
            else:
                label_text = f"{label} ({confidence:.2f})"
                color = (0, 255, 0)

            # Draw box
            cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

            # Show label
            cv2.putText(frame, label_text, (startX, startY - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()