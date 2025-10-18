from ultralytics import YOLO
import cv2
import pytesseract
import re

# 📌 (Optional) Set path for Windows
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Load YOLOv8 model
model = YOLO("best.pt")

# 🎥 Choose source
# For webcam: use 0
# For IP camera: replace the URL below

source = "http://100.115.47.124:8080/video"  # Example


cap = cv2.VideoCapture(source)

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    results = model(frame)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if (x2 - x1 < 40 or y2 - y1 < 20):
                continue

            cropped = frame[y1:y2, x1:x2]
            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

            text = pytesseract.image_to_string(thresh)
            text = re.sub(r'[^\x00-\x7F]+', ' ', text).strip()

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            if text:
                cv2.putText(frame, text, (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("📖 Live Book Title & Author Reader", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()