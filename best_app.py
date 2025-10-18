from ultralytics import YOLO
import cv2q

# Load models
detector = YOLO("book.pt")      # Detects title/author boxes
ocr_model = YOLO("best.pt")     # Reads characters

# Camera/IP stream
source = "http://100.115.47.124:8080/video"
cap = cv2.VideoCapture(source)

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Frame grab failed")
        break

    results = detector(frame)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if (x2 - x1 < 40 or y2 - y1 < 20):
                continue

            roi = frame[y1:y2, x1:x2]

            # Run character detection on cropped box
            char_results = ocr_model(roi)[0]

            chars = []
            for c in char_results.boxes:
                cx1, cy1, cx2, cy2 = map(int, c.xyxy[0])
                cls = int(c.cls[0])  # Class index (character class)
                conf = float(c.conf[0])
                x_center = (cx1 + cx2) // 2
                chars.append((x_center, ocr_model.names[cls]))

            # Sort characters by horizontal position
            chars.sort(key=lambda x: x[0])
            word = ''.join([char for _, char in chars])

            # Draw original box and text
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            if word:
                cv2.putText(frame, word, (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("📖 YOLOv8 Dual-Model OCR", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()