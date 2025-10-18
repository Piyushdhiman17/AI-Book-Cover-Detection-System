from ultralytics import YOLO
import cv2
import pytesseract

# 🔁 If you're on Windows and Tesseract is not in PATH, set the path below
# Make sure this path matches where you installed Tesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Load your trained YOLOv8 model
model = YOLO("best.pt")  # Make sure best.pt is in the same folder or give full path

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run inference with YOLO
    results = model(frame)

    for r in results:
        for box in r.boxes:
            # Get coordinates of bounding box
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Crop the region inside the box
            cropped = frame[y1:y2, x1:x2]

            # Preprocess cropped image for better OCR
            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
            thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)[1]

            # Extract text using OCR
            text = pytesseract.image_to_string(thresh)

            # Draw bounding box and detected text
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, text.strip(), (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Display the result
    cv2.imshow("Book Title & Author Reader", frame)

    # Quit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera and close windows
cap.release()
cv2.destroyAllWindows()


