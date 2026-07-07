import cv2
from ultralytics import YOLO

# Load the YOLOv8 Nano model (downloads automatically the first time)
model = YOLO("yolov8n.pt")

# Video path
video_path = r"C:\Users\thuyt\Documents\tp opencv\people.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Cannot open the video.")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("End of video.")
        break

    # Perform detection
    results = model(frame)

    # Loop through detections
    for result in results:
        boxes = result.boxes

        for box in boxes:
            cls = int(box.cls[0])      # Class ID
            conf = float(box.conf[0])  # Confidence

            # Detect only persons (COCO class 0)
            if cls == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Draw bounding box
                cv2.rectangle(frame,
                              (x1, y1),
                              (x2, y2),
                              (0, 255, 0),
                              2)

                # Draw label
                label = f"Person {conf:.2f}"

                cv2.putText(frame,
                            label,
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2)

    cv2.imshow("YOLOv8 Person Detection", frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()