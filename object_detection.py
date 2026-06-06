import time
import cv2
import csv
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8n.pt")
model.to("cpu")
# Loading classes which type of vehicle class
vehicle_classes = ["car","bus","truck","motorcycle"]

# Open webcam 
mode = input("Enter mode (webcam/video/image): ").strip()

if mode .lower() ==  "video":
    video_path = input("Enter video file path: ")
    cap = cv2.VideoCapture(video_path)
    print("Video is Selected")
    if not cap.isOpened():
        print("Video path is wrong!")
        exit()

elif mode.lower() == "image" :
    image_path = input("Enter image file path: ")
    frame = cv2.imread(image_path)
    print("Image is selected")
    if frame is None:
        print("Image path is wrong!")
        exit()
    result = model(frame, conf=0.5)

    output = result[0].plot()

    cv2.imshow("Image Detection", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    exit()
elif mode.lower() == "webcam":
    cap = cv2.VideoCapture(0)
    cap.set(3, 1280) # WIDTH OF THE FRAME
    cap.set(4, 720) # HEIGHT OF THE FRAME
    print(f"{mode.capitalize()} mode selected")
else:
    print("Input type is incorrect!")
    exit()

if not cap.isOpened():
    print("Error: Cannot access camera")
    exit()

file = open("detection_log.csv", mode="w", newline="")
writer = csv.writer(file)
writer.writerow(["Class Name", "Confidence"])
detection_type = input("Detect (all/person/vehicle): ").lower()

if detection_type not in ["all", "person", "vehicle"]:
    print("Wrong detection type!")
    exit()
while True:
    ret, frame = cap.read()
    if not ret:
        break

    person_count = 0
    start_time = time.time()

    results = model(frame, conf=0.7, verbose=False)
    class_counts = {}

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        class_name = model.names[cls_id]

        if class_name in class_counts:
            class_counts[class_name] += 1
        else:
            class_counts[class_name] = 1

    end_time = time.time()
    fps = 1/(end_time - start_time)

    cv2.putText(frame, f"FPS: {int(fps)}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (100,255,50), 2)

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]
            #GET OBJECT WIDTH
            width = x2 - x1

            #SMART TV vs MONITOR LOGIC WRITTEN HERE
            if label == "tv":
                if width < 400:  #SMALL SIZE = MONITOR
                    label = "monitor"
                else:            #LARGE SIZE = TV
                    label = "tv"
            if conf > 0.7:
                writer.writerow([label, conf])
            if detection_type =="person" and label != "person":
                continue
            if detection_type == "vehicle" and label not in vehicle_classes:
                continue

            if conf > 0.7:
                if label == "person":
                    person_count += 1

            if label in vehicle_classes:
                color = (255, 0, 0)
            else:
                color = (0, 255, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            text = f"{label} {conf:.2f}"
            cv2.putText(frame, text, (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.putText(frame, f"Persons: {person_count}", (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Show class counts
    y_position = 100
    for class_name, count in class_counts.items():
        text = f"{class_name}: {count}"
        cv2.putText(frame, text, (10, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
        y_position += 30

    frame = cv2.resize(frame, (1200, 800))
    cv2.imshow("YOLOv8 Real-Time Detection", frame)

    if (cv2.waitKey(1) & 0xFF == ord('q')) :

        break

cap.release()
cv2.destroyAllWindows()

file.close()


