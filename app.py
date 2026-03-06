import cv2
import cvzone
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from sort import Sort

VIDEO_PATH = Path("video/cars.mp4")
MASK_PATH = Path("mask.png")
MODEL_PATH = Path("yolov8n.pt")


def main() -> None:
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")
    if not MASK_PATH.exists():
        raise FileNotFoundError(f"Mask not found: {MASK_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    model = YOLO(str(MODEL_PATH))
    class_names = model.names

    mask = cv2.imread(str(MASK_PATH), cv2.IMREAD_COLOR)
    if mask is None:
        raise RuntimeError(f"Could not load mask: {MASK_PATH}")

    tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)
    limits = [400, 297, 673, 297]
    total_count = []
    tracked_classes = {"car", "truck", "bus", "motorbike"}

    while True:
        success, img = cap.read()
        if not success or img is None:
            break

        if mask.shape[:2] != img.shape[:2]:
            mask_resized = cv2.resize(mask, (img.shape[1], img.shape[0]))
        else:
            mask_resized = mask

        img_region = cv2.bitwise_and(img, mask_resized)

        detections = np.empty((0, 5))
        results = model(img_region, stream=True, verbose=False)
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                current_class = class_names[cls]

                if current_class in tracked_classes and conf > 0.3:
                    current_array = np.array([x1, y1, x2, y2, conf], dtype=float)
                    detections = np.vstack((detections, current_array))

        results_tracker = tracker.update(detections)

        cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 0, 255), 5)

        for result in results_tracker:
            x1, y1, x2, y2, track_id = result
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            track_id = int(track_id)

            w, h = x2 - x1, y2 - y1
            cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=2, colorR=(255, 0, 255))
            cvzone.putTextRect(
                img,
                f"{track_id}",
                (max(0, x1), max(35, y1)),
                scale=1.5,
                thickness=2,
                offset=8,
            )

            cx, cy = x1 + w // 2, y1 + h // 2
            cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

            if limits[0] < cx < limits[2] and limits[1] - 15 < cy < limits[1] + 15:
                if track_id not in total_count:
                    total_count.append(track_id)
                    cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 255, 0), 5)

        cv2.putText(
            img,
            str(len(total_count)),
            (255, 100),
            cv2.FONT_HERSHEY_PLAIN,
            5,
            (50, 50, 255),
            8,
        )

        cv2.imshow("Car Counter", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
