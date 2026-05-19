import cv2
import time
from ultralytics import YOLO

#Yolo87 - Screen_shot open folder.abs
MODEL_NAME = "yolov8s.pt"   # n / s / m
CONF = 0.5
IOU = 0.5
IMGSZ = 960

#main
def main():
    model = YOLO(MODEL_NAME)
    names = model.names
    #directShow_on 
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    prev = time.time()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        frame = cv2.flip(frame, 1)   # 1 = lật ngang (mirror)

        results = model.predict(
            frame,
            conf=CONF,
            iou=IOU,
            imgsz=IMGSZ,
            verbose=False
        )[0]

        person_count = 0
        object_count = 0

        if results.boxes is not None:
            for box in results.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                label = f"{names.get(cls, str(cls))} {conf:.2f}"

                if cls == 0:
                    # PERSON → xanh lá
                    color = (0, 255, 0)
                    person_count += 1
                else:
                    # OBJECT → đỏ
                    color = (0, 0, 255)
                    object_count += 1

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )
        

        # FPS
        now = time.time()
        dt = now - prev
        prev = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        # HUD
        cv2.putText(frame, f"Nguoi: {person_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Vat khac: {object_count}", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(frame, f"Do nhay: {fps:.1f}", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("Nguoi - Mau xanh | Vat - Mau do | Bam nut 'q' de thoat", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
