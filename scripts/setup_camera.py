"""
Utility: list available cameras and test a chosen index.
Run:  python scripts/setup_camera.py
"""
import cv2


def list_cameras(max_test: int = 6) -> list[int]:
    available = []
    for i in range(max_test):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(i)
            cap.release()
    return available


def preview_camera(index: int = 0) -> None:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print(f"Cannot open camera {index}")
        return
    print(f"Previewing camera {index}. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow(f"Camera {index}", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    cameras = list_cameras()
    if not cameras:
        print("No cameras detected.")
    else:
        print(f"Available camera indices: {cameras}")
        idx = int(input(f"Enter index to preview [{cameras[0]}]: ") or cameras[0])
        preview_camera(idx)
