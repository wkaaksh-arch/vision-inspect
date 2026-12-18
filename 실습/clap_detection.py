# 얼굴 모자이크 + 두 검지가 만난 횟수 세기 (새 MediaPipe 용) — 설치: pip install mediapipe opencv-python
import math
import time
from collections import deque
from pathlib import Path
from urllib.request import urlretrieve
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

BASE = "https://storage.googleapis.com/mediapipe-models/"
MODELS = {
    "hand_landmarker.task": BASE + "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "blaze_face_short_range.tflite": BASE + "face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
}
for name, url in MODELS.items():       # 모델이 없으면 처음 한 번만 받는다
    if not Path(name).exists():
        urlretrieve(url, name)

hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_buffer=Path("hand_landmarker.task").read_bytes()),
    num_hands=2, min_hand_detection_confidence=0.5, min_tracking_confidence=0.5))
faces = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
    base_options=BaseOptions(model_asset_buffer=Path("blaze_face_short_range.tflite").read_bytes()),
    min_detection_confidence=0.5))
LINES = vision.HandLandmarksConnections.HAND_CONNECTIONS     # 손 관절을 잇는 선 21쌍
INDEX_TIP = 8                                                # 검지 끝의 번호

#cap = cv2.VideoCapture(0)      # 0 : 내장카메라, url : 카메라 주소
USE_PHONE = True
if USE_PHONE:
    import sys; sys.path.append(".")
    from 실습.phonecam import PhoneCam
    cap = PhoneCam()
else:
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
times = deque(maxlen=30)       # 최근 30장을 처리한 시각
cnt = 0                        # 카운트
clap_started = False           # 검지가 붙어 있는 중인지

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        break
    ih, iw = image.shape[:2]
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    results_hands = hands.detect(mp_image)
    results_face = faces.detect(mp_image)

    # 얼굴 모자이크
    for detection in results_face.detections:
        b = detection.bounding_box                       # 화소 단위 상자
        x, y = max(0, b.origin_x), max(0, b.origin_y)
        w, h = min(iw - x, b.width), min(ih - y, b.height)
        if w > 0 and h > 0:
            small = cv2.resize(image[y:y + h, x:x + w], (10, 10))
            image[y:y + h, x:x + w] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    # 손 랜드마크
    left_tip = right_tip = None
    for landmarks, handedness in zip(results_hands.hand_landmarks, results_hands.handedness):
        label = handedness[0].category_name              # "Left" 또는 "Right"
        if label == "Left":
            left_tip = landmarks[INDEX_TIP]
        elif label == "Right":
            right_tip = landmarks[INDEX_TIP]

        pts = [(int(p.x * iw), int(p.y * ih)) for p in landmarks]      # 0~1 비율 → 화소
        for c in LINES:
            cv2.line(image, pts[c.start], pts[c.end], (255, 255, 255), 2)
        for p in pts:
            cv2.circle(image, p, 4, (0, 0, 255), -1)

    if left_tip and right_tip:
        distance = math.sqrt((left_tip.x - right_tip.x) ** 2 +
                             (left_tip.y - right_tip.y) ** 2 +
                             (left_tip.z - right_tip.z) ** 2)
        if distance < 0.05:
            if not clap_started:                         # 떨어져 있다가 방금 붙었을 때만 센다
                cnt += 1
                print(f"{cnt}회 검지 만남!")
                clap_started = True
        else:
            clap_started = False

    # FPS: 최근 30장의 평균
    times.append(time.perf_counter())
    fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0
    cv2.putText(image, f"FPS: {int(fps)}", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1, (255, 0, 0), 2)
    cv2.putText(image, f"Count: {cnt}", (20, 80), cv2.FONT_HERSHEY_DUPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("MediaPipe Hands and Face", image)
    if cv2.waitKey(5) & 0xFF == 27:                      # Esc 로 끝낸다
        break

cap.release()
cv2.destroyAllWindows()