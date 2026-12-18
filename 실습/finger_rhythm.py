"""Finger Beat | python finger_rhythm.py [--webcam] [--yolo | --mediapipe]"""
from concurrent.futures import ThreadPoolExecutor  # ★ 추가: 화면과 손 추론 분리
from contextlib import nullcontext  # ★ 추가: YOLO와 MediaPipe의 실행 방식 통일
import argparse
import math
import time
import winsound
from pathlib import Path
from threading import Thread

import cv2
import numpy as np

# ★ 추가: 60 BPM, 한 박자에 한 번씩 총 24개 목표
TITLE = "FINGER BEAT"
BEAT = 1.0
RADIUS = 42
MINT, GOLD, PINK = (186, 255, 68), (60, 219, 255), (156, 89, 255)
WHITE, INK = (246, 246, 246), (35, 20, 18)
PATTERN = [
    (0, 0), (-1, -1), (-2, 0), (-1, 1), (0, 0), (1, -1), (2, 0), (1, 1),
    (0, 1), (-1, 0), (0, -1), (1, 0), (2, 1), (2, -1), (1, 0), (0, 1),
    (-1, 0), (-2, -1), (-2, 1), (-1, 0), (0, -1), (1, 0), (2, 1), (0, 0),
]


# ★ 추가: https://huggingface.co/poptoz/yolo26-hand-pose-face-detection
class YoloHand:
    def __init__(self):
        import onnxruntime as ort
        path = Path(__file__).parent / "models" / "yolo26_hand_pose_fp32.onnx"
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, frame):
        # ★ 추가: 화면 비율을 유지하고 빈 공간을 채워 640x640 입력 생성
        h, w = frame.shape[:2]
        scale = 640 / max(w, h)
        nw, nh = round(w * scale), round(h * scale)
        left, top = (640 - nw) // 2, (640 - nh) // 2
        image = np.full((640, 640, 3), 114, np.uint8)
        image[top:top+nh, left:left+nw] = cv2.resize(frame, (nw, nh))
        blob = cv2.dnn.blobFromImage(image, 1 / 255, swapRB=True)
        rows = self.session.run(None, {self.input_name: blob})[0][0]

        # ★ 추가: 손 검출 정보 6개 다음에 관절별 (x, y, 신뢰도)가 이어짐
        tips = rows[:, 6:].reshape(-1, 21, 3)[:, 8]
        valid = (rows[:, 4] >= 0.4) & (tips[:, 2] >= 0.4)
        if not valid.any():
            return None
        best = np.argmax(np.where(valid, rows[:, 4] * tips[:, 2], -1))
        tx, ty = tips[best, :2]
        x, y = round((tx - left) * w / nw), round((ty - top) * h / nh)
        return (x, y) if 0 <= x < w and 0 <= y < h else None


def load_tracker(use_mediapipe=True):  # ★ 수정: CPU에서 더 빠른 MediaPipe 기본 사용
    if not use_mediapipe:
        return nullcontext(YoloHand())
    from mediapipe.tasks.python import BaseOptions, vision
    model = Path(__file__).parent / "models" / "hand_landmarker.task"
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=model.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_hands=1)
    return vision.HandLandmarker.create_from_options(options)


def fingertip(tracker, frame, timestamp):
    if isinstance(tracker, YoloHand):  # ★ 추가: YOLO 검지 끝 좌표
        return tracker.predict(frame)
    import mediapipe as mp
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)
    if result.hand_landmarks:
        tip = result.hand_landmarks[0][8]
        return round(tip.x * frame.shape[1]), round(tip.y * frame.shape[0])
    return None


def label(img, text, x, y, size=0.65, color=WHITE):
    font = cv2.FONT_HERSHEY_DUPLEX
    width = cv2.getTextSize(text, font, size, 1)[0][0]
    cv2.putText(img, text, (x - width // 2, y), font, size, color, 1, cv2.LINE_AA)


def tone(freq):
    try:
        winsound.Beep(freq, 85)
    except RuntimeError:
        pass  # 소리 출력이 안 되는 PC에서도 시각 박자는 유지


# ★ 추가: 축소되는 원이 목표에 닿는 순간을 기준으로 판정
class Game:
    def __init__(self):
        self.start = None
        self.index = self.score = self.combo = self.best = self.hits = 0
        self.last_beat = -1
        self.feedback_until = 0
        self.hold = None

    def update(self, now, tip, targets):
        if self.start is None:
            if tip is None or math.dist(tip, targets[0]) > RADIUS:
                self.hold = None
            elif self.hold is None:
                self.hold = now
            elif now - self.hold >= 0.8:
                self.start = now
            return

        while self.index < len(targets):
            delta = now - (self.start + (self.index + 1) * BEAT)
            if delta < 0:
                break
            if self.last_beat != self.index:
                self.last_beat = self.index
                if delta <= 0.25:
                    freq = (523, 659, 784, 659, 587, 698, 880, 784)[self.index % 8]
                    Thread(target=tone, args=(freq,), daemon=True).start()
            if delta > 0.25:
                self.combo = 0
                self.feedback = ("MISS", PINK)
            elif tip is not None and math.dist(tip, targets[self.index]) <= RADIUS:
                self.combo += 1
                self.hits += 1
                self.best = max(self.best, self.combo)
                self.score += (100 if delta <= 0.12 else 60) + 5 * (self.combo - 1)
                self.feedback = ("PERFECT", MINT) if delta <= 0.12 else ("GOOD", GOLD)
            else:
                break
            self.feedback_until = now + 0.42
            self.index += 1

    def draw(self, img, now, tip, targets):
        img[:65] = INK
        img[500:] = INK
        label(img, TITLE, 132, 40, 0.84, MINT)
        label(img, f"SCORE  {self.score:05}", 480, 40, 0.83)
        label(img, f"COMBO  x{self.combo}", 830, 40, 0.8, GOLD)
        img[61:65, :round(960 * self.index / len(targets))] = MINT
        label(img, "R  RESTART       Q  QUIT", 795, 526, 0.54)
        label(img, f"60 BPM     {self.index:02} / {len(targets)}", 135, 526, 0.54)
        if self.index == len(targets):
            cv2.rectangle(img, (220, 155), (740, 405), INK, -1)
            label(img, "TRACK COMPLETE", 480, 218, 1.1, MINT)
            label(img, f"{self.hits} HITS    /    BEST x{self.best}", 480, 280, 0.83)
            label(img, "Press R to play again", 480, 357, 0.7, GOLD)
            return

        target = targets[self.index]
        if self.start is None:
            label(img, "Hold your index fingertip in the circle", 480, 147, 0.77)
            label(img, "or press SPACE to start", 480, 427, 0.63, GOLD)
            remaining = 1 if self.hold is None else max(0, 1 - (now - self.hold) / 0.8)
        else:
            remaining = max(0, self.index + 1 - (now - self.start) / BEAT)
            if self.index + 1 < len(targets):
                nxt = targets[self.index + 1]
                cv2.line(img, target, nxt, (145, 130, 123), 2, cv2.LINE_AA)
                cv2.circle(img, nxt, 16, WHITE, 2, cv2.LINE_AA)
                label(img, "NEXT", nxt[0], nxt[1] + 36, 0.42)
        cv2.circle(img, target, RADIUS, INK, -1, cv2.LINE_AA)
        cv2.circle(img, target, RADIUS, MINT, 3, cv2.LINE_AA)
        cv2.circle(img, target, RADIUS + round(48 * remaining), GOLD, 3, cv2.LINE_AA)
        cv2.circle(img, target, 7, MINT, -1, cv2.LINE_AA)
        if now < self.feedback_until:
            label(img, self.feedback[0], 480, 105, 0.9, self.feedback[1])
        if tip is None:
            label(img, "SHOW YOUR HAND", 480, 526, 0.58, PINK)
        else:
            cv2.circle(img, tip, 14, INK, -1, cv2.LINE_AA)
            cv2.circle(img, tip, 10, GOLD, -1, cv2.LINE_AA)
            cv2.circle(img, tip, 15, WHITE, 2, cv2.LINE_AA)


# ★ 추가: 휴대폰 또는 웹캠 영상을 거울처럼 반전하고 화면 비율 유지
def play(cam, tracker):  # ★ 수정: 종료 시 추론 완료 후 모델 해제
    with ThreadPoolExecutor(max_workers=1) as worker:
        play_loop(cam, tracker, worker)


def play_loop(cam, tracker, worker):  # ★ 추가: 추론 중에는 최신 프레임만 보관
    game = Game()
    timestamp = -1
    last_count = -1
    tip = None
    pending = None
    submitted = -1
    tip_time = float("-inf")
    background = None
    while True:
        # ★ 수정: 휴대폰의 같은 프레임을 반복 복사하거나 확대하지 않음
        count = getattr(cam, "count", last_count + 1)
        if background is None or count != last_count:
            ok, raw = cam.read()
            if not ok:
                raise SystemExit("카메라 연결을 확인하세요.")
            last_count = count
            received = time.monotonic()
            h, w = raw.shape[:2]
            scale = min(960 / w, 540 / h)
            w, h = round(w * scale), round(h * scale)
            x, y = (960 - w) // 2, (540 - h) // 2
            frame = cv2.flip(cv2.resize(raw, (w, h)), 1)
            if background is None or shape != (w, h):
                shape = (w, h)
                background = np.full((540, 960, 3), INK, np.uint8)
                targets = [(480 + dx * round(w * 0.16), 275 + dy * round(h * 0.19)) for dx, dy in PATTERN]
                tip = None
            cv2.convertScaleAbs(frame, dst=background[y:y+h, x:x+w], alpha=0.57)

        # ★ 추가: 대기열을 만들지 않고, 완료된 검지 좌표만 게임에 전달
        if pending is not None and pending.done():
            point = pending.result()
            tip = (x + point[0], y + point[1]) if point and sent_shape == shape else None
            tip_time = sent_time
            pending = None
        if pending is None and submitted != last_count:
            submitted, sent_shape, sent_time = last_count, shape, received
            timestamp = max(timestamp + 1, int(received * 1000))
            pending = worker.submit(fingertip, tracker, frame, timestamp)
        now = time.monotonic()
        if now - tip_time > 0.4:  # ★ 수정: 오래된 좌표는 판정에서 제외
            tip = None
        img = background.copy()  # ★ 수정: 같은 영상 위에서도 박자와 목표는 계속 갱신
        game.update(now, tip, targets)
        game.draw(img, now, tip, targets)
        cv2.imshow(TITLE, img)
        key = cv2.waitKey(5) & 255  # ★ 수정: 입력 대기 단축
        if key in (27, ord("q")) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("r"):
            game = Game()
        elif key == 32 and game.start is None:
            game.start = time.monotonic()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--webcam", action="store_true", help="PC 웹캠 사용")
    models = parser.add_mutually_exclusive_group()  # ★ 수정: 모델 선택
    models.add_argument("--mediapipe", dest="yolo", action="store_false", help="MediaPipe 사용 (기본)")
    models.add_argument("--yolo", action="store_true", help="YOLO26 사용")  # ★ 추가
    parser.set_defaults(yolo=False)
    args = parser.parse_args()
    with load_tracker(not args.yolo) as tracker:  # ★ 수정
        if args.webcam:
            cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        else:
            from 실습.phonecam import PhoneCam
            cam = PhoneCam()
        try:
            play(cam, tracker)
        finally:
            cam.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
