import cv2
from ultralytics import YOLO
from PIL import ImageGrab  # ★ 수정: 휴대폰 대신 화면 캡처
import time  # ★ 추가
import numpy as np

VEHICLE_CLASSES = [2, 3, 5, 7]  # ★ 수정: 자동차, 오토바이, 버스, 트럭

# ★ 추가: 주 모니터의 미리보기에서 영상 영역을 선택하고 실제 픽셀 좌표로 변환
def select_video():
    print("3초 안에 영상이 보이도록 전환하세요. 영상 부분을 드래그하고 Enter로 확정하세요.", flush=True)
    time.sleep(3)
    screen = ImageGrab.grab()
    sw, sh = screen.size
    scale = min(0.8, 1200 / sw, 720 / sh)
    pw, ph = round(sw * scale), round(sh * scale)
    preview = cv2.cvtColor(np.asarray(screen.resize((pw, ph))), cv2.COLOR_RGB2BGR)
    title = "Select video - ENTER to confirm, C to cancel"
    x, y, w, h = cv2.selectROI(title, preview, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)
    cv2.waitKey(1)
    if not w or not h:
        raise SystemExit("선택을 취소했습니다.")
    return (round(x * sw / pw), round(y * sh / ph),
            round((x + w) * sw / pw), round((y + h) * sh / ph))


region = select_video()  # ★ 수정: 휴대폰 연결 대신 캡처 영역 선택
model = YOLO("yolov8n.pt")
output_height = max(1, round(640 * (region[3] - region[1]) / (region[2] - region[0])))  # ★ 추가: 비율 유지
line_y = output_height * 3 // 4  # ★ 수정: 화면 위에서 75% 지점에 가로선 표시

last_side = {}  # ★ 수정: True는 아래쪽, False는 위쪽
up_ids, down_ids = set(), set()  # ★ 수정: 방향별로 같은 ID는 한 번만 집계


while True:
    # ★ 수정: 선택 영역을 매번 새로 읽고 기존 기준선에 맞춰 가로 640으로 통일
    screenshot = ImageGrab.grab(bbox=region)
    frame = cv2.cvtColor(np.asarray(screenshot.resize((640, output_height))), cv2.COLOR_RGB2BGR)

    # ★ 수정: 차량만, 신뢰도 0.5 이상만 추적한다
    result = model.track(frame, persist=True, classes=VEHICLE_CLASSES, conf=0.5, verbose=False)[0]  # ★ 수정

    crossed = False
    if result.boxes.id is not None:              # 추적된 사람이 없으면 id 가 None 이다
        for box, tid in zip(result.boxes.xyxy, result.boxes.id):
            x1, y1, x2, y2 = map(int, box)
            tid = int(tid)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # ★ 추가: 차량 외곽에 초록색 박스 표시
            cv2.putText(frame, f"ID {tid}", (x1, max(55, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)  # ★ 추가: 추적 번호
            cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

            if cy == line_y:  # ★ 수정: 선 위에서는 이전 위치 유지
                continue  # ★ 추가: 반대편으로 넘어가야 집계
            side = cy > line_y  # ★ 수정: 나눗셈 없이 중심점의 y좌표만 비교
            if tid in last_side and side != last_side[tid]:      # 쪽이 바뀌었다 = 선을 넘었다
                (down_ids if side else up_ids).add(tid)  # ★ 수정: 이동한 방향에 기록
                crossed = True
            last_side[tid] = side

    color = (255, 255, 255) if crossed else (255, 0, 255)        # 넘는 순간 선이 희게 깜빡인다
    height, width = frame.shape[:2]  # ★ 수정: 캡처 영상 크기 확인
    cv2.line(frame, (0, line_y), (width - 1, line_y), color, 3)  # ★ 수정: 가로선 표시

    frame[:40, :150] = (102, 0, 153)  # ★ 수정: 왼쪽 집계 배경
    frame[:40, -150:] = (102, 0, 153)  # ★ 수정: 오른쪽 집계 배경
    cv2.putText(frame, f"UP: {len(up_ids)}", (6, 28), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)  # ★ 수정
    cv2.putText(frame, f"DOWN: {len(down_ids)}", (width - 144, 28), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)  # ★ 수정

    cv2.imshow("frame", frame)
    if cv2.waitKey(1) in (ord("q"), 27) or cv2.getWindowProperty("frame", cv2.WND_PROP_VISIBLE) < 1:  # ★ 수정: Q, Esc 또는 창 닫기
        break

cv2.destroyAllWindows()
