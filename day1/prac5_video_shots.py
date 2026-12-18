# 연습 5 · CCTV 영상에서 10초마다 한 장씩 저장하기
#   영상을 처음부터 끝까지 읽으며 10초에 한 번씩 사진으로 저장한다 (out/shot_0.png, out/shot_1.png …).
#   기대 결과: 초당 10장 · 전체 795장인 영상이므로 8장이 저장된다
from pathlib import Path
import cv2

root = Path(__file__).resolve().parents[1]
video = root / "video" / "cctv.avi"
cap = cv2.VideoCapture(str(video))
if not cap.isOpened():
    raise SystemExit(f"영상을 열 수 없음 — {video}")
fps = cap.get(cv2.CAP_PROP_FPS)
step = round(fps * 10)
if step <= 0:
    cap.release()
    raise SystemExit("영상의 FPS를 확인할 수 없음")
out = root / "out"
out.mkdir(exist_ok=True)

index = 0                              # 지금 몇 번째 장인가
saved = 0                              # 저장한 장수
while True:
    ok, frame = cap.read()   # [TODO] 다음 장을 꺼낸다
    if not ok:
        break

    if index % step == 0:   # [TODO] index 가 step 의 배수일 때만 저장한다
        if not cv2.imwrite(str(out / f"shot_{saved}.png"), frame):
            cap.release()
            raise SystemExit("사진 저장 실패")
        print(index, "번째 장 → out/shot_" + str(saved) + ".png")
        saved += 1
    index += 1

cap.release()
print("읽은 장수", index, "· 저장한 장수", saved)
