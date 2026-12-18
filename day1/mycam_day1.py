# mycam.py — 나만의 카메라 앱 (1일차: s 사진 저장, r 녹화, q 끝내기)
import time
import cv2
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from 실습.phonecam import PhoneCam

#cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)   # 카메라가 없으면 "video/cctv.avi"
cap = PhoneCam()
out = ROOT / "out"
out.mkdir(exist_ok=True)
print("휴대폰에서 위 주소를 열어 줘. 첫 영상을 최대 120초 기다려.")

writer = None                              # 녹화 중이 아니면 None

while True:
    ok, frame = cap.read()
    if not ok:
        print("휴대폰 영상이 도착하지 않아 종료해.")
        break
    frame = cv2.flip(frame, 1)

    if writer is not None:                 # 녹화 중이면 파일에 쓴다
        writer.write(frame)

    view = frame.copy()                    # 표시는 복사본에 그린다
    if writer is not None:
        cv2.circle(view, (30, 30), 12, (0, 0, 255), -1)   # 빨간 점

    cv2.imshow("mycam", view)
    key = cv2.waitKey(1)

    if key == ord("q"):
        break
    elif key == ord("s"):                  # 사진 한 장 저장
        name = str(out / time.strftime("photo_%H%M%S.png"))
        cv2.imwrite(name, frame)
        print("저장:", name)
    elif key == ord("r"):                  # 녹화 시작 / 정지
        if writer is None:
            h, w = frame.shape[:2]
            name = str(out / time.strftime("video_%H%M%S.mp4"))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(name, fourcc, 30, (w, h))
            print("녹화 시작:", name)
        else:
            writer.release()
            writer = None
            print("녹화 끝")

if writer is not None:
    writer.release()
cap.release()
cv2.destroyAllWindows()
