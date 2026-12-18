import cv2
import numpy as np
import matplotlib.pyplot as plt
from 실습.phonecam import PhoneCam
import os
from datetime import datetime # ⭐ 추가


#cap = cv2.VideoCapture(rf'C:\Users\user1\Downloads\cv_lab\cv_lab\video\cctv.avi') #웹캠, 동영상파일, cctv주소
#cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) #웹캠, 동영상파일, cctv주소
cap = PhoneCam()

ok, frame = cap.read()
if not ok:
    cap.release()
    raise SystemExit("120초 동안 휴대폰 영상이 도착하지 않았어. 다시 실행하고 폰에서 새로고침해 줘.")
h, w = frame.shape[:2]
os.makedirs("out", exist_ok=True)
fourcc = cv2.VideoWriter_fourcc(*"mp4v") # 압축 방식 (mp4)
now = datetime.now().strftime("%Y%m%d_%H%M%S")  # ⭐ 추가
writer = cv2.VideoWriter(f"out/rec_{now}.mp4", fourcc, 30, (w, h)) # ⭐ 수정
count = 0

while ok:
    writer.write(frame) # 한 장씩 파일에 쓴다
    count += 1
    cv2.imshow("recording", frame)
    if cv2.waitKey(33) == ord("q"):
        break
    ok, frame = cap.read()
cap.release()
writer.release()
cv2.destroyAllWindows()
print(count, "장 저장")

