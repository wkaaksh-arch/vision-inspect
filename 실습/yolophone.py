from collections import deque

import cv2
from ultralytics import YOLO
from 실습.phonecam import PhoneCam
import datetime, http.server, ipaddress, os, socket, ssl, tempfile, threading, time
import numpy as np

yolo = YOLO("yolo26n.pt")     # 모델 로드
cap = PhoneCam()              # 터미널에 나온 주소를 폰 브라우저로 연다

times = deque(maxlen=30)
fps = 0
last = -1
      

while True:
    if cap.count == last:
        if cv2.waitKey(1) == ord("q"):
            break
        continue
    last = cap.count

    ok, frame = cap.read()
    if not ok:
        print("폰이 접속하지 않았습니다")
        break

    result = yolo(frame)[0]
    view = result.plot()

    times.append(time.perf_counter())
    if len(times) > 1:
        fps = (len(times) - 1) / (times[-1] - times[0])

    cv2.putText(view, f"FPS : {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("yolo phone", view)
    if cv2.waitKey(1) == ord("q"):
        break



cap.release()
cv2.destroyAllWindows()
