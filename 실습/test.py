# 연습 7 · 몰래 온 손님 찍기
#   처음 한 장을 「빈 장면」 으로 기억해 두고, 지켜보는 구역이 그때와 달라지면 사진을 찍는다.
#   기대 결과: 구역(상자)에 사람이 들어오면 상자가 빨개지고 out/visitor_번호.png 가 쌓인다. 그런데 너무 많이 쌓인다 → 연습 8
#   내 카메라로: SOURCE = 0 으로 바꾸고, 화면에서 비켜난 뒤 b 를 눌러 빈 장면을 다시 기억시킨다
import cv2, os
from 실습.phonecam import PhoneCam  # 🟢 추가

#SOURCE = 0 #"video/cctv.avi"
SERVER = 'http://127.0.0.1:5000/alert'
#Y1, Y2, X1, X2 = 300, 500, 200, 500      # 지켜볼 구역 (세로 범위, 가로 범위)
Y1, Y2, X1, X2 = 100, 350, 100, 400
LIMIT = 2                                # 구역의 2% 넘게 바뀌면 「누가 있다」

#cap = cv2.VideoCapture(SOURCE)
cap = PhoneCam()
ok, frame = cap.read()

if not ok:  # 🟢 추가
    cap.release()
    raise SystemExit("휴대폰 연결 실패")

#base = cv2.cvtColor(frame[Y1:Y2, X1:X2], cv2.COLOR_BGR2GRAY).astype(int)
base = cv2.cvtColor(frame[Y1:Y2, X1:X2], cv2.COLOR_BGR2GRAY).astype(int)   # 빈 장면

os.makedirs("out", exist_ok=True)
shots = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break

    zone = frame[Y1:Y2, X1:X2]   # [TODO] 지켜볼 구역만 잘라 낸다 (frame[세로 범위, 가로 범위])
    gray = cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY).astype(int)   # int: 빼서 음수가 나와도 되게
    rate = (abs(gray - base) > 30).mean() * 100                 # 밝기가 30 넘게 달라진 화소의 비율(%)

    if False:   # [TODO] 비율이 LIMIT 보다 큰지 검사한다
        pass   # [TODO] out/visitor_번호.png 로 저장한다
        shots += 1

    color = (0, 0, 255) if rate > LIMIT else (0, 255, 0)        # 있으면 빨강, 없으면 초록
    cv2.rectangle(frame, (X1, Y1), (X2, Y2), color, 3)          # 구역 표시 (그리기는 내일 배운다)
    cv2.imshow("guard", frame)
    key = cv2.waitKey(30)
    if key == ord("q"):
        break
    if key == ord("b"):
        base = gray                                             # 지금 장면을 빈 장면으로

cap.release()
cv2.destroyAllWindows()
print("찰칵!", shots, "장 저장")