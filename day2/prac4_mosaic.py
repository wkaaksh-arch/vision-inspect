# 연습 4 — 제조 번호 가리기 (모자이크)
#   명판 사진을 밖으로 보내기 전에 제조 번호를 모자이크로 가린다.
#   방법: 그 영역만 잘라 아주 작게 줄였다가, 점을 그대로 키워 제자리에 붙인다.
#   기대 결과: before 창은 원본, after 창은 제조 번호만 네모 점으로 뭉개진 사진
import cv2


def mosaic(img, box, n):
    """img 의 box (x, y, w, h) 영역을 n 화소 크기의 네모 점으로 뭉갠다."""
    x, y, w, h = box
    # 배열은 [세로, 가로] 순서로 자른다.
    roi = img[y:y+h, x:x+w]
    # resize의 크기는 (가로, 세로) 순서로 지정한다.
    small = cv2.resize(roi, (w // n, h // n), interpolation=cv2.INTER_AREA)
    # 가까운 픽셀의 색을 그대로 복사해 네모나게 확대한다.
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    img[y:y+h, x:x+w] = big


img = cv2.imread("img/plate.jpg")
box = (275, 258, 140, 48)          # 제조 번호가 있는 곳 (x, y, w, h)

# 원본을 보존하고 복사본에만 모자이크를 적용한다.
out = img.copy()
mosaic(out, box, n=10)

cv2.imwrite("out/prac4_mosaic.png", out)
cv2.imshow("before", img)
cv2.imshow("after", out)
cv2.waitKey(0)
cv2.destroyAllWindows()
