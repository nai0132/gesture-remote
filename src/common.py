"""수집/추론 스크립트가 함께 쓰는 설정과 함수."""
import cv2

# 클래스 순서 = 데이터셋 폴더 순서 = 모델 출력 순서 (labels.txt 와 반드시 일치)
CLASSES = ["none", "fist", "palm", "v_sign", "thumbs_up", "point"]

# 손을 올려놓을 영역 (x, y, w, h) — 640x480 프레임 기준 오른쪽 가운데
ROI = (340, 100, 260, 260)


def crop_roi(frame):
    x, y, w, h = ROI
    return frame[y:y + h, x:x + w]


def draw_roi(frame, color=(0, 255, 0)):
    x, y, w, h = ROI
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)


def load_labels(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]
