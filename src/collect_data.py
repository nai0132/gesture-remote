"""
웹캠으로 제스처 데이터셋을 수집하는 스크립트.

사용법:
    python collect_data.py --out ../dataset --user jaeseung
    숫자키 0~5 : 해당 클래스로 현재 ROI 이미지 저장 (누르고 있으면 연속 저장)
    q          : 종료

저장 구조: dataset/<클래스명>/<user>_<시간>.jpg
"""
import argparse
import os
import time

import cv2

from common import CLASSES, crop_roi, draw_roi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../dataset", help="데이터셋 저장 폴더")
    ap.add_argument("--user", default="user", help="촬영자 이름 (파일명에 기록)")
    ap.add_argument("--cam", type=int, default=0, help="카메라 번호")
    args = ap.parse_args()

    for name in CLASSES:
        os.makedirs(os.path.join(args.out, name), exist_ok=True)

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    counts = {c: len(os.listdir(os.path.join(args.out, c))) for c in CLASSES}

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)  # 거울 모드
        view = frame.copy()
        draw_roi(view)

        # 화면에 클래스별 수집 개수 표시
        for i, c in enumerate(CLASSES):
            cv2.putText(view, f"{i}:{c} {counts[c]}", (10, 25 + 22 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("collect", view)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if ord("0") <= key < ord("0") + len(CLASSES):
            name = CLASSES[key - ord("0")]
            fname = f"{args.user}_{int(time.time() * 1000)}.jpg"
            cv2.imwrite(os.path.join(args.out, name, fname), crop_roi(frame))
            counts[name] += 1

    cap.release()
    cv2.destroyAllWindows()
    print("수집 결과:", counts)


if __name__ == "__main__":
    main()
