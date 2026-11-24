"""
라즈베리파이 실시간 제스처 리모컨.

카메라 → ROI 크롭 → BGR→RGB → resize → TFLite 추론
→ 안정화(N프레임 연속 + confidence 임계값 + 쿨다운) → 동작 실행 + JSON 로그

사용법 (라즈베리파이):
    DISPLAY=:0 python gesture_remote.py --model ../models/gesture_int8.tflite \
        --labels ../models/labels.txt --action xdotool
    --action none     : 동작 없이 화면/로그만 (기본값, 테스트용)
    --action xdotool  : 키 입력 전송 (sudo apt install xdotool 필요)
"""
import argparse
import json
import shutil
import subprocess
import time
from collections import deque

import cv2
import numpy as np

try:
    import tflite_runtime.interpreter as tflite
except ImportError:  # PC 에서 테스트할 때
    import tensorflow.lite as tflite

from common import crop_roi, draw_roi, load_labels

# 제스처 → 키 입력 (발표 슬라이드/미디어 제어)
ACTIONS = {
    "point": "Right",      # 다음 슬라이드
    "v_sign": "Left",      # 이전 슬라이드
    "fist": "space",       # 재생/정지
    "thumbs_up": "F5",     # 슬라이드쇼 시작
    # "palm", "none" 은 대기(아무 동작 없음)
}


class Stabilizer:
    """프레임 단위 예측을 '확정 판정'으로 바꾸는 후처리."""

    def __init__(self, n_frames=8, threshold=0.75, cooldown=1.5):
        self.hist = deque(maxlen=n_frames)
        self.threshold = threshold
        self.cooldown = cooldown
        self.last_fire = 0.0

    def update(self, label, conf):
        self.hist.append(label if conf >= self.threshold else None)
        full = len(self.hist) == self.hist.maxlen
        same = full and len(set(self.hist)) == 1 and self.hist[0] is not None
        if same and time.time() - self.last_fire > self.cooldown:
            self.last_fire = time.time()
            self.hist.clear()
            return label
        return None


class Classifier:
    def __init__(self, model_path, num_threads=4):
        self.it = tflite.Interpreter(model_path=model_path, num_threads=num_threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.h, self.w = self.inp["shape"][1:3]
        print("input:", self.inp["shape"], self.inp["dtype"], "output:", self.out["shape"], self.out["dtype"])

    def predict(self, bgr):
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)          # 채널 순서 주의!
        img = cv2.resize(img, (self.w, self.h))
        img = np.expand_dims(img, 0).astype(self.inp["dtype"])  # 정규화는 모델 내부에서 처리
        self.it.set_tensor(self.inp["index"], img)
        self.it.invoke()
        y = self.it.get_tensor(self.out["index"])[0].astype(np.float32)
        scale, zero = self.out["quantization"]
        if scale:  # INT8 모델 출력은 역양자화
            y = (y - zero) * scale
        return y


def send_key(mode, key):
    if mode == "xdotool" and shutil.which("xdotool"):
        subprocess.Popen(["xdotool", "key", key])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--action", default="none", choices=["none", "xdotool"])
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.75)
    ap.add_argument("--log", default="events.jsonl")
    ap.add_argument("--cam", type=int, default=0)
    args = ap.parse_args()

    labels = load_labels(args.labels)
    clf = Classifier(args.model)
    stab = Stabilizer(args.frames, args.threshold)

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    fps_hist = deque(maxlen=30)
    log = open(args.log, "a", encoding="utf-8")
    prev = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        t0 = time.time()
        probs = clf.predict(crop_roi(frame))
        infer_ms = (time.time() - t0) * 1000
        idx = int(np.argmax(probs))
        label, conf = labels[idx], float(probs[idx])

        fired = stab.update(label, conf)
        if fired and fired in ACTIONS:
            send_key(args.action, ACTIONS[fired])
            event = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "gesture": fired,
                     "confidence": round(conf, 3), "key": ACTIONS[fired]}
            log.write(json.dumps(event, ensure_ascii=False) + "\n")
            log.flush()
            print(event)

        # 화면 표시
        now = time.time()
        fps_hist.append(1.0 / max(now - prev, 1e-6))
        prev = now
        text = label if conf >= args.threshold else "uncertain"
        draw_roi(frame, (0, 0, 255) if fired else (0, 255, 0))
        cv2.putText(frame, f"{text} {conf:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"FPS {np.mean(fps_hist):.1f} | infer {infer_ms:.0f}ms", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if fired:
            cv2.putText(frame, f"ACTION: {fired}", (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("gesture remote", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    log.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
