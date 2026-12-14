"""
라즈베리파이 실시간 제스처 리모컨.

카메라 → ROI 크롭 → BGR→RGB → resize → TFLite 추론
→ 안정화(N프레임 연속 + confidence 임계값 + 쿨다운) → 동작 실행 + JSON 로그

사용법 (라즈베리파이):
    DISPLAY=:0 python gesture_remote.py --model ../models/gesture_mobilenetv2_int8.tflite \
        --labels ../models/labels.txt --action udp --pc 192.168.0.10:5005

    --action none     : 동작 없이 화면/로그만 (기본값, 테스트용)
    --action udp      : 노트북(pc_receiver.py)으로 제스처 이벤트 전송 → 노트북 슬라이드 조작
    --action xdotool  : 라즈베리파이 자체에 키 입력 (X11 세션 + sudo apt install xdotool)
    --skip N          : N프레임마다 1번만 추론 (처리 효율 실험)
    --frames 1 --threshold 0 --cooldown 0 --no-rearm : 안정화 끄기 (비교 실험)
    --no-rearm        : 같은 제스처를 들고 있으면 쿨다운마다 반복 동작 (기본: 한 번만)
    --mjpg            : 카메라를 MJPG 30fps 모드로 요청 (카메라 읽기 병목 개선 실험)

키: q 종료 / s 현재 손 영역을 failures/ 에 저장 (오인식 분석용)
종료 시 results/session_<시간>.json 에 FPS, 단계별 시간, 메모리, 이벤트 수 저장
"""
import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import time

import cv2
import numpy as np

try:
    import tflite_runtime.interpreter as tflite
except ImportError:  # PC/Colab 에서 테스트할 때
    import tensorflow.lite as tflite

from common import crop_roi, draw_roi, load_labels
from stabilizer import Stabilizer

# 제스처 → 키 (pyautogui 키 이름 기준)
ACTIONS = {
    "point": "right",      # 다음 슬라이드
    "v_sign": "left",      # 이전 슬라이드
    "fist": "b",           # 화면 검게 하기 / 되돌리기 (PowerPoint 슬라이드쇼 B 키)
    "thumbs_up": "f5",     # 슬라이드쇼 시작
    # "palm", "none" 은 대기(아무 동작 없음)
}
XDOTOOL_KEYS = {"right": "Right", "left": "Left", "b": "b", "f5": "F5"}


class Classifier:
    def __init__(self, model_path, num_threads=4):
        self.it = tflite.Interpreter(model_path=model_path, num_threads=num_threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.h, self.w = self.inp["shape"][1:3]
        self.t_pre = self.t_inf = 0.0  # 마지막 호출의 전처리/추론 시간(ms)

    def predict(self, bgr):
        t0 = time.perf_counter()
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)          # 채널 순서 주의!
        img = cv2.resize(img, (self.w, self.h))
        img = np.expand_dims(img, 0).astype(self.inp["dtype"])  # 정규화는 모델 내부에서 처리
        t1 = time.perf_counter()
        self.it.set_tensor(self.inp["index"], img)
        self.it.invoke()
        y = self.it.get_tensor(self.out["index"])[0].astype(np.float32)
        t2 = time.perf_counter()
        scale, zero = self.out["quantization"]
        if scale:  # INT8 모델 출력은 역양자화
            y = (y - zero) * scale
        self.t_pre, self.t_inf = (t1 - t0) * 1000, (t2 - t1) * 1000
        return y


class ActionSender:
    def __init__(self, mode, pc=None):
        self.mode = mode
        self.sock = None
        if mode == "udp":
            host, port = pc.split(":")
            self.addr = (host, int(port))
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if mode == "xdotool" and not shutil.which("xdotool"):
            print("xdotool 이 없습니다: sudo apt install xdotool (동작 없이 계속)")

    def send(self, event):
        if self.mode == "udp":
            self.sock.sendto(json.dumps(event).encode("utf-8"), self.addr)
        elif self.mode == "xdotool" and shutil.which("xdotool"):
            subprocess.Popen(["xdotool", "key", XDOTOOL_KEYS.get(event["key"], event["key"])])


def mem_mb():
    """현재 프로세스 메모리(RSS, MB). 리눅스(/proc) 전용."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float("nan")


def cpu_temp():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read()) / 1000
    except OSError:
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--action", default="none", choices=["none", "udp", "xdotool"])
    ap.add_argument("--pc", default=None, help="udp 모드: 노트북 IP:포트 (예 192.168.0.10:5005)")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.75)
    ap.add_argument("--cooldown", type=float, default=1.5)
    ap.add_argument("--skip", type=int, default=1, help="N프레임마다 1번 추론")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--log", default="../results/events.jsonl")
    ap.add_argument("--no-rearm", action="store_true", help="같은 제스처 유지 시 반복 동작 허용")
    ap.add_argument("--mjpg", action="store_true", help="카메라 MJPG 30fps 요청")
    ap.add_argument("--no-view", action="store_true", help="화면 출력 없이 실행 (SSH 측정용)")
    args = ap.parse_args()
    if args.action == "udp" and not args.pc:
        ap.error("--action udp 는 --pc IP:포트 가 필요합니다")

    os.makedirs("../results", exist_ok=True)
    os.makedirs("../failures", exist_ok=True)
    labels = load_labels(args.labels)
    clf = Classifier(args.model, args.threads)
    stab = Stabilizer(args.frames, args.threshold, args.cooldown,
                      ignore=[c for c in labels if c not in ACTIONS], rearm=not args.no_rearm)
    sender = ActionSender(args.action, args.pc)
    print("input:", clf.inp["shape"], clf.inp["dtype"], "| output:", clf.out["shape"], clf.out["dtype"])

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if args.mjpg:  # USB 웹캠 기본(YUYV)은 640x480 에서 15fps 안팎으로 제한되는 경우가 많음
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # 형식 변경 후 해상도 다시 지정
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    cam_info = {"fourcc": "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)),
                "fps_reported": cap.get(cv2.CAP_PROP_FPS)}
    print("camera:", cam_info)

    stats = {k: [] for k in ("capture", "preprocess", "inference", "post_draw", "loop")}
    events, n_frames, n_infer = [], 0, 0
    label, conf, fired_show = "none", 0.0, 0
    log = open(args.log, "a", encoding="utf-8")
    t_start = time.time()

    # --no-view 일 때는 Ctrl+C 로 종료해도 세션 요약이 저장되도록 처리
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    while cap.isOpened() and not stop["flag"]:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        t1 = time.perf_counter()
        roi = crop_roi(frame)
        n_frames += 1

        fired = None
        if n_frames % args.skip == 0:  # 건너뛴 프레임은 직전 결과 유지
            probs = clf.predict(roi)
            n_infer += 1
            stats["preprocess"].append(clf.t_pre)
            stats["inference"].append(clf.t_inf)
            idx = int(np.argmax(probs))
            label, conf = labels[idx], float(probs[idx])
            fired = stab.update(label, conf)

        if fired and fired in ACTIONS:
            event = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "gesture": fired,
                     "confidence": round(conf, 3), "key": ACTIONS[fired]}
            sender.send(event)
            events.append(event)
            log.write(json.dumps(event, ensure_ascii=False) + "\n")
            log.flush()
            print(event)
            fired_show = 10  # 10프레임 동안 화면에 표시

        key = -1
        if not args.no_view:
            text = label if conf >= args.threshold else "uncertain"
            draw_roi(frame, (0, 0, 255) if fired_show else (0, 255, 0))
            loop_ms = np.mean(stats["loop"][-30:]) if stats["loop"] else 0
            cv2.putText(frame, f"{text} {conf:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"FPS {1000 / max(loop_ms, 1e-6):.1f} | infer {clf.t_inf:.0f}ms",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if fired_show:
                last = events[-1]["gesture"] if events else ""
                cv2.putText(frame, f"ACTION: {last}", (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                fired_show -= 1
            cv2.imshow("gesture remote", frame)
            key = cv2.waitKey(1) & 0xFF
        t2 = time.perf_counter()

        stats["capture"].append((t1 - t0) * 1000)
        stats["post_draw"].append((t2 - t1) * 1000 - (clf.t_pre + clf.t_inf if n_frames % args.skip == 0 else 0))
        stats["loop"].append((t2 - t0) * 1000)

        if key == ord("q"):
            break
        if key == ord("s"):  # 오인식 프레임 저장: 파일명에 모델의 예측 결과 기록
            path = f"../failures/pred-{label}_{conf:.2f}_{int(time.time() * 1000)}.jpg"
            cv2.imwrite(path, roi)
            print("saved", path)

    duration = time.time() - t_start
    log.close()
    cap.release()
    cv2.destroyAllWindows()

    # 세션 요약 (보고서용 수치)
    summary = {
        "model": os.path.basename(args.model),
        "settings": {"frames": args.frames, "threshold": args.threshold, "cooldown": args.cooldown,
                     "skip": args.skip, "threads": args.threads,
                     "rearm": not args.no_rearm, "camera": cam_info},
        "duration_s": round(duration, 1),
        "frames": n_frames, "inferences": n_infer,
        "avg_fps": round(n_frames / max(duration, 1e-6), 1),
        "stage_ms": {k: round(float(np.mean(v)), 2) for k, v in stats.items() if v},
        "memory_MB": round(mem_mb(), 1), "cpu_temp_C": cpu_temp(),
        "events": len(events),
        "events_per_min": round(len(events) / max(duration / 60, 1e-6), 2),
        "events_by_gesture": {g: sum(e["gesture"] == g for e in events) for g in ACTIONS},
    }
    out = f"../results/session_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("저장:", out)


if __name__ == "__main__":
    main()
