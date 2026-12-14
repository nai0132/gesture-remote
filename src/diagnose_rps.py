"""
수업 가위바위보 모델(RPS DenseNet) 오인식 진단 도구.

전처리 조건을 실시간으로 바꿔 가며 어떤 조건에서 틀리는지 비교한다.
  - 색 순서: RGB(정상) / BGR(수업 코드 버그)
  - 입력 영역: 화면 전체를 찌그러뜨려 입력(수업 코드) / 가운데 정사각형만 잘라 입력

    cd ~/gesture-remote/src
    python diagnose_rps.py --model ~/camera_test/cnn/examples/03_CNN_Based_On-Device_AI/RPS_PreTrained_DenseNet.tflite

키:
    b : RGB ↔ BGR 전환          c : 전체 화면 ↔ 가운데 크롭 전환
    z : 지금 '가위'를 내고 있음 → 현재 예측을 정답과 비교해 기록
    x : 지금 '바위(주먹)'       v : 지금 '보'
    s : 현재 화면 캡처 저장      q : 종료 (조건별 결과를 results/rps_diagnosis.json 에 저장)

오른쪽 위 작은 화면 = 모델이 실제로 보는 64×64 입력 (모델이 RGB 로 학습되었다고 가정한 색)
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    import tensorflow.lite as tflite

LABELS = ["scissors", "rock", "paper"]   # 수업 모델 출력 순서
TRUTH_KEYS = {ord("z"): 0, ord("x"): 1, ord("v"): 2}


def softmax_if_needed(p):
    if p.min() < 0 or abs(p.sum() - 1) > 0.05:
        e = np.exp(p - p.max())
        return e / e.sum()
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--crop", type=float, default=0.8, help="가운데 크롭 크기 (화면 짧은 변 대비 비율)")
    args = ap.parse_args()

    it = tflite.Interpreter(model_path=args.model)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    h, w = inp["shape"][1:3]
    print("input:", inp["shape"], inp["dtype"], "output:", out["shape"], out["dtype"])

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    use_rgb, use_crop = True, False
    records = {}  # 조건 → 3x3 혼동행렬 (행: 정답, 열: 예측)
    os.makedirs("../results", exist_ok=True)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        H, W = frame.shape[:2]
        s = int(min(H, W) * args.crop)
        x0, y0 = (W - s) // 2, (H - s) // 2
        src = frame[y0:y0 + s, x0:x0 + s] if use_crop else frame

        img = cv2.cvtColor(src, cv2.COLOR_BGR2RGB) if use_rgb else src
        img = cv2.resize(img, (w, h))
        it.set_tensor(inp["index"], np.expand_dims(img, 0).astype(inp["dtype"]))
        it.invoke()
        p = it.get_tensor(out["index"])[0].astype(np.float32)
        scale, zero = out["quantization"]
        if scale:
            p = (p - zero) * scale
        p = softmax_if_needed(p)
        pred = int(np.argmax(p))

        mode = f"{'RGB' if use_rgb else 'BGR'} + {'crop' if use_crop else 'full'}"
        view = frame.copy()
        if use_crop:
            cv2.rectangle(view, (x0, y0), (x0 + s, y0 + s), (0, 255, 0), 2)

        # 클래스별 확률 막대
        for i, name in enumerate(LABELS):
            y = 30 + 30 * i
            color = (0, 0, 255) if i == pred else (255, 255, 255)
            cv2.rectangle(view, (130, y - 15), (130 + int(200 * p[i]), y), color, -1)
            cv2.putText(view, f"{name:8s} {p[i]:.2f}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        cv2.putText(view, f"mode: {mode}  [b]color [c]crop", (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        # 조건별 누적 정답 수
        y = 155
        for m, cm in records.items():
            cm = np.array(cm)
            per = " ".join(f"{LABELS[k][0].upper()}:{cm[k, k]}/{cm[k].sum()}" for k in range(3))
            cv2.putText(view, f"{m}: {np.trace(cm)}/{cm.sum()}  ({per})", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            y += 22

        # 모델이 보는 64x64 입력 (RGB 학습 가정 시 모델이 인식하는 색으로 표시)
        seen = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (160, 160), interpolation=cv2.INTER_NEAREST)
        view[0:160, W - 160:W] = seen
        cv2.putText(view, "model input", (W - 155, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        cv2.imshow("RPS diagnosis", view)
        key = cv2.waitKey(10) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b"):
            use_rgb = not use_rgb
        if key == ord("c"):
            use_crop = not use_crop
        if key in TRUTH_KEYS:
            cm = records.setdefault(mode, [[0] * 3 for _ in range(3)])
            cm[TRUTH_KEYS[key]][pred] += 1
            print(f"[{mode}] 정답={LABELS[TRUTH_KEYS[key]]} 예측={LABELS[pred]} "
                  f"({', '.join(f'{n}:{v:.2f}' for n, v in zip(LABELS, p))})")
        if key == ord("s"):
            path = f"../results/diag_{mode.replace(' + ', '_')}_{int(time.time())}.png"
            cv2.imwrite(path, view)
            print("saved", path)

    cap.release()
    cv2.destroyAllWindows()

    summary = {}
    for m, cm in records.items():
        cm = np.array(cm)
        summary[m] = {
            "accuracy": f"{np.trace(cm)}/{cm.sum()}",
            "per_class": {LABELS[k]: f"{cm[k, k]}/{cm[k].sum()}" for k in range(3)},
            "confusion(row=truth,col=pred)": cm.tolist(),
        }
    with open("../results/rps_diagnosis.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
