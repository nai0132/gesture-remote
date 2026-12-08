"""
TFLite 모델 비교 평가: 정확도 / 클래스별 정확도 / 혼동행렬 / 크기 / 추론 시간.
FP32 → Dynamic → INT8 변환 시 정확도 손실(%p)과 크기·속도 변화를 한 표로 만든다.

    # 라즈베리파이 또는 Colab 에서 실행
    python evaluate_tflite.py --data ../dataset --files ../models/val_files.txt \
        --labels ../models/labels.txt ../models/*.tflite

    --files 를 주면 학습에 쓰지 않은 검증 이미지 목록만 평가한다 (train_colab.py 가 생성).
    결과: ../results/model_compare.csv, ../results/confusion_<모델명>.csv
"""
import argparse
import csv
import os
import time

import cv2
import numpy as np

from common import load_labels
from gesture_remote import Classifier


def list_images(data_dir, labels, files_txt=None):
    items = []
    if files_txt:
        with open(files_txt, encoding="utf-8") as f:
            for line in f:
                rel = line.strip().replace("\\", "/")
                if rel:
                    cls = rel.split("/")[-2]
                    items.append((os.path.join(data_dir, rel), labels.index(cls)))
    else:
        for ci, cls in enumerate(labels):
            d = os.path.join(data_dir, cls)
            for fn in sorted(os.listdir(d)):
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    items.append((os.path.join(d, fn), ci))
    return items


def evaluate(model_path, items, n_cls):
    clf = Classifier(model_path)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    times = []
    for path, y in items:
        img = cv2.imread(path)
        if img is None:
            continue
        t0 = time.perf_counter()
        probs = clf.predict(img)
        times.append((time.perf_counter() - t0) * 1000)
        cm[y, int(np.argmax(probs))] += 1
    acc = np.trace(cm) / max(cm.sum(), 1)
    per_cls = cm.diagonal() / np.maximum(cm.sum(1), 1)
    return acc, per_cls, cm, float(np.mean(times[5:] or times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--data", required=True, help="dataset 폴더 (클래스별 하위 폴더)")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--files", default=None, help="평가할 이미지 목록 (dataset 기준 상대경로)")
    ap.add_argument("--out", default="../results")
    args = ap.parse_args()

    labels = load_labels(args.labels)
    items = list_images(args.data, labels, args.files)
    print(f"평가 이미지 {len(items)}장")
    os.makedirs(args.out, exist_ok=True)

    rows, base_acc, base_size = [], None, None
    for m in args.models:
        name = os.path.splitext(os.path.basename(m))[0]
        size = os.path.getsize(m) / 1e6
        acc, per_cls, cm, ms = evaluate(m, items, len(labels))
        base_acc = acc if base_acc is None else base_acc
        base_size = size if base_size is None else base_size
        rows.append({
            "model": name, "size_MB": round(size, 2), "size_ratio": round(size / base_size, 3),
            "accuracy": round(acc * 100, 2), "acc_drop_%p": round((base_acc - acc) * 100, 2),
            "infer_ms": round(ms, 1), "FPS(infer)": round(1000 / ms, 1),
            **{f"acc_{c}": round(p * 100, 1) for c, p in zip(labels, per_cls)},
        })
        with open(os.path.join(args.out, f"confusion_{name}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["true\\pred"] + labels)
            for c, r in zip(labels, cm):
                w.writerow([c] + list(r))

    # 첫 번째 모델(보통 FP32)을 기준으로 크기 비율, 정확도 손실 계산
    with open(os.path.join(args.out, "model_compare.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'model':32s} {'MB':>7s} {'ratio':>6s} {'acc%':>6s} {'drop':>6s} {'ms':>7s} {'FPS':>6s}")
    for r in rows:
        print(f"{r['model']:32s} {r['size_MB']:7.2f} {r['size_ratio']:6.2f} {r['accuracy']:6.2f} "
              f"{r['acc_drop_%p']:6.2f} {r['infer_ms']:7.1f} {r['FPS(infer)']:6.1f}")
    print(f"\n저장: {args.out}/model_compare.csv")


if __name__ == "__main__":
    main()
