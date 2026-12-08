"""
Colab Pruning 실험 (강의 03 경량화): 가중치 크기 기반 가지치기 30/50/70% 비교.

train_colab.py 를 먼저 실행해 같은 Colab 런타임에 best.keras 와 dataset/ 가 있어야 한다.
    !python prune_colab.py

방법: Conv/Dense 가중치 중 절댓값이 작은 순서로 sparsity 비율만큼 0으로 만든 뒤,
      0을 유지(mask)한 채 짧게 재학습 → TFLite(FP32, INT8) 변환 → 정확도/크기 비교.
      (tensorflow-model-optimization 은 Keras 3 와 호환 문제가 있어 직접 mask 방식으로 구현)

주의: TFLite 는 0 이 많아도 파일 크기/속도가 그대로일 수 있다. 0 이 많으면 압축(gzip) 크기가 줄어든다.
      속도는 반드시 라즈베리파이에서 evaluate_tflite.py 로 측정한다.
결과: prune_compare.csv, gesture_<backbone>_prune<NN>_{fp32,int8}.tflite
"""
import csv
import gzip

import numpy as np
import tensorflow as tf

DATA_DIR = "dataset"
IMG = 96                    # train_colab.py 와 같게
BACKBONE = "mobilenetv2"    # train_colab.py 와 같게
CLASSES = ["none", "fist", "palm", "v_sign", "thumbs_up", "point"]
SPARSITIES = [0.3, 0.5, 0.7]
FT_EPOCHS = 3

# 같은 seed 로 train_colab.py 와 동일한 train/val 분할
kw = dict(image_size=(IMG, IMG), batch_size=32, class_names=CLASSES, seed=123, validation_split=0.2)
raw_train_ds = tf.keras.utils.image_dataset_from_directory(DATA_DIR, subset="training", **kw)
val_ds = tf.keras.utils.image_dataset_from_directory(DATA_DIR, subset="validation", **kw)
train_ds = raw_train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.cache()


def prunable_kernels(model):
    """모델 안(backbone 포함)의 Conv2D / DepthwiseConv2D / Dense 가중치 목록."""
    found = []

    def walk(layer):
        for sub in getattr(layer, "layers", []):
            walk(sub)
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D, tf.keras.layers.Dense)):
            k = layer.depthwise_kernel if hasattr(layer, "depthwise_kernel") else layer.kernel
            found.append(k)

    walk(model)
    return found


def apply_masks(kernels, sparsity):
    pairs = []
    for v in kernels:
        w = np.array(v.numpy())
        thr = np.quantile(np.abs(w), sparsity)
        mask = (np.abs(w) > thr).astype(w.dtype)
        v.assign(w * mask)
        pairs.append((v, tf.constant(mask)))
    return pairs


class KeepMask(tf.keras.callbacks.Callback):
    """재학습 중에도 가지친 가중치가 0 으로 유지되도록 매 batch 후 mask 재적용."""

    def __init__(self, pairs):
        super().__init__()
        self.pairs = pairs

    def on_train_batch_end(self, batch, logs=None):
        for v, m in self.pairs:
            v.assign(tf.convert_to_tensor(v) * m)


def zero_ratio(kernels):
    total = sum(int(np.prod(v.shape)) for v in kernels)
    zeros = sum(int(np.sum(np.array(v.numpy()) == 0)) for v in kernels)
    return zeros / total


def representative_data():
    for xb, _ in raw_train_ds.take(20):
        for img in xb[:5]:
            yield [tf.expand_dims(tf.cast(img, tf.float32), 0)]


def to_tflite(model, path, int8):
    def configure(conv):
        if int8:
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.representative_dataset = representative_data
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            conv.inference_input_type = tf.uint8
            conv.inference_output_type = tf.uint8

    # Keras 3 에서 from_keras_model 이 실패하면 SavedModel 경로로 재시도
    makers = [lambda: tf.lite.TFLiteConverter.from_keras_model(model),
              lambda: (model.export("saved_model_tmp"), tf.lite.TFLiteConverter.from_saved_model("saved_model_tmp"))[1]]
    for make in makers:
        try:
            conv = make()
            configure(conv)
            data = conv.convert()
            break
        except Exception as e:  # noqa: BLE001
            print("변환 실패, 다른 방법으로 재시도:", e)
    else:
        raise RuntimeError("TFLite 변환 실패")
    with open(path, "wb") as f:
        f.write(data)


def tflite_accuracy(path):
    it = tf.lite.Interpreter(model_path=path)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    correct = total = 0
    for xb, yb in val_ds:
        for x, y in zip(xb.numpy(), yb.numpy()):
            it.set_tensor(inp["index"], np.expand_dims(x, 0).astype(inp["dtype"]))
            it.invoke()
            correct += int(np.argmax(it.get_tensor(out["index"])[0]) == y)
            total += 1
    return correct / total


def sizes(path):
    raw = open(path, "rb").read()
    return len(raw) / 1e6, len(gzip.compress(raw)) / 1e6


rows = []
for sp in [0.0] + SPARSITIES:
    tag = f"prune{int(sp * 100):02d}"
    model = tf.keras.models.load_model("best.keras")
    kernels = prunable_kernels(model)
    if sp > 0:
        model.trainable = True
        pairs = apply_masks(kernels, sp)
        acc_before_ft = model.evaluate(val_ds, verbose=0)[1]
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(train_ds, validation_data=val_ds, epochs=FT_EPOCHS, callbacks=[KeepMask(pairs)])
    else:
        acc_before_ft = None
    keras_acc = model.evaluate(val_ds, verbose=0)[1]

    for kind in ("fp32", "int8"):
        path = f"gesture_{BACKBONE}_{tag}_{kind}.tflite"
        to_tflite(model, path, int8=(kind == "int8"))
        raw_mb, gz_mb = sizes(path)
        rows.append({
            "model": path, "sparsity_target": sp, "zero_ratio": round(zero_ratio(kernels), 3),
            "acc_after_prune_before_ft": None if acc_before_ft is None else round(acc_before_ft * 100, 2),
            "keras_acc": round(keras_acc * 100, 2),
            "tflite_acc": round(tflite_accuracy(path) * 100, 2),
            "size_MB": round(raw_mb, 2), "gzip_MB": round(gz_mb, 2),
        })
        print(rows[-1])

with open("prune_compare.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print(f"\n{'model':40s} {'zero%':>6s} {'acc%':>6s} {'MB':>6s} {'gzipMB':>7s}")
for r in rows:
    print(f"{r['model']:40s} {r['zero_ratio'] * 100:6.1f} {r['tflite_acc']:6.2f} {r['size_MB']:6.2f} {r['gzip_MB']:7.2f}")
