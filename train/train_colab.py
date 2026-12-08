"""
Colab 학습 스크립트: 전이학습(MobileNetV2 / DenseNet121) + TFLite 변환(FP32 / Dynamic / INT8).
Colab 셀에 그대로 붙여넣거나 !python train_colab.py 로 실행.

Colab 사용 순서:
    1) 라즈베리파이에서 수집한 dataset 폴더를 zip 으로 묶어 Colab 에 업로드
    2) !unzip -q dataset.zip   → dataset/none/*.jpg, dataset/fist/*.jpg, ...
    3) 이 스크립트 실행 (BACKBONE, IMG, USE_AUGMENT 를 바꿔 가며 비교 실험)
    4) 생성 파일을 내려받아 models/ 에 넣기:
       gesture_<backbone>_fp32/dynamic/int8.tflite, labels.txt, val_files.txt, curve_<backbone>.png
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

DATA_DIR = "dataset"
IMG = 96                    # 64 / 96 / 128 비교 실험 가능
BACKBONE = "mobilenetv2"    # "mobilenetv2" 또는 "densenet121"
EPOCHS = 15
CLASSES = ["none", "fist", "palm", "v_sign", "thumbs_up", "point"]

# 1) 데이터 로딩 (train/val 8:2)
kw = dict(image_size=(IMG, IMG), batch_size=32, class_names=CLASSES, seed=123, validation_split=0.2)
train_ds = tf.keras.utils.image_dataset_from_directory(DATA_DIR, subset="training", **kw)
val_ds = tf.keras.utils.image_dataset_from_directory(DATA_DIR, subset="validation", **kw)

# 검증 이미지 목록 저장 → 라즈베리파이에서 evaluate_tflite.py --files 로 같은 이미지 평가
with open("val_files.txt", "w") as f:
    f.write("\n".join(os.path.relpath(p, DATA_DIR).replace("\\", "/") for p in val_ds.file_paths))
for name, ds in [("train", train_ds), ("val", val_ds)]:
    counts = np.bincount(np.concatenate([y.numpy() for _, y in ds]), minlength=len(CLASSES))
    print(name, dict(zip(CLASSES, counts.tolist())))  # 클래스별 데이터 수 (보고서용)
AUTOTUNE = tf.data.AUTOTUNE
raw_train_ds = train_ds  # INT8 보정(calibration)용 원본

# 데이터 증강은 학습 데이터 파이프라인에서만 적용 → 변환되는 TFLite 모델에는 포함되지 않음
USE_AUGMENT = True  # False 로 한 번 더 학습해 증강 전/후 정확도 비교
augment = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.2),
    tf.keras.layers.RandomBrightness(0.2, value_range=(0, 255)),
])  # 상하반전은 손 모양 의미가 바뀌므로 사용하지 않음
if USE_AUGMENT:
    train_ds = train_ds.map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=AUTOTUNE)
train_ds, val_ds = train_ds.prefetch(AUTOTUNE), val_ds.prefetch(AUTOTUNE)

# 2) 모델: 전처리 층 + 사전학습 backbone(고정) + 새 head
#    전처리를 모델 안에 넣어서 라즈베리파이에서는 0~255 RGB 를 그대로 입력
if BACKBONE == "mobilenetv2":
    base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
    preprocess = [tf.keras.layers.Rescaling(1 / 127.5, offset=-1)]               # → [-1, 1]
else:
    base = tf.keras.applications.DenseNet121(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
    preprocess = [tf.keras.layers.Rescaling(1 / 255.0),                           # ImageNet 평균/표준편차
                  tf.keras.layers.Normalization(mean=[0.485, 0.456, 0.406],
                                                variance=[0.229 ** 2, 0.224 ** 2, 0.225 ** 2])]
base.trainable = False

inputs = tf.keras.Input((IMG, IMG, 3))          # 입력: 0~255 RGB (라즈베리파이 코드와 동일)
x = inputs
for layer in preprocess:
    x = layer(x)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
ckpt = tf.keras.callbacks.ModelCheckpoint("best.keras", save_best_only=True, monitor="val_accuracy")
hist1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=[ckpt])

# 2-2) Fine-tuning: backbone 마지막 20개 층만 풀고 작은 학습률로 추가 학습
FINE_TUNE_EPOCHS = 5
base.trainable = True
for layer in base.layers[:-20]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
hist2 = model.fit(train_ds, validation_data=val_ds, epochs=FINE_TUNE_EPOCHS, callbacks=[ckpt])
model = tf.keras.models.load_model("best.keras")

# 학습 곡선 저장 (보고서용)
acc = hist1.history["accuracy"] + hist2.history["accuracy"]
val = hist1.history["val_accuracy"] + hist2.history["val_accuracy"]
plt.plot(acc, label="train")
plt.plot(val, label="val")
plt.axvline(EPOCHS - 0.5, ls="--", c="gray", label="fine-tune start")
plt.xlabel("epoch")
plt.ylabel("accuracy")
plt.legend()
plt.savefig(f"curve_{BACKBONE}.png", dpi=120)
print("best val_accuracy:", max(val))

# 3) 혼동행렬 (보고서용)
y_true, y_pred = [], []
for xb, yb in val_ds:
    y_true += list(yb.numpy())
    y_pred += list(np.argmax(model.predict(xb, verbose=0), 1))
print(tf.math.confusion_matrix(y_true, y_pred).numpy())

# 4) TFLite 변환 3종
with open("labels.txt", "w") as f:
    f.write("\n".join(CLASSES))


def convert(model, configure=None):
    """Keras → TFLite. Keras 3 에서 from_keras_model 이 실패하면 SavedModel 경로로 재시도."""
    makers = [lambda: tf.lite.TFLiteConverter.from_keras_model(model),
              lambda: (model.export("saved_model_tmp"), tf.lite.TFLiteConverter.from_saved_model("saved_model_tmp"))[1]]
    for make in makers:
        try:
            conv = make()
            if configure:
                configure(conv)
            return conv.convert()
        except Exception as e:  # noqa: BLE001
            print("변환 실패, 다른 방법으로 재시도:", e)
    raise RuntimeError("TFLite 변환 실패")


def representative_data():
    for xb, _ in raw_train_ds.take(20):
        for img in xb[:5]:
            yield [tf.expand_dims(tf.cast(img, tf.float32), 0)]


def dynamic_range(conv):
    conv.optimizations = [tf.lite.Optimize.DEFAULT]


def full_int8(conv):
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative_data
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    conv.inference_output_type = tf.uint8


for kind, cfg in [("fp32", None), ("dynamic", dynamic_range), ("int8", full_int8)]:
    with open(f"gesture_{BACKBONE}_{kind}.tflite", "wb") as f:
        f.write(convert(model, cfg))
print("done")
