"""
Colab 학습 스크립트: 전이학습(MobileNetV2 / DenseNet121) + TFLite 변환(FP32 / Dynamic / INT8).
Colab 셀에 그대로 붙여넣거나 !python train_colab.py 로 실행.

dataset/ 구조:  dataset/none/*.jpg, dataset/fist/*.jpg, ...
"""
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
AUTOTUNE = tf.data.AUTOTUNE
train_ds, val_ds = train_ds.prefetch(AUTOTUNE), val_ds.prefetch(AUTOTUNE)

# 2) 모델: 증강 + 전처리 + 사전학습 backbone(고정) + 새 head
augment = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.2),
    tf.keras.layers.RandomBrightness(0.2),
])  # 좌우반전은 point/v_sign 방향 의미가 없으면 추가 가능

if BACKBONE == "mobilenetv2":
    base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
    preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
else:
    base = tf.keras.applications.DenseNet121(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
    preprocess = tf.keras.applications.densenet.preprocess_input
base.trainable = False

inputs = tf.keras.Input((IMG, IMG, 3))          # 입력: 0~255 RGB (라즈베리파이 코드와 동일)
x = augment(inputs)
x = preprocess(x)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
          callbacks=[tf.keras.callbacks.ModelCheckpoint("best.keras", save_best_only=True,
                                                        monitor="val_accuracy")])
model = tf.keras.models.load_model("best.keras")

# 3) 혼동행렬 (보고서용)
y_true, y_pred = [], []
for xb, yb in val_ds:
    y_true += list(yb.numpy())
    y_pred += list(np.argmax(model.predict(xb, verbose=0), 1))
print(tf.math.confusion_matrix(y_true, y_pred).numpy())

# 4) TFLite 변환 3종
with open("labels.txt", "w") as f:
    f.write("\n".join(CLASSES))

conv = tf.lite.TFLiteConverter.from_keras_model(model)
open(f"gesture_{BACKBONE}_fp32.tflite", "wb").write(conv.convert())

conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
open(f"gesture_{BACKBONE}_dynamic.tflite", "wb").write(conv.convert())


def representative_data():
    for xb, _ in train_ds.take(20):
        for img in xb[:5]:
            yield [tf.expand_dims(tf.cast(img, tf.float32), 0)]


conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = representative_data
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.uint8
conv.inference_output_type = tf.uint8
open(f"gesture_{BACKBONE}_int8.tflite", "wb").write(conv.convert())
print("done")
