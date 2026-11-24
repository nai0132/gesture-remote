# 비접촉 제스처 리모컨 (On-device AI, Raspberry Pi 5)

웹캠으로 손 제스처를 인식해 PC(발표 슬라이드·미디어)를 조작하는 온디바이스 AI 시스템입니다.
수업 실습(가위바위보 DenseNet TFLite)을 확장해 **직접 수집한 데이터 → 전이학습 → 경량화 → 라즈베리파이 실시간 동작**까지 수행합니다.

## 시스템 구조
```
USB 웹캠 → ROI 크롭 → BGR→RGB, resize → TFLite 추론 (Raspberry Pi 5)
        → 안정화(8프레임 연속, conf ≥ 0.75, 1.5초 쿨다운) → 키 입력 + JSON 로그
```

| 제스처 | 동작 |
|---|---|
| point (검지) | 다음 슬라이드 (→) |
| v_sign | 이전 슬라이드 (←) |
| fist | 재생/정지 (Space) |
| thumbs_up | 슬라이드쇼 시작 (F5) |
| palm, none | 대기 |

## 폴더 구조
```
src/collect_data.py    웹캠 데이터 수집 (숫자키로 클래스별 저장)
src/gesture_remote.py  라즈베리파이 실시간 추론 + 안정화 + 동작 실행
src/benchmark.py       모델 크기/추론 시간/FPS 측정
src/common.py          클래스 목록, ROI 설정
train/train_colab.py   Colab 전이학습 + TFLite 변환 (FP32 / Dynamic / INT8)
models/                변환된 .tflite, labels.txt
docs/progress.md       주차별 진행 상황
```

## 실행 방법 (라즈베리파이, .venv311 환경)
```bash
cd src
python collect_data.py --out ../dataset --user 이름          # 1) 데이터 수집
# 2) dataset 을 Colab 에 올려 train_colab.py 실행 → models/ 에 .tflite 복사
python benchmark.py ../models/*.tflite                       # 3) 경량화 비교
DISPLAY=:0 python gesture_remote.py --model ../models/gesture_mobilenetv2_int8.tflite \
    --labels ../models/labels.txt --action xdotool          # 4) 실시간 동작
```

## 진행 상황
[docs/progress.md](docs/progress.md) 참고
