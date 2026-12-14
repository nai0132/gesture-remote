# 비접촉 제스처 리모컨 (On-device AI, Raspberry Pi 5)

웹캠으로 손 제스처를 인식해 PC(발표 슬라이드·미디어)를 조작하는 온디바이스 AI 시스템입니다.
수업 실습(가위바위보 DenseNet TFLite)을 확장해 **직접 수집한 데이터 → 전이학습 → 경량화(INT8) → 라즈베리파이 실시간 동작 → PC 연동**까지 수행합니다.

## 시스템 구조
```
[Raspberry Pi 5]  USB 웹캠 → ROI 크롭 → BGR→RGB, resize → TFLite 추론
                 → 안정화(8프레임 연속, conf ≥ 0.75, 1.5초 쿨다운) → JSON 이벤트
                        │ UDP (같은 Wi-Fi)
[노트북]          pc_receiver.py → 키 입력 → PowerPoint 슬라이드 조작
```

| 제스처 | 동작 |
|---|---|
| point (검지) | 다음 슬라이드 (→) |
| v_sign | 이전 슬라이드 (←) |
| fist | 화면 검게 하기 / 되돌리기 (B) |
| thumbs_up | 슬라이드쇼 시작 (F5) |
| palm, none | 대기 |

## 폴더 구조
```
src/collect_data.py     웹캠 데이터 수집 (숫자키 0~5 로 클래스별 저장)
src/gesture_remote.py   실시간 추론 + 안정화 + 동작 전송 + 단계별 시간/메모리 측정
src/pc_receiver.py      노트북에서 이벤트 수신 → 키 입력
src/evaluate_tflite.py  TFLite 모델 비교 (정확도, INT8 정확도 손실, 크기, 추론 시간, 혼동행렬)
src/benchmark.py        모델 추론 속도만 빠르게 측정
src/stabilizer.py       다중 프레임 안정화 로직 (8프레임 연속 + confidence + 쿨다운)
src/common.py           클래스 목록, ROI 설정
train/train_colab.py    Colab 전이학습(+fine-tuning) + TFLite 변환 (FP32 / Dynamic / INT8)
train/prune_colab.py    Colab Pruning 30/50/70% 실험 (정확도, 0 비율, 압축 크기 비교)
tests/test_stabilizer.py 안정화 로직 단위 테스트 (카메라/모델 불필요)
models/                 .tflite, labels.txt, val_files.txt
results/                측정 결과 (model_compare.csv, session_*.json)
docs/progress.md        주차별 진행 상황, 실험 기록표
```

## 실행 방법
라즈베리파이는 수업 환경(`.venv311`, numpy 1.26.4, tflite-runtime, opencv-python)을 사용합니다.
```bash
cd src
# 1) 데이터 수집 (라즈베리파이)
python collect_data.py --out ../dataset --user 이름

# 2) dataset.zip 을 Colab 에 올려 train/train_colab.py → train/prune_colab.py 실행
#    → .tflite, labels.txt, val_files.txt 를 models/ 에 복사

# 3) 모델 비교 (라즈베리파이): FP32 대비 INT8 정확도 손실, 크기, 속도
python evaluate_tflite.py --data ../dataset --files ../models/val_files.txt --labels ../models/labels.txt \
    ../models/gesture_mobilenetv2_fp32.tflite ../models/gesture_mobilenetv2_dynamic.tflite ../models/gesture_mobilenetv2_int8.tflite

# 4) 실시간 동작
python pc_receiver.py --port 5005                           # 노트북에서 (pip install pyautogui)
DISPLAY=:0 python gesture_remote.py --model ../models/gesture_mobilenetv2_int8.tflite \
    --labels ../models/labels.txt --action udp --pc <노트북IP>:5005

# 5) 비교 실험
python gesture_remote.py ... --frames 1 --threshold 0 --cooldown 0   # 안정화 끔 → 오작동 횟수 비교
python gesture_remote.py ... --skip 2                                 # 2프레임마다 추론 → FPS 비교
```
실시간 실행 중 `s` 키를 누르면 현재 손 영역 이미지가 `failures/`에 저장됩니다. 저장된 이미지는 오인식 원인 분석에 씁니다.
종료(`q`)하면 평균 FPS, 단계별 처리 시간(capture/preprocess/inference/post), 메모리, 이벤트 수가 `results/session_*.json`에 저장됩니다.

## 주요 기능
- **전이학습**: ImageNet 사전학습 MobileNetV2 / DenseNet121 + 새 분류 head, fine-tuning, 데이터 증강 on/off 비교
- **경량화**: Dynamic Range / Full INT8 양자화, 가중치 Pruning 30/50/70%
- **장치 평가**: 라즈베리파이에서 정확도 손실(%p), 크기, 추론 시간, 단계별 처리 시간, 메모리, CPU 온도 측정
- **실시간 신뢰성**: 다중 프레임 안정화로 오작동 억제, 안정화 on/off 비교 실험
- **시스템 연동**: 라즈베리파이 → 노트북 UDP 이벤트 → 실제 슬라이드 조작, JSON 이벤트 로그
- **오류 분석**: 실행 중 오인식 프레임 저장, 클래스별 혼동행렬

## 검증 상태
- 코드 구현 완료. 라즈베리파이·Colab 실기기 실행 결과는 [docs/progress.md](docs/progress.md)에 순차 기록
- 안정화 로직 단위 테스트: `python tests/test_stabilizer.py`

## 진행 상황
[docs/progress.md](docs/progress.md) 참고
