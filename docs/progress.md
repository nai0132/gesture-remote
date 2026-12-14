# 진행 상황

| 주차 | 목표 | 상태 |
|---|---|---|
| 1주차 | 주제 선정, 기존 가위바위보 코드 분석(BGR→RGB 버그 발견), 프로젝트 코드 골격 작성 | 완료 |
| 2주차 | 전체 코드 구현 완료 (평가·측정, Pruning, PC 연동, 단위 테스트) | 완료 |
| 2~3주차 | 웹캠 데이터 수집, Colab 전이학습, 라즈베리파이 실측 | 진행 중 |
| 3주차 | 라즈베리파이 실시간 추론 + 안정화 + PC 연동(UDP), 오인식 분석 | 예정 |
| 4주차 | 경량화 비교 (FP32 / Dynamic / INT8), 데모 영상, 결과 보고서 | 예정 |

## 실험 기록

### 1. 기존 모델 기준값 (수업 제공 RPS DenseNet)
| 항목 | BGR 버그 수정 전 | 수정 후 |
|---|---|---|
| 가위/바위/보 각 10회 정답 수 (/30) | | |
| 추론 시간(ms) / FPS (모델 단독, 64×64 입력) | 8.2 ± 4.2 ms / 122.1 FPS | 동일 (모델 변경 없음) |

### 2. 데이터셋
| 클래스 | none | fist | palm | v_sign | thumbs_up | point |
|---|---|---|---|---|---|---|
| 이미지 수 | | | | | | |

### 3. 모델 비교 (라즈베리파이 5, `evaluate_tflite.py`)
| 모델 | 크기(MB) | 검증 정확도(%) | FP32 대비 손실(%p) | 추론(ms) | FPS | 비고 |
|---|---|---|---|---|---|---|
| 기존 RPS DenseNet (참고) | 27.92 | - | - | 8.2 | 122.1 | 수업 제공, XNNPACK 사용 |
| MobileNetV2 FP32 | | | 0 | | | |
| MobileNetV2 Dynamic | | | | | | |
| MobileNetV2 INT8 | | | | | | |
| DenseNet121 INT8 | | | | | | |

### 3-1. Pruning 비교 (`prune_colab.py` + 라즈베리파이 `evaluate_tflite.py`)
| 모델 | 0 비율(%) | 정확도(%) | 크기(MB) | 압축 크기(MB) | 추론(ms) |
|---|---|---|---|---|---|
| INT8 (Pruning 없음) | | | | | |
| Pruning 30% + INT8 | | | | | |
| Pruning 50% + INT8 | | | | | |
| Pruning 70% + INT8 | | | | | |

### 4. 실시간 파이프라인 단계별 시간 (`results/session_*.json`)
| 설정 | capture | preprocess | inference | post/draw | 전체 FPS | 메모리(MB) |
|---|---|---|---|---|---|---|
| INT8, skip 1 | | | | | | |
| INT8, skip 2 | | | | | | |

### 5. 안정화 효과
| 설정 | 1분간 오작동 횟수 | 의도한 동작 인식률 |
|---|---|---|
| 안정화 없음 (`--frames 1 --threshold 0 --cooldown 0`) | | |
| 8프레임 + conf 0.75 + 쿨다운 1.5초 | | |

### 6. 오인식 사례 (`failures/`)
| 실제 | 예측 | 추정 원인 (조명/거리/배경/각도) |
|---|---|---|
| | | |

## 작업 로그
- 2026-11-24: 주제 확정 (비접촉 제스처 리모컨), 저장소 생성, 코드 골격 업로드
- 2026-12-02: 평가/측정 코드 추가
  - `evaluate_tflite.py`: 모델별 정확도, INT8 정확도 손실, 크기, 추론 시간, 혼동행렬
  - `gesture_remote.py`: 단계별 처리 시간, 메모리, 프레임 스킵, 오인식 프레임 저장, 안정화 on/off 비교
  - `pc_receiver.py`: 라즈베리파이 → 노트북 UDP 연동으로 실제 슬라이드 조작
  - `train_colab.py`: fine-tuning, 학습 곡선, 검증 이미지 목록, 증강 on/off
- 2026-12-08: 코드 구현 완료
  - `prune_colab.py`: 가중치 Pruning 30/50/70% + INT8, 정확도·0 비율·압축 크기 비교
  - `stabilizer.py` 분리 + `tests/test_stabilizer.py` 단위 테스트 6종
  - TFLite 변환 실패 시 SavedModel 경로로 재시도 (Colab Keras 3 대응)
- 2026-12-14: 라즈베리파이 실기기 확인
  - `tests/test_stabilizer.py` 6개 테스트 통과 (Python 3.11.11, .venv311)
  - 기존 RPS DenseNet 기준값: 27.92MB, 추론 8.2 ± 4.2 ms, 122.1 FPS (benchmark.py, 워밍업 10회 + 100회 평균)
