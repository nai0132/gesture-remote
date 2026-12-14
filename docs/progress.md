# 진행 상황

| 주차 | 목표 | 상태 |
|---|---|---|
| 1주차 | 주제 선정, 기존 가위바위보 코드 분석(BGR→RGB 버그 발견), 프로젝트 코드 골격 작성 | 완료 |
| 2주차 | 전체 코드 구현 완료 (평가·측정, Pruning, PC 연동, 단위 테스트) | 완료 |
| 2~3주차 | 웹캠 데이터 수집, Colab 전이학습, 라즈베리파이 실측, PPT 연동 시연 | 완료 |
| 3주차 | 라즈베리파이 실시간 추론 + 안정화 + PC 연동(UDP), 오인식 분석 | 예정 |
| 4주차 | 경량화 비교 (FP32 / Dynamic / INT8), 데모 영상, 결과 보고서 | 예정 |

## 실험 기록

### 1. 기존 모델 기준값 (수업 제공 RPS DenseNet)
| 항목 | BGR 버그 수정 전 | 수정 후 |
|---|---|---|
| 인식 결과 (정성 관찰) | 바위(주먹) 항상 paper 로 오인식 | 동일: 가위·보는 정상, 바위만 항상 paper |
| 추론 시간(ms) / FPS (모델 단독, 64×64 입력) | 8.2 ± 4.2 ms / 122.1 FPS | 동일 (모델 변경 없음) |

### 2. 데이터셋
| 클래스 | none | fist | palm | v_sign | thumbs_up | point |
|---|---|---|---|---|---|---|
| 이미지 수 | 300 | 301 | 300 | 300 | 300 | 300 |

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
| INT8, skip 1 (YUYV 기본) | 55.35 | 0.35 | 5.16 | 5.78 | 15.0 | 91.5 |
| INT8, skip 1, MJPG 30fps | | | | | | |
| INT8, skip 2 | | | | | | |

### 5. 안정화 효과
| 설정 | 1분간 오작동 횟수 | 의도한 동작 인식률 |
|---|---|---|
| 안정화 없음 (`--frames 1 --threshold 0 --cooldown 0`) | | |
| 8프레임 + conf 0.75 + 쿨다운 1.5초 | | |

### 6. 오인식 사례 (`failures/`)
| 실제 | 예측 | 추정 원인 (조명/거리/배경/각도) |
|---|---|---|
| rock (수업 RPS 모델) | paper 40회, scissors 12회 (정답 7/59) | 라벨 순서 문제 아님 (보→paper, 가위→scissors 정상). 공개 학습 데이터와 웹캠 환경(각도·배경·거리) 차이로 판단 → 직접 데이터 수집·전이학습 필요 근거 |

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
  - 수업 RPS 모델 진단 (`diagnose_rps.py`): BGR 수정 전후 모두 주먹이 항상 paper 로 인식됨. 보·가위는 정상 → 라벨 순서 문제가 아니라 학습 데이터와 실제 환경의 차이로 판단
  - 진단 정량 결과 (RGB + full, 주먹 59회 기록): rock 정답 7/59 (11.9%), paper 40회, scissors 12회 오인식. rock 최대 확률 0.57 → 모델이 주먹을 확신 있게 인식한 적 없음. 자세에 따라 scissors(0.4~0.7) 또는 paper(0.8~0.9) 쪽으로 쏠림
  - 데이터 수집 완료: 6클래스 총 1,801장 (none 300, fist 301, palm 300, v_sign 300, thumbs_up 300, point 300), 촬영자 1명
  - Colab 전이학습 완료 (MobileNetV2, 96×96, 증강 적용, T4 GPU): train 1,441장 / val 360장, 15 epoch + fine-tuning 5 epoch. 검증 정확도 100% (360/360, 혼동행렬 오분류 0). FP32 / Dynamic / INT8 TFLite 변환 성공
  - 주의: 같은 촬영 세션의 연속 프레임을 무작위로 나눠 train/val 이 매우 비슷함 → 100%는 과대평가 가능. 실제 성능은 라즈베리파이 실시간 테스트로 확인 필요
  - 라즈베리파이 실시간 테스트 성공 (INT8, 81초): 동작 제스처 4종 모두 인식 (confidence 0.77~0.996), 이벤트 10회
  - 단계별 시간: capture 55.35 / preprocess 0.35 / inference 5.16 / post 5.78 ms → 평균 15.0 FPS, 메모리 91.5MB, CPU 61.2°C. 병목은 AI 추론(8%)이 아니라 카메라 읽기(83%)
  - 개선 1: 제스처를 들고 있으면 1.5초마다 반복 동작 (PPT 여러 장 넘어감) → rearm 추가: 다른 제스처를 거쳐야 재동작
  - 개선 2: 카메라 병목 → --mjpg 옵션(MJPG 30fps 요청) 추가, 비교 예정
  - 라즈베리파이 → 노트북 UDP 연동 성공 (같은 Yonsei Wi-Fi, pc_receiver.py --dry-run 으로 제스처 이벤트 수신 확인)
  - 주먹 제스처를 Space(PPT 슬라이드쇼에서 '다음 장'과 겹침) → B(화면 검게 하기)로 변경
  - 재무장(rearm) 적용 후 실시간 테스트 (51초): 이벤트 4회, 같은 제스처 반복 0회 (적용 전 81초 테스트: 10회 중 5회가 1~2초 간격 반복). MJPG 요청은 적용 안 됨 (카메라 YUYV 유지, 14.9 FPS)
  - 최종 시연 성공: 제스처로 노트북 PowerPoint 조작 (데모 영상 19초)
