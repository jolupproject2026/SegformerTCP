# Occluded Risk Prediction System

Bench2Drive의 TCP 자율주행 모델에 예측 가림 마스크를 추가했을 때 주행 성능이 달라지는지 평가한 졸업 프로젝트입니다. 공개 TCP를 기준으로 RGB만 추가 학습한 모델(RGB3)과 예측 마스크를 함께 입력해 추가 학습한 모델(RGB4)을 비교했습니다. 주행 점수와 완주율, 충돌뿐 아니라 제어값 계산에 필요한 시간과 GPU 메모리도 측정했습니다.

## 파이프라인

```text
Bench2Drive 전방 RGB, depth, 객체 주석
  → GT 가림 마스크를 생성해 전방 RGB와 함께 NPZ로 저장
  → 전방 RGB에서 마스크를 예측하도록 SegFormer-B0 학습

Bench2Drive 전방, 좌, 우 RGB와 주행 라벨
  ├─ RGB3 TCP: RGB만 입력해 추가 학습
  └─ RGB4 TCP: RGB에 SegFormer 예측 마스크를 붙여 추가 학습
                              ↓
           CARLA Dev10에서 공개 TCP와 closed-loop 비교
```

GT는 전방 depth 영상과 객체의 3D 경계상자를 이용해 가려진 차량과 보행자 영역을 표시합니다. [GT 마스크 정의](docs/mask_definition.md)

RGB4의 네 번째 입력은 SegFormer가 **전방 RGB 영상**으로 생성한 예측 마스크입니다. 좌우 영역은 0으로 채웁니다. TCP 학습에는 미리 계산한 예측 마스크를 사용하고, CARLA 평가 중에는 매 제어 단계에서 생성합니다. SegFormer의 가중치는 고정한 상태에서 TCP를 추가 학습했습니다.

## 저장소 구조

| 폴더 | 주요 내용 |
| --- | --- |
| `scripts/` | GT 마스크 생성, SegFormer의 학습, 추론, 평가, TCP 학습 데이터 준비 및 Dev10 평가 |
| `src/` | 가림 마스크 계산, 데이터 로더, 4채널 TCP 변환과 학습 로직 |
| `configs/`, `offsets.json` | GT 생성 설정과 객체별 표면 깊이 보정값 |
| `GT/` | 표면 깊이 보정값을 다시 산출하는 도구 |
| `_truncated/` | 과거 실험 코드, 중간 산출물, 운영 문서의 [보관 안내](_truncated/truncated_readme.md) |
| `docs/` | 데이터 형식, Linux GPU 실행 방법, 실험 결과 |
| `tests/` | 데이터, 학습, 모델 변환 및 평가 결과 처리 검증 |

## 실행 과정

1. Bench2Drive 클립으로 GT 마스크와 NPZ를 만듭니다. 클립 단위로 학습, 검증, 테스트 데이터를 나눕니다.
2. SegFormer-B0를 학습하고 검증 balanced MAE로 체크포인트를 선택합니다. 프로젝트에서 사용한 모델은 10 epoch 중 검증 지표가 가장 좋았던 1 epoch 저장본입니다.
3. Bench2Drive 원본 998개 경로를 검사하고 정상 970개 경로로 TCP 인덱스를 구성합니다. 같은 공개 TCP 가중치에서 RGB3, RGB4를 각각 5 epoch까지 학습합니다.
4. CARLA 0.9.15와 Bench2Drive 평가기를 사용해 공개 TCP와 학습 모델을 Dev10의 동일한 10개 경로에서 평가합니다. 평가 중 모델의 조향, 가속, 제동이 다음 프레임에 반영됩니다.

설치, 단계별 실행 명령, 입력 파일은 [Linux GPU 실행 가이드](docs/reproduction.md)에 정리했습니다. 원본 데이터, 학습 가중치와 대용량 평가 로그는 실행 전에 별도로 준비합니다.

## 결과

SegFormer는 테스트 이미지 7,047장에서 balanced MAE **0.05679**를 기록했습니다. 모든 픽셀을 0으로 예측한 기준은 **0.08132**였습니다.

TCP 본 비교에는 공개 TCP와 검증 손실이 가장 낮았던 RGB3, RGB4의 2 epoch 모델을 사용했습니다.

| 모델 | Driving Score ↑ | 평균 진행률 ↑ | 완주 ↑ | 차량 충돌 ↓ | 평균 제어 지연 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 공개 TCP | 46.43 | 71.92% | 6/10 | 13 | 106.42 ms |
| RGB3 TCP 2 epoch | 52.20 | 82.59% | 8/10 | 8 | 106.10 ms |
| RGB4 TCP 2 epoch | 52.09 | 89.75% | 8/10 | 10 | 122.66 ms |

두 추가 학습 모델 모두 공개 TCP보다 Driving Score와 완주율이 높았습니다. RGB4 2 epoch는 RGB3 2 epoch보다 평균 진행률이 높았고, 차량 충돌과 평균 제어 지연도 증가했습니다. 전체 평가에서는 **RGB4 TCP 4 epoch가 Driving Score 69.71**로 가장 높았습니다.

Dev10은 모델별 10개 경로를 각 1회 평가한 결과입니다. 일부 epoch는 서로 다른 클라우드 서버에서 실행했으므로 지연 시간의 차이에는 실행 환경의 영향이 포함됩니다. [1~5 epoch 상세 결과](docs/results.md)
