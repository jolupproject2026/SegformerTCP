# 데이터 포맷 명세

이 문서는 Bench2Drive 기반 occlusion-aware autonomous driving 파이프라인에서 사용하는 원본 데이터, processed 학습 샘플, 모델 입출력, 저장 파일의 역할을 정의한다. 환경 간 연결은 Python import가 아니라 `.png`, `.npz`, `.pt`, `.csv` 같은 파일 단위 산출물로만 수행한다.

## 1. 원본 Bench2Drive 데이터와 processed 데이터

### 원본 Bench2Drive 데이터

원본 Bench2Drive 데이터는 CARLA/Bench2Drive 시뮬레이션에서 저장된 센서 및 주석 정보이다. occlusion risk mask 생성기는 이 원본 데이터를 입력으로 사용한다.

주요 원본 데이터는 다음과 같다.

- `RGB image`: 전방 카메라 이미지
- `depth image`: 픽셀별 깊이 정보
- `annotation`: actor, ego, timestamp, scenario 정보 등 프레임 단위 메타데이터
- `3D bbox`: actor의 3차원 bounding box 정보
- `ego trajectory`: ego vehicle의 위치 및 주행 궤적 정보

원본 데이터는 occlusion 판단을 위한 재료이며, SegFormer 학습 코드가 직접 의존해야 하는 최종 포맷은 아니다.

### processed 데이터

processed 데이터는 SegFormer 학습 및 평가에 바로 사용할 수 있도록 원본 데이터를 정리한 샘플 단위 파일이다. 각 샘플은 하나의 `.npz` 파일로 저장하며, RGB 이미지와 GT occlusion mask가 픽셀 단위로 정렬되어 있어야 한다.

processed 데이터의 목적은 다음과 같다.

- 원본 Bench2Drive 디렉터리 구조와 학습 코드의 결합도를 낮춘다.
- CARLA 의존성이 없는 환경에서도 SegFormer 학습, 추론, metric 계산을 수행할 수 있게 한다.
- RGB와 GT mask의 shape, dtype, range를 명확하게 검증할 수 있게 한다.

## 2. processed `.npz` 파일 필수 key

각 processed `.npz` 파일은 최소한 아래 key를 포함해야 한다.

| key | 필수 여부 | shape / type | 설명 |
| --- | --- | --- | --- |
| `rgb` | 필수 | `H x W x 3`, `uint8` 또는 `float32` | RGB 이미지. `uint8`이면 일반적으로 `[0, 255]`, `float32`이면 구현에 따라 `[0, 1]` 또는 정규화 전 값을 사용할 수 있다. |
| `gt_mask` | 필수 | `H x W`, `float32`, range `[0, 1]` | GT occlusion risk mask. 값이 클수록 occlusion risk가 큰 픽셀을 의미한다. |
| `frame_id` | 필수 | `str` | 프레임을 식별하는 문자열 ID. 파일명, timestamp, 원본 frame index 등을 조합할 수 있다. |
| `scenario_id` | 선택 | `str` | Bench2Drive scenario 또는 route를 식별하는 문자열 ID. |
| `timestamp` | 선택 | `float` | 원본 시뮬레이션 또는 센서 프레임의 시간 정보. |

검증 조건은 다음과 같다.

- `rgb.ndim == 3`
- `rgb.shape[2] == 3`
- `gt_mask.ndim == 2`
- `rgb.shape[:2] == gt_mask.shape`
- `gt_mask.dtype == float32`
- `0.0 <= gt_mask.min()` 및 `gt_mask.max() <= 1.0`

## 3. SegFormer 학습 입력/출력

SegFormer는 RGB 이미지를 입력으로 받아 occlusion risk mask를 예측하는 dense prediction 모델로 사용한다.

| 항목 | 내용 |
| --- | --- |
| input | RGB image |
| target | GT occlusion mask |
| output | predicted occlusion mask |

학습 시 `rgb`는 모델 입력 tensor로 변환되고, `gt_mask`는 동일한 해상도의 target mask로 사용된다. 모델 출력은 일반적으로 `H x W` 또는 `1 x H x W` 형태의 predicted occlusion mask이며, 후처리 후 range `[0, 1]`의 risk map으로 저장하거나 TCP 입력에 전달한다.

SegFormer 실제 구현을 import할 수 없는 개발 환경에서는 dummy model을 사용해 같은 입출력 규약을 유지해야 한다. 이렇게 하면 dataset, metric, visualization, profiler, TCP adapter가 실제 모델 유무와 관계없이 검증될 수 있다.

## 4. TCP 입력 후보

TCP와 연결되는 입력 방식은 실험 단계에 따라 다음과 같이 구분한다.

### baseline

- 입력: RGB 3채널
- 형태: `3 x H x W`
- 목적: 기존 TCP와 동일한 조건의 기준 성능 측정

### risk-map version

- 입력: RGB 3채널 + predicted occlusion mask 1채널
- 형태: `4 x H x W`
- 구성: `RGB 3ch + pred_mask 1ch`
- 목적: occlusion-aware TCP의 1차 실험 방식

`pred_mask`는 SegFormer가 RGB 이미지로부터 예측한 occlusion risk map이다. TCP 4채널 입력 adapter는 RGB와 predicted mask를 같은 해상도와 정렬 상태로 맞춘 뒤 channel dimension으로 concatenate해야 한다.

### optional feature-map version

- 입력: SegFormer 내부 feature map 또는 중간 representation
- 목적: predicted mask 1채널보다 더 풍부한 occlusion feature를 TCP에 전달하는 후순위 실험

feature-map version은 1차 목표가 아니다. 먼저 risk-map version으로 baseline TCP 대비 안전성 및 성능 변화를 확인한 뒤 optional 실험으로 분리한다.

## 5. 저장 파일 역할

| 확장자 | 역할 |
| --- | --- |
| `.png` | RGB 이미지, depth visualization, GT/predicted mask visualization, overlay 이미지 저장에 사용한다. 사람이 직접 확인하는 디버깅 및 보고용 산출물이다. |
| `.npz` | processed 학습 샘플 저장에 사용한다. `rgb`, `gt_mask`, `frame_id` 등을 하나의 샘플 파일로 묶는다. SegFormer dataset loader의 기본 입력 포맷이다. |
| `.pt` | PyTorch 모델 checkpoint 저장에 사용한다. SegFormer 학습 결과, dummy model checkpoint, TCP adapter 실험 checkpoint 등을 저장할 수 있다. |
| `.csv` | metric, latency, memory, closed-loop 결과 로그 저장에 사용한다. Precision, Recall, F1, IoU, mIoU, inference time, GPU memory 등을 기록한다. |

## 6. RGB와 mask 정렬 주의사항

RGB와 mask는 반드시 같은 resize/preprocess를 거쳐야 한다. 두 데이터가 픽셀 단위로 정렬되지 않으면 SegFormer는 잘못된 target으로 학습되고, TCP에 전달되는 risk map도 실제 위험 위치와 어긋난다.

특히 다음 조건을 지켜야 한다.

- RGB와 `gt_mask`는 같은 원본 프레임에서 생성되어야 한다.
- crop, resize, padding, flip 같은 spatial transform은 RGB와 mask에 동일하게 적용해야 한다.
- RGB에만 적용되는 color jitter, normalization 등 비공간 transform은 mask에 적용하지 않는다.
- mask resize에는 label/risk 값의 의미를 고려해야 한다. 연속값 risk map이면 bilinear resize를 사용할 수 있지만, binary mask로 thresholding한 뒤에는 nearest resize가 더 적절할 수 있다.
- dataset loader, visualization, metric, TCP adapter 모두에서 `rgb.shape[:2] == mask.shape`를 검사해야 한다.

정렬 검사는 선택 사항이 아니라 파이프라인의 기본 안전장치로 취급한다.
