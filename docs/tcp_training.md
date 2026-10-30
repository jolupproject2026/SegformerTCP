# TCP 3채널/4채널 미세조정

## 현재 상태와 실행 장소

2026-10-30: 미니PC `pcconn@hyun-server`에서 998개 원본 경로의 전체 검사를 완료했다.
970개가 통과했고 28개는 오류가 있다. 첫 학습은 정상 970개만 사용하도록 준비한다.
팀원 계정의 RunPod 크레딧을 먼저 사용한다. 인계용 실행 순서는 [RunPod 안내](../RUNPOD_TCP.md)를 따른다.

- 원본: `/home/pcconn/jolup/segformerTCP/data/raw/bench2drive/base/clips`
- 실행 코드: `/home/pcconn/jolup/segformerTCP/releases/tcp_training_20261029/prepare_tcp_data.py`
- 완료한 검사: `outputs/tcp_prepare_20261029_v2/{audit.log,audit.jsonl,progress.json,audit_summary.json}`
- 검사 tmux `tcp-audit-20261029-v2`는 종료됐다.
- 인덱스 작업 위치: `/home/pcconn/tcp_runpod_20261030/prepared/` (여유 있는 시스템 디스크).
- 첫 검사 `outputs/tcp_prepare_20261029`는 expert 경계 파일 규칙 확인 후 중단한 기록이다.

원본 expert 파일은 `-0001`부터 시작하고 마지막 이미지 프레임의 expert 파일이 없을 수 있다.
공개 TCP처럼 마지막 센서 프레임을 제외하며, **프레임을 한 칸 밀지 않는다**. 같은 번호의
이미지·annotation·expert를 연결한다. 음수 속도는 원본 값으로 유지한다.
방향 `theta=NaN`인 실제 표본이 발견되었다. 현재 검사에서는 오류로 기록하며 자동 보정하거나
원본을 바꾸지 않는다. 공개 loader는 NaN 방향을 0으로 바꾸지만 이번 인계본은
오류 경로 28개 전체를 제외한다(23개 annotation 누락, 5개 방향 NaN 포함).
기본 index 명령은 오류가 있으면 중단하며, 검토 후 `--exclude-invalid-routes`를 명시한
경우에만 정상 경로로 인덱스를 만들고 제외 이유를 기록한다.

## 1. 전체 파일 검사 — 미니PC CPU

필요 패키지는 numpy, Pillow이다. CARLA/PyTorch/GPU가 필요하지 않다.
이미지 3종을 전부 디코딩하고 크기/색상 형식, 프레임 ID 집합, gzip JSON, 유한한 운전 라벨,
expert의 1536차원 feature + value + action 총 1538개 값과 action 범위를 검사한다.
손상 파일은 건너뛰지 않고 route별 오류 개수/예시를 남긴다.
파일 목록·크기·수정 시각의 fingerprint로 검사 중/인덱스 생성 전 소스 변화를 확인한다.
모든 원본 파일의 내용 SHA-256을 계산하는 보관용 체크섬 검사는 아니다.

새 검사는 **새 출력 폴더**를 사용한다. 현재 실행 중인 검사를 중복 실행하지 않는다.

```bash
python scripts/prepare_tcp_data.py audit \
  --clips-root /home/pcconn/jolup/segformerTCP/data/raw/bench2drive/base/clips \
  --manifests /home/pcconn/jolup/segformerTCP/manifests \
  --out-dir outputs/tcp_prepare_NEW --workers 2
```

기존 SegFormer `train/val/test.jsonl`의 `clip` 분할을 우선 보존한다. 원본에는 있지만
SegFormer 표본 manifest에는 없는 경로만 `SHA256("tcp-split-42:" + route) % 100`으로
train 0–79 / val 80–89 / test 90–99에 배정한다. 실제 비율은 정확히 80/10/10이 아닐 수 있다.
배정은 `route_splits.json`에 저장된다. 기존 route의 split 충돌은 오류다.
이는 이번 실험의 분할이며 공개 benchmark의 공식 학습/검증 분할과 같다는 뜻은 아니다.
공개 pretrained TCP가 과거에 본 데이터까지 분리하는 정책은 아니므로 최종 성능은 별도의
동일 조건 closed-loop 평가로 확인한다.

## 2. 공개 TCP 형식 인덱스 — 미니PC CPU

완료한 `audit_summary.json`이 있어야 실행된다. 일부 오류가 있으면
`--exclude-invalid-routes`를 명시해 정상 경로만 사용할 수 있다.

```bash
python scripts/prepare_tcp_data.py index \
  --clips-root /home/pcconn/jolup/segformerTCP/data/raw/bench2drive/base/clips \
  --manifests /home/pcconn/jolup/segformerTCP/manifests \
  --out-dir outputs/tcp_prepare_NEW
```

`indexes/<route>.npy`는 공개 `TCP.data.CARLA_Data`가 읽는 key와 자료 구조를 사용한다.
하나의 거대한 pickle 대신 route별 shard와 `index.json`을 만든다. 원본 공개 loader는
shard 하나씩 읽을 수 있고, 새 loader는 전체 index를 읽으며 `--clips-root`로 서버 경로를
다시 지정한다. **직접 생성한 신뢰 가능한 npy만 읽는다.**

공개 commit `8a08b07883f10b7d83f6bf5dd475bda91a91c50a`의 표본 규칙을 따른다:
N프레임 경로에서 마지막 프레임과 여유 tail을 제외한 `N-26`개 입력,
미래 offset `[5,10,15,20]` (원본 10 Hz 기준 0.5/1.0/1.5/2.0초).

## 3. 예측 마스크 캐시 — 준비가 끝난 뒤 GPU

GPU 환경에는 기존 추론용 PyTorch/transformers/numpy/Pillow 환경을 사용한다.
CUDA PyTorch(torch >= 2.6)를 먼저 설치하고 `pip install -r requirements-tcp-training.txt`로
나머지 패키지를 설치한다. GPU 학습 호환성·배치 크기는 대여 후 짧은 시험으로 검증해야 한다.
학습·캐시 생성에는 CARLA 실행과 Lightning이 필요하지 않다.
기본값은 FP32이며 TCP 학습만 선택적으로 `--amp`를 사용할 수 있다.

```bash
python scripts/cache_tcp_masks.py \
  --index /data/tcp/indexes/index.json --clips-root /data/clips \
  --checkpoint /models/segformer_best_model.pt --out-dir /data/tcp/masks
```

정면의 **모든 프레임**을 저장된 JPEG 그대로 SegFormer에 넣고, sigmoid 출력을
900×1600에서 기존 정면 crop과 panorama 위치에 정렬한 뒤 256×900으로 축소한다.
좌우 영역은 0(예측하지 않은 영역)이다. float16 압축 NPZ에 저장하며 원본 JPEG SHA-256을
함께 기록한다. 입력 RGB는 기존 공개 학습 loader와 같이 저장 JPEG를 추가 압축하지 않는다.
RGB에만 ImageNet 정규화를 적용하고 mask 값은 [0,1] 그대로 붙인다.

같은 명령으로 재개하면 checkpoint/index provenance와 파일 내용/이미지 해시를 검사해
정상 캐시를 재사용한다. 완료 시 `complete.json`을 쓴다. GT 마스크는 TCP 입력으로 쓰지 않는다.
캐시 파일과 완료 표시는 한 프로세스가 관리하므로 같은 폴더에 동시 실행하지 않는다.

## 4. 짧은 시험 학습, 그 뒤 본 학습

```bash
python scripts/train_tcp_4ch.py \
  --tcp-repo /code/Bench2DriveZoo --tcp-checkpoint /models/tcp_b2d.ckpt \
  --index /data/tcp/indexes/index.json --clips-root /data/clips \
  --masks-root /data/tcp/masks --out-dir outputs/tcp4_smoke \
  --channels 4 --batch-size 4 --epochs 1 --max-train-batches 8 --max-val-batches 4
```

속도/메모리/유한 손실을 확인한 뒤 **새 폴더에서 공개 가중치부터** 본 학습을 시작한다.
시험용 batch 제한을 제거하고 `--epochs 10 --lr 1e-5`를 초기 설정으로 사용한다.
배치 크기와 epoch 수는 아직 전체 데이터 GPU 실험으로 검증한 최적값이 아니다.

- TCP 전체 파라미터를 학습한다. 새 채널은 기존 프로젝트처럼 RGB 커널 평균으로 초기화한다.
- SegFormer는 캐시 생성 시 eval/frozen 상태이며 TCP optimizer에 들어가지 않는다.
- 소량 배치에서 BatchNorm running statistics를 고정한다. affine 파라미터는 학습한다.
- 현재 action CE, 미래 4개 action CE 평균, waypoint L1, speed L1×0.05,
  두 value MSE 합×0.001, 두 feature MSE 합×0.05, 미래 feature MSE 평균×0.05를 합한다.
- 공개 학습 코드에서 현재 action loss가 미래 loop 변수로 덮이는 오류를 수정했다.
  validation도 미래 네 시점을 모두 사용하고 같은 total loss로 best를 선택한다.
  따라서 공개 코드의 loss/선택 기준을 그대로 재현하는 실험은 아니다.
- route 순서를 epoch별 섞고 route 안의 표본도 섞되, 한 batch는 한 route에서 읽는다.
  worker별 최대 두 shard를 보관해 메모리와 디스크 재읽기를 제한한다.
- `best.pt`, `last.pt`, `metrics.jsonl`, `config.json`을 저장한다. epoch 경계 재개는
  같은 명령에 `--resume <out-dir>/last.pt`를 추가한다. provenance와 핵심 설정이 달라지면 거부한다.
- 재개 시 `--epochs`는 추가 횟수가 아니라 총 epoch 수이다. 시험 가중치를 본 학습으로
  재개할 수 없도록 batch 제한도 checkpoint 설정에 포함한다.

동일한 seed/분할/손실/epoch/배치 설정으로 `--channels 3`도 학습해 비교한다.
공개 3ch 원본, 추가 학습한 3ch, 추가 학습한 4ch를 구분하고 test는 best 선택에 쓰지 않는다.
최종 주행 안전성은 오프라인 loss만으로 판단하지 않는다.

학습된 checkpoint는 `src.tcp_integration.training.load_finetuned_tcp`로 strict load한다.
기존 profiler의 `load_public_tcp`는 공개 가중치 SHA만 허용하므로 학습 checkpoint를 직접
넘기면 안 된다. 학습 모델의 CARLA closed-loop 연결/평가는 별도 단계다.

## 검증

```bash
python -m unittest discover -s tests -p test_tcp_training.py -v
```

프레임 집합 불일치, 손상 이미지, NaN 라벨, split 누출, 좌표 변환, 마스크 이미지 출처,
현재와 미래 네 action loss의 gradient를 검사한다.

2026-10-29 로컬 CPU 검증 결과:

- 기존 4채널 변환과 신규 학습 데이터 테스트 총 10개 통과.
- 실제 train/val/test 경로에서 각 2프레임을 별도 복사해 SegFormer 마스크 6개 생성.
- train 2개, val 2개로 TCP optimizer step, checkpoint 저장, 다음 epoch 재개 및 strict reload 확인.
  test 표본은 학습/모델 선택에 사용하지 않았다.
- 첫 convolution의 네 번째 채널 가중치 최대 변화 `2.0000152e-05`, 재로딩 후 유한한 waypoint 출력 확인.
- 상세 결과: 로컬 `outputs/tcp_training_prepare/smoke_result.json`.

이는 실제 파일을 연결한 동작 검사이며 학습 완료나 주행 성능 개선의 증거가 아니다.
로컬 PyTorch 2.12.0 CPU에서 수행했다. 공개 모델의 기존 `Dropout2d`가 2차원 입력에 대해
deprecation warning을 내지만 현재 실행은 성공했다. upstream 모델 소스는 수정하지 않았다.
