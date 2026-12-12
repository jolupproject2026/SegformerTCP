# RunPod에서 TCP 4채널 학습하기

팀원 본인 RunPod 계정의 크레딧으로 **GPU Pod**를 실행한다. 코드만 GitHub에서 받고,
데이터와 학습된 SegFormer 가중치는 별도로 전달한다. 이 안내는 2026-10-30 준비본이며
RunPod에서 GPU 학습을 완료한 결과가 아니다.

## 이번 실험 조건

| 항목 | 설정 |
|---|---|
| GPU | RTX 4090 24GB 1장 권장, On-Demand Pod |
| CPU/RAM | 8 vCPU / RAM 32GB 권장; 실제 호스트 할당 확인 |
| 환경 | Linux, Python 3.10–3.12, PyTorch 2.6.0 CUDA 12.4 |
| 데이터 | 전체 검사 998경로 중 정상 **970경로**만 사용 |
| 분할 | train **775경로 / 170,621표본**, val **98 / 21,435**, test **97 / 21,496** |
| 입력 | `[B,4,256,900]`: RGB panorama + 정면 SegFormer 예측 마스크 |
| 초기화 | 공개 TCP pretrained; 4번째 입력 커널은 RGB 커널 평균 |
| 학습 | TCP 전체 미세조정; SegFormer 고정; BatchNorm running statistics 고정 |
| 초기 설정 | batch 4, AdamW, lr `1e-5`, seed 42, workers 4, FP32 |
| 진행 순서 | 소량 GPU 시험 → 전체 마스크 → **1 epoch 먼저** → 비용 확인 후 총 3 epoch |
| 비교군 | 여유가 있으면 같은 조건의 RGB 3채널 추가 학습 |
| 결과 선택 | val total loss 최소인 `best.pt`; test는 선택에 사용하지 않음 |

오류가 있던 28개 경로는 전부 제외한다. NaN을 임의의 방향값으로 채우거나 원본 파일을
삭제하지 않는다. 제외 목록은 `data/indexes/excluded_routes.json`에 남는다.
3ch와 4ch 모두 이 동일한 인덱스를 사용한다. 추후 경로를 복구하면 별도 실험으로 분리한다.

## 0. Deploy 전에 준비할 것

담당자는 미니PC에서 인덱스와 전송 목록이 **완료**됐는지 확인한다.

```bash
cat /home/pcconn/tcp_runpod_20261030/transfer/transfer_summary.json
test -f /home/pcconn/tcp_runpod_20261030/prepared/indexes/index.json
```

실제 파일 전송량과 필요한 `/workspace` 크기는 summary의
`camera_bytes`, `index_bytes`, `recommended_workspace_gb_decimal`을 사용한다.
전체 1.9TB 원본이나 SegFormer 학습 NPZ는 복사하지 않는다. 필요한 세 카메라 JPEG,
TCP 인덱스, checkpoint만 옮긴다. 캐시 마스크 공간도 포함한 크기를 선택한다.
Container disk는 환경 설치용 30GB 이상, 영속적인 `/workspace`는 위 권장 용량 이상으로 잡는다.
모든 코드·데이터·가중치·결과는 `/workspace` 아래에 저장한다.

GPU 가격은 Deploy 화면의 실제 금액으로 확인한다. $50로 몇 epoch가 가능한지는 아직
측정하지 않았다. 전송·마스크 생성·학습·저장 비용을 모두 합쳐야 하므로 전체 금액을
GPU 시간으로만 계산하지 않는다. 초기에는 $10 정도를 여유로 남기고 시험 결과로 시간을 추산한다.

네트워크 볼륨은 Pod와 독립적으로 유지된다. 일반 volume disk는 Stop/재시작 동안 유지되지만
Terminate하면 삭제된다. Stop 후에도 저장 비용은 발생한다.
[RunPod 저장소 안내](https://docs.runpod.io/pods/storage/types)

## 1. 팀원: Pod를 만들고 웹 터미널에서 코드 준비

공식 PyTorch 템플릿 중 Python 3.10–3.12를 제공하는 것을 선택한다.
CUDA 12.4 PyTorch가 동작하는 NVIDIA 드라이버가 필요하며 setup에서 실제 CUDA를 확인한다.
아래 `codex/runpod-tcp-training`은 담당자가 직접 푸시할 브랜치명이다.
다른 이름으로 올렸다면 clone 명령의 브랜치도 바꾼다.

```bash
cd /workspace
git clone --branch codex/runpod-tcp-training --single-branch \
  https://github.com/jolupproject2026/SegformerTCP.git
cd /workspace/SegformerTCP
bash scripts/setup_runpod_tcp.sh /workspace/tcp_run
```

비공개 저장소라면 팀원 GitHub 계정에 저장소 접근 권한이 있어야 한다.
GitHub 인증은 본인 계정으로 진행한다. RunPod 계정을 공유할 필요는 없다.
setup은 별도 venv, 고정 TCP 소스 commit, 공개 TCP checkpoint를 준비한다.
기존 모델 파일의 SHA-256이 다르면 중단한다.

아래 명령에서 필요한 `tmux`, `rsync`가 없으면 Pod에서 설치한다(root 템플릿 기준).

```bash
apt-get update
apt-get install -y tmux rsync
mkdir -p /workspace/tcp_run/data/clips /workspace/tcp_run/data/indexes
```

웹 터미널은 초기 명령에 사용할 수 있다. 긴 작업은 tmux 안에서 실행한다.
[RunPod 접속 안내](https://docs.runpod.io/pods/connect-to-a-pod)

## 2. 담당자: 데이터와 SegFormer 가중치 전달

RunPod에서 `hyun-server`라는 내부 호스트명이 해석된다고 가정하지 않는다.
**미니PC에서 RunPod로 밀어 넣는 방식**으로 전송한다.
팀원에게 Pod의 공개 TCP SSH IP·포트와 원격 계정을 받아야 한다. RunPod 프록시 SSH 주소 대신
SCP/rsync를 지원하는 직접 SSH 연결을 사용하고 양쪽에 rsync가 있어야 한다.

미니PC용 전송 SSH 키를 만들고 공개키만 팀원에게 전달해 Pod의 SSH 인증에 등록한다.
이미 전용 키가 있다면 그 경로를 사용한다. 기존 키를 덮어쓰지 않는다.

```bash
# 미니PC에서, 이 이름의 키가 없을 때만 실행
ssh-keygen -t ed25519 -f ~/.ssh/runpod_tcp -C tcp-data-transfer
cat ~/.ssh/runpod_tcp.pub
```

다음 값은 팀원이 제공한 실제 접속 정보로 바꾼다. `POD_PORT`는 숫자로 지정한다.
먼저 SSH로 한 번 접속해 호스트 키와 인증을 확인한다.

```bash
# 미니PC 터미널
POD_HOST='root@실제_PUBLIC_IP'
POD_PORT='실제_TCP_SSH_PORT'
PREP=/home/pcconn/tcp_runpod_20261030
CLIPS=/home/pcconn/jolup/segformerTCP/data/raw/bench2drive/base/clips
ssh -i ~/.ssh/runpod_tcp -p "$POD_PORT" "$POD_HOST" hostname

rsync -rt --partial --info=progress2 \
  --files-from="$PREP/transfer/camera_files.txt" \
  -e "ssh -i $HOME/.ssh/runpod_tcp -p $POD_PORT" \
  "$CLIPS/" "$POD_HOST:/workspace/tcp_run/data/clips/"

rsync -rt --partial --info=progress2 \
  -e "ssh -i $HOME/.ssh/runpod_tcp -p $POD_PORT" \
  "$PREP/prepared/indexes/" "$POD_HOST:/workspace/tcp_run/data/indexes/"
```

전송이 중단되면 같은 명령으로 재개한다. 다운로드가 느린 경우 GPU 사용료가 계속 나가므로
데이터 전달 담당자와 시간을 맞춰 Deploy한다. 네트워크 볼륨의 별도 업로드 경로가 이미 있다면
Pod 실행 전에 데이터를 미리 올려 두는 방법도 사용할 수 있다.

현재 검증된 SegFormer 가중치는 담당자 Windows 작업 폴더에 있다.
Windows PowerShell에서 본인에게 등록된 Pod SSH 키로 다음 파일만 전송한다.
이 키의 공개키도 Pod에 등록되어 있어야 한다. 서버에 이미 동일한 가중치가 있다면 그 사본을
전송해도 되지만 SHA-256이 아래와 같아야 한다.

```powershell
cd D:\2_Konkuk\Project\Python\jol_up
scp -i C:\path\to\your_runpod_key -P 실제포트 `
  outputs/tcp_runtime_prepare/segformer_best_model.pt `
  root@실제_PUBLIC_IP:/workspace/tcp_run/models/segformer_best_model.pt
```

- SegFormer SHA-256: `23c790ffb73145a04e6858e473d4ca5a32d8bad6fe8fa2ab54a1ab9e453e026f`
- TCP SHA-256: `e6573ff1f8ea910b9a53eddfb68f69cac469bf5bfa253a516578f6126110b4fe`

## 3. 팀원: 전송 검사와 작은 GPU 시험

```bash
cd /workspace/SegformerTCP
source /workspace/tcp_run/.venv/bin/activate
python scripts/runpod_tcp.py preflight
tmux new -s tcp-training
```

tmux 안에서 실행한다. `Ctrl+B`, 그 뒤 `D`로 나와도 작업은 유지된다.
다시 접속할 때는 `tmux attach -t tcp-training`을 사용한다.

```bash
cd /workspace/SegformerTCP
source /workspace/tcp_run/.venv/bin/activate
set -o pipefail
python scripts/runpod_tcp.py smoke 2>&1 | tee /workspace/tcp_run/logs/smoke.log
cat /workspace/tcp_run/results/smoke_rgb4/metrics.jsonl
```

preflight는 전체 파일명·빈 파일 여부와 모델/인덱스 해시, 각 카메라 첫/마지막 이미지 디코딩을
확인한다. 원본에서 이미 수행한 전체 이미지 디코딩 검사를 반복하는 것은 아니다.
smoke는 train 최대 64개, val 최대 16개로 작은 캐시를 만들고 실제로 train 8 batches,
val 4 batches까지 시험한다. test는 읽어 학습하거나 모델 선택에 사용하지 않는다.

손실이 유한하고 메모리가 충분하며 `best.pt`, `last.pt`가 생기는지 확인한다.
metrics에는 초당 표본 수와 CUDA peak allocated MiB도 저장된다. 작은 표본 속도는 전체 데이터
I/O보다 빠를 수 있다. 실패하면 본 학습으로 넘어가지 않는다.
OOM이면 `--batch-size 2`로 낮추고 실패한 시험 결과 폴더를 다른 이름으로 **보관**한 뒤 다시 실행한다.
본 학습과 3ch 비교에도 동일한 배치 크기를 사용한다.

## 4. 팀원: 전체 마스크 생성 후 1 epoch

smoke 통과 후 같은 tmux 안에서 순서대로 실행한다.

```bash
python scripts/runpod_tcp.py cache 2>&1 | tee /workspace/tcp_run/logs/cache.log
python scripts/runpod_tcp.py train --epochs 1 2>&1 | tee /workspace/tcp_run/logs/train_rgb4.log
```

cache가 성공한 뒤에만 train을 실행한다. 캐시는 모든 정상 경로의 정면 이미지를 처리한다.
중단됐다면 같은 cache 명령으로 정상 파일을 검증하고 재사용한다.
smoke 가중치는 본 학습에 사용하지 않으며, 본 학습은 공개 가중치부터 새로 시작한다.

첫 epoch의 실제 시간, val loss, 비용을 확인하고 예산이 충분하면 총 3 epoch까지 재개한다.

```bash
python scripts/runpod_tcp.py resume --epochs 3 2>&1 | tee -a /workspace/tcp_run/logs/train_rgb4.log
```

재개는 완료된 epoch 경계의 `last.pt`에서 한다. epoch 중간에 중단되면 해당 epoch는 다시 계산하며,
첫 epoch 저장 전에 중단됐다면 공개 가중치부터 재시작해야 한다. 기본 인계 설정의 최대 목표는
3 epoch이고, 초기 예산으로 10 epoch까지 실행하도록 지시하지 않는다.
평가는 val로 하며 test는 최종 별도 평가용으로 남긴다.

선택적으로 RGB 비교군도 같은 epoch 수로 학습한다.

```bash
python scripts/runpod_tcp.py smoke --channels 3
python scripts/runpod_tcp.py train --channels 3 --epochs 3
```

설정 확인만 하려면 어느 단계든 `--dry-run`을 붙이면 된다.

## 5. 결과 전달과 Pod 정지

팀원이 전달할 파일은 `/workspace/tcp_run/results/tcp_rgb4/`의
`best.pt`, `last.pt`, `config.json`, `metrics.jsonl`과 `/workspace/tcp_run/logs/`이다.
이번 코드 commit도 `git rev-parse HEAD`로 기록한다.
3ch를 실행했다면 `results/tcp_rgb3/`도 전달한다. 모델·로그는 GitHub에 넣지 않는다.

담당자는 미니PC의 여유 있는 **시스템 디스크**로 결과를 가져올 수 있다.
기존 `/home/pcconn/jolup` 데이터 디스크는 2026-10-30 확인 시 가득 차 있었다.

```bash
# 미니PC, 2단계의 POD_HOST/POD_PORT와 키 사용
mkdir -p /home/pcconn/tcp_runpod_20261030/results
rsync -rt --partial --info=progress2 \
  -e "ssh -i $HOME/.ssh/runpod_tcp -p $POD_PORT" \
  "$POD_HOST:/workspace/tcp_run/results/" /home/pcconn/tcp_runpod_20261030/results/
rsync -rt --partial \
  -e "ssh -i $HOME/.ssh/runpod_tcp -p $POD_PORT" \
  "$POD_HOST:/workspace/tcp_run/logs/" /home/pcconn/tcp_runpod_20261030/logs/
```

백업한 파일 크기와 SHA-256을 원본과 대조한 뒤 팀원이 RunPod 콘솔에서 **Stop**한다.
이 코드에는 RunPod 계정 API key가 없으며 **학습이 끝나도 Pod를 자동 정지하지 않는다**.
실패하거나 입력 전송이 지연돼 GPU를 오래 사용하지 않을 때도 팀원이 상태를 보고 Stop한다.
Terminate는 일반 volume 데이터를 삭제하므로 결과 확보 이후에만 선택한다.
[RunPod Pod 관리 안내](https://docs.runpod.io/pods/manage-pods)

## 코드 검증 범위

기존 CPU 시험에서 실제 SegFormer 예측, 실제 TCP optimizer step, 가중치 변화,
checkpoint 저장·재개·strict reload를 확인했다. 2026-10-30에는 Git 업로드 목록의 파일만
기존 HEAD 위에 복사한 깨끗한 코드 사본에서 **13개 테스트 통과**, 다섯 실행 단계의
명령 구성 검증, 실제 train 2프레임/val 2프레임으로 preflight와 smoke의 전체 CPU 실행을
확인했다. test 프레임은 학습에 사용하지 않았다. Bash 설치 스크립트는 문법 검사를 통과했다.
로컬 검증 기록은 `outputs/runpod_handoff/{export_validation.json,smoke_validation.json}`이다.
새 GPU Pod에서의 CUDA 학습과 실제 처리 속도는
팀원이 3단계 smoke로 확인해야 한다. 오프라인 loss 감소는 주행 안전성 개선의 증거가 아니다.
