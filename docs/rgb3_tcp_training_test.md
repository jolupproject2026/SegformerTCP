# RGB3 TCP RunPod 추가 학습과 Dev10 테스트

팀원은 RGB3 TCP의 **학습과 CARLA 주행 테스트를 RunPod GPU Pod 한 곳에서** 진행한다.
기존 RGB3 `last.pt`는 3 epoch 완료본이고, `best.pt`는 검증 손실이 가장 낮았던
2 epoch 저장본이다. 추가 학습은 `last.pt`에서 재개한다. `--epochs 4`는
4 epoch 추가가 아니라 **누적 4 epoch까지** 학습한다는 뜻이다.
RGB3에는 SegFormer 가중치와 예측 마스크 캐시가 필요 없다. 필요한 입력은
전방·좌·우 RGB JPEG, 같은 TCP 인덱스, 공개 TCP 가중치, RGB3 `last.pt`다.

### 1. GPU Pod와 접속 준비

RunPod에서 On-Demand GPU Pod를 만들고 Python 3.10이 있는 PyTorch 템플릿을 고른다.
이전 학습과 Dev10 평가에 사용한 RTX 4090 24 GB급 GPU가 기준이다. `/workspace`에는
RGB 영상·CARLA 0.9.15·AdditionalMaps·체크포인트·평가 결과를 둘 충분한
volume disk 또는 network volume을 배정한다. 200 GB를 시작점으로 삼되
전송 목록의 실제 크기와 Pod의 `df -h /workspace`를 확인한다.

RunPod의 **SSH 공개키 등록** 후 Pod의 Connect 화면에서 **SSH over exposed TCP**
주소와 포트를 확인한다. 데이터 전송에는 SCP/rsync가 가능한 이 직접 SSH 연결이
필요하다. 기본 프록시 SSH는 파일 전송을 지원하지 않는다.
[RunPod SSH 안내](https://docs.runpod.io/pods/configuration/use-ssh)를 참고한다.
긴 학습과 평가는 `tmux`에서 실행한다.

### 2. Pod에 코드와 학습 환경 준비

아래 명령은 Pod 터미널에서 실행한다. 팀원이 전달받은 코드는 현재
`tcp-training` 브랜치를 사용한다. 저장소 접근 권한이 없다면 먼저 담당자에게
읽기 권한을 요청한다.

```bash
ROOT=/workspace/tcp_eval
mkdir -p "$ROOT"
git clone --branch tcp-training --single-branch \
  https://github.com/jolupproject2026/SegformerTCP.git "$ROOT/SegformerTCP"
cd "$ROOT/SegformerTCP"
git rev-parse HEAD
apt-get update && apt-get install -y tmux rsync
TORCH_CUDA_WHEEL=cu126 bash scripts/setup_runpod_tcp.sh "$ROOT"
"$ROOT/.venv/bin/python" -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

출력이 `2.6.0+cu126 True`인지 확인한다. 이전 체크포인트에는 이 PyTorch 빌드,
batch 4, 학습률 `1e-5`, seed 42, FP32 설정이 기록돼 있다. 준비 스크립트는
고정된 TCP Zoo 코드와 공개 `tcp_b2d.ckpt`를 준비하고 해시를 검사한다.

### 3. 학습 데이터와 이전 가중치 전송

데이터 보관 담당자가 미니PC에서 Pod로 전송한다. 아래 원본 경로는 이전 실행에서
확인한 값이므로 파일과 마운트 상태를 다시 확인한다. Pod의 **실제 공개 IP·SSH 포트**와
등록한 키를 넣는다.

```bash
# 미니PC에서 실행
PREP=/home/pcconn/tcp_runpod_20261030
CLIPS=/mnt/bench2drive-recovery/segformerTCP/data/raw/bench2drive/base/clips
RGB3=/home/pcconn/tcp_runpod_20261110/results/tcp_rgb3
POD_HOST='root@이번_Pod의_공개_IP'
POD_PORT='이번_Pod의_SSH_포트'
KEY="$HOME/.ssh/이번_Pod에_등록한_개인키"
RSH="ssh -i $KEY -p $POD_PORT"
test -s "$PREP/prepared/indexes/index.json"
test -s "$PREP/transfer/camera_files.txt"
test -s "$RGB3/last.pt"
sha256sum "$PREP/prepared/indexes/index.json" "$RGB3/last.pt"
ssh -i "$KEY" -p "$POD_PORT" "$POD_HOST" \
  'mkdir -p /workspace/tcp_eval/data/indexes /workspace/tcp_eval/data/clips /workspace/tcp_eval/results/tcp_rgb3'
rsync -rt --partial --info=progress2 -e "$RSH" \
  "$PREP/prepared/indexes/" "$POD_HOST:/workspace/tcp_eval/data/indexes/"
rsync -rt --partial --info=progress2 \
  --files-from="$PREP/transfer/camera_files.txt" -e "$RSH" \
  "$CLIPS/" "$POD_HOST:/workspace/tcp_eval/data/clips/"
rsync -rt --partial --info=progress2 -e "$RSH" \
  "$RGB3/" "$POD_HOST:/workspace/tcp_eval/results/tcp_rgb3/"
ssh -i "$KEY" -p "$POD_PORT" "$POD_HOST" \
  'sha256sum /workspace/tcp_eval/data/indexes/index.json /workspace/tcp_eval/results/tcp_rgb3/last.pt'
```

인덱스의 기대 SHA-256은
`526f65b095e0e1b65ec5943f6ba57929f85e4eeeccce573ce814ecc8e58accc8`,
Windows에 백업된 RGB3 3 epoch `last.pt`의 SHA-256은
`7e35a6c3d48f8c6f620d7747b429b47122da7834c8e59aaa55b821ddc3558470`이다.
원격 해시를 원본과 대조한다. 전송 대상은 정상 **970경로의 세 카메라 JPEG와
인덱스**, 이전 RGB3 체크포인트·학습 기록이다.

### 4. 사전 점검과 4 epoch까지 이어 학습

Pod에서 `preflight --channels 3`으로 파일과 해시를 검사한다. `smoke`는 작은
표본으로 별도 학습을 시험하며 기존 3 epoch 가중치를 덮어쓰지 않는다.

```bash
ROOT=/workspace/tcp_eval
cd "$ROOT/SegformerTCP"
PY=$ROOT/.venv/bin/python
"$PY" scripts/runpod_tcp.py preflight --root "$ROOT" --channels 3
"$PY" - <<'PY'
import torch
p = '/workspace/tcp_eval/results/tcp_rgb3/last.pt'
x = torch.load(p, map_location='cpu', weights_only=True)
print('completed_epoch=', x['epoch'] + 1, 'config=', x['config'])
assert x['epoch'] == 2 and x['config']['channels'] == 3
assert x['config']['index_sha256'] == '526f65b095e0e1b65ec5943f6ba57929f85e4eeeccce573ce814ecc8e58accc8'
assert x['config']['torch'] == str(torch.__version__)
PY
"$PY" scripts/runpod_tcp.py smoke --root "$ROOT" --channels 3
```

시험이 통과하면 `tmux new -s rgb3-train`으로 세션에 들어가 아래 명령을 실행한다.
`Ctrl+B`, `D`로 분리하고 `tmux attach -t rgb3-train`으로 다시 들어간다.
`last.pt`는 재개할 때 덮어쓰므로 기존 3 epoch와 새 4 epoch 저장본을 따로 보존한다.

```bash
ROOT=/workspace/tcp_eval
cd "$ROOT/SegformerTCP"
PY=$ROOT/.venv/bin/python
set -o pipefail
cp "$ROOT/results/tcp_rgb3/last.pt" "$ROOT/results/tcp_rgb3/epoch3.pt"
"$PY" -u scripts/runpod_tcp.py resume --root "$ROOT" --channels 3 --epochs 4 \
  2>&1 | tee "$ROOT/logs/rgb3_resume.log"
cp "$ROOT/results/tcp_rgb3/last.pt" "$ROOT/results/tcp_rgb3/epoch4.pt"
```

5 epoch까지 진행하려면 같은 `resume` 명령에 `--epochs 5`를 넣고 완료 직후
`epoch5.pt`를 복사한다. `best.pt`는 검증 손실이 개선될 때만 갱신되므로
여전히 2 epoch일 수 있다. **새 학습 결과의 주행 테스트에는 `epoch4.pt`
또는 그 이후 저장본을 지정한다.** 검증 손실은 `metrics.jsonl`에서 확인한다.

### 5. 같은 Pod에서 CARLA Dev10 주행 테스트

학습이 끝난 뒤 CARLA 0.9.15와 AdditionalMaps, Bench2Drive 0.0.3 평가기를
준비한다. 아래 기존 설치 스크립트는 이름에 `vast`가 있지만
`/workspace/tcp_eval` 경로에 CARLA와 맵을 받는 작업만 하므로 RunPod에서도
사용한다. 평가에는 일반 사용자 `ubuntu`를 사용한다.

```bash
ROOT=/workspace/tcp_eval
CODE=$ROOT/SegformerTCP
id ubuntu >/dev/null 2>&1 || useradd -m -s /bin/bash ubuntu
"$ROOT/.venv/bin/python" -m pip install torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu126
"$ROOT/.venv/bin/python" -m pip install -r "$CODE/requirements-bench2drive-eval.txt"
git clone --depth 1 --branch 0.0.3 \
  https://github.com/Thinklab-SJTU/Bench2Drive.git "$ROOT/Bench2Drive"
test "$(git -C "$ROOT/Bench2Drive" rev-parse HEAD)" = \
  2645714eb1f3a100217928dd113093cae0779f36
bash "$CODE/scripts/setup_vast_carla_eval.sh"
bash "$CODE/scripts/patch_bench2drive_py310.sh" "$ROOT/Bench2Drive"
mkdir -p "$ROOT/runs"
chown -R ubuntu:ubuntu "$ROOT/Bench2Drive" "$ROOT/Bench2DriveZoo" "$ROOT/runs"
```

`tmux new -s rgb3-eval`로 별도 세션에 들어가 평가 명령을 실행한다.
`--variants rgb3`은 RGB4·SegFormer 가중치를 요구하지 않는다. Dev10 경로,
Traffic Manager seed 42, `merge_ctrl_traj` 제어 조건을 사용한다. 출력 폴더는
매번 **새 이름**을 지정한다.

```bash
ROOT=/workspace/tcp_eval
CODE=$ROOT/SegformerTCP
runuser -u ubuntu -- "$ROOT/.venv/bin/python" -u \
  "$CODE/scripts/run_tcp_closed_loop_eval.py" \
  --bench-root "$ROOT/Bench2Drive" --zoo-root "$ROOT/Bench2DriveZoo" \
  --carla-root "$ROOT/carla" \
  --routes "$ROOT/Bench2Drive/leaderboard/data/drivetransformer_bench2drive_dev10.xml" \
  --public-checkpoint "$ROOT/models/tcp_b2d.ckpt" \
  --rgb3-checkpoint "$ROOT/results/tcp_rgb3/epoch4.pt" \
  --variants rgb3 --planner-type merge_ctrl_traj \
  --out-root "$ROOT/runs/rgb3_epoch4_dev10"
```

`runs/rgb3_epoch4_dev10/experiment.json`에는 설정과 코드·가중치 해시가,
`rgb3/checkpoint.json`과 `summary.json`에는 경로별 결과가 남는다.
`rgb3/exit_code.txt`가 `0`이고 `summary.json`의 `recorded_routes`가 `10`인지
확인한다. 제한 시간에 걸린 경로가 있으면 `global_status=Failed`가 될 수 있으므로
경로별 진행률·충돌·위반도 함께 확인한다. 기존 RGB3 평가와 비교할 때
CARLA 버전, 두 공식 저장소 commit, 경로 XML, seed, 제어 설정을 일치시킨다.

### 6. 결과 백업과 Pod 정지

Pod를 끄기 전에 `results/tcp_rgb3/`의 `last.pt`(다음 재개용), 평가한
`epoch4.pt`, `best.pt`, `config.json`, `metrics.jsonl`과
`runs/rgb3_epoch4_dev10/`의 JSON·CSV·로그를 로컬 또는 미니PC로 복사한다.
아래는 미니PC 또는 Linux 로컬 터미널에서 실행하는 예시다.

```bash
POD_HOST='root@이번_Pod의_공개_IP'
POD_PORT='이번_Pod의_SSH_포트'
KEY="$HOME/.ssh/이번_Pod에_등록한_개인키"
RSH="ssh -i $KEY -p $POD_PORT"
BACKUP=$HOME/rgb3_tcp_backup
mkdir -p "$BACKUP/train" "$BACKUP/eval"
rsync -rt --partial -e "$RSH" \
  "$POD_HOST:/workspace/tcp_eval/results/tcp_rgb3/" "$BACKUP/train/"
rsync -rt --partial --prune-empty-dirs \
  --include='*/' --include='*.csv' --include='*.json' --include='*.jsonl' \
  --include='*.log' --include='*.txt' --exclude='*' -e "$RSH" \
  "$POD_HOST:/workspace/tcp_eval/runs/rgb3_epoch4_dev10/" "$BACKUP/eval/"
```

가중치와 결과 파일의 SHA-256을 Pod와 백업본에서 대조한 뒤
RunPod 콘솔에서 Pod를 **Stop**한다. volume disk는 Pod를 삭제하면 사라지므로
다시 이어 학습할 데이터가 있다면 백업 또는 독립된 network volume에 남긴다.
[RunPod 저장공간 안내](https://docs.runpod.io/pods/storage/types)와
[Pod 관리 안내](https://docs.runpod.io/pods/manage-pods)를 참고한다.
