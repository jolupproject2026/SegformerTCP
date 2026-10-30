# 직접 GitHub에 올리는 방법 (Windows PowerShell)

저장소: `https://github.com/jolupproject2026/SegformerTCP.git`
확인 당시 현재 브랜치: `feature/tcp_4ch`.
이 안내에서 Codex는 git add/commit/push를 실행하지 않았다.
작업 폴더에는 이전 작업의 변경도 있으므로 `git add .` 대신 아래 파일만 선택한다.

## 1. 현재 상태 확인 후 인계용 브랜치 생성

```powershell
cd D:\2_Konkuk\Project\Python\jol_up
git status --short
git diff --cached --name-only
git switch -c codex/runpod-tcp-training
```

두 번째 명령에 이미 다른 파일이 나오면 기존 staged 작업부터 구분한다.
브랜치가 이미 있으면 새로 만들지 말고 `git switch codex/runpod-tcp-training`을 사용한다.
switch가 충돌 때문에 거부되면 `--force`, reset, clean을 사용하지 말고 현재 상태를 먼저 확인한다.

## 2. 필요한 코드·문서·테스트만 stage

```powershell
$tcpFiles = @(
  '.gitattributes',
  'RUNPOD_TCP.md',
  'configs/tcp_runpod.json',
  'requirements-tcp-training.txt',
  'docs/tcp_training.md',
  'docs/git_upload_tcp_runpod.md',
  'scripts/prepare_tcp_data.py',
  'scripts/prepare_tcp_transfer.py',
  'scripts/create_tcp_smoke_index.py',
  'scripts/cache_tcp_masks.py',
  'scripts/train_tcp_4ch.py',
  'scripts/runpod_tcp.py',
  'scripts/preflight_tcp_runpod.py',
  'scripts/setup_runpod_tcp.sh',
  'src/blindspot/segformer_risk.py',
  'src/tcp_agent/modified_tcp_4ch.py',
  'src/tcp_agent/weight_utils.py',
  'src/tcp_integration/__init__.py',
  'src/tcp_integration/risk_map_adapter.py',
  'src/tcp_integration/bench2drive_runtime.py',
  'src/tcp_integration/training.py',
  'src/tcp_integration/training_data.py',
  'tests/test_tcp_4ch.py',
  'tests/test_tcp_training.py',
  'tests/test_runpod_handoff.py'
)
git add -- $tcpFiles
git diff --cached --stat
git diff --cached --check
git diff --cached
```

목록에 데이터, checkpoint, SSH 개인키, `.env`가 없는지 확인한다.
기존 `.gitignore`는 `data/`, `outputs/`, `checkpoints/`, `*.pt`, `*.ckpt`를 제외한다.
`README.md`와 관련 없는 이전 작업 변경은 이번 목록에 넣지 않았다.
위 파일들이 사용하는 나머지 `src/__init__.py` 등은 이미 저장소에 추적된 파일이다.

## 3. 검증 후 commit/push

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_tcp*.py' -v
.venv\Scripts\python.exe -m unittest discover -s tests -p test_runpod_handoff.py -v
git commit -m "Add reproducible TCP training workflow for RunPod"
git push -u origin codex/runpod-tcp-training
git rev-parse HEAD
```

테스트나 commit이 실패했다면 다음 단계로 넘어가지 말고 출력 원인을 확인한다.
push가 인증 문제로 실패하면 본인 GitHub 계정으로 인증한다. 저장소 쓰기 권한도 필요하다.
force push는 필요하지 않다. 마지막 명령으로 나온 commit ID를 팀원에게 전달한다.

## 4. GitHub에서 확인

푸시 후 아래 브랜치의 `RUNPOD_TCP.md`, `scripts/runpod_tcp.py`, `configs/tcp_runpod.json`을
웹에서 열어 보이면 인계할 수 있다.

`https://github.com/jolupproject2026/SegformerTCP/tree/codex/runpod-tcp-training`

main으로 merge하지 않아도 팀원은 위 브랜치를 clone해서 실행할 수 있다.
GitHub에는 코드만 올라간다. 모델·데이터 전달은 `RUNPOD_TCP.md` 2단계를 따른다.

## 팀원에게 보낼 메시지 초안

> RunPod $50 크레딧부터 사용해서 TCP 4채널 학습하려고 해.
> 네 계정에서 GPU Pod를 만들어서 실행해 주면 되고 계정을 공유할 필요는 없어.
> 코드: https://github.com/jolupproject2026/SegformerTCP/tree/codex/runpod-tcp-training
> 위 브랜치의 RUNPOD_TCP.md를 순서대로 보면 돼. 실행 commit은 [푸시 후 commit ID]야.
>
> RTX 4090 24GB 1장, On-Demand, Python 3.10–3.12 PyTorch 템플릿으로 부탁해.
> /workspace 크기는 내가 전송 요약에서 알려주는 권장 용량 이상으로 잡아 줘.
> 데이터는 정상 970경로만 쓰고 batch 4, lr 1e-5, seed 42, FP32 조건이야.
> 먼저 smoke를 통과한 뒤 전체 마스크를 만들고 1 epoch만 돌려서 시간·비용을 보자.
> 예산에 맞으면 last.pt에서 총 3 epoch까지 재개하면 돼.
>
> Git clone으로 데이터나 SegFormer 가중치가 내려오지는 않아.
> Deploy 전에 전송 시간을 맞추고, Pod의 직접 SSH IP·포트를 알려주면 필요한 데이터만
> 미니PC에서 보낼게. 전송용 공개키도 등록해 줘.
>
> 끝나면 best.pt, last.pt, config.json, metrics.jsonl과 로그를 전달해 줘.
> 학습 코드가 Pod를 자동으로 끄지는 않으니 결과 백업 후 콘솔에서 Stop해 줘.
> GPU에서는 아직 시험하지 않았으니 smoke 오류가 나면 본 학습 진행 전에 로그를 알려줘.

위 메시지의 링크와 commit ID는 실제 push를 마친 뒤 전달한다.
