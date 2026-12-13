# Linux GPU에서 재현하기

저장소 루트에서 실행합니다. 예시는 Python 3.10, CUDA PyTorch 2.6.0과 CARLA 0.9.15를 사용합니다. Bench2Drive 원본 클립을 `data/clips/`, 모델을 `checkpoints/` 아래에 준비합니다. GT 생성에는 전방 RGB·depth·annotation이 필요하고, TCP 학습에는 전방·좌·우 RGB와 annotation·expert 라벨이 필요합니다.

## 환경 준비

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install PyYAML -r requirements-segformer.txt -r requirements-tcp-training.txt
mkdir -p checkpoints outputs

git clone https://github.com/Thinklab-SJTU/Bench2DriveZoo.git outputs/Bench2DriveZoo
git -C outputs/Bench2DriveZoo checkout --detach 8a08b07883f10b7d83f6bf5dd475bda91a91c50a
curl -fL --retry 3 -o checkpoints/tcp_b2d.ckpt \
  https://huggingface.co/rethinklab/Bench2DriveZoo/resolve/main/tcp_b2d.ckpt
```

## 1. GT 마스크 생성

이미 프로젝트의 NPZ 데이터셋을 갖고 있다면 해당 경로를 다음 단계의 `--data-root`에 지정합니다. 아래 명령은 현재 저장소의 마스크 정의로 새 NPZ를 생성합니다. 실험에 사용한 NPZ의 정확한 생성 코드 버전이 확인되지 않아, 보고서 수치를 재현하려면 당시 사용한 NPZ와 manifest가 필요합니다. [GT 정의와 보정 방법](mask_definition.md), [데이터 형식](data_format.md)

```bash
python scripts/gen_occlusion_masks.py --data-root data/clips --dry-run
python scripts/gen_occlusion_masks.py \
  --data-root data/clips --out-root data/occlusion_mask_dataset \
  --config configs/occlusion_mask.yaml --offsets offsets.json --workers 4
```

## 2. SegFormer 학습과 테스트

```bash
python scripts/train_segformer_occlusion.py \
  --data-root data/occlusion_mask_dataset --out-dir outputs/segformer \
  --device cuda --amp --num-workers 4 --image-size 288 512 \
  --batch-size 4 --epochs 10 --seed 42

python scripts/evaluate_segformer_test.py \
  --data-root data/occlusion_mask_dataset \
  --checkpoint outputs/segformer/best_model.pt --out-dir outputs/segformer_test
```

테스트 스크립트는 기본으로 7,047장을 기대합니다. 새 데이터셋에서는 실제 test 표본 수를 `--expected-count`로 지정합니다. 프레임별 출력이 필요할 때는 `scripts/infer_occlusion_masks.py`를 사용합니다.

## 3. TCP 학습

```bash
python scripts/prepare_tcp_data.py audit \
  --clips-root data/clips --manifests data/occlusion_mask_dataset/manifests \
  --out-dir outputs/tcp_data --workers 2
python scripts/prepare_tcp_data.py index \
  --clips-root data/clips --manifests data/occlusion_mask_dataset/manifests \
  --out-dir outputs/tcp_data --exclude-invalid-routes

python scripts/cache_tcp_masks.py \
  --index outputs/tcp_data/indexes/index.json --clips-root data/clips \
  --checkpoint outputs/segformer/best_model.pt --out-dir outputs/tcp_masks

python scripts/train_tcp_4ch.py \
  --tcp-repo outputs/Bench2DriveZoo --tcp-checkpoint checkpoints/tcp_b2d.ckpt \
  --index outputs/tcp_data/indexes/index.json --clips-root data/clips \
  --channels 3 --epochs 5 --batch-size 4 --lr 1e-5 --seed 42 --out-dir outputs/rgb3

python scripts/train_tcp_4ch.py \
  --tcp-repo outputs/Bench2DriveZoo --tcp-checkpoint checkpoints/tcp_b2d.ckpt \
  --index outputs/tcp_data/indexes/index.json --clips-root data/clips \
  --masks-root outputs/tcp_masks --channels 4 \
  --epochs 5 --batch-size 4 --lr 1e-5 --seed 42 --out-dir outputs/rgb4
```

인덱스 생성 전 검사 결과에서 제외될 경로를 확인합니다. RGB4 평가에는 학습용 마스크 캐시를 생성할 때 사용한 SegFormer 가중치를 사용합니다. 학습 폴더에는 `epoch1.pt`부터 `epoch5.pt`까지, `best.pt`, `last.pt`, 학습 로그가 저장됩니다.

## 4. CARLA Dev10 평가

CARLA 0.9.15와 AdditionalMaps를 설치하고, 일반 사용자 권한으로 실행합니다. 맵에 Town13과 Town15가 포함되어야 합니다. [Bench2Drive 설치 안내](https://github.com/Thinklab-SJTU/Bench2Drive/blob/0.0.3/README.md)

```bash
python -m pip install -r requirements-bench2drive-eval.txt
git clone --depth 1 --branch 0.0.3 https://github.com/Thinklab-SJTU/Bench2Drive.git outputs/Bench2Drive
bash scripts/patch_bench2drive_py310.sh outputs/Bench2Drive

CARLA_ROOT=/path/to/carla
ROUTES=outputs/Bench2Drive/leaderboard/data/drivetransformer_bench2drive_dev10.xml
python scripts/run_tcp_closed_loop_eval.py \
  --bench-root outputs/Bench2Drive --zoo-root outputs/Bench2DriveZoo \
  --carla-root "$CARLA_ROOT" --routes "$ROUTES" \
  --public-checkpoint checkpoints/tcp_b2d.ckpt \
  --rgb3-checkpoint outputs/rgb3/epoch2.pt --rgb4-checkpoint outputs/rgb4/epoch2.pt \
  --segformer-checkpoint outputs/segformer/best_model.pt \
  --out-root outputs/dev10_e2 --variants public rgb3 rgb4 --planner-type merge_ctrl_traj

python scripts/summarize_control_latency.py outputs/dev10_e2
```

다른 epoch를 평가할 때는 해당 `epochN.pt`로 바꾸고 새 출력 폴더를 지정합니다. `experiment.json`에 실행 조건과 가중치 해시, `comparison.csv`에 모델별 결과, 각 모델의 `summary.json`과 `checkpoint.json`에 경로별 점수와 위반이 기록됩니다. 지연 시간과 GPU 메모리는 `agent_logs/*/controls.csv`에 기록됩니다.

## 코드 검증

```bash
python src/blindspot/occlusion_gt_walker.py --selftest
python -m unittest discover -s tests -v
```
