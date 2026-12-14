#!/usr/bin/env python3
"""
'사람(walker)' 에 맞는 offset / 가림 판정 예외 규칙을 적용한 GT 마스크 데이터셋을
만든다. 배치 로직(클립 탐색·split·npz 저장·manifest 집계)은 원본을 그대로 
재사용하고, 마스크를 만드는 부분만 src/blindspot/occlusion_gt_walker.py 의 
클래스 예외 버전으로 갈아끼운다.

교체 지점
--------
1) occlusion_gt_walker.install() 이 occlusion_gt.frame_records 를 클래스 예외
   버전으로 바꾼다. generate_frame 이 그 이름을 모듈 전역에서 찾으므로 배치 경로
   전체가 walker 규칙을 타게 된다. ProcessPoolExecutor 의 워커도 이 모듈을 다시
   임포트하며 같은 교체가 적용된다(fork / spawn 모두).

2) gen.discover_clips 를 '깊이 자동 확장' 버전으로 바꾼다.
   이 수정본은 --clip-depth 부터 시작해 클립을 찾을 때까지 깊이를 한 단계씩
   늘리며(최대 --clip-depth-max) 재탐색한다. 따라서 아래가 전부 동작한다:

       --data-root data/raw/bench2drive/base/clips
       --data-root data/raw/bench2drive/base        ← 권장
       --data-root data/raw/bench2drive
       --data-root data/raw

   주의: 깊이를 넓히면 서로 다른 하위 세트(base / mini / v0.0.4)의 클립이 한꺼번에
   잡혀 npz 파일명이 충돌할 수 있다. 원본이 그 경우 '클립 이름이 중복됩니다' 로
   막아 주므로, 그때는 data-root 를 한 단계 좁히면 된다.

walker 에 적용되는 예외 (자세한 근거는 occlusion_gt_walker.py 상단 주석)
  - surf_hi 1.20 -> 0.60 (+ 박스 기하로 상한) : 몸통 옆을 스쳐 배경을 맞은 레이를
    분모에서 뺀다. 원본은 이걸 '표면' 으로 세어 occl_ratio 를 희석시켰고,
    그 결과 가려진 보행자가 tau_vis 게이트에서 'visible' 로 탈락했다.
  - tol_occ 0.35 -> 0.25
  - 몸통 창(u 중앙 60 %, v 15~65 %) 레이로만 판정. 칠하는 픽셀은 OBB 전체 유지.
  - min_bbox_area_px 64 -> 24 / min_rays 20 -> 10 / min_den_rays 15 -> 8,
    대신 max_depth_m 60 -> 40.

추가 변경 (walker 전용이 아니라 이 스크립트가 만드는 전체 클래스 공통)
  - '2초 안에 ego 경로로 안 들어오면 제외(no_conflict)' 게이트를 제거했다.
    실제 클립은 그 조건을 만족하는 시나리오 자체가 드물어서, 이 게이트 하나 때문에
    가려진 actor 가 있어도 마스크가 거의 항상 텅 비어 SegFormer 가 raw RGB 를 외우는
    것과 다를 게 없어지는 문제가 있었다. 대신 지평선 안에서 ego 에 가장 가까이
    붙는 순간을 그대로 써서 위험도를 연속적으로 매긴다 — 자세한 내용과 원복 방법
    (config 의 future.require_conflict: true)은 occlusion_gt_walker.py 상단
    '추가 변경' 절 참조.

사용
----
  # 0) 먼저 walker 예외를 반영한 오프셋을 뽑는다
  python prototype/b2d_occ_walker.py --mode audit --step 1 --clip <B2D 클립들...>

  # 1) 그 offsets.json 으로 GT 데이터셋 생성 (출력 기본값이 원본과 분리돼 있다)
  python scripts/gen_occlusion_masks_walker.py \
      --data-root data/raw/bench2drive/base \
      --offsets offsets.json --workers 8 --overlay-every 50

  # 어떤 클립이 잡히는지 먼저 확인
  python scripts/gen_occlusion_masks_walker.py \
      --data-root data/raw/bench2drive/base --dry-run

원본 CLI 인자를 그대로 받는다. 추가 인자는 --clip-depth / --clip-depth-max 뿐이다.
--out-root 를 주지 않으면 data/occlusion_mask_dataset_walker 로 나가서 기존
데이터셋을 덮어쓰지 않는다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

MARKERS = ("scripts/gen_occlusion_masks.py", "src/blindspot/occlusion_gt_walker.py")


def find_repo_root():
    """저장소 루트를 찾는다.

    이 파일이 scripts/ 안에 있다고 가정하지 않는다.
    자기 위치와 현재 디렉터리에서 위로 올라가며 표식 파일 두 개를 찾는다.
    """
    here = Path(__file__).resolve()
    for start in (here.parent, *here.parents, Path.cwd().resolve(), *Path.cwd().resolve().parents):
        if all((start / m).exists() for m in MARKERS):
            return start
    sys.exit(
        "[error] 저장소 루트를 찾지 못했습니다.\n"
        f"  찾는 표식: {', '.join(MARKERS)}\n"
        f"  이 파일 위치: {here}\n"
        f"  현재 디렉터리: {Path.cwd()}\n"
        "  -> SegformerTCP 저장소 루트에서 실행하거나, 아래처럼 제자리에 두십시오:\n"
        "       mv gen_occlusion_masks_walker.py scripts/\n"
        "       mv b2d_occ_walker.py b2d_walker_scan.py prototype/\n"
        "       # occlusion_gt_walker.py 는 src/blindspot/ 에"
    )


REPO_ROOT = find_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.blindspot.occlusion_gt_walker import (  # noqa: E402
    ClipReader,
    generate_frame,
    load_config,
    load_offsets,
)
# 마스크 생성기를 walker 예외 버전으로 교체 (임포트 시점에 적용 -> 워커에도 전파)
from src.blindspot import occlusion_gt_walker as walker  # noqa: E402

walker.install()
'''
#  배치 스크립트는 원본을 그대로 로드해 재사용 (scripts 는 패키지가 아니라 경로 로드)
_spec = importlib.util.spec_from_file_location(
    "gen_occlusion_masks_base", REPO_ROOT / "scripts" / "gen_occlusion_masks.py")
gen = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gen
_spec.loader.exec_module(gen)          # type: ignore[union-attr]
'''
try:  # RGB 로딩 / 오버레이 저장에만 필요
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None
    
try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None

DEFAULT_OUT_ROOT = "data/occlusion_mask_dataset_walker"

# ★ 3. 클립 탐색 깊이 (원본 기본값 3 은 data/raw 같은 상위 루트를 못 훑는다)
DEFAULT_CLIP_DEPTH = 3       # 여기서 시작해서
DEFAULT_CLIP_DEPTH_MAX = 8   # 여기까지 한 단계씩 넓히며 재탐색

SPLITS = ("train", "val", "test")

def _resolve(path: str | Path) -> Path:
    """상대경로는 저장소 루트 기준으로 해석한다 (어디서 실행하든 동일하게)."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)


def stable_unit(key: str) -> float:
    """key -> [0,1) 결정적 난수. 실행 순서/워커 수와 무관하게 같은 답을 준다."""
    h = hashlib.md5(key.encode("utf-8")).hexdigest()[:8]
    return int(h, 16) / float(1 << 32)


def discover_clips(root: Path, anno_dir: str, max_depth: int = 3) -> List[Path]:
    """`{clip}/{anno_dir}` 이 존재하는 디렉터리를 클립으로 본다 (중첩 구조 허용)."""
    found: List[Path] = []
    root = root.resolve()
    root_depth = len(root.parts)
    for cur, subdirs, _files in os.walk(root):
        cur_path = Path(cur)
        if len(cur_path.parts) - root_depth > max_depth:
            subdirs[:] = []
            continue
        if (cur_path / anno_dir).is_dir():
            found.append(cur_path)
            subdirs[:] = []          # 클립 내부는 더 내려가지 않는다
            continue
        subdirs[:] = [d for d in subdirs if not d.startswith(".")]
    return sorted(found)

_ORIG_DISCOVER = discover_clips
_CLIP_DEPTH = DEFAULT_CLIP_DEPTH
_CLIP_DEPTH_MAX = DEFAULT_CLIP_DEPTH_MAX

def assign_splits(clip_names: Sequence[str], ratio: Sequence[float],
                  seed: int) -> Dict[str, str]:
    """클립 단위 분할. 이름 정렬 후 seed 셔플이라 실행마다 동일하다."""
    import random

    names = sorted(clip_names)
    rng = random.Random(seed)
    shuffled = names[:]
    rng.shuffle(shuffled)

    total = sum(ratio)
    if total <= 0:
        raise ValueError("--split-ratio 합이 0 입니다")
    r = [x / total for x in ratio]

    n = len(shuffled)
    n_train = int(round(n * r[0]))
    n_val = int(round(n * r[1]))
    # 클립이 적을 때 val/test 가 0개가 되지 않도록 보정
    if n >= 3:
        n_train = min(n_train, n - 2)
        n_val = max(1, min(n_val, n - n_train - 1))
    n_train = max(0, n_train)
    n_val = max(0, n_val)

    out: Dict[str, str] = {}
    for i, name in enumerate(shuffled):
        if i < n_train:
            out[name] = "train"
        elif i < n_train + n_val:
            out[name] = "val"
        else:
            out[name] = "test"
    return out


def read_rgb(path: str) -> np.ndarray:
    if Image is None:  # pragma: no cover
        raise RuntimeError("Pillow 가 필요합니다: pip install Pillow")
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


def save_overlay(rgb: np.ndarray, mask: np.ndarray, path: Path,
                 alpha: float = 0.6, recs: Optional[Sequence[Any]] = None) -> None:
    """정렬 눈검증용. 칠해진 actor 는 빨간 박스로 테두리."""
    if Image is None:  # pragma: no cover
        return
    m = np.clip(mask, 0.0, 1.0).astype(np.float32)[..., None] * float(alpha)
    red = np.array([255.0, 40.0, 40.0], dtype=np.float32)
    ov = np.clip(rgb.astype(np.float32) * (1.0 - m) + red * m, 0, 255).astype(np.uint8)
    im = Image.fromarray(ov)
    if recs:
        from PIL import ImageDraw
        dr = ImageDraw.Draw(im)
        for r in recs:
            if getattr(r, "weight", 0.0) > 0.0 and getattr(r, "box", None):
                u0, v0, u1, v1 = r.box
                dr.rectangle([u0, v0, u1, v1], outline=(255, 0, 0), width=3)
                dr.text((u0 + 3, max(v0 - 12, 0)),
                        f"{r.cls[0]} occ={r.occl_ratio:.2f}", fill=(255, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def frame_timestamp(anno: Dict[str, Any], index: int, fps: float) -> float:
    """anno 에 시각 필드가 있으면 쓰고, 없으면 index/fps 로 대체한다."""
    for key in ("timestamp", "time", "sim_time", "elapsed_seconds"):
        v = anno.get(key)
        if isinstance(v, (int, float)):
            return float(v)
    return float(index) / float(fps if fps else 1.0)


def save_sample(out_path: Path, rgb: np.ndarray, mask: np.ndarray,
                frame_id: str, scenario_id: str, timestamp: float,
                compress: bool) -> None:
    """임시파일 -> rename. 중간에 끊겨도 깨진 npz 가 남지 않는다."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.parent / f".{out_path.stem}.tmp.npz"
    writer = np.savez_compressed if compress else np.savez
    writer(
        tmp,
        rgb=rgb,
        gt_mask=mask,
        frame_id=np.array(frame_id),
        scenario_id=np.array(scenario_id),
        timestamp=np.float32(timestamp),
    )
    os.replace(tmp, out_path)


# ------------------------------------------------------------ clip worker ----

def process_clip(task: Dict[str, Any]) -> Dict[str, Any]:
    """클립 하나를 프레임 순서대로 처리한다. ProcessPoolExecutor 의 작업 단위.

    순차 스캔이라 ClipReader 의 future anno 캐시가 그대로 적중한다.
    예외는 프레임 단위로 삼켜서 skip 사유로 기록한다. 클립 하나가 깨져도
    전체 배치가 죽지 않아야 한다.
    """
    cfg = task["cfg"]
    opt = task["opt"]
    clip_dir = task["clip_dir"]
    clip_name = task["clip_name"]
    split = task["split"]

    result: Dict[str, Any] = {
        "clip": clip_name,
        "split": split,
        "rows": [],
        "records": [],
        "skipped": Counter(),
        "error": None,
    }

    try:
        reader = ClipReader(clip_dir, cfg)
        offsets = task["offsets"]
        n_files = len(reader)
        if n_files == 0:
            result["error"] = "anno 파일이 없습니다"
            return result

        fps = float(cfg["future"]["fps"])
        horizon = int(round(float(cfg["future"]["horizon_s"]) * fps))
        last = n_files if opt["keep_tail"] else max(0, n_files - horizon)

        indices = list(range(0, last, max(1, opt["stride"])))
        if opt["max_frames_per_clip"] > 0:
            indices = indices[: opt["max_frames_per_clip"]]

        out_dir = Path(opt["out_root"]) / split
        for i in indices:
            frame_id = f"{clip_name}/{i:05d}"
            out_path = out_dir / f"{clip_name}_{i:05d}.npz"

            if out_path.exists() and not opt["overwrite"]:
                result["skipped"]["already_exists"] += 1
                continue

            depth_path = reader.depth_path(i)
            if not os.path.exists(depth_path):
                result["skipped"]["missing_depth"] += 1
                continue
            rgb_path = reader.rgb_path(i)
            if not os.path.exists(rgb_path):
                result["skipped"]["missing_rgb"] += 1
                continue

            try:
                mask, recs = generate_frame(reader, i, offsets)
                rgb = read_rgb(rgb_path)
            except Exception as exc:  # noqa: BLE001
                result["skipped"][f"error:{type(exc).__name__}: {exc}"[:120]] += 1
                if opt["fail_fast"]:
                    result["error"] = f"frame {i}: {exc}\n{traceback.format_exc()}"
                    return result
                continue

            # RGB 와 mask 는 같은 원본 프레임의 같은 해상도여야 한다.
            # 어긋나면 조용히 resize 하지 않고 건너뛴다. 정렬 붕괴가 학습에서
            # 드러나면 원인 추적이 훨씬 비싸다 (docs/data_format.md 6절).
            if rgb.shape[:2] != mask.shape[:2]:
                result["skipped"]["shape_mismatch"] += 1
                continue

            mask = np.clip(np.nan_to_num(mask, nan=0.0), 0.0, 1.0).astype(np.float32)
            mask_max = float(mask.max()) if mask.size else 0.0
            is_empty = mask_max <= 0.0

            # '안전한 상황' 프레임: 버리지 않되 비율만 남긴다.
            if is_empty and stable_unit(frame_id) >= opt["neg_ratio"]:
                result["skipped"]["negative_sampled_out"] += 1
                continue

            anno = reader.anno(i)
            ts = frame_timestamp(anno, i, fps)
            save_sample(out_path, rgb, mask, frame_id, clip_name, ts,
                        compress=opt["compress"])

            occluded = [r for r in recs if r.weight > 0.0]
            row = {
                "file": str(out_path.relative_to(Path(opt["out_root"]))),
                "split": split,
                "clip": clip_name,
                "frame": i,
                "frame_id": frame_id,
                "timestamp": ts,
                "height": int(mask.shape[0]),
                "width": int(mask.shape[1]),
                "mask_max": round(mask_max, 6),
                "active_ratio": round(float((mask > 0.0).mean()), 8),
                "active_ratio_p50": round(float((mask > 0.5).mean()), 8),
                "n_actors": len(recs),
                "n_occluded": len(occluded),                       # 마스크에 칠해진 actor
                "n_eval_risk": sum(1 for r in recs if r.eval_risk > 0.0),  # 평가용 위험 actor
                "empty": is_empty,
            }
            result["rows"].append(row)

            if opt["dump_records"]:
                result["records"].append({
                    "frame_id": frame_id,
                    "actors": [r.to_dict() for r in recs],
                })

            if opt["overlay_every"] > 0 and (i % opt["overlay_every"] == 0):
                save_overlay(
                    rgb, mask,
                    Path(opt["out_root"]) / "overlays" / f"{clip_name}_{i:05d}.png",
                    recs=recs,
                )

    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

    result["skipped"] = dict(result["skipped"])
    return result


def discover_clips_autodepth(root, anno_dir, max_depth=None):
    """`{clip}/{anno_dir}` 을 찾을 때까지 탐색 깊이를 한 단계씩 넓힌다.

    원본 discover_clips 를 그대로 호출하되 max_depth 만 바꿔 가며 재시도한다.
    (원본은 클립을 찾으면 그 아래로 안 내려가므로, 깊이를 넓혀도 클립 내부를
     헤집지 않는다.)
    """
    start = _CLIP_DEPTH if max_depth is None else int(max_depth)
    last = max(start, _CLIP_DEPTH_MAX)
    for d in range(start, last + 1):
        found = _ORIG_DISCOVER(root, anno_dir, d)
        if found:
            if d != start:
                print(f"[walker] 클립 탐색 깊이 {start} -> {d} 로 넓혀서 "
                      f"{len(found)}개를 찾았습니다.")
            return found
    print(f"[walker] 깊이 {start}~{last} 까지 훑었지만 '{anno_dir}' 를 가진 "
          f"디렉터리를 못 찾았습니다: {root}")
    return []


discover_clips = discover_clips_autodepth


def _take_int_opt(argv, name, default):
    """argv 에서 `--name V` / `--name=V` 를 떼어내 값을 돌려준다."""
    val = default
    out, i = [], 0
    while i < len(argv):
        a = argv[i]
        if a == name:
            if i + 1 >= len(argv):
                sys.exit(f"[error] {name} 에 값이 필요합니다")
            val = int(argv[i + 1]); i += 2; continue
        if a.startswith(name + "="):
            val = int(a.split("=", 1)[1]); i += 1; continue
        out.append(a); i += 1
    argv[:] = out
    return val

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Bench2Drive 클립 -> occlusion GT 마스크 .npz 데이터셋 배치 생성",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # 입출력
    p.add_argument("--data-root", required=True,
                   help="Bench2Drive 원본 루트. 하위에서 {clip}/anno 를 찾아 클립으로 인식")
    p.add_argument("--out-root", default="data/occlusion_mask_dataset",
                   help="occlusion_mask_dataset 출력 루트")
    p.add_argument("--config", default="configs/occlusion_mask.yaml",
                   help="occlusion GT 파라미터 yaml (없으면 DEFAULTS 사용)")
    p.add_argument("--offsets", default=None,
                   help="차종별 표면 오프셋 json. 기본은 config 의 io.offsets_json")

    # 클립/프레임 선택
    p.add_argument("--clips", nargs="*", default=None,
                   help="처리할 클립 이름(디렉터리명) 화이트리스트")
    p.add_argument("--exclude-clips", nargs="*", default=None, help="제외할 클립 이름")
    p.add_argument("--limit-clips", type=int, default=0,
                   help="앞에서부터 N개 클립만 처리 (0=전부). 소규모 확인용")
    p.add_argument("--stride", type=int, default=1, help="프레임 샘플링 간격")
    p.add_argument("--max-frames-per-clip", type=int, default=0,
                   help="클립당 최대 프레임 수 (0=제한 없음)")
    p.add_argument("--keep-tail", action="store_true",
                   help="클립 끝 horizon 구간도 포함 (미래를 끝까지 못 봐 라벨이 약해짐)")

    # 분할
    p.add_argument("--split-ratio", nargs=3, type=float, default=[0.8, 0.1, 0.1],
                   metavar=("TRAIN", "VAL", "TEST"), help="클립 단위 분할 비율")
    p.add_argument("--seed", type=int, default=0, help="클립 분할 셔플 시드")
    p.add_argument("--split", choices=SPLITS, default=None,
                   help="분할하지 않고 모든 클립을 이 split 으로 몰아넣는다")

    # 샘플 정책
    p.add_argument("--neg-ratio", type=float, default=0.3,
                   help="마스크가 전부 0인 '안전한 상황' 프레임을 남길 비율 (1.0=전부, 0=제외)")
    p.add_argument("--no-compress", action="store_true",
                   help="savez_compressed 대신 무압축 savez (용량↑, 로딩↑)")

    # 실행
    p.add_argument("--workers", type=int, default=1, help="클립 단위 병렬 프로세스 수")
    p.add_argument("--overwrite", action="store_true", help="기존 npz 를 다시 만든다")
    p.add_argument("--fail-fast", action="store_true", help="첫 프레임 오류에서 클립 중단")
    p.add_argument("--dry-run", action="store_true",
                   help="클립 탐색과 분할 결과만 출력하고 아무것도 쓰지 않는다")

    # 부가 산출물
    p.add_argument("--overlay-every", type=int, default=0,
                   help="N 프레임마다 RGB+mask 오버레이 png 저장 (0=off)")
    p.add_argument("--dump-records", action="store_true",
                   help="actor 별 occl_ratio/tau/lat/weight/note 를 manifests/records 에 기록")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t0 = time.time()

    data_root = Path(args.data_root).expanduser().resolve()
    if not data_root.is_dir():
        print(f"[error] --data-root 가 디렉터리가 아닙니다: {data_root}", file=sys.stderr)
        return 2
    out_root = _resolve(args.out_root)

    cfg_path = _resolve(args.config)
    cfg = load_config(str(cfg_path) if cfg_path.exists() else None)
    if not cfg_path.exists():
        print(f"[warn] config 없음 -> DEFAULTS 사용: {cfg_path}")

    offsets_path = args.offsets or cfg["io"].get("offsets_json")
    offsets = load_offsets(str(_resolve(offsets_path))) if offsets_path else {}
    if offsets_path and not offsets:
        print(f"[warn] offsets 를 읽지 못했습니다 (빈 dict 로 진행): {offsets_path}")

    if not (0.0 <= args.neg_ratio <= 1.0):
        print("[error] --neg-ratio 는 0..1 범위여야 합니다", file=sys.stderr)
        return 2

    # ---- 클립 탐색 --------------------------------------------------------
    clip_dirs = discover_clips(data_root, cfg["io"]["anno_dir"])
    if args.clips:
        want = set(args.clips)
        clip_dirs = [c for c in clip_dirs if c.name in want]
    if args.exclude_clips:
        bad = set(args.exclude_clips)
        clip_dirs = [c for c in clip_dirs if c.name not in bad]
    if args.limit_clips > 0:
        clip_dirs = clip_dirs[: args.limit_clips]
    if not clip_dirs:
        print(f"[error] 클립을 찾지 못했습니다. {data_root} 아래에 "
              f"'{cfg['io']['anno_dir']}' 디렉터리를 가진 폴더가 있어야 합니다.",
              file=sys.stderr)
        return 1

    names = [c.name for c in clip_dirs]
    if len(set(names)) != len(names):
        dup = [n for n, k in Counter(names).items() if k > 1]
        print(f"[error] 클립 이름이 중복됩니다 (npz 파일명이 충돌): {dup}", file=sys.stderr)
        return 1

    if args.split:
        split_of = {n: args.split for n in names}
    else:
        split_of = assign_splits(names, args.split_ratio, args.seed)

    per_split = Counter(split_of.values())
    print(f"클립 {len(clip_dirs)}개 발견 | " +
          " ".join(f"{s}={per_split.get(s, 0)}" for s in SPLITS))

    if args.dry_run:
        print(f"\n출력 예정 루트: {out_root}")
        print(f"{'clip':<56} {'split':>6} {'anno':>6}")
        print("-" * 72)
        total_frames = 0
        horizon = int(round(float(cfg["future"]["horizon_s"])
                            * float(cfg["future"]["fps"])))
        for c in clip_dirs:
            n = len(sorted((c / cfg["io"]["anno_dir"]).glob("*")))
            usable = n if args.keep_tail else max(0, n - horizon)
            usable = len(range(0, usable, max(1, args.stride)))
            if args.max_frames_per_clip > 0:
                usable = min(usable, args.max_frames_per_clip)
            total_frames += usable
            print(f"{c.name[:55]:<56} {split_of[c.name]:>6} {usable:>6}")
        print("-" * 72)
        print(f"처리 예정 프레임 (빈 마스크 샘플링 전): {total_frames}")
        print("dry-run 이므로 아무 파일도 쓰지 않았습니다.")
        return 0

    # ---- 준비 -------------------------------------------------------------
    manifest_dir = out_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        (out_root / s).mkdir(parents=True, exist_ok=True)

    opt = {
        "out_root": str(out_root),
        "stride": args.stride,
        "max_frames_per_clip": args.max_frames_per_clip,
        "keep_tail": args.keep_tail,
        "neg_ratio": args.neg_ratio,
        "overwrite": args.overwrite,
        "fail_fast": args.fail_fast,
        "compress": not args.no_compress,
        "overlay_every": args.overlay_every,
        "dump_records": args.dump_records,
    }
    tasks = [
        {"clip_dir": str(c), "clip_name": c.name, "split": split_of[c.name],
         "cfg": cfg, "offsets": offsets, "opt": opt}
        for c in clip_dirs
    ]

    # 이어하기 시 manifest 가 덮이지 않도록 append. --overwrite 면 새로 쓴다.
    mode = "w" if args.overwrite else "a"
    handles = {s: (manifest_dir / f"{s}.jsonl").open(mode, encoding="utf-8")
               for s in SPLITS}
    rec_handles: Dict[str, Any] = {}

    written = Counter()
    empty_written = Counter()
    skipped_total: Counter = Counter()
    active_ratios: List[float] = []
    failed_clips: List[Dict[str, str]] = []

    def consume(res: Dict[str, Any]) -> None:
        if res["error"]:
            failed_clips.append({"clip": res["clip"], "error": res["error"]})
            print(f"[fail] {res['clip']}: {res['error'].splitlines()[0]}",
                  file=sys.stderr)
        h = handles[res["split"]]
        for row in res["rows"]:
            h.write(json.dumps(row, ensure_ascii=False) + "\n")
            written[res["split"]] += 1
            if row["empty"]:
                empty_written[res["split"]] += 1
            else:
                active_ratios.append(row["active_ratio"])
        h.flush()
        if res["records"]:
            rh = rec_handles.get(res["clip"])
            if rh is None:
                rdir = manifest_dir / "records"
                rdir.mkdir(parents=True, exist_ok=True)
                rh = (rdir / f"{res['clip']}.jsonl").open("w", encoding="utf-8")
                rec_handles[res["clip"]] = rh
            for rec in res["records"]:
                rh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            rh.close()
            rec_handles.pop(res["clip"], None)
        skipped_total.update(res["skipped"])

    bar = tqdm(total=len(tasks), unit="clip") if tqdm else None

    def tick(name: str) -> None:
        if bar:
            bar.set_postfix_str(f"{name[:28]} | npz={sum(written.values())}")
            bar.update(1)
        else:
            print(f"  [{sum(written.values()):>7} npz] {name}")

    try:
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(process_clip, t): t["clip_name"] for t in tasks}
                for fut in as_completed(futures):
                    consume(fut.result())
                    tick(futures[fut])
        else:
            for t in tasks:
                consume(process_clip(t))
                tick(t["clip_name"])
    except KeyboardInterrupt:
        print("\n[중단] 사용자 인터럽트. 지금까지 만든 npz 와 manifest 는 유효합니다.",
              file=sys.stderr)
    finally:
        if bar:
            bar.close()
        for h in handles.values():
            h.close()
        for rh in rec_handles.values():
            rh.close()

    # ---- 요약 -------------------------------------------------------------
    total = sum(written.values())
    total_empty = sum(empty_written.values())
    elapsed = time.time() - t0
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": round(elapsed, 1),
        "data_root": str(data_root),
        "out_root": str(out_root),
        "config_path": str(cfg_path),
        "args": vars(args) | {"split_ratio": list(args.split_ratio)},
        "config": cfg,
        "clips": {"total": len(clip_dirs), "per_split": dict(per_split),
                  "split_of": split_of},
        "written": {"total": total, "per_split": dict(written),
                    "empty_total": total_empty, "empty_per_split": dict(empty_written)},
        "skipped": dict(skipped_total),
        "active_ratio": {
            "n_non_empty": len(active_ratios),
            "mean": round(float(np.mean(active_ratios)), 6) if active_ratios else None,
            "median": round(float(np.median(active_ratios)), 6) if active_ratios else None,
            "p90": round(float(np.percentile(active_ratios, 90)), 6) if active_ratios else None,
        },
        "failed_clips": failed_clips,
    }
    with (manifest_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    print("\n" + "=" * 72)
    print(f"npz {total}개 생성  ({elapsed/60:.1f}분)")
    for s in SPLITS:
        w = written.get(s, 0)
        e = empty_written.get(s, 0)
        share = f"{e/w:.0%}" if w else "-"
        print(f"  {s:<6} {w:>7}개  (안전 상황 {e}개, {share})")
    if active_ratios:
        print(f"  가려짐 프레임 활성픽셀 비율  평균 {np.mean(active_ratios):.3%} / "
              f"중앙값 {np.median(active_ratios):.3%}")
    if skipped_total:
        print("  건너뜀: " + ", ".join(f"{k}={v}" for k, v in
                                      sorted(skipped_total.items(), key=lambda x: -x[1])))
    if failed_clips:
        print(f"  [주의] 실패한 클립 {len(failed_clips)}개 — summary.json 참조")
    print(f"  manifest: {manifest_dir}")
    print("=" * 72)
    print("다음: python scripts/inspect_npz_dataset.py "
          f"--data-root {out_root} --split train --max-files 0")

    if total == 0 and not skipped_total.get("already_exists"):
        return 1
    return 0

def sub_main(argv=None) -> int:
    global _CLIP_DEPTH, _CLIP_DEPTH_MAX
    argv = list(sys.argv[1:] if argv is None else argv)

    _CLIP_DEPTH = _take_int_opt(argv, "--clip-depth", DEFAULT_CLIP_DEPTH)
    _CLIP_DEPTH_MAX = _take_int_opt(argv, "--clip-depth-max", DEFAULT_CLIP_DEPTH_MAX)

    if not any(a == "--out-root" or a.startswith("--out-root=") for a in argv):
        argv += ["--out-root", DEFAULT_OUT_ROOT]

    print("[walker] frame_records = occlusion_gt_walker (클래스 예외 규칙 적용)")
    print(f"[walker] walker geometry 예외: {walker.CLASS_GEOM_DEFAULTS['walker']}")
    print(f"[walker] 클립 탐색 깊이: {_CLIP_DEPTH} (못 찾으면 {_CLIP_DEPTH_MAX} 까지 확장)")
    return main(argv)

if __name__ == "__main__":
    raise SystemExit(main())
