#!/usr/bin/env python3
"""gen_occlusion_masks_walker.py — gen_occlusion_masks.py 수정본.

'사람(walker)' 에 맞는 offset / 가림 판정 예외 규칙을 적용한 GT 마스크 데이터셋을
만든다. 배치 로직(클립 탐색·split·npz 저장·manifest 집계)은 원본
scripts/gen_occlusion_masks.py 를 그대로 재사용하고, 마스크를 만드는 부분만
src/blindspot/occlusion_gt_walker.py 의 클래스 예외 버전으로 갈아끼운다.
원본 파일 두 개는 건드리지 않는다.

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

import importlib.util
import sys
from pathlib import Path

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

# ★ 1. 마스크 생성기를 walker 예외 버전으로 교체 (임포트 시점에 적용 -> 워커에도 전파)
from src.blindspot import occlusion_gt_walker as walker  # noqa: E402

walker.install()

# ★ 2. 배치 스크립트는 원본을 그대로 로드해 재사용 (scripts 는 패키지가 아니라 경로 로드)
_spec = importlib.util.spec_from_file_location(
    "gen_occlusion_masks_base", REPO_ROOT / "scripts" / "gen_occlusion_masks.py")
gen = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gen
_spec.loader.exec_module(gen)          # type: ignore[union-attr]

DEFAULT_OUT_ROOT = "data/occlusion_mask_dataset_walker"

# ★ 3. 클립 탐색 깊이 (원본 기본값 3 은 data/raw 같은 상위 루트를 못 훑는다)
DEFAULT_CLIP_DEPTH = 3       # 여기서 시작해서
DEFAULT_CLIP_DEPTH_MAX = 8   # 여기까지 한 단계씩 넓히며 재탐색

_ORIG_DISCOVER = gen.discover_clips
_CLIP_DEPTH = DEFAULT_CLIP_DEPTH
_CLIP_DEPTH_MAX = DEFAULT_CLIP_DEPTH_MAX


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


gen.discover_clips = discover_clips_autodepth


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


def main(argv=None) -> int:
    global _CLIP_DEPTH, _CLIP_DEPTH_MAX
    argv = list(sys.argv[1:] if argv is None else argv)

    _CLIP_DEPTH = _take_int_opt(argv, "--clip-depth", DEFAULT_CLIP_DEPTH)
    _CLIP_DEPTH_MAX = _take_int_opt(argv, "--clip-depth-max", DEFAULT_CLIP_DEPTH_MAX)

    if not any(a == "--out-root" or a.startswith("--out-root=") for a in argv):
        argv += ["--out-root", DEFAULT_OUT_ROOT]

    print("[walker] frame_records = occlusion_gt_walker (클래스 예외 규칙 적용)")
    print(f"[walker] walker geometry 예외: {walker.CLASS_GEOM_DEFAULTS['walker']}")
    print(f"[walker] 클립 탐색 깊이: {_CLIP_DEPTH} (못 찾으면 {_CLIP_DEPTH_MAX} 까지 확장)")
    return gen.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
