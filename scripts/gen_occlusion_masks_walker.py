#!/usr/bin/env python3
"""gen_occlusion_masks_walker.py — gen_occlusion_masks.py 수정본.

'사람(walker)' 에 맞는 offset / 가림 판정 예외 규칙을 적용한 GT 마스크 데이터셋을
만든다. 배치 로직(클립 탐색·split·npz 저장·manifest 집계)은 원본
scripts/gen_occlusion_masks.py 를 그대로 재사용하고, 마스크를 만드는 부분만
src/blindspot/occlusion_gt_walker.py 의 클래스 예외 버전으로 갈아끼운다.
원본 파일 두 개는 건드리지 않는다.

교체 지점
--------
occlusion_gt_walker.install() 이 occlusion_gt.frame_records 를 클래스 예외
버전으로 바꾼다. generate_frame 이 그 이름을 모듈 전역에서 찾으므로 배치 경로
전체가 walker 규칙을 타게 된다. ProcessPoolExecutor 의 워커도 이 모듈을 다시
임포트하며 같은 교체가 적용된다(fork / spawn 모두).

walker 에 적용되는 예외 (자세한 근거는 occlusion_gt_walker.py 상단 주석)
  - surf_hi 1.20 -> 0.60 (+ 박스 기하로 상한) : 몸통 옆을 스쳐 배경을 맞은 레이를
    분모에서 뺀다. 원본은 이걸 '표면' 으로 세어 occl_ratio 를 희석시켰고,
    그 결과 가려진 보행자가 tau_vis 게이트에서 'visible' 로 탈락했다.
  - tol_occ 0.35 -> 0.25
  - 몸통 창(u 중앙 60 %, v 15~65 %) 레이로만 판정. 칠하는 픽셀은 OBB 전체 유지.
  - min_bbox_area_px 64 -> 24 / min_rays 20 -> 10 / min_den_rays 15 -> 8,
    대신 max_depth_m 60 -> 40.

사용
----
  # 0) 먼저 walker 예외를 반영한 오프셋을 뽑는다
  python prototype/b2d_occ_walker.py --mode audit --step 1 --clip <B2D 클립들...>

  # 1) 그 offsets.json 으로 GT 데이터셋 생성 (출력 기본값이 원본과 분리돼 있다)
  python scripts/gen_occlusion_masks_walker.py \
      --data-root <B2D_ROOT> --offsets offsets.json --workers 8 --overlay-every 50

원본 CLI 인자를 그대로 받는다. --out-root 를 주지 않으면
data/occlusion_mask_dataset_walker 로 나가서 기존 데이터셋을 덮어쓰지 않는다.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

MARKERS = ("scripts/gen_occlusion_masks.py", "src/blindspot/occlusion_gt.py")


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


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not any(a == "--out-root" or a.startswith("--out-root=") for a in argv):
        argv += ["--out-root", DEFAULT_OUT_ROOT]
    print("[walker] frame_records = occlusion_gt_walker (클래스 예외 규칙 적용)")
    print(f"[walker] walker geometry 예외: {walker.CLASS_GEOM_DEFAULTS['walker']}")
    return gen.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
