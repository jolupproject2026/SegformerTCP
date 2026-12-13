#!/usr/bin/env python3
"""diag_walker_gt.py — "walker 위험이 0개" 의 원인을 한 번에 찾는 진단 도구.

두 가지를 따로 본다.

  [A] 데이터셋 감사 (--out-root)
      npz 가 실제로 몇 개 있는지, manifests/summary.json 의 skipped 사유가
      무엇인지, records/*.jsonl 이 있는지. "프레임 0" 이 나오는 대부분의 원인은
      여기서 잡힌다 (already_exists / --dump-records 미사용 / 다른 out-root).

  [B] 라이브 재현 (--data-root)
      데이터셋을 만들지 않고 frame_records 를 직접 돌려, actor 가 어느 게이트에서
      떨어지는지 클래스별 note 히스토그램으로 보여준다. walker 는 원본 규칙과
      walker 예외 규칙을 같은 프레임에서 A/B 로 비교한다.

사용
----
    # 둘 다
    python scripts/diag_walker_gt.py \
        --data-root data/raw/bench2drive \
        --out-root data/occlusion_mask_dataset_walker \
        --limit-clips 3 --max-frames 40

    # 데이터셋 감사만
    python scripts/diag_walker_gt.py --out-root data/occlusion_mask_dataset_walker

    # 라이브 재현만 (권장 첫 실행)
    python scripts/diag_walker_gt.py --data-root data/raw/bench2drive --limit-clips 3 --max-frames 40
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

MARKERS = ("scripts/gen_occlusion_masks.py", "src/blindspot/occlusion_gt_walker.py")


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for start in (here.parent, *here.parents, Path.cwd().resolve(), *Path.cwd().resolve().parents):
        if all((start / m).exists() for m in MARKERS):
            return start
    sys.exit("[error] 저장소 루트를 찾지 못했습니다. SegformerTCP 루트에서 실행하십시오.")


REPO_ROOT = find_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.blindspot import occlusion_gt as base            # noqa: E402
from src.blindspot import occlusion_gt_walker as walker   # noqa: E402

SPLITS = ("train", "val", "test")


def _resolve(p) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)


# --------------------------------------------------------------- [A] 감사 ----

def audit_dataset(out_root: Path) -> None:
    print("=" * 78)
    print(f"[A] 데이터셋 감사  {out_root}")
    print("=" * 78)
    if not out_root.exists():
        print("  ✗ 디렉터리가 없습니다 — 생성 스크립트가 아무것도 쓰지 않았습니다.")
        print("    (walker 스크립트의 기본 out-root 는 data/occlusion_mask_dataset_walker 입니다.")
        print("     --out-root 를 따로 줬다면 그 경로로 다시 확인하십시오.)")
        return

    for s in SPLITS:
        d = out_root / s
        n = len(list(d.glob("*.npz"))) if d.is_dir() else 0
        print(f"  {s:<6} npz {n:>7}개")

    man = out_root / "manifests"
    if not man.is_dir():
        print("  ✗ manifests/ 없음 — 생성이 '준비' 단계 전에 끝났습니다 (클립 미발견 / dry-run / 조기 종료).")
        return

    for s in SPLITS:
        f = man / f"{s}.jsonl"
        n = sum(1 for _ in f.open()) if f.exists() else -1
        print(f"  manifests/{s}.jsonl  {'없음' if n < 0 else f'{n}줄'}")

    rdir = man / "records"
    rfiles = sorted(rdir.glob("*.jsonl")) if rdir.is_dir() else []
    print(f"  manifests/records/   {len(rfiles)}개 파일"
          + ("   ← 비어 있으면 --dump-records 없이 돌린 것" if not rfiles else ""))

    sj = man / "summary.json"
    if not sj.exists():
        print("  ✗ summary.json 없음 — 생성이 끝까지 가지 못했습니다 (중단/크래시).")
        return
    S = json.load(sj.open())
    w = S.get("written", {})
    print(f"\n  생성 시각 {S.get('generated_at')}   소요 {S.get('elapsed_sec')}s")
    print(f"  data_root {S.get('data_root')}")
    print(f"  npz 총 {w.get('total')}개 (빈 마스크 {w.get('empty_total')}개)")
    args = S.get("args", {}) or {}
    for k in ("offsets", "neg_ratio", "overwrite", "dump_records", "limit_clips",
              "stride", "max_frames_per_clip", "workers", "keep_tail"):
        if k in args:
            print(f"    --{k.replace('_', '-')} = {args[k]}")
    sk = S.get("skipped") or {}
    if sk:
        print("  건너뜀:")
        for k, v in sorted(sk.items(), key=lambda x: -x[1]):
            print(f"    {v:>8}  {k}")
        if sk.get("already_exists"):
            print("    ⚠ already_exists 가 있으면 그 프레임은 재처리도, records 기록도 안 됩니다."
                  " → --overwrite 로 다시 도십시오.")
    if S.get("failed_clips"):
        print(f"  ⚠ 실패 클립 {len(S['failed_clips'])}개:")
        for fc in S["failed_clips"][:5]:
            print(f"    {fc['clip']}: {str(fc['error']).splitlines()[0]}")

    # records 안의 note 분포 (있으면)
    if rfiles:
        notes = defaultdict(Counter)
        wts = defaultdict(list)
        nframe = 0
        for f in rfiles:
            for line in f.open():
                rec = json.loads(line)
                nframe += 1
                for a in rec.get("actors", []):
                    notes[a.get("cls")][a.get("note") or "(빈값)"] += 1
                    if (a.get("weight") or 0) > 0:
                        wts[a.get("cls")].append(a["weight"])
        print(f"\n  records 프레임 {nframe}개")
        for cls in sorted(notes):
            tot = sum(notes[cls].values())
            print(f"    [{cls}] actor {tot}개")
            for k, v in notes[cls].most_common():
                print(f"       {v:>7} ({v/tot:5.1%})  {k}")
            if wts[cls]:
                a = np.array(wts[cls])
                print(f"       weight>0 {a.size}개  mean {a.mean():.3f} "
                      f"p50 {np.median(a):.3f} max {a.max():.3f}")


# ----------------------------------------------------------- [B] 라이브 ----

def discover_clips(root: Path, anno_dir: str, max_depth: int = 3):
    found, root = [], root.resolve()
    rd = len(root.parts)
    for cur, subdirs, _f in os.walk(root):
        cp = Path(cur)
        if len(cp.parts) - rd > max_depth:
            subdirs[:] = []
            continue
        if (cp / anno_dir).is_dir():
            found.append(cp)
            subdirs[:] = []
            continue
        subdirs[:] = [d for d in subdirs if not d.startswith(".")]
    return sorted(found)


def live(data_root: Path, cfg, offsets, clips, max_frames: int, stride: int) -> None:
    print("=" * 78)
    print(f"[B] 라이브 재현  {data_root}   클립 {len(clips)}개")
    print("=" * 78)
    if not clips:
        print(f"  ✗ 클립을 못 찾았습니다. {data_root} 아래에 '{cfg['io']['anno_dir']}' "
              "디렉터리를 가진 폴더가 있어야 합니다. → 생성 스크립트도 같은 이유로 0개였을 것입니다.")
        return

    fns = {"원본": walker.ORIG_FRAME_RECORDS, "walker예외": walker.frame_records}
    notes = {k: defaultdict(Counter) for k in fns}
    occl = {k: defaultdict(list) for k in fns}
    wts = {k: defaultdict(list) for k in fns}
    seen_frames = 0
    missing_depth = 0

    for cdir in clips:
        reader = base.ClipReader(str(cdir), cfg)
        n = len(reader)
        if n == 0:
            print(f"  [skip] {cdir.name}: anno 없음")
            continue
        horizon = int(round(float(cfg["future"]["horizon_s"]) * float(cfg["future"]["fps"])))
        idx = list(range(0, max(0, n - horizon), max(1, stride)))[:max_frames]
        print(f"  {cdir.name}: anno {n}개 → 검사 {len(idx)}프레임")
        for i in idx:
            if not os.path.exists(reader.depth_path(i)):
                missing_depth += 1
                continue
            try:
                anno, fut, dep = reader.anno(i), reader.future(i), reader.depth(i)
            except Exception as e:  # noqa: BLE001
                print(f"    [err] frame {i}: {type(e).__name__}: {e}")
                continue
            seen_frames += 1
            for tag, fn in fns.items():
                for r in fn(anno, fut, dep, cfg, offsets):
                    notes[tag][r.cls][r.note or "(빈값)"] += 1
                    if r.occl_ratio is not None:
                        occl[tag][r.cls].append(r.occl_ratio)
                    if r.weight > 0:
                        wts[tag][r.cls].append(r.weight)

    print(f"\n  검사한 프레임 {seen_frames}개"
          + (f" (depth 없어 건너뜀 {missing_depth})" if missing_depth else ""))
    if seen_frames == 0:
        print("  ✗ 검사 가능한 프레임이 0개였습니다. depth_dir 경로(configs/occlusion_mask.yaml "
              "io.depth_dir)와 실제 클립 구조를 확인하십시오.")
        return

    classes = sorted({c for tag in fns for c in notes[tag]})
    for cls in classes:
        print("\n" + "-" * 78)
        print(f"  클래스 [{cls}]")
        for tag in fns:
            cnt = notes[tag][cls]
            tot = sum(cnt.values())
            if tot == 0:
                print(f"    {tag:<9} actor 0개  ← anno 에 이 클래스가 없거나 "
                      "io.classes 에서 빠졌습니다")
                continue
            nrisk = cnt.get("risk", 0)
            print(f"    {tag:<9} actor {tot}개 / 위험 {nrisk}개 ({nrisk/tot:.1%})")
            for k, v in cnt.most_common(10):
                print(f"        {v:>7} ({v/tot:5.1%})  {k}")
            o = np.array(occl[tag][cls]) if occl[tag][cls] else None
            if o is not None:
                print(f"        occl_ratio  n={o.size} p10 {np.percentile(o,10):.2f} "
                      f"p50 {np.median(o):.2f} p90 {np.percentile(o,90):.2f}  "
                      f">=tau_vis({cfg['risk']['tau_vis']}) {float((o>=cfg['risk']['tau_vis']).mean()):.1%}")
            if wts[tag][cls]:
                a = np.array(wts[tag][cls])
                print(f"        weight      n={a.size} mean {a.mean():.3f} max {a.max():.3f}")

    print("\n  읽는 법")
    print("   · too_small / too_few_rays / out_of_range → 진입 게이트. walker 예외가 안 먹었다는 뜻")
    print("     (walker 행에서 이게 많으면 install() 이 적용 안 된 경로로 돈 것)")
    print("   · visible 이 압도적 → occl_ratio 가 tau_vis 아래. surf_hi / torso_window 문제")
    print("   · static → min_actor_speed_mps 에 걸림. 서 있는 보행자는 전부 여기서 빠진다")
    print("   · no_conflict → 2초 안에 ego 경로로 안 들어옴. d_lat_m / horizon_s 문제")
    print("   · below_w_min → 위험은 맞는데 w_min(0.05) 미달")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="walker GT 위험 0개 원인 진단")
    ap.add_argument("--data-root", default=None, help="Bench2Drive 원본 루트 ([B] 라이브 재현)")
    ap.add_argument("--out-root", default=None, action="append",
                    help="감사할 데이터셋 루트 ([A]). 여러 번 줄 수 있음")
    ap.add_argument("--config", default="configs/occlusion_mask.yaml")
    ap.add_argument("--offsets", default=None)
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--limit-clips", type=int, default=3)
    ap.add_argument("--max-frames", type=int, default=40, help="클립당 검사 프레임 수")
    ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args(argv)

    outs = a.out_root or ([] if a.data_root else
                          ["data/occlusion_mask_dataset_walker", "data/occlusion_mask_dataset"])
    for o in outs:
        audit_dataset(_resolve(o))
        print()

    if not a.data_root:
        return 0

    cfg_path = _resolve(a.config)
    cfg = base.load_config(str(cfg_path) if cfg_path.exists() else None)
    if not cfg_path.exists():
        print(f"[warn] config 없음 → DEFAULTS 사용: {cfg_path}")
    off_path = a.offsets or cfg["io"].get("offsets_json")
    offsets = base.load_offsets(str(_resolve(off_path))) if off_path else {}
    print(f"[cfg ] {cfg_path}")
    print(f"[offs] {_resolve(off_path) if off_path else '(없음)'}  키 {len(offsets)}개  "
          f"_class:walker={offsets.get('_class:walker')}  _default={offsets.get('_default')}")
    print(f"[gate] tau_vis={cfg['risk']['tau_vis']} w_min={cfg['risk']['w_min']} "
          f"min_actor_speed={cfg['future']['min_actor_speed_mps']} d_lat=ego_hw+{cfg['future']['lat_margin_m']}")
    print(f"[walk] {walker.CLASS_GEOM_DEFAULTS['walker']}")
    print(f"[io  ] classes={cfg['io']['classes']} anno={cfg['io']['anno_dir']} "
          f"depth={cfg['io']['depth_dir']}\n")

    dr = Path(a.data_root).expanduser().resolve()
    if not dr.is_dir():
        print(f"[error] --data-root 가 디렉터리가 아닙니다: {dr}", file=sys.stderr)
        return 2
    clips = discover_clips(dr, cfg["io"]["anno_dir"])
    if a.clips:
        want = set(a.clips)
        clips = [c for c in clips if c.name in want]
    if a.limit_clips > 0:
        clips = clips[: a.limit_clips]
    live(dr, cfg, offsets, clips, a.max_frames, a.stride)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
