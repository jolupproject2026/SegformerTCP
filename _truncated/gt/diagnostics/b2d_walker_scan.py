#!/usr/bin/env python3
"""b2d_walker_scan.py — anno 만 훑어 보행자 클립을 고르는 사전 스캔.

depth PNG 를 전혀 열지 않는다(이미지 크기 확인용으로 헤더만 1회 읽는다). 그래서
1000 클립 전수 조사가 audit 한 번보다 훨씬 싸다. audit 을 어디에 쓸지 먼저 정하는 게
목적이다.

왜 필요한가
-----------
offset audit 은 '가림이 거의 없는 깨끗한 박스' 만 쓴다. 그런데 DynamicObjectCrossing
같은 ego 침범 시나리오의 보행자는 '가려져 있다가 튀어나오는' 게 본질이라, 정작
보정 표본으로는 오염 게이트에서 대량 탈락한다. 즉 두 목적에 필요한 클립이 다르다.

  보정용(calib)     : 보행자가 화면에 오래, 안 가려진 채, 3~30 m 에 잡히는 클립
  학습·검증용(intr) : 보행자가 ego corridor 로 들어오는 클립

이 스캔은 두 목록을 따로 뽑아 준다.

한계 (정직하게)
--------------
depth 를 안 읽으므로 '가려짐' 은 **기하 근사**다. 더 가까운 vehicle 의 ROI 가 보행자
ROI 를 얼마나 덮는지로만 판정한다. 건물·기둥·수풀에 의한 가림은 잡지 못하고,
vehicle ROI 는 축정렬 사각형이라 실제보다 크게 덮는 쪽으로 치우친다. 따라서
calib_frames 는 '가림 없는 프레임 수' 가 아니라 **상한 추정**이다. 순위를 매기는
용도로만 쓰고, 최종 판단은 audit 의 IQR 로 한다.

사용
----
  python prototype/b2d_walker_scan.py --root <B2D_ROOT> --workers 8 --step 2
  python prototype/b2d_walker_scan.py --root <B2D_ROOT> --top 150   # 목록만 다시 뽑기

산출
----
  walker_scan_clips.csv      클립별 집계
  walker_scan_instances.csv  보행자 인스턴스별 집계
  clips_calib.txt            보정용 클립 (calib 인스턴스 많은 순)
  clips_intrusion.txt        ego corridor 침범 클립

이어서
------
  python prototype/b2d_occ_walker.py --mode audit --step 1 \\
      --clip $(sed 's|^|<B2D_ROOT>/|' clips_calib.txt | tr '\\n' ' ')
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b2d_occ_walker import CLASS_RULES, box_frame, load, roi  # noqa: E402

try:
    from PIL import Image
except Exception:
    Image = None

# 판정 기준 — audit 의 walker 규칙과 맞춰 둔다
_WK            = CLASS_RULES['walker']
T_LO, T_HI     = _WK['t_range']          # (3.0, 30.0)
MIN_AREA_PX    = 24                      # occlusion_gt_walker 의 walker 하한과 동일
MAX_OCC_FRAC   = 0.15                    # vehicle ROI 가 이만큼 넘게 덮으면 오염으로 본다
D_LAT_M        = 1.8                     # ego corridor 반폭 (configs/occlusion_mask.yaml)
LON_FRONT_M    = 20.0                    # 전방 판정 거리 (넉넉히)
LON_BACK_M     = 2.0
DEFAULT_WH     = (1600, 900)             # 이미지 크기를 못 읽을 때 Bench2Drive 기본값


# ------------------------------------------------------------------ utils ----

def image_wh(clip):
    """depth/rgb PNG 헤더만 읽어 (W, H). 디코딩하지 않는다."""
    if Image is None:
        return DEFAULT_WH
    for sub in ('camera/depth_front', 'camera/rgb_front'):
        g = sorted(glob.glob(os.path.join(clip, sub, '*')))
        if g:
            try:
                with Image.open(g[0]) as im:
                    return im.size          # lazy — 픽셀을 읽지 않는다
            except Exception:
                pass
    return DEFAULT_WH


def ego_pose(an):
    """(x, y, yaw_rad). occlusion_gt.ego_pose 의 축약판."""
    for b in an.get('bounding_boxes', []) or []:
        if b.get('class') == 'ego_vehicle':
            loc, rot = b.get('location') or b.get('center'), b.get('rotation')
            if loc is not None and rot is not None:
                return float(loc[0]), float(loc[1]), math.radians(float(rot[1]))
            if 'world_cord' in b:
                c, axes, _ = box_frame(b)
                return float(c[0]), float(c[1]), float(math.atan2(axes[0][1], axes[0][0]))
    if 'world2ego' in an:
        E = np.linalg.inv(np.array(an['world2ego'], float))
        return float(E[0, 3]), float(E[1, 3]), float(math.atan2(E[1, 0], E[0, 0]))
    return None


def cam_forward(center_w, W2C):
    """카메라 전방 거리(z-depth 근사). CV 변환에서 전방 성분은 CARLA cam x 다."""
    p = W2C @ np.r_[np.asarray(center_w, float), 1.0]
    return float(p[0])


def rect_overlap_frac(a, b):
    """a(보행자 ROI) 중 b(차량 ROI) 에 덮이는 면적 비율."""
    u0 = max(a[0], b[0]); u1 = min(a[1], b[1])
    v0 = max(a[2], b[2]); v1 = min(a[3], b[3])
    if u1 <= u0 or v1 <= v0:
        return 0.0
    inter = (u1 - u0) * (v1 - v0)
    area = max((a[1] - a[0]) * (a[3] - a[2]), 1)
    return float(inter) / float(area)


# ------------------------------------------------------------- clip scan ----

def scan_clip(args):
    clip, step = args
    name = os.path.basename(clip.rstrip('/'))
    files = sorted(glob.glob(os.path.join(clip, 'anno', '*')))
    if not files:
        return name, [], dict(clip=name, error='no_anno')

    W, H = image_wh(clip)
    inst = defaultdict(lambda: dict(
        type_id='?', seen=0, inview=0, calib=0, intrude=0,
        dist_min=float('inf'), dist_calib=[], occ_frac=[]))
    n_frames = 0

    for k in range(0, len(files), step):
        try:
            an = load(files[k])
        except Exception:
            continue
        s = (an.get('sensors') or {}).get('CAM_FRONT')
        if not s:
            continue
        n_frames += 1
        W2C = np.array(s['world2cam'], float)
        ep = ego_pose(an)

        # 같은 프레임의 vehicle ROI 를 가림 근사용으로 미리 모아 둔다
        vehs = []
        walkers = []
        for b in an.get('bounding_boxes', []) or []:
            c = b.get('class')
            if c not in ('vehicle', 'walker') or 'world_cord' not in b:
                continue
            cw = np.array(b['world_cord'], float)
            r = roi(cw, np.array(s['intrinsic'], float), W2C, W, H)
            if r is None:
                if c == 'walker':
                    walkers.append((b, None, None))
                continue
            z = cam_forward(box_frame(b)[0], W2C)
            (vehs if c == 'vehicle' else walkers).append((b, r, z))

        for b, r, z in walkers:
            wid = b.get('id')
            d = inst[wid]
            d['type_id'] = b.get('type_id', '?')
            d['seen'] += 1

            # ego corridor 침범 — 가림 여부와 무관하게 센다 (학습용 클립 선별 기준)
            if ep is not None:
                cx, cy = box_frame(b)[0][:2]
                dx, dy = cx - ep[0], cy - ep[1]
                cs, sn = math.cos(ep[2]), math.sin(ep[2])
                lon, lat = dx * cs + dy * sn, -dx * sn + dy * cs
                if -LON_BACK_M < lon <= LON_FRONT_M and abs(lat) <= D_LAT_M + 0.3:
                    d['intrude'] += 1

            if r is None:
                continue
            area = (r[1] - r[0] + 1) * (r[3] - r[2] + 1)
            if area < MIN_AREA_PX:
                continue
            d['inview'] += 1
            d['dist_min'] = min(d['dist_min'], z)

            # --- 보정 표본 후보인가 (기하 근사) ---
            if not (T_LO <= z <= T_HI) or r[4]:
                continue
            occ = 0.0
            for vb, vr, vz in vehs:
                if vz < z - 0.5:
                    occ += rect_overlap_frac(r, vr)
                    if occ >= MAX_OCC_FRAC:
                        break
            d['occ_frac'].append(min(occ, 1.0))
            if occ < MAX_OCC_FRAC:
                d['calib'] += 1
                d['dist_calib'].append(z)

    rows = []
    for wid, d in inst.items():
        rows.append(dict(
            clip=name, box_id=wid, type_id=d['type_id'],
            seen=d['seen'], inview=d['inview'], calib=d['calib'], intrude=d['intrude'],
            dist_min=None if d['dist_min'] == float('inf') else round(d['dist_min'], 1),
            dist_calib_med=round(float(np.median(d['dist_calib'])), 1) if d['dist_calib'] else None,
            occ_frac_med=round(float(np.median(d['occ_frac'])), 3) if d['occ_frac'] else None,
        ))

    agg = dict(
        clip=name, n_frames=n_frames,
        n_walker_inst=len(rows),
        n_calib_inst=sum(1 for r in rows if r['calib'] >= 3),   # 3 프레임 이상 깨끗
        n_intrude_inst=sum(1 for r in rows if r['intrude'] >= 2),
        calib_frames=sum(r['calib'] for r in rows),
        intrude_frames=sum(r['intrude'] for r in rows),
        n_types=len({r['type_id'] for r in rows}),
        error='',
    )
    return name, rows, agg


# ----------------------------------------------------------------- report ----

def cumulative_table(clips_sorted, key, label, target_hint):
    print(f'\n[{label}] 상위 클립 누적')
    print(f'{"#":>4} {"클립":<52}{key:>8}{"누적":>8}')
    cum = 0
    marks = {10, 25, 50, 75, 100, 150, 200, 300}
    for i, c in enumerate(clips_sorted[:300], 1):
        cum += c[key]
        if i <= 15 or i in marks:
            print(f'{i:>4} {c["clip"][:51]:<52}{c[key]:>8}{cum:>8}')
    print(f'  -> 전체 {len(clips_sorted)}개 클립 누적 {sum(c[key] for c in clips_sorted)}')
    if target_hint:
        print(f'  {target_hint}')


def report(aggs, rows, top):
    ok = [a for a in aggs if not a['error']]
    n_inst = sum(a['n_walker_inst'] for a in ok)
    n_cal = sum(a['n_calib_inst'] for a in ok)
    n_int = sum(a['n_intrude_inst'] for a in ok)
    print('=' * 72)
    print(f'클립 {len(ok)}개 / 보행자 인스턴스 {n_inst}개')
    print(f'  보정 후보 인스턴스(깨끗 3프레임+)   {n_cal}')
    print(f'  corridor 침범 인스턴스(2프레임+)    {n_int}')
    with_w = [a for a in ok if a['n_walker_inst'] > 0]
    with_c = [a for a in ok if a['n_calib_inst'] > 0]
    print(f'  보행자가 있는 클립 {len(with_w)}개 / 그중 보정 후보가 있는 클립 {len(with_c)}개')
    types = sorted({r['type_id'] for r in rows})
    print(f'  보행자 type_id {len(types)}종: {", ".join(types[:8])}{" ..." if len(types) > 8 else ""}')

    calib = sorted(ok, key=lambda a: (-a['n_calib_inst'], -a['calib_frames']))
    intr = sorted(ok, key=lambda a: (-a['n_intrude_inst'], -a['intrude_frames']))
    cumulative_table(calib, 'n_calib_inst', '보정용 (offset audit)',
                     '목표는 인스턴스 수가 아니라 IQR<=0.20 이다. 여기서는 "audit 에 넣을'
                     ' 후보가 몇 명인가" 만 본다 — 실제 판정은 audit 이 한다.')
    cumulative_table(intr, 'n_intrude_inst', '학습·검증용 (ego corridor 침범)', '')

    for fname, lst, key in (('clips_calib.txt', calib, 'n_calib_inst'),
                            ('clips_intrusion.txt', intr, 'n_intrude_inst')):
        sel = [a['clip'] for a in lst if a[key] > 0][:top]
        open(fname, 'w').write('\n'.join(sel) + '\n')
        print(f'\n저장: {fname} ({len(sel)}개 클립)')


def main():
    ap = argparse.ArgumentParser(description='anno 만 훑어 보행자 클립 선별')
    ap.add_argument('--root', default='.', help='Bench2Drive 루트 ({clip}/anno 를 찾는다)')
    ap.add_argument('--step', type=int, default=2, help='프레임 샘플링 간격')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0, help='앞에서 N개 클립만 (확인용)')
    ap.add_argument('--top', type=int, default=200, help='목록 파일에 담을 클립 수')
    ap.add_argument('--from-csv', action='store_true',
                    help='스캔을 다시 돌리지 않고 기존 csv 로 목록만 다시 뽑는다')
    a = ap.parse_args()

    if a.from_csv:
        aggs = [dict(r, **{k: int(r[k]) for k in
                           ('n_frames', 'n_walker_inst', 'n_calib_inst',
                            'n_intrude_inst', 'calib_frames', 'intrude_frames', 'n_types')})
                for r in csv.DictReader(open('walker_scan_clips.csv'))]
        rows = list(csv.DictReader(open('walker_scan_instances.csv')))
        report(aggs, rows, a.top); return

    clips = sorted(d for d in glob.glob(os.path.join(a.root, '*'))
                   if os.path.isdir(os.path.join(d, 'anno')))
    if not clips:   # 중첩 구조 대비
        clips = sorted({os.path.dirname(p) for p in
                        glob.glob(os.path.join(a.root, '*', '*', 'anno'))})
    if a.limit:
        clips = clips[:a.limit]
    if not clips:
        print(f'클립을 찾지 못했다: {a.root}/*/anno'); return
    print(f'클립 {len(clips)}개 스캔 (step={a.step}, workers={a.workers}) — anno 만 읽는다')

    tasks = [(c, a.step) for c in clips]
    results = []
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(scan_clip, t) for t in tasks]
            for i, f in enumerate(as_completed(futs), 1):
                results.append(f.result())
                if i % 50 == 0:
                    print(f'  ... {i}/{len(tasks)}', flush=True)
    else:
        for i, t in enumerate(tasks, 1):
            results.append(scan_clip(t))
            if i % 50 == 0:
                print(f'  ... {i}/{len(tasks)}', flush=True)

    aggs = [r[2] for r in results]
    rows = [x for r in results for x in r[1]]

    with open('walker_scan_clips.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(aggs[0].keys())); w.writeheader(); w.writerows(aggs)
    if rows:
        with open('walker_scan_instances.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('저장: walker_scan_clips.csv / walker_scan_instances.csv')

    report(aggs, rows, a.top)


if __name__ == '__main__':
    main()
