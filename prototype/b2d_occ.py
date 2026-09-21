#!/usr/bin/env python3
# b2d_occ.py — Bench2Drive: depth/기하 편향 audit + 가림(occlusion) GT 생성
#
# ★ 규약 메모:
#   CARLA depth map은 '카메라 평면으로부터의 z-depth' (광선 유클리드 거리 아님).
#   rays_obb()의 방향벡터는 카메라 전방 성분이 1이 되도록 만들었으므로
#   레이 파라미터 t == z-depth. 절대 방향벡터를 정규화하지 말 것
#
# 사용:
#   python b2d_occ.py --selftest
#   python b2d_occ.py --mode audit --step 2 --clip <clip1> <clip2> ...   # → offsets.json (t 히스토그램 출력)
#   python b2d_occ.py --mode gt --clip <clip> --step 1 --out occ_gt

import gzip, json, glob, os, argparse
import random
import numpy as np
from PIL import Image

NEAR, SCALE      = 0.1, 1.0      # SCALE은 audit로 검증된 값 1.0만 사용
TOL_O, SURF_HI   = 0.35, 1.2     # res < -TOL_O → 가림 / res > SURF_HI → 유리통과·배경
BAND             = (-0.6, 2.0)   # 표면 클러스터 물리 prior (표면은 OBB 앞면 뒤 0~2 m)
MIN_RAYS, BUDGET = 20, 6000      # 박스당 최대 레이 수 예산 → stride 자동 결정

load = lambda f: json.load(gzip.open(f)) if f.endswith('.gz') else json.load(open(f))
CV   = lambda p: np.stack([p[..., 1], -p[..., 2], p[..., 0]], -1)  # CARLA cam → CV cam
EDGES = [(0,1),(0,2),(0,4),(1,3),(1,5),(2,3),(2,6),(3,7),(4,5),(4,6),(5,7),(6,7)]

def load_depth(p):
    a = np.array(Image.open(p))
    if a.ndim == 3:                                  # CARLA RGB 인코딩 덤프 대비
        a = a[..., :3].astype(np.float64)
        d = (a[..., 0] + a[..., 1]*256 + a[..., 2]*65536) / (2**24 - 1) * 1000.0
    else:
        d = a.astype(np.float64) * SCALE
    assert 1.0 < d.max() < 1500, f'depth 단위 의심: dtype={a.dtype}, max={d.max():.1f}'
    return d

def box_frame(b):
    # world_cord 꼭짓점 순서 가정: bit2→x+, bit1→y+, bit0→z+ (CARLA get_world_vertices)
    c = np.array(b['world_cord'], float)
    ex, ey, ez = c[4]-c[0], c[2]-c[0], c[1]-c[0]
    A = np.stack([ex, ey, ez]); L = np.linalg.norm(A, axis=1)
    return c[0] + 0.5*(ex+ey+ez), A / np.clip(L[:, None], 1e-9, None), L/2.0

def roi(cw, K, W2C, W, H):
    """8꼭짓점 투영 대신 12개 엣지를 near-plane에서 3D 클리핑 후 투영.
       근접·화면 걸침 박스도 살아남는다. return (u0,u1,v0,v1,truncated) or None"""
    v = CV((W2C @ np.c_[cw, np.ones(8)].T).T[:, :3])
    pts = []
    for i, j in EDGES:
        a, b = v[i].copy(), v[j].copy()
        if a[2] < NEAR and b[2] < NEAR: continue
        if a[2] < NEAR: a += (b - a) * (NEAR - a[2]) / (b[2] - a[2])
        if b[2] < NEAR: b += (a - b) * (NEAR - b[2]) / (a[2] - b[2])
        pts += [a, b]
    if not pts: return None
    q  = (K @ np.array(pts).T).T
    uv = q[:, :2] / q[:, 2:3]
    u0 = max(int(np.floor(uv[:, 0].min())), 0); u1 = min(int(np.ceil(uv[:, 0].max())), W-1)
    v0 = max(int(np.floor(uv[:, 1].min())), 0); v1 = min(int(np.ceil(uv[:, 1].max())), H-1)
    if u1 <= u0 or v1 <= v0: return None
    trunc = uv[:, 0].min() < 0 or uv[:, 0].max() > W-1 or uv[:, 1].min() < 0 or uv[:, 1].max() > H-1
    return u0, u1, v0, v1, bool(trunc)

def rays_obb(b, K, C2W, r, stride):
    u0, u1, v0, v1, _ = r
    Rc, Cw = C2W[:3, :3], C2W[:3, 3]
    center, axes, half = box_frame(b)
    uu, vv = np.meshgrid(np.arange(u0, u1+1, stride), np.arange(v0, v1+1, stride))
    uu, vv = uu.ravel(), vv.ravel()
    dcv = np.linalg.inv(K) @ np.stack([uu + 0.5, vv + 0.5, np.ones(uu.size)])  # 픽셀 중심
    dw  = Rc @ np.stack([dcv[2], dcv[0], -dcv[1]])   # 전방성분=1 → t == z-depth. 정규화 금지!
    o, d = axes @ (Cw - center), axes @ dw
    tmin = np.full(uu.size, -np.inf); tmax = np.full(uu.size, np.inf)
    for k in range(3):
        par = np.abs(d[k]) < 1e-9; dk = np.where(par, 1.0, d[k])
        t1, t2 = (-half[k]-o[k])/dk, (half[k]-o[k])/dk
        lo, hi = np.minimum(t1, t2), np.maximum(t1, t2); ins = abs(o[k]) <= half[k]
        lo = np.where(par, -np.inf if ins else np.inf, lo)
        hi = np.where(par,  np.inf if ins else -np.inf, hi)
        tmin, tmax = np.maximum(tmin, lo), np.minimum(tmax, hi)
    h = (tmax >= np.maximum(tmin, 0.)) & (tmax > 0)
    return uu[h], vv[h], np.maximum(tmin[h], NEAR)

def frames(clip, step):
    files = sorted(glob.glob(f'{clip}/anno/*'))
    for i in range(0, len(files), step):
        dp = f'{clip}/camera/depth_front/{i:05d}.png'
        if not os.path.exists(dp): continue
        an = load(files[i]); s = an['sensors']['CAM_FRONT']
        yield i, an, np.array(s['intrinsic'], float), np.array(s['world2cam'], float), load_depth(dp)

def sample_clips(root, count, seed):
    """Return a reproducible random sample of valid Bench2Drive clip directories."""
    candidates = sorted(
        path for path in glob.glob(os.path.join(root, '*'))
        if os.path.isdir(path) and os.path.isdir(os.path.join(path, 'anno'))
    )
    if not candidates:
        raise FileNotFoundError(f'클립을 찾을 수 없습니다: {root}')
    rng = random.Random(seed)
    return rng.sample(candidates, min(count, len(candidates)))

def iter_boxes(an, K, W2C, C2W, W, H, classes=('vehicle',)):
    for b in an['bounding_boxes']:
        if b.get('class') not in classes or 'world_cord' not in b: continue  # walker 확장 지점 / ego 포함 덤프면 id로 제외
        r = roi(np.array(b['world_cord'], float), K, W2C, W, H)
        if r is None:
            yield b, None, None; continue
        stride = max(1, int(np.ceil(np.sqrt((r[1]-r[0]+1) * (r[3]-r[2]+1) / BUDGET))))
        uu, vv, t = rays_obb(b, K, C2W, r, stride)
        yield b, r, ((uu, vv, t) if uu.size >= MIN_RAYS else None)

def theil_sen(x, y, m=4000, seed=0):
    g = np.random.default_rng(seed)
    ij = g.integers(0, len(x), (m, 2)); ij = ij[x[ij[:, 0]] != x[ij[:, 1]]]
    s = np.median((y[ij[:, 1]] - y[ij[:, 0]]) / (x[ij[:, 1]] - x[ij[:, 0]]))
    return float(s), float(np.median(y - s * x))

def audit(clips, step):
    import csv
    import pandas as pd
    import matplotlib.pyplot as plt
    '''
    clips = ["Accident_Town03_Route156_Weather0", "VehicleTurningRoute_Town15_Route443_Weather1", 
        "YieldToEmergencyVehicle_Town04_Route165_Weather7", "DynamicObjectCrossing_Town02_Route13_Weather6"]
    
    step = 1
    '''
    rows = []
    for clip in clips :
        for i, an, K, W2C, D in frames(clip, step):
            C2W = np.linalg.inv(W2C); H, W = D.shape
            
            # mini dataset에서 보행자 offset 불안정. base dataset으로 보완중
            for b, r, hit in iter_boxes(an, K, W2C, C2W, W, H, classes={'vehicle','walker'}): 

                # box 중심 기준 시야각 계산
                center, axes, half = box_frame(b)
                cam_pos = C2W[:3, 3]
                to_cam = cam_pos - center
                azimuth = np.degrees(np.arctan2(to_cam @ axes[1], to_cam @ axes[0]))
                
                if hit is None: continue
                uu, vv, t = hit
                if not (3 < t.min() < 60): continue
                res = D[vv, uu] - t
                if (res < BAND[0]).mean() > 0.10: continue   # 가림 있는 박스 → 보정 오염, 제외
                core = res[(res > BAND[0]) & (res < BAND[1])]
                if core.size < 20: continue
                rows.append((float(np.median(t)), float(np.median(core)), b.get('type_id', '?'), b.get('class', '?'), r[4], azimuth, b.get('id','?')))

    if not rows: print('표본 없음 — 경로/클립 확인'); return
    t  = np.array([r[0] for r in rows]); e = np.array([r[1] for r in rows])
    ty = np.array([r[2] for r in rows]); cl = np.array([r[3] for r in rows])
    trunc = np.array([r[4] for r in rows]); rowsAzimuth = np.array([r[5] for r in rows])

    # 기존 테이블 및 오프셋 통계 출력
    print(f'보정 표본 {len(t)}개 (가림≈0 박스만)\n{"구간":<9}{"n":>5}{"res_med(m)":>12}')
    for lo, hi in [(3,10),(10,15),(15,20),(20,30),(30,40),(40,60)]:
        m = (t >= lo) & (t < hi)
        if m.sum(): print(f'{f"{lo}-{hi}m":<9}{m.sum():>5}{np.median(e[m]):>12.3f}')

    with open('audit.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'res', 'type_id', 'class', 'trunc', 'azimuth'])
        w.writerows(rows)

    df = pd.read_csv('audit.csv')
    bins = [3,10,15,20,30,40,60]
    df['bucket'] = pd.cut(df['t'], bins=bins)

    # 인스턴스 당 1개의 행으로 줄이기 - 30~40m 스파이크 완화 기대
    # 같은 차량을 여러 프레임에서 관측한 경우, t가 달라서 bucket이 달라질 수 있음. 따라서 clip+box_id 기준으로 그룹화 후 중앙값으로 집계
    df_dedup = df.groupby(['clip', 'box_id']).agg(
        t=('t', 'median'), res=('res', 'median'),
        azimuth=('azimuth', 'median'), type_id=('type_id', 'first')
    ).reset_index()
    '''
    # 중앙값 크로스탭
    pivot_med = df.pivot_table(index='type_id', columns='bucket', values='res', aggfunc='median')
    # 표본 수 크로스탭
    pivot_count = df.pivot_table(index='type_id', columns='bucket', values='res', aggfunc='count')
    '''
    pivot_med = df_dedup.pivot_table(index='type_id', columns='bucket', values='res', aggfunc='median')
    pivot_count = df_dedup.pivot_table(index='type_id', columns='bucket', values='res', aggfunc='count')

    print()
    print("중앙값 크로스탭")
    print(pivot_med.round(3)); print()
    print("표본 수 크로스탭")
    print(pivot_count)

    ''' 시각적으로 확인
    색 - type 구분.
    t 커질수록 res도 커짐 -> 거리비례 성분 존재. (차종별로 오프셋 보정 필요)
    '''
    for tid, g in df.groupby('type_id'):
        plt.scatter(g['t'], g['res'], s=8, alpha=0.4, label=tid)
    plt.legend(fontsize=6); plt.xlabel('t (m)'); plt.ylabel('res (m)')
    plt.savefig('res_by_type_distance.png', dpi=150)

    # azimuth-distance 교란 여부 직접 확인
    plt.scatter(df_dedup['t'], df_dedup['azimuth'], s=10, alpha=0.4)
    plt.xlabel('t (m)'); plt.ylabel('azimuth (deg)')
    plt.savefig('azimuth_by_distance.png', dpi=150)

    if len(t) < 10: print('표본 부족 — 클립 추가 필요'); return
    a, b0 = theil_sen(t, e)
    print(f'\nTheil-Sen: res = {a:+.5f}*t {b0:+.3f}')
    print('판정:', 'SCALE 재검토 (거리비례 성분 큼)' if abs(a) > 0.008
          else 'SCALE=1.0 유지, 오프셋은 차종별로 보정')
    off = {'_default': float(np.median(e))}
    print(f'\n차종별 표면 오프셋 → offsets.json  (_default={off["_default"]:+.3f})')
    for u in sorted(set(ty)):
        m = ty == u
        if m.sum() >= 8:
            off[u] = float(np.median(e[m])); q1, q3 = np.percentile(e[m], [25, 75])
            print(f'  {u:<42} n={m.sum():>4}  off={off[u]:+.3f}  IQR={q3-q1:.3f}')

    print('\n클래스별 오프셋 (type_id 표본이 부족한 클래스용 폴백)')
    for c in sorted(set(cl)):
        m = cl == c
        if m.sum() >= 8:
            off[f'_class:{c}'] = float(np.median(e[m]))
            q1, q3 = np.percentile(e[m], [25, 75])
            print(f'  {c:<12} n={m.sum():>5}  off={off[f"_class:{c}"]:+.3f}  IQR={q3-q1:.3f}')
            
    json.dump(off, open('offsets.json', 'w'), indent=1)

def gen_gt(clip, out, step, off):
    os.makedirs(out, exist_ok=True)
    json.dump(dict(scale=SCALE, tol_o=TOL_O, surf_hi=SURF_HI, budget=BUDGET,
                   min_rays=MIN_RAYS, offsets=off), open(f'{out}/meta.json', 'w'), indent=1)
    for i, an, K, W2C, D in frames(clip, step):
        C2W = np.linalg.inv(W2C); H, W = D.shape
        recs = []
        for b, r, hit in iter_boxes(an, K, W2C, C2W, W, H):
            rec = dict(id=b.get('id'), type=b.get('type_id'))
            if r is None or hit is None:
                rec.update(occl_ratio=None, note='out_of_view' if r is None else 'too_few_rays')
                recs.append(rec); continue
            uu, vv, t = hit
            res = D[vv, uu] - t - off.get(b.get('type_id', ''), off.get('_default', 0.0))
            n_occ = int((res < -TOL_O).sum())
            n_on  = int(((res >= -TOL_O) & (res <= SURF_HI)).sum())
            n_thr = int((res > SURF_HI).sum())          # 유리 통과·배경 (분모에서 제외)
            den = n_occ + n_on
            ratio = (n_occ / den) if den >= 15 else None # 샘플이 적절한지 판단 - 너무 적으면 노이즈에 크게 흔들림
            rec.update(t_med=round(float(np.median(t)), 2), n_rays=int(uu.size),
                       n_occ=n_occ, n_on=n_on, n_thr=n_thr,
                       occl_ratio=None if ratio is None else round(ratio, 4),
                       vis=None if ratio is None else int(ratio >= 0.10) + int(ratio > 0.50),  # 0=G 1=O 2=R
                       truncated=r[4])
            recs.append(rec)
        json.dump(dict(frame=i, boxes=recs), open(f'{out}/{i:05d}.json', 'w'))
    print(f'{out}: 완료')

def selftest():
    K = np.array([[100., 0, 63.5], [0, 100., 63.5], [0, 0, 1.]])
    W2C = np.eye(4)                                   # world == CARLA cam (x 전방)
    cs = np.array([[10 + (1 if i & 4 else -1), (1 if i & 2 else -1), (1 if i & 1 else -1)]
                   for i in range(8)], float)         # 전방 10m, half=1 → 앞면 z-depth = 9
    b = {'world_cord': cs.tolist()}
    r = roi(cs, K, W2C, 128, 128)
    assert r is not None and not r[4]
    uu, vv, t = rays_obb(b, K, np.linalg.inv(W2C), r, 1)
    m = (uu == 63) & (vv == 63)                       # 픽셀중심 63.5 == 주점 → 광축 레이
    assert m.any() and abs(t[m][0] - 9.0) < 1e-9, '광축 t != 앞면 z-depth'
    e = (uu == uu.min()) & (vv == 63)                 # 가장자리 레이도 t는 z-depth여야 함
    assert abs(t[e][0] - 9.0) < 1e-6, '가장자리 t가 z-depth가 아님 (d 정규화 버그?)'
    cs2 = cs.copy(); cs2[:, 0] -= 10.5                # 박스가 카메라를 관통
    assert roi(cs2, K, W2C, 128, 128) is not None, 'near-plane 클리핑 실패'
    print('selftest OK — t==z-depth 규약 / 픽셀중심 / near-plane 클리핑 검증')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip', nargs='*', default=[])
    ap.add_argument('--clip-root', default='/home/pcconn/jolup/segformerTCP/data/raw/bench2drive/base/clips',
                    help='--clip 미지정 시 클립을 찾을 기본 디렉터리')
    ap.add_argument('--num-clips', type=int, default=150,
                    help='audit에서 무작위로 조회할 클립 수')
    ap.add_argument('--seed', type=int, default=0,
                    help='audit 클립 샘플링 시드')
    ap.add_argument('--mode', choices=['audit', 'gt'], default='audit')
    ap.add_argument('--out', default='occ_gt')
    ap.add_argument('--step', type=int, default=3, help='audit=3 권장, gt=1 권장')
    ap.add_argument('--offsets', default='offsets.json')
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.mode == 'audit':
        clips = args.clip or sample_clips(args.clip_root, args.num_clips, args.seed)
        print(f'audit 대상 클립: {len(clips)}개 (seed={args.seed})')
        audit(clips, args.step)
    else:
        off = json.load(open(args.offsets)) if os.path.exists(args.offsets) else {}
        if not off: print('경고: offsets.json 없음 → 오프셋 0 (audit 먼저 권장)')
        for c in args.clip:
            gen_gt(c, os.path.join(args.out, os.path.basename(c.rstrip('/'))), max(1, args.step), off)