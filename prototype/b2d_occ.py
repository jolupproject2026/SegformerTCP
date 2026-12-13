#!/usr/bin/env python3
# b2d_occ.py — Bench2Drive: depth/기하 편향 audit + 가림(occlusion) GT 생성
#
# ★ 규약 메모 :
#   CARLA depth map 은 '카메라 평면으로부터의 z-depth' (광선 유클리드 거리 아님).
#   rays_obb() 의 방향벡터는 카메라 전방 성분이 1 이 되도록 만들었으므로
#   레이 파라미터 t == z-depth. 절대 방향벡터를 정규화하지 말 것.
#
# ──────────────────────────────────────────────────────────────────────────
# 왜 '사람' 을 예외로 두는가  (차량 offset 연산 vs 보행자 offset 연산)
# ──────────────────────────────────────────────────────────────────────────
# offset 은 res = depth - t - off 의 기준면 보정값이다. t 는 OBB 앞면의 z-depth 이고
# 실제와의 간극을 offset 으로 흡수한다.
#
# [차량]  OBB 가 차체를 거의 꽉 채운다. 박스에 들어온 레이는 대부분 차체를 맞고,
#         잔차는 좁은 단봉 분포가 된다. 그래서 '밴드 안 잔차의 중앙값' = 차종 상수.
#
# [보행자] 같은 가정이 세 군데에서 깨진다.
#   (1) 박스 >> 몸통. 박스 안 레이의 절반 이상이 몸통 옆을 스쳐 '배경' 을 맞고, 잔차에 큰 + 꼬리를 만든다.
#   (2) BAND 상한 2.0 m 가 무의미.  차량은 앞면 뒤 0~2 m 에 표면이 있는 게 맞지만
#       보행자 몸통 깊이는 0.3~0.6 m 다. (-0.6, 2.0) 밴드는 몸통을 지나 1~2 m 뒤의
#       지면/벽을 맞은 레이를 그대로 core 에 넣어 중앙값을 + 쪽으로 끌어올린다.
#   (3) 다리 사이·머리 위 여백.  박스 하단(다리 사이)은 바로 뒤 노면을 맞는데 그
#       노면 depth 가 t 와 비슷해 '표면' 으로 오인된다. 상단 모서리도 빈 공간이다.
#
#   게이트도 차량 기준이라 보행자가 통째로 탈락한다.
#   - 3 < t.min() < 60 : 40 m 보행자는 ROI 가 몇 px 라 표본 가치가 없는데 통과해
#     중앙값을 흔든다.  -> walker 는 상한을 30 m 로 내린다.
#   - (res < BAND[0]).mean() > 0.10 : '가림 오염' 판정인데 분모에 배경 레이가 섞여
#     분모가 부풀고 실제 가림을 놓친다.  -> 분모를 (가림 + 몸통) 으로 바꾼다.
#   - core.size >= 20, type 별 n >= 8 : 보행자에겐 사실상 도달 불가.
#     -> 임계를 낮추는 대신 IQR 안정성 검사로 신뢰도를 담보한다.
#
# 수정본이 walker 에 적용하는 예외 (CLASS_RULES / GT_RULES 참조)
#   A. 몸통 창(torso window) : ROI 의 u 중앙 60 %, v 15~65 % 구간 레이만 사용.
#      머리 위 여백 · 다리 사이 · 발밑 노면을 사전 제거한다.
#   B. 밴드 상한을 박스 기하에서 유도 : hi = min(0.80, 2*min(half_x, half_y) + 0.25).
#   C. 통계량을 '하위 60 % 중앙값(lower_median)' 으로 교체. 남은 배경 + 꼬리에
#      중앙값이 끌려가지 않는다.
#   D. 게이트 : 거리 3~30 m, 화면에 잘린 박스 제외(몸통 창 중심이 어긋남),
#      몸통 레이 비율 >= 0.25, 가림 오염 >= 0.10 이면 제외.
#   E. 집계 : ★ n 은 '관측 행' 이 아니라 '(clip, box_id) 인스턴스' 로 센다.
#      같은 보행자를 100 프레임 보면 행은 100 개지만 독립 표본은 1 명이다. 행 수로
#      집계하면 표본이 충분한 것처럼 보이고 IQR 도 실제보다 좁게 나온다. 인스턴스별
#      중앙값으로 먼저 접은 뒤, 그 사이의 IQR 을 본다 — 이것이 곧 "이 오프셋을 처음
#      보는 보행자에게 써도 되는가" 를 재는 값이다.
#      보정 목표는 **IQR <= 0.20 하나** 이고, min_inst 는 IQR 이 의미를 갖기 위한
#      계산 하한일 뿐이다. n / IQR / MAD / 인스턴스 내 퍼짐을 offsets_stats.json 에
#      남겨 재보정 판단 근거를 보존한다.
#
# 사용:
#   python b2d_occ.py --selftest
#   python b2d_occ.py --mode audit --step 2 --clip <clip1> <clip2> ...   # → offsets.json (t 히스토그램 출력)
#   python b2d_occ.py --mode gt --clip <clip> --step 1 --out occ_gt

import gzip, json, glob, os, csv, argparse
import random
import numpy as np
from PIL import Image

NEAR, SCALE      = 0.1, 1.0      # SCALE 은 audit 로 검증된 값 1.0 만 사용
MIN_RAYS, BUDGET = 20, 6000      # 박스당 최대 레이 수 예산 -> stride 자동 결정

# ------------------------------------------------- 클래스별 예외 규칙 (audit) ----
# torso = (u 중앙 비율, v 시작 비율, v 끝 비율) / None 이면 ROI 전체 사용
# max_iqr  : ★ 보정 목표. 이 값을 넘으면 오프셋을 쓰지 않는다.
# min_inst : 목표가 아니라 '계산 하한'. 인스턴스가 1~2 개면 IQR 이 0 에 가깝게 나와
#            목표를 무의미하게 통과하므로, IQR 이 의미를 갖는 최소 개수만 요구한다.
CLASS_RULES = {
    'vehicle': dict(
        band=(-0.6, 2.0), t_range=(3.0, 60.0), torso=None,
        min_core=20, min_body_frac=0.0, occ_contam=0.10,
        stat='median', min_inst=8,
        max_iqr=None, skip_truncated=False, band_from_box=False,
    ),
    'walker': dict(
        band=(-0.35, 0.80), t_range=(3.0, 30.0), torso=(0.60, 0.15, 0.65),
        min_core=8, min_body_frac=0.25, occ_contam=0.10,
        stat='lower_median', min_inst=3,
        max_iqr=0.20, skip_truncated=True, band_from_box=True,
    ),
}

# --------------------------------------------- 클래스별 예외 규칙 (gt 판정) ----
# 배경을 맞은 레이가 n_on 으로 잡히면 occl_ratio 가 희석된다. walker 는 surf_hi 를
# 몸통 깊이 수준으로 내려 배경을 분모에서 확실히 뺀다.
GT_RULES = {
    'vehicle': dict(tol_o=0.35, surf_hi=1.20, torso=None, surf_hi_from_box=False),
    'walker':  dict(tol_o=0.25, surf_hi=0.60, torso=(0.60, 0.15, 0.65),
                    surf_hi_from_box=True),
}

rule_for    = lambda cls: CLASS_RULES.get(cls, CLASS_RULES['vehicle'])
gt_rule_for = lambda cls: GT_RULES.get(cls, GT_RULES['vehicle'])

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


# --------------------------------------------------------- walker 전용 도구 ----

def torso_mask(uu, vv, r, torso, min_keep=8):
    """ROI 안에서 '몸통이 있을 구간' 만 남기는 불리언 마스크.

    보행자 박스는 팔·다리를 감싸므로 가장자리 레이는 몸통 옆을 지나 배경을 맞는다.
    하단(다리 사이)은 노면을, 상단 모서리는 하늘/배경을 맞는다. 중앙 기둥만 쓰면
    잔차 분포가 배경 꼬리 없이 단봉에 가까워진다.
    torso 가 None(차량)이면 전부 통과시켜 원본과 동일하게 동작한다.
    """
    if torso is None:
        return np.ones(uu.size, bool)
    fu, v_lo, v_hi = torso
    u0, u1, v0, v1 = r[0], r[1], r[2], r[3]
    cu = 0.5 * (u0 + u1)
    wu = max((u1 - u0 + 1) * float(fu), 3.0)
    hv = (v1 - v0 + 1)
    m = ((uu >= cu - wu / 2) & (uu <= cu + wu / 2) &
         (vv >= v0 + hv * v_lo) & (vv <= v0 + hv * v_hi))
    # 창이 너무 좁아 표본이 남지 않으면(아주 먼 보행자) ROI 전체로 되돌린다.
    return m if m.sum() >= min_keep else np.ones(uu.size, bool)


def band_for(cls, half):
    """잔차 밴드. walker 는 상한을 박스 기하에서 유도한다.

    몸통 깊이는 대략 2*min(half_x, half_y) 이고 그보다 더 뒤는 전부 배경이다.
    차량은 원본 상수를 그대로 쓴다.
    """
    lo, hi = rule_for(cls)['band']
    if rule_for(cls)['band_from_box']:
        hi = float(min(hi, 2.0 * float(min(half[0], half[1])) + 0.25))
    return float(lo), float(hi)


def surface_stat(core, how):
    """표면 잔차 대표값.

    median        : 차량. 밴드 안이 거의 전부 차체라 중앙값이 곧 표면.
    lower_median  : 보행자. 밴드가 먼 배경을 이미 잘라내도, 몸통 바로 뒤의 노면/벽처럼
                    밴드 안에 남는 근접 배경이 분포를 오른쪽으로 비틀어 중앙값을
                    표면보다 뒤로 밀어낸다. 하위 60 % 안에서 중앙값을 잡으면 그
                    꼬리 영향이 절반 이하로 줄어든다.
                    전제: 밴드 안 오염 비율 < 40 %. 그 이상이면 어떤 통계량도
                    복구하지 못하므로 min_body_frac 게이트에서 박스째 버린다.
    """
    core = np.asarray(core, float)
    if how == 'lower_median':
        sub = core[core <= np.percentile(core, 60)]
        return float(np.median(sub if sub.size >= 4 else core))
    return float(np.median(core))


def robust_stats(x):
    x = np.asarray(x, float)
    q1, q3 = np.percentile(x, [25, 75])
    return dict(n=int(x.size), med=float(np.median(x)), iqr=float(q3 - q1),
                mad=float(np.median(np.abs(x - np.median(x)))))


# ----------------------------------------------------------------- 공통 IO ----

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
    '''walker 밴드를 기하에서 유도해야 한다.'''
    for b in an['bounding_boxes']:
        if b.get('class') not in classes or 'world_cord' not in b: continue  # walker 확장 지점 / ego 포함 덤프면 id로 제외
        r = roi(np.array(b['world_cord'], float), K, W2C, W, H)
        _, _, half = box_frame(b)
        if r is None:
            yield b, None, None, half; continue
        stride = max(1, int(np.ceil(np.sqrt((r[1]-r[0]+1) * (r[3]-r[2]+1) / BUDGET))))
        uu, vv, t = rays_obb(b, K, C2W, r, stride)
        yield b, r, ((uu, vv, t) if uu.size >= MIN_RAYS else None), half


def theil_sen(x, y, m=4000, seed=0):
    g = np.random.default_rng(seed)
    ij = g.integers(0, len(x), (m, 2)); ij = ij[x[ij[:, 0]] != x[ij[:, 1]]]
    s = np.median((y[ij[:, 1]] - y[ij[:, 0]]) / (x[ij[:, 1]] - x[ij[:, 0]]))
    return float(s), float(np.median(y - s * x))

def audit(clips, step, out_json='offsets.json', stats_json='offsets_stats.json',
          csv_path='audit.csv'):
    """표면 오프셋 보정.

    ★ n 의 재정의
    ---------------------
    같은 보행자를 100 프레임 관측하면 행은 100 개지만 독립 표본은 1 명이다.
    행 수를 n 으로 쓰면 표본이 충분한 것처럼 보이고 IQR 도 실제보다 좁게 나온다.
    그래서 집계 전에 (clip, box_id) 단위 중앙값으로 접어 **인스턴스 1개 = 표본 1개**
    로 만든다. IQR 은 인스턴스들 사이의 퍼짐이고, 그것이 "이 오프셋을 처음 보는
    보행자에게 써도 되는가" 를 재는 값이다.

    보정 목표는 IQR <= rule['max_iqr'] (walker 0.20) 하나뿐이다.
    """
    rows, drop = [], {}

    def note(cls, why):
        drop[f'{cls}:{why}'] = drop.get(f'{cls}:{why}', 0) + 1

    for clip in clips:
        cname = os.path.basename(clip.rstrip('/'))
        for i, an, K, W2C, D in frames(clip, step):
            C2W = np.linalg.inv(W2C); H, W = D.shape
<<<<<<< HEAD
            
=======

>>>>>>> origin/final
            # mini dataset에서 보행자 offset 불안정. base dataset 활용함으로서 보완
            for b, r, hit, half in iter_boxes(an, K, W2C, C2W, W, H, classes={'vehicle','walker'}):
                cls = b.get('class', '?'); ru = rule_for(cls)
                if hit is None:
                    note(cls, 'no_rays'); continue
                if ru['skip_truncated'] and r[4]:
                    note(cls, 'truncated'); continue      # 몸통 창 중심이 어긋난다
<<<<<<< HEAD
                
                uu, vv, t = hit
                tlo, thi = ru['t_range']
                if not (tlo < t.min() < thi):
                    note(cls, 'range'); continue 
=======

                uu, vv, t = hit
                tlo, thi = ru['t_range']
                if not (tlo < t.min() < thi):
                    note(cls, 'range'); continue
>>>>>>> origin/final

                # box 중심 기준 시야각 계산 ((azimuth-거리 교란 진단용)
                # center, axes, half = box_frame(b)
                center, axes, _ = box_frame(b)
                # cam_pos = C2W[:3, 3]
                # to_cam = cam_pos - center
                to_cam = C2W[:3, 3] - center
                azimuth = float(np.degrees(np.arctan2(to_cam @ axes[1], to_cam @ axes[0])))
                '''
                if hit is None: continue
                uu, vv, t = hit
                if not (3 < t.min() < 60): continue
                '''
                m_t = torso_mask(uu, vv, r, ru['torso'])
                uu, vv, t = uu[m_t], vv[m_t], t[m_t]
                if uu.size < ru['min_core']:
                    note(cls, 'torso_too_few'); continue
                res = D[vv, uu] - t
                lo, hi = band_for(cls, half)
                occ  = res <= lo                  # 앞에 뭔가 있다 = 가림
                body = (res > lo) & (res < hi)    # 차체/몸통 표면 후보
                body_frac = float(body.mean())    # 분모는 몸통 창 안 전체 레이
                if body_frac < ru['min_body_frac']:
                    note(cls, 'body_frac'); continue
                den = int(occ.sum() + body.sum())
                # 배경 제외
                if den > 0 and (occ.sum() / den) > ru['occ_contam']:
                    note(cls, 'occluded'); continue
                core = res[body]
                if core.size < ru['min_core']:
                    note (cls, 'core_too_few'); continue
                rows.append((float(np.median(t)), surface_stat(core, ru['stat']), b.get('type_id', '?'), cls, bool(r[4]), azimuth, b.get('id','?'), cname, round(body_frac, 3), int(core.size)))
                '''
                if (res < BAND[0]).mean() > 0.10: continue   # 가림 있는 박스 → 보정 오염, 제외
                core = res[(res > BAND[0]) & (res < BAND[1])]
                if core.size < 20: continue
                rows.append((float(np.median(t)), float(np.median(core)), b.get('type_id', '?'), b.get('class', '?'), r[4], azimuth, b.get('id','?')))
                '''

    if not rows: print('표본 없음 — 경로/클립 확인'); print('탈락 사유:', drop); return
    '''
    t  = np.array([r[0] for r in rows]); e = np.array([r[1] for r in rows])
    ty = np.array([r[2] for r in rows]); cl = np.array([r[3] for r in rows])
    trunc = np.array([r[4] for r in rows]); rowsAzimuth = np.array([r[5] for r in rows])

    # 기존 테이블 및 오프셋 통계 출력
    print(f'보정 표본 {len(t)}개 (가림≈0 박스만)\n{"구간":<9}{"n":>5}{"res_med(m)":>12}')
    for lo, hi in [(3,10),(10,15),(15,20),(20,30),(30,40),(40,60)]:
        m = (t >= lo) & (t < hi)
        if m.sum(): print(f'{f"{lo}-{hi}m":<9}{m.sum():>5}{np.median(e[m]):>12.3f}')
    '''
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'res', 'type_id', 'class', 'trunc', 'azimuth', 'box_id', 'clip', 'body_frac', 'n_core'])
        w.writerows(rows)
    '''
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
    # ---------------- 인스턴스 단위로 접기 ((clip, box_id) = 표본 1개) ----------------
    inst = {}
    for t_med, res_v, tid, cls, trunc, az, bid, cname, bfrac, ncore in rows:
        d = inst.setdefault((cname, bid),
                            dict(res=[], t=[], type_id=tid, cls=cls, clip=cname, box_id=bid))
        d['res'].append(res_v); d['t'].append(t_med)
    for d in inst.values():
        a = np.asarray(d['res'], float)
        d['res_med'] = float(np.median(a))
        d['t_med'] = float(np.median(d['t']))
        d['n_obs'] = int(a.size)
        # 인스턴스 '안' 의 퍼짐. 이게 크면 표본을 늘려도 IQR 은 안 좁아진다
        # (측정 잡음 · 자세 변화). 인스턴스 '사이' 의 IQR 과 구분해서 봐야 한다.
        d['spread'] = float(np.subtract(*np.percentile(a, [75, 25]))) if a.size >= 4 else float('nan')
<<<<<<< HEAD
    
=======

>>>>>>> origin/final
    with open('audit_instances.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['clip', 'box_id', 'class', 'type_id', 't_med', 'res_med', 'n_obs', 'spread'])
        for d in inst.values():
            w.writerow([d['clip'], d['box_id'], d['cls'], d['type_id'],
                        round(d['t_med'], 2), round(d['res_med'], 4), d['n_obs'],
                        '' if np.isnan(d['spread']) else round(d['spread'], 4)])
<<<<<<< HEAD
    
=======

>>>>>>> origin/final
    vals = list(inst.values())
    t  = np.array([d['t_med'] for d in vals]); e = np.array([d['res_med'] for d in vals])
    ty = np.array([d['type_id'] for d in vals]); cl = np.array([d['cls'] for d in vals])
    spread = np.array([d['spread'] for d in vals])
<<<<<<< HEAD
    
=======

>>>>>>> origin/final
    print(f'관측 행 {len(rows)}개 -> 인스턴스 {len(vals)}개 (가림 오염 박스 제외)')
    for c in sorted(set(cl)):
        m = cl == c
        sp = spread[m][~np.isnan(spread[m])]
        print(f'  {c:<8} 인스턴스 {int(m.sum()):>5}  관측행 {int(sum(d["n_obs"] for d in vals if d["cls"] == c)):>6}'
           + (f'  인스턴스내 퍼짐(중앙값) {np.median(sp):.3f}' if sp.size else ''))
    print('탈락 사유:', {k: v for k, v in sorted(drop.items(), key=lambda x: -x[1])})
<<<<<<< HEAD
    
=======

>>>>>>> origin/final
        # ★ 거리 진단은 반드시 클래스별로 본다.
        # walker 는 3~30 m 에만 존재하고 offset 이 vehicle 보다 0.2 가량 작다. 두 클래스를
        # 섞어서 구간 중앙값을 내면 근거리는 walker 가 끌어내리고 원거리는 vehicle 만 남아,
        # '클래스 구성의 변화' 가 '거리 비례 성분' 으로 둔갑한다. Theil-Sen 도 마찬가지다.
    BINS = [(3,10),(10,15),(15,20),(20,30),(30,40),(40,60)]
    print('\n거리 구간별 잔차 중앙값 (클래스별)')
    for c in sorted(set(cl)):
        mc = cl == c
        cells = []
        for lo, hi in BINS:
            m = mc & (t >= lo) & (t < hi)
            cells.append((f'{lo}-{hi}m', int(m.sum()),
                         float(np.median(e[m])) if m.sum() else None))
        print(f'  [{c}]')
        print('    구간 ' + ' '.join(f'{k:>8}' for k, _, _ in cells))
        print('    inst ' + ' '.join(f'{n:>8}' for _, n, _ in cells))
        print('    res  ' + ' '.join((f'{v:>8.3f}' if v is not None else f'{"-":>8}')
                                      for _, _, v in cells))
        tc, ec = t[mc], e[mc]
        if tc.size >= 10:
            a, b0 = theil_sen(tc, ec)
            verdict = ('SCALE 재검토 (거리비례 성분 큼)' if abs(a) > 0.008
                        else 'SCALE=1.0 유지, 오프셋은 차종별 상수로 충분')
            print(f'    Theil-Sen: res = {a:+.5f}*t {b0:+.3f}  -> {verdict}')
        else:
            print(f'    Theil-Sen: 인스턴스 {tc.size}개 — 판정 보류')
<<<<<<< HEAD
    
=======

>>>>>>> origin/final
    '''
    # 중앙값 크로스탭
    pivot_med = df.pivot_table(index='type_id', columns='bucket', values='res', aggfunc='median')
    # 표본 수 크로스탭
    pivot_count = df.pivot_table(index='type_id', columns='bucket', values='res', aggfunc='count')
    '''
    '''
    pivot_med = df_dedup.pivot_table(index='type_id', columns='bucket', values='res', aggfunc='median')
    pivot_count = df_dedup.pivot_table(index='type_id', columns='bucket', values='res', aggfunc='count')

    print()
    print("중앙값 크로스탭")
    print(pivot_med.round(3)); print()
    print("표본 수 크로스탭")
    print(pivot_count)
    '''
    ''' 시각적으로 확인
    색 - type 구분.
    t 커질수록 res도 커짐 -> 거리비례 성분 존재. (차종별로 오프셋 보정 필요)
    '''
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
    '''
    off = {'_default': float(np.median(e))}
    stats = {'_default': robust_stats(e), '_n_rows': len(rows), '_n_inst': len(vals),
             '_drop': drop, '_rules': CLASS_RULES, '_n_unit': 'instance=(clip,box_id)'}

    print(f'\n차종별 표면 오프셋 -> {out_json}  (_default={off["_default"]:+.3f})')
    print(f'{"  목표: IQR <= max_iqr (인스턴스 사이 퍼짐). n 은 계산 하한일 뿐":<70}')
    for u in sorted(set(ty)):
        m = ty == u
        '''
        if m.sum() >= 8:
            off[u] = float(np.median(e[m])); q1, q3 = np.percentile(e[m], [25, 75])
            print(f'  {u:<42} n={m.sum():>4}  off={off[u]:+.3f}  IQR={q3-q1:.3f}')
        '''
        c = cl[m][0]; ru = rule_for(c)
        st = robust_stats(e[m]); stats[u] = dict(st, cls=c)
        if st['n'] < ru['min_inst']:
            stats[u].update(kept=False, why='below_min_inst')
            print(f'  [skip] {u:<40} inst={st["n"]:>4}  (IQR 계산 하한 {ru["min_inst"]} 미만)')
            continue
        if ru['max_iqr'] is not None and st['iqr'] > ru['max_iqr']:
            stats[u].update(kept=False, why='iqr_over_target')
            print(f'  [skip] {u:<40} inst={st["n"]:>4}  IQR={st["iqr"]:.3f} > 목표 {ru["max_iqr"]}'
                  f'  -> 클래스 폴백에 위임')
            continue
        off[u] = st['med']; stats[u]['kept'] = True
        # IQR 은 사분위 '사이' 거리라 n 이 작으면 몇 개 값만으로 정해진다. 통과했어도
        # 표본이 적으면 '안정적' 이 아니라 '퍼짐을 아직 못 본 것' 일 수 있다.
        weak = st['n'] < 8
        stats[u]['weak_sample'] = bool(weak)
        print(f'  {u:<42} inst={st["n"]:>4}  off={st["med"]:+.3f}  IQR={st["iqr"]:.3f}'
           + ('   [주의] n 이 작아 IQR 이 낙관적일 수 있다 — 폴백과 값이 비슷하면 빼는 게 안전'
                if weak else ''))

    print('\n클래스별 오프셋 (type_id 표본이 부족한 클래스용 폴백)')
    for c in sorted(set(cl)):
        m = cl == c; ru = rule_for(c)
        st = robust_stats(e[m]); key = f'_class:{c}'; stats[key] = st
        if st['n'] < ru['min_inst']:
            stats[key].update(kept=False, why='below_min_inst')
            print(f'  [skip] {c:<12} inst={st["n"]:>5}  (IQR 계산 하한 {ru["min_inst"]} 미만)')
            continue
        off[key] = st['med']; stats[key]['kept'] = True
        tgt = ru['max_iqr']
        flag = ''
        if tgt is not None:
            flag = f'  목표 IQR<={tgt}  -> ' + ('달성' if st['iqr'] <= tgt else '미달')
        print(f'  {c:<12} inst={st["n"]:>5}  off={st["med"]:+.3f}  IQR={st["iqr"]:.3f}{flag}')
<<<<<<< HEAD
        
=======

>>>>>>> origin/final
            # ------------------------------- 목표 판정 -------------------------------
    wk = stats.get('_class:walker')
    tgt = rule_for('walker')['max_iqr']
    print('\n' + '=' * 72)
    if wk is None:
        print(f'보정 목표 (walker IQR <= {tgt}) : 판정 불가 — walker 인스턴스가 없다')
    elif wk['n'] < rule_for('walker')['min_inst']:
        print(f'보정 목표 (walker IQR <= {tgt}) : 판정 불가 — 인스턴스 {wk["n"]}개'
                f' (IQR 이 의미를 가지려면 {rule_for("walker")["min_inst"]}개 이상)')
    elif wk['iqr'] <= tgt:
        print(f'보정 목표 달성 — walker IQR={wk["iqr"]:.3f} <= {tgt}'
                f'  (인스턴스 {wk["n"]}개, off={wk["med"]:+.3f})')
    else:
        sp_w = spread[cl == 'walker']; sp_w = sp_w[~np.isnan(sp_w)]
        within = float(np.median(sp_w)) if sp_w.size else float('nan')
        print(f'보정 목표 미달 — walker IQR={wk["iqr"]:.3f} > {tgt} (인스턴스 {wk["n"]}개)')
        if not np.isnan(within) and within > 0.6 * wk['iqr']:
            print(f'  진단: 인스턴스 "안" 퍼짐이 {within:.3f} 로 이미 IQR 의 대부분이다.')
            print('        -> 클립을 늘려도 IQR 은 안 좁아진다. 몸통 창/밴드를 조이거나')
            print('           t_range 상한을 낮춰 원거리 잡음을 빼는 쪽이 맞다.')
        else:
            print('  진단: 퍼짐이 주로 인스턴스 "사이" 에서 온다 (보행자마다 다르다).')
            print('        -> 깨끗한 보행자가 많은 클립을 더 넣으면 좁아질 여지가 있다.')
            print('           b2d_walker_scan.py 로 후보 클립을 먼저 고를 것.')
    print('=' * 72)
<<<<<<< HEAD
        
    json.dump(off, open(out_json, 'w'), indent=1)
    json.dump(stats, open(stats_json, 'w'), indent=1, ensure_ascii=False)
    print(f'\n저장: {out_json} / {stats_json} / {csv_path} / audit_instances.csv')
        
        # ------------------------------------------------------------------ gt ----
        
=======

    json.dump(off, open(out_json, 'w'), indent=1)
    json.dump(stats, open(stats_json, 'w'), indent=1, ensure_ascii=False)
    print(f'\n저장: {out_json} / {stats_json} / {csv_path} / audit_instances.csv')

        # ------------------------------------------------------------------ gt ----

>>>>>>> origin/final
def pick_offset(off, b):
    """원본과 동일한 폴백 순서: type_id -> _class:{class} -> _default -> 0.0"""
    v = off.get(b.get('type_id', ''))
    if v is None: v = off.get(f'_class:{b.get("class", "")}')
    if v is None: v = off.get('_default', 0.0)
    return float(v)
    '''
        if m.sum() >= 8:
            off[f'_class:{c}'] = float(np.median(e[m]))
            q1, q3 = np.percentile(e[m], [25, 75])
            print(f'  {c:<12} n={m.sum():>5}  off={off[f"_class:{c}"]:+.3f}  IQR={q3-q1:.3f}')
<<<<<<< HEAD
            
=======

>>>>>>> origin/final
    json.dump(off, open('offsets.json', 'w'), indent=1)
    '''
def gen_gt(clip, out, step, off):
    os.makedirs(out, exist_ok=True)
    json.dump(dict(scale=SCALE, budget=BUDGET, min_rays=MIN_RAYS,
                   gt_rules=GT_RULES, offsets=off),
              open(f'{out}/meta.json', 'w'), indent=1)
    for i, an, K, W2C, D in frames(clip, step):
        C2W = np.linalg.inv(W2C); H, W = D.shape
        recs = []
        for b, r, hit, half in iter_boxes(an, K, W2C, C2W, W, H,
                                          classes=('vehicle', 'walker')):
            cls = b.get('class', '?'); gr = gt_rule_for(cls)
            rec = dict(id=b.get('id'), type=b.get('type_id'), cls=cls)
            if r is None or hit is None:
                rec.update(occl_ratio=None, note='out_of_view' if r is None else 'too_few_rays')
                recs.append(rec); continue
            uu, vv, t = hit
            off_v = pick_offset(off, b)
            # res = D[vv, uu] - t - off.get(b.get('type_id', ''), off.get('_default', 0.0))
            # 판정 레이: walker 는 몸통 창만 쓴다 (배경/노면 레이가 분모를 오염시킴)
            m_t = torso_mask(uu, vv, r, gr['torso'])
            gu, gv, gt_ = uu[m_t], vv[m_t], t[m_t]
<<<<<<< HEAD
            
=======

>>>>>>> origin/final
            surf_hi = float(gr['surf_hi'])
            if gr['surf_hi_from_box']:
                surf_hi = min(surf_hi, 2.0 * float(min(half[0], half[1])) + 0.25)
            tol_o = float(gr['tol_o'])
<<<<<<< HEAD
            
=======

>>>>>>> origin/final
            res = D[gv, gu] - gt_ - off_v
            n_occ = int((res < -tol_o).sum())
            n_on  = int(((res >= -tol_o) & (res <= surf_hi)).sum())
            n_thr = int((res > surf_hi).sum())   # 유리 통과 · 몸통 옆 배경 (분모 제외)
            den = n_occ + n_on
            ratio = (n_occ / den) if den >= 15 else None # 샘플이 적절한지 판단 - 너무 적으면 노이즈에 크게 흔들림
            rec.update(t_med=round(float(np.median(t)), 2), n_rays=int(uu.size),
                       n_gate_rays=int(gu.size), off=round(off_v, 4),
                       tol_o=tol_o, surf_hi=round(surf_hi, 3),
                       n_occ=n_occ, n_on=n_on, n_thr=n_thr,
                       occl_ratio=None if ratio is None else round(ratio, 4),
                       vis=None if ratio is None else int(ratio >= 0.10) + int(ratio > 0.50),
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

    # --- walker 예외 로직 ---
    # 1) 몸통 창: 차량(None)은 전부 통과, walker 는 ROI 중앙만 남는다
    assert torso_mask(uu, vv, r, None).all(), '차량은 ROI 전체를 써야 한다'
    mt = torso_mask(uu, vv, r, (0.60, 0.15, 0.65))
    assert 0 < mt.sum() < uu.size, 'walker 몸통 창이 ROI 를 줄이지 못했다'
    cu = 0.5 * (r[0] + r[1])
    assert abs(float(uu[mt].mean()) - cu) < 1.0, '몸통 창이 ROI 중앙에 있지 않다'

    # 2) 밴드: walker 상한이 박스 깊이에서 유도돼 차량보다 좁아야 한다
    assert band_for('vehicle', np.array([0.3, 0.3, 0.9]))[1] == 2.0, '차량 밴드가 바뀌었다'
    hi_w = band_for('walker', np.array([0.3, 0.3, 0.9]))[1]
    assert abs(hi_w - 0.80) < 1e-9, f'walker 밴드 상한이 상수 0.80 에 걸려야 한다: {hi_w}'
    hi_thin = band_for('walker', np.array([0.20, 0.20, 0.9]))[1]   # 2*0.2+0.25 = 0.65
    assert abs(hi_thin - 0.65) < 1e-9, f'얇은 박스는 밴드가 더 좁아야 한다: {hi_thin}'
    assert hi_thin < hi_w < 2.0, 'walker 밴드가 박스 기하를 따라가지 않는다'

    # 3) lower_median: 밴드 안에 남은 근접 배경의 우측 꼬리를 끊어야 한다
    rng = np.random.default_rng(0)
    core = 0.10 + rng.exponential(0.30, 4000)    # 표면 0.10 + 우측 꼬리(노면/벽)
    med = surface_stat(core, 'median'); lm = surface_stat(core, 'lower_median')
    assert med > lm > 0.10, f'lower_median 이 median 보다 작아야 한다 ({med:.3f}, {lm:.3f})'
    assert (lm - 0.10) < 0.6 * (med - 0.10), \
        f'꼬리 편향을 충분히 줄이지 못했다 (median +{med-0.10:.3f} / lower +{lm-0.10:.3f})'
    core2 = np.r_[np.full(65, 0.10), np.full(35, 0.70)]   # 오염 35 % (게이트 통과 범위)
    assert abs(surface_stat(core2, 'lower_median') - 0.10) < 1e-6, 'lower_median 오염에 끌렸다'

    # 4) offset 폴백 순서
    off = {'_default': 0.3, '_class:walker': 0.09, 'walker.pedestrian.0007': 0.12}
    assert pick_offset(off, {'class': 'walker', 'type_id': 'walker.pedestrian.0007'}) == 0.12
    assert pick_offset(off, {'class': 'walker', 'type_id': 'walker.pedestrian.0042'}) == 0.09
    assert pick_offset(off, {'class': 'vehicle', 'type_id': 'vehicle.x.y'}) == 0.3

    print('selftest OK — t==z-depth 규약 / near-plane 클리핑 / walker 몸통창·밴드·'
          'lower_median·offset 폴백 검증')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip', nargs='*', default=[])
<<<<<<< HEAD
    ap.add_argument('--clip-root', default='/home/pcconn/jolup/segformerTCP/data/raw/bench2drive/base/clips',
=======
    ap.add_argument('--clip-root', default='data/clips',
>>>>>>> origin/final
                    help='--clip 미지정 시 클립을 찾을 기본 디렉터리')
    ap.add_argument('--num-clips', type=int, default=150,
                    help='audit에서 무작위로 조회할 클립 수')
    ap.add_argument('--seed', type=int, default=0,
                    help='audit 클립 샘플링 시드')
    ap.add_argument('--mode', choices=['audit', 'gt'], default='audit')
    ap.add_argument('--out', default='occ_gt')
    ap.add_argument('--step', type=int, default=3, help='audit=3 권장, gt=1 권장')
    ap.add_argument('--offsets', default='offsets.json')
    ap.add_argument('--stats', default='offsets_stats.json')
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.mode == 'audit':
        clips = args.clip or sample_clips(args.clip_root, args.num_clips, args.seed)
        print(f'audit 대상 클립: {len(clips)}개 (seed={args.seed})')
        audit(clips, max(1, args.step), out_json=args.offsets, stats_json=args.stats)
    else:
        off = json.load(open(args.offsets)) if os.path.exists(args.offsets) else {}
        if not off: print('경고: offsets.json 없음 → 오프셋 0 (audit 먼저 권장)')
        for c in args.clip:
<<<<<<< HEAD
            gen_gt(c, os.path.join(args.out, os.path.basename(c.rstrip('/'))), max(1, args.step), off)
=======
            gen_gt(c, os.path.join(args.out, os.path.basename(c.rstrip('/'))), max(1, args.step), off)
>>>>>>> origin/final
