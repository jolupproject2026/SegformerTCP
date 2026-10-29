#!/usr/bin/env python3
"""occlusion_gt.py — 미래 조회(future lookahead) + 위험도 가중치 기반 occlusion GT 마스크.

정의 요약
---------
현재 프레임 t 에서 각 actor a 에 대해

  1) 가림도  o_a(t) : ray-OBB 로 얻은 레이 중 depth 상 가려진 비율   (b2d_occ.py 규약 계승)
  2) 미래 충돌 tau_a : t..t+H 구간에서 a 가 ego corridor 안으로 들어오는 '최초' 시각
     최소 횡거리 lat_a : 그 조우 구간 전체에서 |lat| 이 '최소' 인 순간의 값
  3) 위험도  w_a     = w_occ * w_time * w_lat * w_class   in [0,1]
  4) 마스크          = max_a ( w_a * stamp_a )   , stamp_a 는 '현재 프레임' a 의 픽셀 footprint
  5) 정지 상태 (static) : Horizon 구간에서 움직이는지 판단.
                        현재 프레임의 순간 속도가 0인지를 보지 않고, 앞으로 움직이는지/traffic이나 주차된 차인지를 판단

★ GT 마스크 정의
   마스크 = "지금 (일부라도) 가려진 모든 vehicle/walker 가 현재 화면의 어디에 있는가".
   정지/주차 여부, ego 경로 진입 여부, 진입 시각과 무관하게 전부 칠한다 (config mask.*).
   위 2)~5) 의 미래 조우·위험도는 TCP 를 CARLA 에서 평가할 때 쓰는 기준으로만 계산해
   record 의 eval_risk / eval_note 에 남기며, 마스크 값에는 쓰지 않는다.

★ 규약 1 — 좌표계 (b2d_occ.py 와 동일, 절대 변경 금지)
   CARLA depth = 카메라 평면 z-depth. rays_obb 의 방향벡터는 전방 성분이 1 이므로 t == z-depth.
   방향벡터를 정규화하면 안 된다.

★ 규약 2 — tau 와 lat 은 '서로 다른 시각' 에서 뽑는다
   tau 는 "언제 닥치는가" 이므로 최초 진입 시각이 맞다.
   lat 은 "얼마나 정면으로 오는가" 이므로 최초 진입 시각을 쓰면 안 된다. 옆에서 다가오는
   물체는 |lat| 이 단조 감소하며 들어오므로, 최초 진입 순간은 정의상 |lat| 이 '가장 큰'
   순간이다. 그 값을 쓰면 정중앙으로 돌진하는 actor 가 가장 낮은 w_lat 을 받는다.
   따라서 lat 은 조우 구간 전체의 최소 |lat| 로 평가한다.
   (이 규약이 없던 시절에는 w_lat 바닥값(w_lat_min)으로 증상만 눌렀다. 지금은 불필요.)

사용
----
   python -m src.blindspot.occlusion_gt --selftest
   python -m src.blindspot.occlusion_gt --clip <clip_dir> --frame 40 --out /tmp/m.npy
"""
from __future__ import annotations

import argparse
import copy
import glob
import gzip
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

try:  # PIL 은 depth 로딩에만 필요 (selftest 는 없어도 동작)
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

try:  # scipy 가 있으면 렌더링 필터를 C 구현으로 대체 (없어도 결과 동일 수준)
    from scipy import ndimage as _ndi
except Exception:  # pragma: no cover
    _ndi = None


# ---------------------------------------------------------------- config ----

DEFAULTS: Dict[str, Any] = {
    "io": {
        "anno_dir": "anno",
        "rgb_dir": "camera/rgb_front",
        "depth_dir": "camera/depth_front",
        "sensor_key": "CAM_FRONT",
        "offsets_json": "offsets.json",
        "classes": ["vehicle", "walker"],
    },
    "geometry": {
        "depth_scale": 1.0,
        "near": 0.1,
        "tol_occ": 0.35,
        "surf_hi": 1.2,
        "ray_budget": 6000,
        "min_rays": 20,
        "min_den_rays": 15,
        "min_bbox_area_px": 64,           # [비활성] 64px 하한은 frame_records 에서 주석처리됨 (현재 미사용)
        "max_depth_m": 60.0,
        "min_depth_m": 0.5,
    },
    "future": {
        "fps": 10,
        "horizon_s": 2.0,
        # 횡: corridor 는 '도로' 가 아니라 'ego 진행 경로'. 차로 폭이 아니라 ego 반폭에서 출발.
        "ego_half_width_m": 1.1,          # 폴백 전용: anno 의 ego extent[1] 이 없을 때만 사용 (ego_half_width())
        "ego_half_length_m": 2.4,         # anno 의 ego extent[0] 이 있으면 그쪽 우선
        # "d_lat_m": 1.8,                 # [구버전, 주석처리] 상수 게이트 반폭. 아래 lat_margin_m 으로 대체
        "lat_margin_m": 0.7,              # 게이트 반폭 d_lat = ego 반폭(anno extent[1]) + 이 여유
        # 종: 제동거리 기반 동적 판정
        "lon_front_mode": "dynamic",      # dynamic | fixed
        "lon_front_m": 8.0,               # fixed 모드 전용
        "brake_mu": 0.8,
        "reaction_time_s": 0.2,
        "lon_front_margin_m": 1.0,
        "lon_front_min_m": 3.0,
        "lon_front_max_m": 25.0,
        "lon_back_m": 2.0,
        "use_actor_extent": True,
        "min_actor_speed_mps": 0.3,
        "extrapolate_missing": True,
    },
    # GT 마스크 정의: 가려진 actor 전부
    "mask": {
        "occ_min": 0.05,                  # occl_ratio 가 이 이상이면 '가려짐' (depth/offset 노이즈 바닥)
        "value": "binary",                # binary(1.0) | occl_ratio
        "class_weight": {"vehicle": 1.0, "walker": 1.0},
    },
    # 이하 future / risk 는 평가용 (TCP CARLA 평가 기준). 마스크에는 영향 없음
    "risk": {
        "tau_vis": 0.30,
        "occ_gamma": 1.0,
        "time_mode": "linear",            # linear | exp
        "time_tau_s": 1.0,
        "w_min": 0.05,
        "class_weight": {"vehicle": 1.0, "walker": 1.0},
    },
    "render": {
        "paint": "all",                   # all | occluded
        "dilate_px": 3,
        "blur_sigma_px": 2.0,
        "keep_peak": True,
        "dtype": "float32",
    },
}


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """configs/occlusion_mask.yaml 을 읽어 DEFAULTS 위에 덮어쓴다."""
    if not path:
        return copy.deepcopy(DEFAULTS)
    try:
        import yaml  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise ImportError("pyyaml 이 필요합니다: pip install pyyaml") from e
    with open(path, "r", encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    return _deep_merge(DEFAULTS, user)


# -------------------------------------------------------------- geometry ----

EDGES = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
         (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]

_load_json = lambda f: json.load(gzip.open(f)) if f.endswith(".gz") else json.load(open(f))
_CV = lambda p: np.stack([p[..., 1], -p[..., 2], p[..., 0]], -1)   # CARLA cam -> CV cam


def load_depth(path: str, scale: float = 1.0) -> np.ndarray:
    """CARLA depth png -> 미터 단위 z-depth (b2d_occ.load_depth 와 동일 규약)."""
    if Image is None:  # pragma: no cover
        raise RuntimeError("PIL 이 필요합니다")
    a = np.array(Image.open(path))
    if a.ndim == 3:
        a = a[..., :3].astype(np.float64)
        d = (a[..., 0] + a[..., 1] * 256 + a[..., 2] * 65536) / (2 ** 24 - 1) * 1000.0
    else:
        d = a.astype(np.float64) * scale
    if not (1.0 < d.max() < 1500):
        raise ValueError(f"depth 단위 의심: dtype={a.dtype}, max={d.max():.1f}")
    return d


def box_frame(world_cord: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """world_cord 8꼭짓점 -> (중심, 단위축 3, 반크기 3). bit2->x+, bit1->y+, bit0->z+."""
    c = np.asarray(world_cord, float)
    ex, ey, ez = c[4] - c[0], c[2] - c[0], c[1] - c[0]
    A = np.stack([ex, ey, ez])
    L = np.linalg.norm(A, axis=1)
    return c[0] + 0.5 * (ex + ey + ez), A / np.clip(L[:, None], 1e-9, None), L / 2.0


def roi(cw: np.ndarray, K: np.ndarray, W2C: np.ndarray, W: int, H: int,
        near: float = 0.1):
    """12 엣지를 near-plane 에서 3D 클리핑 후 투영. -> (u0,u1,v0,v1,truncated) | None"""
    v = _CV((W2C @ np.c_[cw, np.ones(8)].T).T[:, :3])
    pts: List[np.ndarray] = []
    for i, j in EDGES:
        a, b = v[i].copy(), v[j].copy()
        if a[2] < near and b[2] < near:
            continue
        if a[2] < near:
            a = a + (b - a) * (near - a[2]) / (b[2] - a[2])
        if b[2] < near:
            b = b + (a - b) * (near - b[2]) / (a[2] - b[2])
        pts += [a, b]
    if not pts:
        return None
    q = (K @ np.array(pts).T).T
    uv = q[:, :2] / q[:, 2:3]
    u0 = max(int(np.floor(uv[:, 0].min())), 0); u1 = min(int(np.ceil(uv[:, 0].max())), W - 1)
    v0 = max(int(np.floor(uv[:, 1].min())), 0); v1 = min(int(np.ceil(uv[:, 1].max())), H - 1)
    if u1 <= u0 or v1 <= v0:
        return None
    trunc = bool(uv[:, 0].min() < 0 or uv[:, 0].max() > W - 1
                 or uv[:, 1].min() < 0 or uv[:, 1].max() > H - 1)
    return u0, u1, v0, v1, trunc


def rays_obb(world_cord: np.ndarray, K: np.ndarray, C2W: np.ndarray, r, stride: int,
             near: float = 0.1):
    """ROI 안의 픽셀 중심에서 레이를 쏴 OBB 와 교차하는 픽셀과 앞면 z-depth 를 반환."""
    u0, u1, v0, v1, _ = r
    Rc, Cw = C2W[:3, :3], C2W[:3, 3]
    center, axes, half = box_frame(world_cord)
    uu, vv = np.meshgrid(np.arange(u0, u1 + 1, stride), np.arange(v0, v1 + 1, stride))
    uu, vv = uu.ravel(), vv.ravel()
    dcv = np.linalg.inv(K) @ np.stack([uu + 0.5, vv + 0.5, np.ones(uu.size)])
    dw = Rc @ np.stack([dcv[2], dcv[0], -dcv[1]])      # 전방성분=1 -> t == z-depth. 정규화 금지
    o, d = axes @ (Cw - center), axes @ dw
    tmin = np.full(uu.size, -np.inf); tmax = np.full(uu.size, np.inf)
    for k in range(3):
        par = np.abs(d[k]) < 1e-9
        dk = np.where(par, 1.0, d[k])
        t1, t2 = (-half[k] - o[k]) / dk, (half[k] - o[k]) / dk
        lo, hi = np.minimum(t1, t2), np.maximum(t1, t2)
        ins = abs(o[k]) <= half[k]
        lo = np.where(par, -np.inf if ins else np.inf, lo)
        hi = np.where(par, np.inf if ins else -np.inf, hi)
        tmin, tmax = np.maximum(tmin, lo), np.minimum(tmax, hi)
    h = (tmax >= np.maximum(tmin, 0.0)) & (tmax > 0)
    return uu[h], vv[h], np.maximum(tmin[h], near)


# ------------------------------------------------------------ ego / actor ----

def _yaw_from_matrix(M: np.ndarray) -> float:
    return float(math.atan2(M[1, 0], M[0, 0]))


def ego_pose(anno: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
    """(x, y, yaw_rad) in world. BEV 로직이 아니라 '주석에 이미 있는 pose 를 읽는' 코드다.

    우선순위: ego_vehicle bbox(location/rotation) > world2ego 역행렬 > top-level x/y/theta
    world2ego 는 좌표 변환에 쓰지 않고 위치·yaw 숫자 3개만 뽑아 쓰고 버린다.
    """
    for b in anno.get("bounding_boxes", []) or []:
        if b.get("class") == "ego_vehicle":
            loc = b.get("location") or b.get("center")
            rot = b.get("rotation")
            if loc is not None and rot is not None:
                return float(loc[0]), float(loc[1]), math.radians(float(rot[1]))
            if "world_cord" in b:
                c, axes, _ = box_frame(np.array(b["world_cord"], float))
                return float(c[0]), float(c[1]), float(math.atan2(axes[0][1], axes[0][0]))
    if "world2ego" in anno:
        E = np.linalg.inv(np.array(anno["world2ego"], float))
        return float(E[0, 3]), float(E[1, 3]), _yaw_from_matrix(E)
    if "x" in anno and "y" in anno and "theta" in anno:
        return float(anno["x"]), float(anno["y"]), float(anno["theta"])
    return None


def actor_center(box: Dict[str, Any]) -> Optional[np.ndarray]:
    """xy 중심만 빠르게. world_cord 중심 = 0.5*(c1+c2+c4) - 0.5*c0 (box_frame 과 동일)."""
    wc = box.get("world_cord")
    if wc is not None:
        c = wc
        return np.array([0.5 * (c[1][0] + c[2][0] + c[4][0] - c[0][0]),
                         0.5 * (c[1][1] + c[2][1] + c[4][1] - c[0][1])], float)
    loc = box.get("location") or box.get("center")
    return None if loc is None else np.array([float(loc[0]), float(loc[1])])


def ego_half_length(anno: Dict[str, Any], cfg: Dict[str, Any]) -> float:
    """ego 중심~앞범퍼 거리. anno 의 ego extent[0] 우선, 없으면 config 값."""
    for b in anno.get("bounding_boxes", []) or []:
        if b.get("class") == "ego_vehicle" and b.get("extent"):
            return float(b["extent"][0])
    return float(cfg["future"]["ego_half_length_m"])


def ego_half_width(anno: Dict[str, Any], cfg: Dict[str, Any]) -> float:
    """ego 반폭. anno 의 ego extent[1] (CARLA extent 는 반크기) 우선, 없으면 config 폴백.

    횡방향 게이트는 d_lat = ego_half_width + lat_margin_m 으로 프레임마다 계산한다.
    """
    for b in anno.get("bounding_boxes", []) or []:
        if b.get("class") == "ego_vehicle" and b.get("extent") and len(b["extent"]) > 1:
            return float(b["extent"][1])
    return float(cfg["future"]["ego_half_width_m"])


def actor_radius(box: Dict[str, Any]) -> float:
    """게이트 폭에 가산할 actor 등방 반경 근사."""
    ex = box.get("extent")
    if ex is None:
        if "world_cord" not in box:
            return 0.0
        _, _, half = box_frame(np.array(box["world_cord"], float))
        return float(0.5 * (half[0] + half[1]))
    ex = np.asarray(ex, float)
    return float(0.5 * (ex[0] + ex[1]))


def actor_speed(box: Dict[str, Any]) -> Optional[float]:
    s = box.get("speed")
    if s is None:
        return None
    if isinstance(s, (list, tuple, np.ndarray)):
        return float(np.linalg.norm(np.asarray(s, float)[:2]))
    return abs(float(s))


def future_index(annos: Sequence[Dict[str, Any]]) -> List[Dict[Any, np.ndarray]]:
    """미래 프레임별 {actor_id: xy} 인덱스. actor 마다 전체 스캔하는 비용을 없앤다."""
    idx: List[Dict[Any, np.ndarray]] = []
    for an in annos:
        d: Dict[Any, np.ndarray] = {}
        for b in an.get("bounding_boxes", []) or []:
            i = b.get("id")
            if i is None:
                continue
            p = actor_center(b)
            if p is not None:
                d[i] = p
        idx.append(d)
    return idx


def _track_actor(index: Sequence[Dict[Any, np.ndarray]], actor_id: Any,
                 extrapolate: bool) -> List[Optional[np.ndarray]]:
    """future_index 에서 id 로 actor 를 추적. 소실 구간은 등속 외삽(옵션)."""
    seq: List[Optional[np.ndarray]] = [d.get(actor_id) for d in index]
    if not extrapolate:
        return seq
    known = [k for k, p in enumerate(seq) if p is not None]
    if len(known) < 2:
        return seq
    k0, k1 = known[-2], known[-1]
    v = (seq[k1] - seq[k0]) / max(k1 - k0, 1)
    for k in range(k1 + 1, len(seq)):
        if seq[k] is None:
            seq[k] = seq[k1] + v * (k - k1)
    return seq


# --------------------------------------------------------------- records ----

@dataclass
class ActorRisk:
    """프레임당 actor 1개의 GT 근거. 통계 리포트(9번)가 그대로 소비한다."""
    id: Any
    cls: str
    type_id: str
    dist_m: float
    n_rays: int
    area_px: int
    occl_ratio: Optional[float]
    tau_s: Optional[float]
    lat_m: Optional[float]          # 조우 구간 최소 |lat| 순간의 부호 있는 lat
    lon_m: Optional[float]          # 그 순간의 lon
    lat_entry_m: Optional[float] = None   # 최초 진입 순간의 lat (진단용, 가중치엔 미사용)
    w_occ: float = 0.0
    w_time: float = 0.0
    w_lat: float = 0.0
    weight: float = 0.0
    note: str = ""
    box: Optional[Tuple[int, int, int, int]] = None
    truncated: bool = False
    pixels: Optional[Tuple[np.ndarray, np.ndarray]] = field(default=None, repr=False)

    speed_mps: Optional[float] = None
    disp_m: Optional[float] = None
    eval_risk: float = 0.0          # 평가용 위험도 (마스크와 무관). weight 는 마스크 값
    eval_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "pixels"}
        d["box"] = list(self.box) if self.box else None
        return d


class Conflict(NamedTuple):
    """미래 조우 요약. tau 와 lat 은 서로 다른 시각에서 뽑는다 (모듈 docstring 규약 2)."""
    tau_s: float          # 최초 진입 시각
    lat_m: float          # 조우 구간 최소 |lat| 순간의 부호 있는 lat
    lon_m: float          # 그 순간의 lon
    lat_entry_m: float    # 최초 진입 순간의 lat


# ------------------------------------------------------------ risk terms ----

def ego_speeds(ego_track: Sequence[Optional[Tuple[float, float, float]]],
               fps: float) -> np.ndarray:
    """ego_track 유한차분 -> 미래 시각별 속력 [m/s]. anno 스키마에 의존하지 않는다.

    주의: 전방차분이므로 엄밀히는 v(k+0.5). 가속 3 m/s² 기준 0.15 m/s 어긋나고
    제동거리로 환산하면 0.15 m — mu 가정 불확실성(±0.5 m)보다 작아 무시한다.
    다만 v 는 '전문가가 실제로 낸 속도' 이므로, 전문가가 위험을 보고 미리 감속했다면
    판정 구간이 함께 좁아진다(라벨 약화). 9번에서 ego 속도 x 활성 비율 교차표로 확인할 것.
    """
    n = len(ego_track)
    v = np.zeros(n, dtype=float)
    xy = [(None if p is None else (p[0], p[1])) for p in ego_track]
    for k in range(n):
        a, b = (k, k + 1) if k + 1 < n else (k - 1, k)
        if a < 0 or xy[a] is None or xy[b] is None:
            v[k] = v[k - 1] if k > 0 else 0.0
            continue
        v[k] = math.hypot(xy[b][0] - xy[a][0], xy[b][1] - xy[a][1]) * fps
    return v


def stopping_distance(v: np.ndarray, cfg: Dict[str, Any],
                      half_len_m: float) -> np.ndarray:
    """ego 전방 판정 거리 [m].

        lon_front = 앞범퍼(=반길이) + 반응거리 v·t_react + 제동거리 v²/(2·mu·g) + 여유

    각 미래 시각 k 마다 '그 순간 제동을 시작한다면' 을 독립적으로 묻는 구조이므로,
    공식이 요구하는 '제동 개시 순간의 속도' 는 곧 v[k] 다.
    """
    fut = cfg["future"]
    g = 9.81
    mu = max(float(fut["brake_mu"]), 1e-3)
    tr = float(fut["reaction_time_s"])
    s = half_len_m + v * tr + v * v / (2.0 * mu * g) + float(fut["lon_front_margin_m"])
    return np.clip(s, float(fut["lon_front_min_m"]), float(fut["lon_front_max_m"]))


def lon_front_seq(ego_track: Sequence[Optional[Tuple[float, float, float]]],
                  cfg: Dict[str, Any], half_len_m: float) -> np.ndarray:
    """미래 시각별 전방 판정 거리. fixed 모드면 상수 배열."""
    n = len(ego_track)
    fut = cfg["future"]
    if str(fut.get("lon_front_mode", "fixed")).lower() != "dynamic":
        return np.full(n, float(fut["lon_front_m"]))
    return stopping_distance(ego_speeds(ego_track, float(fut["fps"])), cfg, half_len_m)


def conflict_time(ego_track: Sequence[Optional[Tuple[float, float, float]]],
                  actor_xy: Sequence[Optional[np.ndarray]],
                  radius: float, cfg: Dict[str, Any],
                  lon_front: Optional[np.ndarray] = None,
                  ego_hw: Optional[float] = None) -> Optional[Conflict]:
    """미래 구간에서 actor 가 ego corridor 안에 있는 시각들을 훑어 Conflict 를 만든다.

    같은 시각 k 의 ego pose 기준으로 actor 를 종/횡 분해한다 (공간-시간 동시 판정).
    swept volume 과 달리 '지나간 자리를 나중에 지나가는' 가짜 충돌이 잡히지 않는다.

    tau  = 조건을 만족하는 최초 k          ("언제 닥치는가")
    lat  = 조건을 만족하는 k 들 중 |lat| 최소  ("얼마나 정면으로 오는가")
    조기 반환하지 않고 지평선을 끝까지 훑는다 (최소값을 알아야 하므로).

    lon_front 는 프레임당 1회 계산해 넘긴다 (actor 마다 재계산하지 않는다).
    """
    fut = cfg["future"]
    fps = float(fut["fps"])
    # [구버전, 주석처리] 상수 d_lat_m 사용
    # d_lat = float(fut["d_lat_m"]) + (radius if fut["use_actor_extent"] else 0.0)
    # 신규: d_lat = ego 반폭 + 여유 (+ actor 반경). ego 반폭은 anno 실측값(ego_hw), 없으면 config 폴백
    hw = float(fut["ego_half_width_m"]) if ego_hw is None else float(ego_hw)
    d_lat = hw + float(fut["lat_margin_m"]) + (radius if fut["use_actor_extent"] else 0.0)
    lon_b = float(fut["lon_back_m"])
    if lon_front is None:
        lon_front = np.full(len(ego_track), float(fut["lon_front_m"]))

    tau: Optional[float] = None
    lat_entry = 0.0
    best_lat, best_lon, best_abs = 0.0, 0.0, float("inf")
    for k, (pose, p) in enumerate(zip(ego_track, actor_xy)):
        if pose is None or p is None:
            continue
        ex, ey, yaw = pose
        dx, dy = float(p[0]) - ex, float(p[1]) - ey
        c, s = math.cos(yaw), math.sin(yaw)
        lon = c * dx + s * dy            # ego 전방
        lat = -s * dx + c * dy           # ego 우측
        if abs(lat) > d_lat or not (-lon_b <= lon <= lon_front[k]):
            continue
        if tau is None:
            tau, lat_entry = k / fps, float(lat)
        if abs(lat) < best_abs:
            best_abs, best_lat, best_lon = abs(lat), float(lat), float(lon)
    if tau is None:
        return None
    return Conflict(tau, best_lat, best_lon, lat_entry)


def risk_weight(occl_ratio: float, tau_s: float, lat_m: float, cls: str,
                radius: float, cfg: Dict[str, Any],
                ego_hw: Optional[float] = None) -> Tuple[float, float, float, float]:
    """(w, w_occ, w_time, w_lat). 세 항의 곱 -> [0,1].

    w_lat 은 코어 안에서 1.0, 게이트 경계에서 0.0 으로 선형 감쇠한다. 바닥값을 두지
    않으므로 게이트 안팎이 연속으로 이어지고, '가장자리만 스치는 actor' 와
    '정면으로 돌진하는 actor' 가 비로소 구분된다 (모듈 docstring 규약 2 참조).
    """
    rk, fut = cfg["risk"], cfg["future"]

    tau_vis = float(rk["tau_vis"])
    w_occ = np.clip((occl_ratio - tau_vis) / max(1.0 - tau_vis, 1e-6), 0.0, 1.0)
    w_occ = float(w_occ ** float(rk["occ_gamma"]))

    H = float(fut["horizon_s"])
    if str(rk["time_mode"]).lower() == "exp":
        w_time = float(math.exp(-max(tau_s, 0.0) / max(float(rk["time_tau_s"]), 1e-6)))
    else:
        w_time = float(np.clip(1.0 - max(tau_s, 0.0) / max(H, 1e-6), 0.0, 1.0))

    r_add = radius if fut["use_actor_extent"] else 0.0
    # [구버전, 주석처리]
    # core = float(fut["ego_half_width_m"]) + r_add
    # outer = float(fut["d_lat_m"]) + r_add
    hw = float(fut["ego_half_width_m"]) if ego_hw is None else float(ego_hw)
    core = hw + r_add
    outer = hw + float(fut["lat_margin_m"]) + r_add
    a = abs(lat_m)
    if a <= core:
        w_lat = 1.0
    elif a >= outer or outer <= core:
        w_lat = 0.0
    else:
        w_lat = 1.0 - (a - core) / (outer - core)

    w_cls = float(rk.get("class_weight", {}).get(cls, 1.0))
    return (float(np.clip(w_occ * w_time * w_lat * w_cls, 0.0, 1.0)),
            w_occ, w_time, float(w_lat))


# ------------------------------------------------------------- rendering ----

def _box1d(a: np.ndarray, r: int, ax: int) -> np.ndarray:
    a = np.moveaxis(a, ax, 0)
    n = a.shape[0]
    c = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, 0)], 0)
    i = np.arange(n)
    lo = np.clip(i - r, 0, n); hi = np.clip(i + r + 1, 0, n)
    cnt = (hi - lo).reshape((n,) + (1,) * (a.ndim - 1))
    out = (c[hi] - c[lo]) / np.maximum(cnt, 1)
    return np.moveaxis(out, 0, ax)


def _blur(a: np.ndarray, sigma: float, passes: int = 2) -> np.ndarray:
    """가우시안 블러. scipy 가 있으면 gaussian_filter, 없으면 박스블러 근사 O(HW)."""
    if sigma <= 0:
        return a
    if _ndi is not None:
        return _ndi.gaussian_filter(a, sigma, mode="constant", cval=0.0)
    r = max(1, int(round(sigma * math.sqrt(3.0 / passes))))
    out = a
    for _ in range(passes):
        out = _box1d(_box1d(out, r, 0), r, 1)
    return out


def _dilate(a: np.ndarray, r: int) -> np.ndarray:
    """분리형 max filter. 입력은 r 이상 zero-pad 되어 있다고 가정 (roll wrap 안전)."""
    if r <= 0:
        return a
    if _ndi is not None:
        return _ndi.maximum_filter(a, size=2 * r + 1, mode="constant", cval=0.0)
    out = a
    for ax in (0, 1):
        acc = out.copy()
        for s in range(1, r + 1):
            acc = np.maximum(acc, np.roll(out, s, axis=ax))
            acc = np.maximum(acc, np.roll(out, -s, axis=ax))
        out = acc
    return out


def build_mask(H: int, W: int, records: Sequence[ActorRisk],
               cfg: Dict[str, Any]) -> np.ndarray:
    """마스크 값이 붙은 actor 들을 화면에 스탬핑 -> float32 [0,1] (H, W).

    stamp -> dilate -> blur -> (peak 로 나눔) -> x w -> 전역 max 합성.
    keep_peak 로 나누는 이유: blur 감쇠율이 물체 크기에 의존하므로, 나누지 않으면
    마스크 값이 '위험도 x 크기' 가 되어 모델이 "작고 먼 것 = 덜 위험" 을 배운다.
    나누면 값=위험도 / 면적=크기 로 두 축이 분리된다.
    """
    rd = cfg["render"]
    mask = np.zeros((H, W), dtype=np.float32)
    dil = int(rd["dilate_px"])
    sig = float(rd["blur_sigma_px"])
    pad = dil + int(math.ceil(sig * 3)) + 1

    for r in records:
        if r.weight <= 0.0 or r.pixels is None:
            continue
        uu, vv = r.pixels
        if uu.size == 0:
            continue
        u0, u1 = int(uu.min()), int(uu.max())
        v0, v1 = int(vv.min()), int(vv.max())
        w0, w1 = max(u0 - pad, 0), min(u1 + pad, W - 1)
        h0, h1 = max(v0 - pad, 0), min(v1 + pad, H - 1)
        win = np.zeros((h1 - h0 + 1, w1 - w0 + 1), dtype=np.float32)
        win[vv - h0, uu - w0] = 1.0
        win = _dilate(win, dil)
        win = _blur(win, sig)
        peak = win.max()
        if peak <= 0:
            continue
        if rd["keep_peak"]:
            win = win / peak
        win = np.clip(win, 0.0, 1.0) * float(r.weight)
        np.maximum(mask[h0:h1 + 1, w0:w1 + 1], win, out=mask[h0:h1 + 1, w0:w1 + 1])

    return np.clip(mask, 0.0, 1.0).astype(np.dtype(rd["dtype"]))


# ------------------------------------------------------------ main entry ----

def frame_records(anno: Dict[str, Any], future_annos: Sequence[Dict[str, Any]],
                  depth: np.ndarray, cfg: Dict[str, Any],
                  offsets: Optional[Dict[str, float]] = None) -> List[ActorRisk]:
    """현재 프레임 anno + 미래 anno 열 + depth -> actor 별 위험도 레코드.

    탈락한 actor 도 note 를 달아 반환한다. 9번 통계에서 활성 비율이 목표를 벗어났을 때
    note 분포를 보면 어느 게이트가 원인인지 즉시 갈린다.
    """
    offsets = offsets or {}
    g, io_, rd = cfg["geometry"], cfg["io"], cfg["render"]
    s = anno["sensors"][io_["sensor_key"]]
    K = np.array(s["intrinsic"], float)
    W2C = np.array(s["world2cam"], float)
    C2W = np.linalg.inv(W2C)
    Himg, Wimg = depth.shape
    near = float(g["near"])

    fps = float(cfg["future"]["fps"])
    n_fut = int(round(float(cfg["future"]["horizon_s"]) * fps)) + 1
    fut = list(future_annos)[:n_fut]
    ego_track = [ego_pose(a) for a in fut]
    fut_idx = future_index(fut)
    lon_f = lon_front_seq(ego_track, cfg, ego_half_length(anno, cfg))   # 프레임당 1회
    ego_hw = ego_half_width(anno, cfg)                                  # 프레임당 1회 (anno 실측)

    out: List[ActorRisk] = []
    for b in anno.get("bounding_boxes", []) or []:
        cls = b.get("class")
        if cls not in io_["classes"] or "world_cord" not in b:
            continue
        cw = np.array(b["world_cord"], float)
        rec = ActorRisk(id=b.get("id"), cls=cls, type_id=b.get("type_id", "?"),
                        dist_m=float("nan"), n_rays=0, area_px=0,
                        occl_ratio=None, tau_s=None, lat_m=None, lon_m=None)

        # --- 화면 안에 유효 크기로 잡히는가 ---
        r = roi(cw, K, W2C, Wimg, Himg, near)
        if r is None:
            rec.note = "out_of_view"; out.append(rec); continue
        area = (r[1] - r[0] + 1) * (r[3] - r[2] + 1)
        rec.area_px, rec.box, rec.truncated = int(area), (r[0], r[2], r[1], r[3]), r[4]
        # [비활성] ROI 면적 64px 하한 (too_small). 마스크 정의: 화면 안 + 가시거리 이내 + 가려진 actor.
        # 극소 ROI 는 아래 min_rays / min_den_rays 로 자연히 걸러진다.
        # if area < int(g["min_bbox_area_px"]):
        #     rec.note = "too_small"; out.append(rec); continue

        stride = max(1, int(np.ceil(np.sqrt(area / float(g["ray_budget"])))))
        uu, vv, t = rays_obb(cw, K, C2W, r, stride, near)
        rec.n_rays = int(uu.size)
        if uu.size < int(g["min_rays"]):
            rec.note = "too_few_rays"; out.append(rec); continue
        rec.dist_m = round(float(np.median(t)), 2)
        if not (float(g["min_depth_m"]) < rec.dist_m < float(g["max_depth_m"])):
            rec.note = "out_of_range"; out.append(rec); continue

        # --- 가림도 (분모에서 유리통과·배경 제외) ---
        # off = offsets.get(b.get("type_id", ""), offsets.get("_default", 0.0))
        off = offsets.get(b.get("type_id", ""))
        if off is None:
            off = offsets.get(f'_class:{b.get("class","")}')
        if off is None:
            off = offsets.get("_default", 0.0)
        off = float(off)
        res = depth[vv, uu] - t - off
        occ_m = res < -float(g["tol_occ"])
        on_m = (res >= -float(g["tol_occ"])) & (res <= float(g["surf_hi"]))
        den = int(occ_m.sum() + on_m.sum())
        if den < int(g["min_den_rays"]):
            rec.note = "few_valid_rays"; out.append(rec); continue
        rec.occl_ratio = round(float(occ_m.sum() / den), 4)
        # ===== GT 마스크: 가려진 actor 는 움직임/경로와 무관하게 전부 칠한다 =====
        mk = cfg["mask"]
        if int(occ_m.sum()) > 0 and rec.occl_ratio >= float(mk["occ_min"]):
            if str(mk.get("value", "binary")).lower() == "occl_ratio":
                val = float(rec.occl_ratio)
            else:
                val = 1.0
            val *= float(mk.get("class_weight", {}).get(cls, 1.0))
            rec.weight = round(float(np.clip(val, 0.0, 1.0)), 4)
        if rec.weight > 0.0:
            rec.note = "occluded"
            rec.pixels = _footprint(cw, K, C2W, r, near, depth, off, g, rd)
        else:
            rec.note = "visible"

        # ===== 평가용 진단 (TCP CARLA 평가 기준) — 마스크에는 영향 없음 =====
        _eval_risk(rec, b, cls, fut_idx, ego_track, lon_f, cfg, ego_hw=ego_hw)
        out.append(rec)
    return out


def _eval_risk(rec: "ActorRisk", b: Dict[str, Any], cls: str,
               fut_idx, ego_track, lon_f, cfg: Dict[str, Any],
               conflict_fallback=None, ego_hw: Optional[float] = None) -> None:
    """가림 + 정지 판정 + 미래 ego corridor 조우 -> rec.eval_risk / rec.eval_note.

    GT 마스크 정의가 아니라, 나중에 TCP 를 CARLA 에서 평가할 때 쓰는 기준값이다.
    eval_note: visible | static | no_conflict | below_w_min | risk
    """
    sp = actor_speed(b)
    rec.speed_mps = round(sp, 3) if sp is not None else None
    if rec.occl_ratio is None or rec.occl_ratio < float(cfg["risk"]["tau_vis"]):
        rec.eval_note = "visible"; return

    min_sp = float(cfg["future"]["min_actor_speed_mps"])
    seq = _track_actor(fut_idx, b.get("id"), bool(cfg["future"]["extrapolate_missing"]))

    # static 은 horizon 변위로 본다 ('지금 멈춰있더라도 곧 튀어나오는' 물체는 살린다)
    if min_sp > 0:
        pts = [np.asarray(p, dtype=float) for p in seq if p is not None]
        if len(pts) >= 2:
            p0 = pts[0][:2]
            rec.disp_m = round(float(max(np.linalg.norm(p[:2] - p0) for p in pts[1:])), 3)
            is_static = rec.disp_m < min_sp * float(cfg["future"]["horizon_s"])
        else:
            is_static = sp is not None and sp < min_sp
        if is_static:
            rec.eval_note = "static"; return

    rad = actor_radius(b)
    cf = conflict_time(ego_track, seq, rad, cfg, lon_f, ego_hw=ego_hw)
    if cf is None and conflict_fallback is not None:
        cf = conflict_fallback(ego_track, seq)
    if cf is None:
        rec.eval_note = "no_conflict"; return
    rec.tau_s = round(cf.tau_s, 3)
    rec.lat_m = round(cf.lat_m, 3)
    rec.lon_m = round(cf.lon_m, 3)
    rec.lat_entry_m = round(cf.lat_entry_m, 3)

    w, w_o, w_t, w_l = risk_weight(rec.occl_ratio, cf.tau_s, cf.lat_m, cls, rad, cfg,
                                   ego_hw=ego_hw)
    rec.w_occ, rec.w_time, rec.w_lat = round(w_o, 4), round(w_t, 4), round(w_l, 4)
    if w < float(cfg["risk"]["w_min"]):
        rec.eval_note = "below_w_min"; return
    rec.eval_risk = round(float(w), 4)
    rec.eval_note = "risk"


def _footprint(cw, K, C2W, r, near, depth, off, g, rd):
    """stride=1 로 OBB 에 맞는 픽셀을 다시 구한다. paint=occluded 면 가려진 픽셀만."""
    du, dv, dt = rays_obb(cw, K, C2W, r, 1, near)
    if str(rd["paint"]).lower() == "occluded":
        dres = depth[dv, du] - dt - off
        m = dres < -float(g["tol_occ"])
        if m.sum() >= int(g["min_rays"]):
            du, dv = du[m], dv[m]
    return (du, dv)


class ClipReader:
    """{clip}/anno, {clip}/camera/depth_front 를 지연 로딩 + FIFO 캐싱.

    순차 스캔이면 future(i) 의 21프레임 중 20개가 다음 프레임에서 재사용되어
    디스크 읽기는 프레임당 anno 1개로 수렴한다. depth 는 프레임당 1회만 쓰므로 캐시 안 함.
    """

    def __init__(self, clip: str, cfg: Dict[str, Any], cache: int = 64):
        self.clip, self.cfg = clip, cfg
        self.files = sorted(glob.glob(os.path.join(clip, cfg["io"]["anno_dir"], "*")))
        self._anno: Dict[int, Dict[str, Any]] = {}
        self._order: List[int] = []
        self._cache = cache

    def __len__(self) -> int:
        return len(self.files)

    def anno(self, i: int) -> Dict[str, Any]:
        if i not in self._anno:
            self._anno[i] = _load_json(self.files[i])
            self._order.append(i)
            while len(self._order) > self._cache:
                self._anno.pop(self._order.pop(0), None)
        return self._anno[i]

    def depth_path(self, i: int) -> str:
        return os.path.join(self.clip, self.cfg["io"]["depth_dir"], f"{i:05d}.png")

    def depth(self, i: int) -> np.ndarray:
        return load_depth(self.depth_path(i), float(self.cfg["geometry"]["depth_scale"]))

    def rgb_path(self, i: int, ext: str = "jpg") -> str:
        d = os.path.join(self.clip, self.cfg["io"]["rgb_dir"])
        for e in (ext, "jpg", "png", "jpeg"):
            p = os.path.join(d, f"{i:05d}.{e}")
            if os.path.exists(p):
                return p
        return os.path.join(d, f"{i:05d}.{ext}")

    def future(self, i: int) -> List[Dict[str, Any]]:
        n = int(round(float(self.cfg["future"]["horizon_s"])
                      * float(self.cfg["future"]["fps"]))) + 1
        return [self.anno(k) for k in range(i, min(i + n, len(self.files)))]


def generate_frame(reader: ClipReader, i: int,
                   offsets: Optional[Dict[str, float]] = None
                   ) -> Tuple[np.ndarray, List[ActorRisk]]:
    """클립의 프레임 i 에 대한 (mask, records). 7번 배치 스크립트의 단위 호출."""
    anno = reader.anno(i)
    depth = reader.depth(i)
    recs = frame_records(anno, reader.future(i), depth, reader.cfg, offsets)
    return build_mask(depth.shape[0], depth.shape[1], recs, reader.cfg), recs


def load_offsets(path: Optional[str]) -> Dict[str, float]:
    if path and os.path.exists(path):
        return json.load(open(path))
    return {}


# -------------------------------------------------------------- selftest ----

def _synthetic_scene(cfg: Dict[str, Any]):
    """데이터 없이 규약을 검증하기 위한 합성 장면.

    world == CARLA cam (x 전방). ego 8 m/s 로 +x 진행.
    - walker  : x=14, y=+2.0 에서 -y 로 2 m/s -> tau≈0.7 s 에 corridor 진입.
                depth 12 m 벽에 가려짐 (occl_ratio≈1)
    - vehicle : x=20, y=+6.0 정지, 자기 앞면이 그대로 보임 -> 위험 0
    """
    W = H = 256
    K = np.array([[200.0, 0, 127.5], [0, 200.0, 127.5], [0, 0, 1.0]])
    W2C = np.eye(4)
    fps = float(cfg["future"]["fps"])

    def corners(cx, cy, cz, hx, hy, hz):
        return [[cx + (hx if i & 4 else -hx), cy + (hy if i & 2 else -hy),
                 cz + (hz if i & 1 else -hz)] for i in range(8)]

    def frame(k):
        tt = k / fps
        return {
            "sensors": {"CAM_FRONT": {"intrinsic": K.tolist(), "world2cam": W2C.tolist()}},
            "bounding_boxes": [
                {"class": "ego_vehicle", "id": 0, "location": [8.0 * tt, 0.0, 0.0],
                 "rotation": [0.0, 0.0, 0.0], "extent": [2.4, 1.0, 0.8]},
                {"class": "walker", "id": 7, "type_id": "walker.pedestrian.0001",
                 "extent": [0.3, 0.3, 0.9], "speed": 2.0,
                 "world_cord": corners(14.0, 2.0 - 2.0 * tt, 0.9, 0.3, 0.3, 0.9)},
                {"class": "vehicle", "id": 9, "type_id": "vehicle.audi.tt",
                 "extent": [2.4, 1.0, 0.8], "speed": 0.0,
                 "world_cord": corners(20.0, 6.0, 0.8, 2.4, 1.0, 0.8)},
            ],
        }

    annos = [frame(k) for k in range(int(cfg["future"]["horizon_s"] * fps) + 2)]
    depth = np.full((H, W), 40.0)                       # 배경
    cv_ = np.array(annos[0]["bounding_boxes"][2]["world_cord"], float)
    rv = roi(cv_, K, W2C, W, H, 0.1)
    assert rv is not None
    vu, vv_, vt = rays_obb(cv_, K, np.linalg.inv(W2C), rv, 1, 0.1)
    depth[vv_, vu] = vt                                  # 정지 vehicle 실제 표면 depth (가림 0)
    cw = np.array(annos[0]["bounding_boxes"][1]["world_cord"], float)
    r = roi(cw, K, W2C, W, H, 0.1)
    assert r is not None
    depth[max(r[2] - 6, 0):r[3] + 7, max(r[0] - 6, 0):r[1] + 7] = 12.0   # walker 를 가리는 벽
    return annos, depth, r


def selftest() -> None:
    cfg = copy.deepcopy(DEFAULTS)
    annos, depth, r = _synthetic_scene(cfg)

    # 1) 기하 규약: 광축 레이든 가장자리 레이든 t == 앞면 z-depth
    K = np.array(annos[0]["sensors"]["CAM_FRONT"]["intrinsic"], float)
    cs = np.array([[10 + (1 if i & 4 else -1), (1 if i & 2 else -1), (1 if i & 1 else -1)]
                   for i in range(8)], float)
    rr = roi(cs, K, np.eye(4), 256, 256)
    uu, vv, t = rays_obb(cs, K, np.eye(4), rr, 1)
    m = (uu == 127) & (vv == 127)
    assert m.any() and abs(t[m][0] - 9.0) < 1e-6, "광축 t != 앞면 z-depth"
    e = (uu == uu.min()) & (vv == 127)
    assert abs(t[e][0] - 9.0) < 1e-6, "가장자리 t 가 z-depth 가 아님 (방향벡터 정규화 버그)"

    # 2) lat 샘플링 규약 — 첫 진입이 아니라 '가장 정면에 오는 순간' 으로 평가하는가
    #    ego 정지, actor 는 종방향 사정권 안에서 옆으로 가로질러 정중앙을 통과한다.
    ego_still = [(0.0, 0.0, 0.0)] * 21
    cross = [np.array([5.0, 3.0 - 2.0 * k / 10.0]) for k in range(21)]
    cf = conflict_time(ego_still, cross, 0.3, cfg, np.full(21, 8.0))
    assert cf is not None, "가로지르는 actor 를 놓쳤다"
    assert abs(cf.lat_entry_m) > 1.5, f"진입 시점 lat 기록 이상 {cf.lat_entry_m}"
    assert abs(cf.lat_m) < 0.15, f"최소 |lat| 이 아니라 진입 시점 lat 을 쓰고 있다 {cf.lat_m}"
    _, _, _, wl = risk_weight(1.0, cf.tau_s, cf.lat_m, "walker", 0.3, cfg)
    assert wl == 1.0, f"정면으로 돌진하는데 w_lat={wl}"
    #    가장자리만 스치는 actor 는 반대로 낮은 w_lat 을 받아야 한다
    graze = [np.array([5.0, 2.05]) for _ in range(21)]
    cg = conflict_time(ego_still, graze, 0.3, cfg, np.full(21, 8.0))
    assert cg is not None
    _, _, _, wg = risk_weight(1.0, cg.tau_s, cg.lat_m, "walker", 0.3, cfg)
    assert wg < 0.15, f"스치는 actor 의 w_lat 이 너무 높다 {wg}"

    # 3) 위험도 레코드
    recs = frame_records(annos[0], annos, depth, cfg)
    by = {x.id: x for x in recs}
    w7 = by[7]
    assert w7.occl_ratio is not None and w7.occl_ratio > 0.9, f"walker 가림도 {w7.occl_ratio}"
    assert w7.tau_s is not None and 0.3 < w7.tau_s < 1.8, f"walker tau {w7.tau_s}"
    assert w7.note == "occluded" and w7.weight == 1.0, f"가려진 walker 마스크 {w7.note} {w7.weight}"
    assert w7.eval_note == "risk" and w7.eval_risk > 0.2, f"walker 평가 위험도 {w7.eval_risk}"
    assert by[9].weight == 0.0 and by[9].note == "visible", \
        f"보이는 vehicle 이 칠해짐: {by[9].note}"
    assert by[9].eval_risk == 0.0

    # 4) 마스크 계약
    mask = build_mask(depth.shape[0], depth.shape[1], recs, cfg)
    assert mask.dtype == np.float32, mask.dtype
    assert mask.shape == depth.shape, (mask.shape, depth.shape)
    assert 0.0 <= mask.min() and mask.max() <= 1.0, (mask.min(), mask.max())
    cu, cv_ = (r[0] + r[1]) // 2, (r[2] + r[3]) // 2
    assert mask[cv_, cu] > 0.2, f"walker 중심 픽셀 값 {mask[cv_, cu]:.3f}"
    assert mask[10, 10] == 0.0, "배경이 0 이 아님"
    frac = float((mask > 0).mean())
    assert 0 < frac < 0.2, f"활성 픽셀 비율 이상 {frac:.3%}"

    # 5) keep_peak: 크기가 달라도 stamp 최대값 == w 인가
    big = [x for x in recs if x.weight > 0]
    assert len(big) == 1
    assert big and abs(mask.max() - big[0].weight) < 1e-5, \
        f"peak({mask.max():.4f}) != w({big[0].weight})"

    # 6) 파라미터 반응성
    cfg2 = _deep_merge(cfg, {"geometry": {"tol_occ": 100.0}})
    r2 = frame_records(annos[0], annos, depth, cfg2)
    assert {x.id: x for x in r2}[7].note == "visible", "tol_occ / tau_vis 게이트 미반영"
    assert build_mask(depth.shape[0], depth.shape[1], r2, cfg2).max() == 0.0
    # horizon 을 줄여 미래 조우가 사라져도 '가려진 물체' 이므로 마스크는 그대로 칠해진다.
    # 평가용 위험도만 0 이 된다.
    cfg3 = _deep_merge(cfg, {"future": {"horizon_s": 0.3}})
    r3 = frame_records(annos[0], annos[:5], depth, cfg3)
    m3 = build_mask(depth.shape[0], depth.shape[1], r3, cfg3)
    b3 = {x.id: x for x in r3}
    assert m3[cv_, cu] > 0.9, "미래 조우가 없다고 가려진 walker 가 빠짐"
    assert b3[7].eval_risk == 0.0 and b3[7].eval_note == "no_conflict", "horizon_s 가 평가에 미반영"

    print("selftest OK — t==z-depth / lat=최소값 규약 / 가림도 / tau / 위험도 / "
          "마스크(가려진 actor 전부) [0,1] float32 / keep_peak / 평가 위험도 분리\n"
          f"  walker  mask={w7.weight:.2f} eval_risk={w7.eval_risk:.3f}  tau={w7.tau_s:.2f}s  "
          f"lat={w7.lat_m:+.2f}m (진입시 {w7.lat_entry_m:+.2f}m)  활성픽셀 {frac:.2%}")


def _main() -> None:
    ap = argparse.ArgumentParser(description="occlusion GT 마스크 (미래 조회 + 위험도 가중치)")
    ap.add_argument("--config", default="configs/occlusion_mask.yaml")
    ap.add_argument("--clip", default=None)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--out", default=None, help=".npy 로 마스크 저장")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest or not a.clip:
        selftest()
        return

    cfg = load_config(a.config if os.path.exists(a.config) else None)
    reader = ClipReader(a.clip, cfg)
    offs = load_offsets(cfg["io"]["offsets_json"])
    mask, recs = generate_frame(reader, a.frame, offs)
    risky = [x for x in recs if x.weight > 0]
    print(f"frame {a.frame}: actor {len(recs)}개 | 가려짐(마스크) {len(risky)}개 | "
          f"평가위험 {sum(x.eval_risk > 0 for x in recs)}개 | "
          f"활성픽셀 {float((mask > 0).mean()):.2%} | max {mask.max():.3f}")
    for x in sorted(risky, key=lambda z: -z.weight)[:10]:
        print(f"  id={x.id} {x.cls:<7} d={x.dist_m:6.1f}m occ={x.occl_ratio:.2f} "
              f"eval={x.eval_note}:{x.eval_risk:.3f}")
    if a.out:
        np.save(a.out, mask)
        print(f"저장: {a.out}")


if __name__ == "__main__":
    _main()
