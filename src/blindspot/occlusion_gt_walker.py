#!/usr/bin/env python3
"""occlusion_gt_walker.py — occlusion_gt.py 수정본.

frame_records 의 가림도(occl_ratio) 판정을 **클래스별 예외 규칙**으로 바꾼다.
원본 src/blindspot/occlusion_gt.py 는 건드리지 않고, 이 모듈이 install() 로
occlusion_gt.frame_records 를 교체한다. 나머지(미래 조회, 위험도, 렌더링, 데이터
포맷)는 전부 원본을 그대로 쓴다.

──────────────────────────────────────────────────────────────────────────
왜 '사람' 을 예외로 두는가
──────────────────────────────────────────────────────────────────────────
가림도는 res = depth - t - off 로 판정한다.

    res < -tol_occ           -> 가림 (n_occ)
    -tol_occ <= res <= surf_hi -> 표면  (n_on)
    res > surf_hi            -> 유리 통과·배경 (분모에서 제외)
    occl_ratio = n_occ / (n_occ + n_on)

[차량] OBB 가 차체를 거의 꽉 채우므로 박스에 들어온 레이는 대부분 차체를 맞는다.
       surf_hi=1.2 는 앞유리를 통과한 레이를 걸러내기 위한 값이고 잘 동작한다.

[보행자] 세 가지가 동시에 틀어진다.
  (1) 박스 >> 몸통.  walker OBB 는 팔·다리를 감싸 상면 투영이 0.6 x 0.6 m 인데
      몸통 단면은 0.3 m 안팎이다. 박스 안 레이의 상당수가 몸통 옆을 스쳐 **배경**
      을 맞는다. 그 배경이 1.2 m 이내에 있으면(벽 앞, 차 옆, 인도 뒤 화단 등)
      surf_hi=1.2 에 걸려 **n_on 으로 계수된다.**  분모만 커지고 분자는 그대로라
      occl_ratio 가 실제보다 낮게 나온다  ->  tau_vis(0.30) 게이트에서
      "이미 보임(visible)" 으로 탈락  ->  **가장 중요한 보행자 사각지대가 GT 에서 사라진다.**
  (2) 다리 사이·머리 위 여백.  박스 하단 레이는 바로 뒤 노면을 맞는데 그 노면
      depth 는 t 와 비슷해 확실하게 '표면' 으로 계수된다. (1) 과 같은 방향의 오염.
  (3) 진입 게이트가 차량 크기 기준.  min_bbox_area_px=64 / min_rays=20 /
      min_den_rays=15 는 20 m 보행자(폭 6~8 px)를 too_small · too_few_rays 로
      떨어뜨린다. 정작 사각지대 위험이 큰 거리 구간이다.

이 모듈이 walker 에 적용하는 예외 (CLASS_GEOM_DEFAULTS)
  A. surf_hi 0.60 (+ 박스 기하에서 유도: min(0.60, 2*min(half_x,half_y)+0.25)).
     몸통 깊이를 넘는 레이는 배경으로 보고 분모에서 뺀다.  (1)(2) 해결.
  B. tol_occ 0.25. 보행자는 얇아 가림 판정 여유를 차량만큼 둘 이유가 없다.
  C. 몸통 창(torso window) : occl_ratio 를 ROI 의 u 중앙 60 %, v 15~65 % 레이로만
     계산한다.  **칠하는 픽셀(footprint)은 종전대로 OBB 전체다** — 마스크는 사람
     전체를 덮어야 하고, 창은 '판정' 에만 쓴다.
  D. 진입 게이트 완화 : min_bbox_area_px 24 / min_rays 10 / min_den_rays 8,
     대신 max_depth_m 40 으로 신뢰 못 할 원거리 보행자는 잘라낸다.

offset 자체(offsets.json)는 prototype/b2d_occ_walker.py 의 audit 이 만든다.
폴백 순서는 원본과 동일: type_id -> _class:{class} -> _default -> 0.0.

사용
----
   python -m src.blindspot.occlusion_gt_walker --selftest
   python scripts/gen_occlusion_masks_walker.py --data-root <B2D_ROOT> ...

configs/occlusion_mask.yaml 에서 geometry.class_overrides 로 덮어쓸 수 있다:

   geometry:
     class_overrides:
       walker:
         surf_hi: 0.5
         torso_window: [0.5, 0.15, 0.60]
"""
from __future__ import annotations

import argparse
import copy
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

try:  # 패키지로 임포트될 때
    from . import occlusion_gt as base
except ImportError:  # 스크립트로 직접 실행될 때
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.blindspot import occlusion_gt as base  # type: ignore

# 원본 구현을 임포트 시점에 붙잡아 둔다 (install() 이후에도 A/B 비교·복원이 가능하도록)
ORIG_FRAME_RECORDS = base.frame_records

ActorRisk = base.ActorRisk
ClipReader = base.ClipReader
load_config = base.load_config
load_offsets = base.load_offsets
build_mask = base.build_mask
generate_frame = base.generate_frame          # install() 후 walker 규칙으로 동작한다


# ------------------------------------------------- 클래스별 geometry 예외 ----

CLASS_GEOM_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "walker": {
        "tol_occ": 0.25,            # 얇은 몸통 — 가림 판정 여유를 줄인다
        "surf_hi": 0.60,            # 몸통 깊이 수준. 그 뒤는 배경 -> 분모 제외
        "surf_hi_from_box": True,   # min(surf_hi, 2*min(half_x,half_y)+0.25)
        "min_bbox_area_px": 24,     # 20~30 m 보행자를 살린다
        "min_rays": 10,
        "min_den_rays": 8,
        "max_depth_m": 40.0,        # 대신 원거리는 잘라낸다
        "torso_window": [0.60, 0.15, 0.65],   # (u 중앙 비율, v 시작, v 끝)
    },
}


def resolve_geom(cfg: Dict[str, Any], cls: str) -> Dict[str, Any]:
    """geometry <- CLASS_GEOM_DEFAULTS[cls] <- cfg.geometry.class_overrides[cls]"""
    g = dict(cfg["geometry"])
    g.setdefault("torso_window", None)
    g.setdefault("surf_hi_from_box", False)
    for src in (CLASS_GEOM_DEFAULTS.get(cls), (cfg["geometry"].get("class_overrides") or {}).get(cls)):
        if src:
            g.update(src)
    return g


def torso_rays(uu: np.ndarray, vv: np.ndarray, r, window, min_keep: int = 8):
    """판정에 쓸 레이만 남기는 불리언 마스크.

    window 가 None(차량)이면 ROI 전체 -> 원본과 완전히 동일하게 동작한다.
    창이 너무 좁아 표본이 안 남으면(아주 먼 보행자) ROI 전체로 되돌린다.
    """
    if not window:
        return np.ones(uu.size, bool)
    fu, v_lo, v_hi = float(window[0]), float(window[1]), float(window[2])
    u0, u1, v0, v1 = r[0], r[1], r[2], r[3]
    cu = 0.5 * (u0 + u1)
    wu = max((u1 - u0 + 1) * fu, 3.0)
    hv = (v1 - v0 + 1)
    m = ((uu >= cu - wu / 2) & (uu <= cu + wu / 2) &
         (vv >= v0 + hv * v_lo) & (vv <= v0 + hv * v_hi))
    return m if m.sum() >= min_keep else np.ones(uu.size, bool)


def effective_surf_hi(g: Dict[str, Any], half: np.ndarray) -> float:
    """배경 컷오프. walker 는 실제 박스 깊이를 넘지 않게 조인다."""
    hi = float(g["surf_hi"])
    if g.get("surf_hi_from_box"):
        hi = min(hi, 2.0 * float(min(half[0], half[1])) + 0.25)
    return hi


def pick_offset(offsets: Dict[str, float], b: Dict[str, Any]) -> float:
    """원본과 동일한 폴백 순서: type_id -> _class:{class} -> _default -> 0.0"""
    off = offsets.get(b.get("type_id", ""))
    if off is None:
        off = offsets.get(f'_class:{b.get("class", "")}')
    if off is None:
        off = offsets.get("_default", 0.0)
    return float(off)


# ------------------------------------------------------- frame_records ----

def frame_records(anno: Dict[str, Any], future_annos: Sequence[Dict[str, Any]],
                  depth: np.ndarray, cfg: Dict[str, Any],
                  offsets: Optional[Dict[str, float]] = None) -> List[ActorRisk]:
    """원본 frame_records 의 클래스 예외 버전.

    바뀐 곳은 '가림도 판정' 블록과 그 앞의 진입 게이트뿐이다. 미래 조회 · 위험도 ·
    칠할 픽셀은 원본 코드를 그대로 따른다. note 문자열도 원본과 같게 유지해
    기존 통계/리포트가 그대로 동작한다.
    """
    offsets = offsets or {}
    io_, rd = cfg["io"], cfg["render"]
    s = anno["sensors"][io_["sensor_key"]]
    K = np.array(s["intrinsic"], float)
    W2C = np.array(s["world2cam"], float)
    C2W = np.linalg.inv(W2C)
    Himg, Wimg = depth.shape
    near = float(cfg["geometry"]["near"])

    fps = float(cfg["future"]["fps"])
    n_fut = int(round(float(cfg["future"]["horizon_s"]) * fps)) + 1
    fut = list(future_annos)[:n_fut]
    ego_track = [base.ego_pose(a) for a in fut]
    fut_idx = base.future_index(fut)
    lon_f = base.lon_front_seq(ego_track, cfg, base.ego_half_length(anno, cfg))

    geom_cache: Dict[str, Dict[str, Any]] = {}

    out: List[ActorRisk] = []
    for b in anno.get("bounding_boxes", []) or []:
        cls = b.get("class")
        if cls not in io_["classes"] or "world_cord" not in b:
            continue

        # ★ 클래스별 예외 규칙 (없는 클래스는 원본 geometry 그대로)
        g = geom_cache.get(cls) or geom_cache.setdefault(cls, resolve_geom(cfg, cls))

        cw = np.array(b["world_cord"], float)
        rec = ActorRisk(id=b.get("id"), cls=cls, type_id=b.get("type_id", "?"),
                        dist_m=float("nan"), n_rays=0, area_px=0,
                        occl_ratio=None, tau_s=None, lat_m=None, lon_m=None)

        # --- 화면 안에 유효 크기로 잡히는가 ---
        r = base.roi(cw, K, W2C, Wimg, Himg, near)
        if r is None:
            rec.note = "out_of_view"; out.append(rec); continue
        area = (r[1] - r[0] + 1) * (r[3] - r[2] + 1)
        rec.area_px, rec.box, rec.truncated = int(area), (r[0], r[2], r[1], r[3]), r[4]
        if area < int(g["min_bbox_area_px"]):
            rec.note = "too_small"; out.append(rec); continue

        stride = max(1, int(np.ceil(np.sqrt(area / float(g["ray_budget"])))))
        uu, vv, t = base.rays_obb(cw, K, C2W, r, stride, near)
        rec.n_rays = int(uu.size)
        if uu.size < int(g["min_rays"]):
            rec.note = "too_few_rays"; out.append(rec); continue
        rec.dist_m = round(float(np.median(t)), 2)
        if not (float(g["min_depth_m"]) < rec.dist_m < float(g["max_depth_m"])):
            rec.note = "out_of_range"; out.append(rec); continue

        # --- 가림도 (분모에서 유리통과·배경 제외) ---
        off = pick_offset(offsets, b)
        _, _, half = base.box_frame(cw)
        surf_hi = effective_surf_hi(g, half)
        tol_occ = float(g["tol_occ"])

        # 판정 레이: walker 는 몸통 창만. 차량은 ROI 전체(원본과 동일).
        m_gate = torso_rays(uu, vv, r, g.get("torso_window"))
        gu, gv, gt = uu[m_gate], vv[m_gate], t[m_gate]

        res = depth[gv, gu] - gt - off
        occ_m = res < -tol_occ
        on_m = (res >= -tol_occ) & (res <= surf_hi)
        den = int(occ_m.sum() + on_m.sum())

        # 진단용 부가 필드 (dump-records 로 그대로 떨어진다)
        rec.n_gate_rays = int(gu.size)           # type: ignore[attr-defined]
        rec.off_used = round(off, 4)             # type: ignore[attr-defined]
        rec.surf_hi_used = round(surf_hi, 3)     # type: ignore[attr-defined]
        rec.n_bg_rays = int((res > surf_hi).sum())  # type: ignore[attr-defined]

        if den < int(g["min_den_rays"]):
            rec.note = "few_valid_rays"; out.append(rec); continue
        rec.occl_ratio = round(float(occ_m.sum() / den), 4)
        if rec.occl_ratio < float(cfg["risk"]["tau_vis"]):
            rec.note = "visible"; out.append(rec); continue

        sp = base.actor_speed(b)
        rec.speed_mps = round(sp, 3) if sp is not None else None
        min_sp = float(cfg["future"]["min_actor_speed_mps"])

        # --- 미래 조회 ---
        seq = base._track_actor(fut_idx, b.get("id"),
                                bool(cfg["future"]["extrapolate_missing"]))

        # static 은 horizon 변위로 본다 (원본 규약 유지).
        if min_sp > 0:
            pts = [np.asarray(p, dtype=float) for p in seq if p is not None]
            if len(pts) >= 2:
                p0 = pts[0][:2]
                rec.disp_m = round(float(max(np.linalg.norm(p[:2] - p0) for p in pts[1:])), 3)
                is_static = rec.disp_m < min_sp * float(cfg["future"]["horizon_s"])
            else:
                is_static = sp is not None and sp < min_sp
            if is_static:
                rec.note = "static"; out.append(rec); continue

        rad = base.actor_radius(b)
        cf = base.conflict_time(ego_track, seq, rad, cfg, lon_f)
        if cf is None:
            rec.note = "no_conflict"; out.append(rec); continue
        rec.tau_s = round(cf.tau_s, 3)
        rec.lat_m = round(cf.lat_m, 3)
        rec.lon_m = round(cf.lon_m, 3)
        rec.lat_entry_m = round(cf.lat_entry_m, 3)

        w, w_o, w_t, w_l = base.risk_weight(rec.occl_ratio, cf.tau_s, cf.lat_m, cls, rad, cfg)
        rec.w_occ, rec.w_time, rec.w_lat = round(w_o, 4), round(w_t, 4), round(w_l, 4)
        if w < float(cfg["risk"]["w_min"]):
            rec.note = "below_w_min"; out.append(rec); continue
        rec.weight = round(float(w), 4)
        rec.note = "risk"

        # --- 칠할 픽셀 ---
        # ★ 몸통 창은 '판정' 에만 쓴다. footprint 는 OBB 전체여야 사람 전체가 칠해진다.
        du, dv, dt = base.rays_obb(cw, K, C2W, r, 1, near)
        if str(rd["paint"]).lower() == "occluded":
            dres = depth[dv, du] - dt - off
            m = dres < -tol_occ
            if m.sum() >= int(g["min_rays"]):
                du, dv = du[m], dv[m]
        rec.pixels = (du, dv)
        out.append(rec)
    return out


# ------------------------------------------------------------- install ----

_INSTALLED = False


def install() -> None:
    """occlusion_gt.frame_records 를 클래스 예외 버전으로 교체한다.

    base.generate_frame 이 모듈 전역으로 frame_records 를 찾으므로, 이 한 줄이면
    generate_frame / gen_occlusion_masks 경로 전체가 walker 규칙을 쓴다.
    (spawn 방식 멀티프로세싱에서도 워커가 이 모듈을 다시 임포트하며 재적용된다.)
    """
    global _INSTALLED
    base.frame_records = frame_records
    _INSTALLED = True


def uninstall() -> None:
    """원본 frame_records 로 되돌린다 (A/B 비교용)."""
    global _INSTALLED
    base.frame_records = ORIG_FRAME_RECORDS
    _INSTALLED = False


# ------------------------------------------------------------ selftest ----

def selftest() -> None:
    cfg = copy.deepcopy(base.DEFAULTS)
    annos, depth, r = base._synthetic_scene(cfg)

    # 1) 클래스 예외가 실제로 갈리는가
    gv = resolve_geom(cfg, "vehicle")
    gw = resolve_geom(cfg, "walker")
    assert gv["surf_hi"] == cfg["geometry"]["surf_hi"] and gv.get("torso_window") is None, \
        "차량 geometry 가 바뀌었다 — 수정본이 차량 동작을 건드리면 안 된다"
    assert gw["surf_hi"] < gv["surf_hi"] and gw["tol_occ"] < gv["tol_occ"]
    assert gw["min_bbox_area_px"] < gv["min_bbox_area_px"]
    assert effective_surf_hi(gw, np.array([0.30, 0.30, 0.90])) == 0.60
    assert abs(effective_surf_hi(gw, np.array([0.15, 0.15, 0.90])) - 0.55) < 1e-9, \
        "얇은 박스는 배경 컷오프가 더 좁아져야 한다"
    assert effective_surf_hi(gv, np.array([2.4, 1.0, 0.8])) == cfg["geometry"]["surf_hi"]

    # 2) yaml 오버라이드가 먹히는가
    cfg_ov = base._deep_merge(cfg, {"geometry": {"class_overrides": {"walker": {"surf_hi": 0.4}}}})
    assert resolve_geom(cfg_ov, "walker")["surf_hi"] == 0.4, "class_overrides 미반영"

    # 3) 몸통 창: 차량은 전체, walker 는 중앙만
    uu, vv, _ = base.rays_obb(np.array(annos[0]["bounding_boxes"][1]["world_cord"], float),
                              np.array(annos[0]["sensors"]["CAM_FRONT"]["intrinsic"], float),
                              np.eye(4), r, 1, 0.1)
    assert torso_rays(uu, vv, r, None).all(), "차량은 ROI 전체를 써야 한다"
    mt = torso_rays(uu, vv, r, gw["torso_window"])
    assert 0 < mt.sum() < uu.size, "walker 몸통 창이 ROI 를 줄이지 못했다"
    assert abs(float(uu[mt].mean()) - 0.5 * (r[0] + r[1])) < 1.0, "몸통 창이 중앙이 아니다"

    # 4) 원본과 같은 장면에서 결과가 퇴보하지 않는가
    recs_b = ORIG_FRAME_RECORDS(annos[0], annos, depth, cfg)
    recs_w = frame_records(annos[0], annos, depth, cfg)
    by_b = {x.id: x for x in recs_b}
    by_w = {x.id: x for x in recs_w}
    assert by_w[7].occl_ratio is not None and by_w[7].occl_ratio > 0.9, \
        f"walker 가림도 {by_w[7].occl_ratio}"
    assert by_w[7].weight >= by_b[7].weight - 1e-6, "walker 위험도가 오히려 낮아졌다"
    assert by_w[9].note == by_b[9].note and by_w[9].weight == by_b[9].weight, \
        f"차량 결과가 달라졌다: {by_b[9].note} -> {by_w[9].note}"

    # 5) footprint 는 OBB 전체 (몸통 창으로 좁아지면 안 된다) — 원본과 픽셀이 동일해야 한다
    du, dv = by_w[7].pixels
    bu, bv = by_b[7].pixels
    assert np.array_equal(du, bu) and np.array_equal(dv, bv), \
        "칠하는 픽셀이 원본과 달라졌다 (몸통 창이 footprint 까지 좁혔다)"
    mtw = torso_rays(du, dv, r, gw["torso_window"])
    assert mtw.sum() < du.size, "판정 창과 footprint 가 구분되지 않는다 (전제 확인)"

    # 6) 배경 오염 시나리오 — 이 수정본의 핵심.
    #    walker 뒤 1.0 m 에 벽이 있고 몸통 옆 레이가 그 벽을 맞는 상황.
    #    surf_hi=1.2(원본)면 그 레이들이 n_on 으로 계수돼 occl_ratio 가 희석된다.
    d2 = depth.copy()
    d2[max(r[2] - 6, 0):r[3] + 7, max(r[0] - 6, 0):r[1] + 7] = 40.0     # 벽 제거
    cw7 = np.array(annos[0]["bounding_boxes"][1]["world_cord"], float)
    K7 = np.array(annos[0]["sensors"]["CAM_FRONT"]["intrinsic"], float)
    uu7, vv7, t7 = base.rays_obb(cw7, K7, np.eye(4), r, 1, 0.1)
    cu = 0.5 * (r[0] + r[1])
    body = np.abs(uu7 - cu) <= (r[1] - r[0] + 1) * 0.25              # 몸통 기둥
    d2[vv7[body], uu7[body]] = t7[body] - 2.0                         # 몸통은 가려짐
    d2[vv7[~body], uu7[~body]] = t7[~body] + 1.0                      # 옆은 1 m 뒤 벽
    rb = {x.id: x for x in ORIG_FRAME_RECORDS(annos[0], annos, d2, cfg)}[7]
    rw = {x.id: x for x in frame_records(annos[0], annos, d2, cfg)}[7]
    assert rb.occl_ratio is not None and rw.occl_ratio is not None
    assert rw.occl_ratio > rb.occl_ratio + 0.2, \
        f"배경 레이를 분모에서 못 뺐다 (원본 {rb.occl_ratio} / 수정본 {rw.occl_ratio})"
    assert rw.occl_ratio > 0.9, f"몸통이 전부 가려졌는데 {rw.occl_ratio}"

    # 7) install() 후 generate_frame 경로가 실제로 교체되는가
    install()
    assert base.frame_records is frame_records
    m = base.build_mask(depth.shape[0], depth.shape[1],
                        base.frame_records(annos[0], annos, depth, cfg), cfg)
    assert m.dtype == np.float32 and 0.0 <= m.min() and m.max() <= 1.0
    assert m[(r[2] + r[3]) // 2, (r[0] + r[1]) // 2] > 0.2, "walker 중심 픽셀이 비었다"
    uninstall()
    assert base.frame_records is ORIG_FRAME_RECORDS, "uninstall() 로 복원되지 않았다"
    install()

    print("selftest OK — 클래스 예외 분기 / yaml 오버라이드 / 몸통 창 / 차량 무영향 /"
          " footprint 보존 / 배경 분모 제외 / install()\n"
          f"  walker  occl={by_w[7].occl_ratio:.3f} w={by_w[7].weight:.3f}"
          f"  (배경오염 장면: 원본 {rb.occl_ratio:.3f} -> 수정본 {rw.occl_ratio:.3f})")


def _main() -> None:
    ap = argparse.ArgumentParser(description="occlusion GT (walker 예외 규칙 적용)")
    ap.add_argument("--config", default="configs/occlusion_mask.yaml")
    ap.add_argument("--clip", default=None)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--out", default=None, help=".npy 로 마스크 저장")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest or not a.clip:
        selftest(); return

    install()
    cfg = base.load_config(a.config if os.path.exists(a.config) else None)
    reader = base.ClipReader(a.clip, cfg)
    offs = base.load_offsets(cfg["io"]["offsets_json"])
    mask, recs = base.generate_frame(reader, a.frame, offs)
    risky = [x for x in recs if x.weight > 0]
    print(f"frame {a.frame}: actor {len(recs)}개 | 위험 {len(risky)}개 | "
          f"활성픽셀 {float((mask > 0).mean()):.2%} | max {mask.max():.3f}")
    for x in sorted(risky, key=lambda z: -z.weight)[:10]:
        print(f"  id={x.id} {x.cls:<7} d={x.dist_m:6.1f}m occ={x.occl_ratio:.2f} "
              f"tau={x.tau_s:.2f}s lat={x.lat_m:+.2f}m w={x.weight:.3f}")
    if a.out:
        np.save(a.out, mask); print(f"저장: {a.out}")


if __name__ == "__main__":
    _main()
