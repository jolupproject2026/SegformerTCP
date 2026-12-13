# Occlusion Risk Mask 정의 명세

이 문서는 `occlusion_mask_dataset`의 GT(`gt_mask`)가 **무엇을 의미하고 어떻게 계산되는지**를 정의한다. 데이터 파일 포맷·정렬 규약은 `docs/data_format.md`가 담당하며, 이 문서는 그 `gt_mask` 채널의 **값의 정의**만 다룬다.

배치 생성기는 `scripts/gen_occlusion_masks.py`이고, 프레임 단위 계산의 실체는 `src/blindspot/occlusion_gt_walker.py`의 `generate_frame()`이다. `gen_occlusion_masks.py`는 Bench2Drive 클립을 순회하며 프레임마다 `generate_frame()`을 호출하고, 결과 `gt_mask`(+`rgb`, `frame_id` 등)를 `.npz` 학습 샘플로 저장한다(`docs/data_format.md` 2절 규약).

> 파이프라인 상태 요약: 아래 정의와 생성기는 **Bench2Drive-mini**로 end-to-end 검사를 마쳤다. 다만 mini는 보행자(walker) 표본이 극히 적어 표면 오프셋(offset)이 통계적으로 불안정하다. 실제 학습은 base(full) dataset으로 확장하고, **학습 직전 오프셋 재보정**을 거쳐야 한다. 근거와 절차는 6절에 정리했다.

---

## 1. 한 줄 정의

`gt_mask`는 다음 질문에 대한 `[0, 1]` 마스크다.

> "지금 (일부라도) 가려진 vehicle/walker가 **현재 프레임 화면의 어디에** 있는가."

- **대상**: 화면 안에 있고, 가시거리(`geometry.max_depth_m`; 화창한 날 평지 기준) 이내이며, 가림도 `occl_ratio ≥ mask.occ_min`(기본 0.05, depth/offset 노이즈 바닥)인 모든 actor. **정지·주차 여부, ego 경로 진입 여부, 진입 시각과 무관하게 전부 칠한다.**
- **값**: `mask.value = binary`(기본)이면 가려진 actor 모두 1.0(동일하게 주의). `occl_ratio`로 바꾸면 가려진 비율을 값으로 쓴다.
- **위치(footprint)**: 현재 프레임에서 그 actor의 OBB가 차지하는 픽셀.
- **범위/형식**: `float32`, shape `H x W`, range `[0, 1]`.

```text
mask(t) = max_a ( v_a · stamp_a )   # v_a = 1.0 (가려짐) 또는 occl_ratio, 보이는 actor 는 0
```

> **평가 기준과의 분리**: 3절의 위험도 `w_a`(정지 판정, ego corridor 조우, `w_time`, `w_lat`)는 **마스크 정의가 아니다.** 최종적으로 TCP를 CARLA에서 주행시킬 때의 평가 기준이며, 생성기는 이를 actor 레코드의 `eval_risk` / `eval_note`(`visible|static|no_conflict|below_w_min|risk`)로만 기록한다(`--dump-records`). 레코드의 `weight` / `note`(`occluded|visible|...`)가 마스크 값이다.

---

## 2. 입력과 산출 위치 (`gen_occlusion_masks.py`)

| 구분 | 내용 |
| --- | --- |
| 입력(프레임별) | 전방 RGB, 전방 depth(`z-depth`), 현재+미래 H초 anno(3D bbox·ego pose), 차종별 표면 오프셋 `offsets.json` |
| 계산 단위 | `generate_frame(reader, i, offsets)` → `frame_records(...)`로 actor별 위험도 산출 후 `build_mask(...)`로 픽셀 합성 |
| 출력 | `gt_mask`(`float32 HxW [0,1]`)를 포함한 `.npz` 샘플 + `manifests/`(jsonl, summary.json) |
| 파라미터 | `configs/occlusion_mask.yaml`(코드의 `DEFAULTS`와 deep-merge) |

`gen_occlusion_masks.py`는 정의 자체를 바꾸지 않는다. 클립→split 분할(클립 단위, temporal leakage 방지), '안전한 상황'(마스크 전부 0) 프레임의 비율 샘플링(`--neg-ratio`), 클립 끝 horizon 구간 제외(`--keep-tail`), 이어하기/오버레이 같은 **배치 정책**만 담당한다. 마스크 값의 의미는 전적으로 `occlusion_gt_walker.py`에 있다.

---

## 3. actor별 위험도 `w_a` — 평가용 (마스크에는 쓰지 않음)

> 이 절의 값은 `eval_risk`로만 기록된다. 아래 "마스크에 기여하지 않는다"는 표현은 구버전 정의 기준이며, 현재는 평가 위험도가 0이 된다는 뜻이다.

각 actor의 위험도는 네 항의 곱이며 `[0, 1]`로 클리핑된다.

```text
w_a = w_occ · w_time · w_lat · w_class
```

세 개의 게이트(`tau_vis`, `static`, `w_min`)를 통과하지 못한 actor는 마스크에 기여하지 않는다(위험도 0). 각 항의 정의는 다음과 같다.

### 3.1 가림도 `w_occ` — "지금 얼마나 가려져 있는가"

actor의 OBB(3D bounding box)를 향해 ROI 픽셀에서 레이를 쏘고, 각 레이의 OBB 앞면 파라미터 `t`와 그 픽셀의 depth를 비교한다.

- **좌표 규약(절대 변경 금지)**: CARLA depth는 카메라 평면 기준 `z-depth`이고, 레이 방향벡터는 전방 성분이 1이므로 레이 파라미터 `t == z-depth`이다. 방향벡터를 정규화하면 안 된다.
- **표면 잔차**: `res = depth - t - off`. 여기서 `off`는 OBB 앞면과 실제 mesh 표면 사이의 간극을 메우는 **차종별 표면 오프셋**이다(5절).
- **레이 분류**:
  - 가려짐: `res < -tol_occ` (표면보다 앞에 다른 물체가 있음)
  - 표면 위: `-tol_occ ≤ res ≤ surf_hi`
  - 통과/배경: `res > surf_hi` → 유리 통과·배경으로 보고 **분모에서 제외**
- **가림도**: `occl_ratio = n_occ / (n_occ + n_on)` (분모가 `min_den_rays` 미만이면 계산 불가로 스킵)
- **가시 게이트**: `occl_ratio < tau_vis`이면 "이미 보이는 물체"로 간주하고 제외(`note = visible`).
- **가중치**: 게이트를 넘긴 뒤 `tau_vis`~`1.0` 구간을 선형으로 펴서

  ```text
  w_occ = clip( (occl_ratio − tau_vis) / (1 − tau_vis), 0, 1 ) ** occ_gamma
  ```

### 3.2 미래 조우 `w_time`, `w_lat` — "언제, 얼마나 정면으로 오는가"

현재 프레임의 ego pose를 기준으로, 미래 H초 동안 매 시각 `k`마다 actor를 종(lon)·횡(lat)으로 분해해 ego corridor 안에 들어오는지 본다(공간-시간 동시 판정이라 '지나간 자리를 나중에 지나가는' 가짜 충돌을 잡지 않는다).

- **corridor 정의**
  - 종방향(`dynamic`): `lon_front = 반길이 + v·t_react + v²/(2·μ·g) + margin`을 `[lon_front_min, lon_front_max]`로 클리핑. 매 미래 시각의 ego 속도 `v`(ego_track 유한차분)로 계산하므로, 정지 시 좁아지고 고속 시 넓어진다. 후방은 `lon_back` 상수.
  - 횡방향: 게이트 반폭 `d_lat`에 actor 반경을 가산(`use_actor_extent`).
- **`tau`(최초 진입 시각)**: corridor 조건을 만족하는 **가장 이른** `k`. "언제 닥치는가."
- **`lat`(최소 횡거리)**: 조우 구간 전체에서 `|lat|`이 **최소**인 순간의 부호 있는 `lat`. "얼마나 정면으로 오는가."
  - 규약: `tau`와 `lat`은 **서로 다른 시각**에서 뽑는다. 옆에서 다가오는 물체는 최초 진입 순간이 정의상 `|lat|`이 가장 큰 순간이라, 그 값을 쓰면 정중앙으로 돌진하는 actor가 오히려 가장 낮은 횡방향 가중치를 받게 된다.
- **시간 가중치**
  - `linear`: `w_time = clip(1 − tau / H, 0, 1)`
  - `exp`: `w_time = exp(−tau / time_tau_s)`
- **횡 가중치**(코어 안 1.0, 게이트 경계 0.0으로 선형 감쇠). `core = ego_half_width + r`, `outer = d_lat + r`:

  ```text
  |lat| ≤ core           → w_lat = 1.0
  core < |lat| < outer   → w_lat = 1 − (|lat| − core) / (outer − core)
  |lat| ≥ outer          → w_lat = 0.0
  ```

- **정적(static) 판정**: 순간 속도가 아니라 horizon 변위로 본다. 미래 구간 최대 이동거리가 `min_actor_speed_mps · horizon_s`(기본 0.3×2.0 = 0.6 m) 미만이면 정지 물체(주차 차량 등)로 보고 제외한다. "지금 멈춰 있어도 곧 튀어나오는" 물체는 살린다.

### 3.3 클래스 가중치 `w_class`

`class_weight`에서 actor 클래스별 배수를 곱한다(현재 `vehicle: 1.0`, `walker: 1.0`).

### 3.4 최종 게이트

`w_a < w_min`이면 버린다(`note = below_w_min`). 통과하면 `note = risk`로 마킹되어 마스크에 스탬핑된다.

---

## 4. actor → 픽셀 마스크 합성 (`build_mask`)

가려진 actor의 현재 프레임 footprint 픽셀을 다음 순서로 마스크에 찍는다.

```text
stamp(1픽셀) → dilate(dilate_px) → blur(blur_sigma_px) → keep_peak 정규화 → × v_a → 전역 max 합성
```

- **`keep_peak` 정규화**: blur 뒤 stamp의 최댓값으로 나눠 피크를 1로 되돌린다(값 = `v_a`). 나누지 않으면 마스크 값이 `위험도 × 크기`가 되어, 모델이 "작고 먼 물체 = 덜 위험"이라는 잘못된 상관을 학습한다. 나누면 **값 = 위험도**, **면적 = 물체 크기**로 두 축이 분리된다.
- **전역 max 합성**: 여러 actor가 겹치는 픽셀은 합이 아니라 최댓값을 취해 `[0, 1]`을 유지한다.

칠할 픽셀 집합은 `render.paint`로 결정한다(`all`=OBB에 맞은 전 픽셀, `occluded`=가려진 픽셀만).

---

## 5. 표면 오프셋 `offsets.json`

### 5.1 역할

`off`는 3.1의 `res = depth − t − off`에 직접 들어가 가림 판정 기준면을 정한다. OBB 앞면(`t`)은 실제로 보이는 차체/사람 표면보다 약간 앞에 있으므로, 이 간극을 보정하지 않으면 표면 픽셀이 통째로 "가려짐" 또는 "통과"로 오분류된다. 즉 **오프셋이 틀리면 `occl_ratio`가 계통적으로 편향되고, 그 편향이 `w_occ` → 위험도 → GT 마스크 전체로 전파된다.**

actor마다 오프셋을 고르는 폴백 순서는 다음과 같다.

```text
1. offsets[type_id]          # 차종별 (예: vehicle.audi.tt, walker.pedestrian.0007)
2. offsets["_class:{class}"] # 클래스 폴백 (_class:vehicle, _class:walker)
3. offsets["_default"]       # 전역 기본값
4. 0.0                       # 위 어느 것도 없을 때
```

### 5.2 보정(calibration) 방법

오프셋은 [`GT/b2d_occ.py`](../GT/b2d_occ.py)의 **audit** 모드가 산출한다.

- 가림이 거의 없는 깨끗한 박스만 사용한다(잔차 하한을 넘는 픽셀 비율이 높은 박스는 보정 오염으로 제외).
- 표면 클러스터(core) 잔차의 **중앙값**을 오프셋으로 삼는다.
- `type_id`별로 표본 `n ≥ 8`이면 차종별 오프셋을, 클래스별로 `n ≥ 8`이면 클래스 폴백 오프셋을 기록한다. IQR을 함께 출력해 분포의 폭(안정성)을 확인한다.
- Theil–Sen 회귀로 거리비례 성분(SCALE)을 점검한다(현재 `SCALE = 1.0` 확정).

결과 `offsets.json`을 `configs/occlusion_mask.yaml`의 `io.offsets_json`이 가리키고, `gen_occlusion_masks.py`가 생성 시점에 읽어 쓴다.

---

## 6. mini dataset의 한계와 base 확장 · 학습 직전 재보정

### 6.1 검사 완료 사항

정의(3~4절)와 생성기(`gen_occlusion_masks.py`)는 **Bench2Drive-mini**로 파이프라인 전 구간을 확인했다(클립 탐색 → split 분할 → `generate_frame` → `.npz` 저장 → `manifests/summary.json` 집계까지 오류 없이 동작). 즉 코드 경로·데이터 규약·좌표 규약은 검증되었다.

### 6.2 문제: 보행자 표본 부족 → walker 오프셋 불안정

mini는 규모가 작아 **보행자(walker) 표본이 극히 적다.** 그 결과 walker 오프셋이 표본·클립 구성에 따라 크게 흔들리거나 아예 산출되지 않는다. 저장소의 현재 산출물이 이를 그대로 보여준다.

- 프레임 레코드 표본에서 actor 클래스 분포가 **vehicle ≈ 2,965 : walker ≈ 2**로, 보행자가 사실상 없다.
- 현재 `offsets.json`에는 보행자 항목이 단 하나(`walker.pedestrian.0007`)뿐이고, 클래스 폴백 `_class:walker` 값이 그 단일 차종 값과 **완전히 동일**하다. 즉 모든 보행자가 사실상 **하나의 표본에서 나온 오프셋**을 공유한다.
- 반면 앞선 다중 클립 산출물([`offsetsFromAllClips.json`](../_truncated/gt/artifacts/offsetsFromAllClips.json))에는 `walker` 항목이 **아예 없다.** 포함 클립이 조금만 달라져도 보행자 오프셋이 존재↔소멸을 오간다는 뜻으로, 통계적 불안정을 직접 보여준다.

보정 단계는 "가림이 거의 없는 깨끗한 박스"만 쓰고 보행자는 얇고 작아 자주 걸러지므로, 원 actor 수보다도 **유효 보정 표본이 더 줄어든다.** 게다가 보행자는 blind-spot 위험의 핵심 케이스(`DynamicObjectCrossing` 등)라, walker 오프셋 편향은 곧 가장 중요한 GT 품질 저하로 이어진다.

### 6.3 결론 — 학습 전 필수 절차

1. 학습 데이터셋은 **base(full) Bench2Drive**로 확장한다. 특히 보행자가 풍부한 시나리오(`DynamicObjectCrossing`, `VehicleTurningRoute` 등)를 충분히 포함한다.
2. **학습 직전에 오프셋을 재보정한다.** base 클립으로 `GT/b2d_occ.py`의 audit을 다시 돌려 `offsets.json`을 갱신하고, `_class:walker`(및 개별 보행자 차종) 오프셋이 **충분한 `n`과 좁은 IQR**을 갖는지 확인한다.
3. 재보정된 `offsets.json`으로 `gen_occlusion_masks.py`를 실행해 학습 데이터셋을 생성한다.
4. 생성 후 검증: 오버레이(`--overlay-every`)로 정렬·가림 판정을 눈으로 확인하고, 보행자 프레임의 `occl_ratio`/활성 픽셀 비율 분포가 정상 범위인지 점검한다.

요약하면, **mini는 파이프라인 검증용으로 충분하지만 오프셋 보정용으로는 부족하다.** 오프셋(특히 보행자)은 base dataset으로 확장해 학습 직전에 다시 보정하는 것을 전제로 한다.

---

## 7. 파라미터 요약

마스크 값의 의미를 정의하는 핵심 파라미터(`configs/occlusion_mask.yaml`).

| 키 | 기본값 | 의미 |
| --- | --- | --- |
| `mask.occ_min` | 0.05 | 이 가림도 이상이면 마스크에 칠함 (가려진 actor 전부) |
| `mask.value` | binary | 마스크 값: binary(1.0) / occl_ratio |
| `geometry.tol_occ` | 0.35 | `res < −tol_occ` → 그 레이는 '가려짐' |
| `geometry.surf_hi` | 1.2 | `res > surf_hi` → 유리 통과·배경 → 분모에서 제외 |
| `geometry.min_den_rays` | 15 | `n_occ + n_on` 하한. 미달 시 `occl_ratio` 계산 불가 |
| `future.horizon_s` | 2.0 | 미래 조회 구간 H(초) |
| `future.lat_margin_m` | 0.7 | 횡방향 게이트 반폭 `d_lat` = ego 반폭(anno `extent[1]`) + 이 여유 |
| `future.lon_front_mode` | dynamic | 종방향 판정 거리(제동거리 기반 동적/고정) |
| `future.min_actor_speed_mps` | 0.3 | horizon 변위 기준 정지 물체 제외 임계 |
| `risk.tau_vis` | 0.30 | `occl_ratio`가 이 값 미만이면 '이미 보임' → 제외 |
| `risk.occ_gamma` | 1.0 | `w_occ` 지수(>1이면 강한 가림만 강조) |
| `risk.time_mode` | linear | `w_time` 감쇠 방식(linear/exp) |
| `risk.w_min` | 0.05 | 이보다 작은 위험도는 0으로 버림 |
| `risk.class_weight` | vehicle/walker 1.0 | 클래스별 위험도 배수 |
| `render.keep_peak` | true | blur 후 피크를 1로 재정규화(값·크기 분리) |
| `io.offsets_json` | offsets.json | 차종별 표면 오프셋(audit 산출물) |

---

## 8. 관련 파일

| 파일 | 역할 |
| --- | --- |
| `scripts/gen_occlusion_masks.py` | Bench2Drive 클립 → `.npz` 데이터셋 배치 생성(분할·샘플링 정책) |
| `src/blindspot/occlusion_gt_walker.py` | 마스크 정의의 실체(`generate_frame`, `frame_records`, `risk_weight`, `build_mask`) |
| `GT/b2d_occ.py` | 표면 오프셋 보정(audit) 및 가림도 규약의 원형 |
| `configs/occlusion_mask.yaml` | 모든 파라미터(코드 `DEFAULTS`와 deep-merge) |
| `offsets.json` | 차종/클래스별 표면 오프셋 |
| `docs/data_format.md` | `.npz` 키·shape·정렬 등 데이터 포맷 규약 |
