# 과거 실험 자료를 보관한 이유

GT 마스크를 설계하면서 검토한 코드와 중간 산출물, SegFormer와 TCP를 결합한 초기 데모를 보관합니다.

## 초기 가림 판정

### `separateHis.py`

Bench2Drive base 데이터셋에서 보행자, 각 차종 별 크기 파악 및 히스토그램으로 파악하려 작성한 파일.
GT 마스크 생성 과정에서 어느 정도 가려져야 "가려진 물체"인지 그 판단 기준을 설정하기 위해 사용했던 파일이며 학습 과정에서 필요하지 않음.

보관된 버전은 차량을 대상으로 깊이 차이를 보정하고, Lincoln MKZ 2017과 2020의 거리 구간별 표본 수를 각각 출력합니다.

## GT 표면 보정 코드

| 파일 | 보관한 이유 |
| --- | --- |
| `gt/calibration/b2d_depth.py` | 실제 영상의 깊이 픽셀값을 미터로 읽는 여러 방식을 실험한 기록입니다. |
| `gt/calibration/b2d_probe.py` | 깊이 이미지의 채널과 자료형을 조사하고, 여러 디코딩 방식의 오차를 비교한 기록입니다. |
| `gt/calibration/b2d_scale.py` | 거리가 멀어질수록 오차가 커지는지 확인해 깊이 배율과 표면 보정값을 정할 때 참고했습니다. |
| `gt/calibration/b2d_separateHis.py` | 루트의 `separateHis.py`와 같은 내용이며, 차종별 표본 분포와 표면 보정을 비교한 코드로 분류했습니다. |

## GT 진단 및 생성 코드

| 파일 | 보관한 이유 |
| --- | --- |
| `gt/diagnostics/b2d_final.py` | 3D 박스의 축 순서와 깊이 배율을 확인하고 화면에 투영해 본 초기 검증 코드입니다. |
| `gt/diagnostics/b2d_mat.py` | 카메라 변환 행렬과 역행렬을 비교해 위치와 좌표계 설정을 점검했습니다. |
| `gt/diagnostics/b2d_overlay.py` | 광선과 3D 박스의 교차로 구한 가림 판정을 영상 위에 겹쳐 확인했습니다. |
| `gt/diagnostics/b2d_scan.py` | 클립별 차량·보행자 수를 조사하고 상세 검증에 쓸 클립을 고르는 데 사용했습니다. |
| `gt/diagnostics/b2d_verify.py` | 지면을 역투영하고 프레임별 가시성 분포를 계산해 깊이 영상과 박스의 정렬을 점검했습니다. |
| `gt/diagnostics/b2d_walker_scan.py` | 보행자 표면 보정에 적합한 클립과 보행자가 자차 경로에 진입하는 클립을 주석으로 찾아본 실험입니다. |
| `gt/diagnostics/diag_walker_gt.py` | 보행자가 마스크나 위험도 기록에서 빠지는 이유를 찾기 위해 저장 결과와 프레임별 판정 사유를 점검했습니다. |
| `gt/generation/gen_occlusion_masks_walker.py` | 보행자 가림 예외 규칙을 적용한 GT를 별도 경로에 생성하던 이전 배치 스크립트입니다. |

## GT 중간 산출물

`gt/artifacts/offsetsFromAllClips.json`은 여러 클립에서 산출한 초기 표면 오프셋입니다. 표본 구성에 따라 보행자 보정값이 달라지는지 비교한 기록으로 남겼습니다.

아래 10개 `meta.json`은 `gt/artifacts/mask/` 아래에 있습니다. 각 클립의 초기 가림 판정에서 사용한 깊이 배율, 임계값, 광선 설정, 차량별 오프셋을 확인할 수 있도록 보관했습니다.

- `AccidentTwoWays_Town12_Route1444_Weather0/meta.json`
- `Accident_Town03_Route156_Weather0/meta.json`
- `ConstructionObstacle_Town05_Route68_Weather8/meta.json`
- `ControlLoss_Town11_Route401_Weather11/meta.json`
- `DynamicObjectCrossing_Town02_Route13_Weather6/meta.json`
- `HardBreakRoute_Town01_Route30_Weather3/meta.json`
- `OppositeVehicleTakingPriority_Town13_Route600_Weather2/meta.json`
- `ParkedObstacle_Town10HD_Route371_Weather7/meta.json`
- `VehicleTurningRoute_Town15_Route443_Weather1/meta.json`
- `YieldToEmergencyVehicle_Town04_Route165_Weather7/meta.json`

## SegFormer와 TCP 결합 데모

`segformer/segformerMap.py`는 SegFormer가 예측한 영역을 영상에 빨갛게 표시하고, 원본 RGB와 강조 RGB를 합쳐 TCP에 6채널로 전달하는 아이디어를 시험한 데모입니다. 최종 RGB4 모델은 원본 RGB에 예측 마스크 한 채널을 추가하는 방식으로 구현했습니다.
