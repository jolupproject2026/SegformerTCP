# SegformerTCP

CARLA 시뮬레이션 데이터와 blindspot/occlusion risk mask을 기존 TCP 자율주행 모델에 결합하여, RGB + blindspot mask 4채널 TCP를, baseline TCP와 비교하기 위한 프로젝트입니다.

현재 단계의 목표는 성능 개선이 아니라 개발 가능한 저장소 구조를 만들고, TCP의 3채널 RGB 입력을 4채널 입력으로 확장하는 forward pass 파이프라인을 오류 없이 확인하는 것입니다.

최종 목표는 단순히 입력 채널을 4채널로 확장하는 데서 끝나지 않고, 시스템 부하를 최소화하면서 의미 있는 사각지대 마스크를 생성하고, 이를 통해 baseline TCP 대비 주행 안정성과 성능 향상을 확인하는 것입니다.

## 프로젝트 목표

1. CARLA에서 전방/후방 RGB 카메라 이미지를 수집합니다.
2. RGB 이미지와 같은 `H x W` 크기의 1채널 blindspot 또는 occlusion risk mask를 생성합니다.
3. 기존 TCP의 RGB 3채널 입력을 `RGB + mask` 4채널 입력으로 확장합니다.
4. TCP image encoder의 첫 번째 convolution layer를 3채널 입력에서 4채널 입력으로 수정합니다.
5. pretrained TCP weight를 로드할 때 기존 RGB 3채널 weight는 그대로 복사하고, 새로 추가되는 4번째 채널 weight는 RGB weight의 평균값으로 초기화합니다.
6. baseline TCP와 4-channel blindspot TCP를 비교할 수 있는 실험 구조를 만듭니다.

## 전체 파이프라인

```text
CARLA server
  -> Python client
  -> front/rear RGB camera frames
  -> blindspot mask generator 또는 SegFormer predictor
  -> RGB + mask tensor
  -> modified TCP 4-channel image encoder
  -> control output and experiment logs
```

## 폴더 구조

```text
SegformerTCP/
  README.md
  requirements.txt
  .gitignore

  prototype/
    segformer_initial_prototype.py

  src/
    carla_client/
      run_carla_client.py
      sensor_manager.py
      vehicle_manager.py

    tcp_agent/
      tcp_wrapper.py
      run_tcp_baseline.py
      modified_tcp_4ch.py
      weight_utils.py

    blindspot/
      blindspot_predictor.py
      mask_generator.py
      dataset.py
      train_segformer.py

    experiment/
      run_baseline.py
      run_blindspot_4ch.py
      logger.py
      metrics.py

  scripts/
    start_carla.sh
    run_baseline.sh
    run_blindspot_4ch.sh
    sync_from_gpu_server.sh
    sync_to_gpu_server.sh

  configs/
    carla.yaml
    tcp_baseline.yaml
    tcp_4ch.yaml
    storage.yaml
```

## 개발 환경 역할 분리

- Local 노트북 : 코드 작성, README 정리, GitHub 관리
- Ubuntu 미니PC : 공용 개발 서버, 코드 저장, 외장하드 연결, 데이터/로그/checkpoint 저장
- 외장하드 : `data/`, `experiments/`, `checkpoints/`, `outputs/` 같은 대용량 파일 저장
- GPU 서버 : CARLA와 TCP 실험 실행
- Colab : CARLA 실행용이 아니라 SegFormer 또는 blindspot 모델 학습/테스트 보조 용도

## GPU 서버 운영 전략

`vast.ai`에서 CARLA 실행 가능성을 확인했더라도, 비용이 계속 발생하므로 메인 개발 서버로 상시 사용하지 않습니다.

우선순위는 다음과 같습니다.

1. GitHub Student Developer Pack
2. Azure Student
3. GCP 무료 크레딧 또는 학생 크레딧
4. vast.ai 백업/검증용 단기 사용

어떤 클라우드를 사용하든 다음 원칙을 지킵니다.

- Billing Alert와 예산 제한을 먼저 설정합니다.
- GPU VM quota, NVIDIA driver, CARLA 실행, Python client 접속, TCP 실행을 확인합니다.
- 실험 종료 후 인스턴스를 반드시 중지하거나 삭제합니다.
- 무료 크레딧을 얻기 위한 계정 순환 등 약관 위반 가능성이 있는 방식은 사용하지 않습니다.

## 데이터 관리 전략

GitHub에는 코드, 설정 파일, README, 작은 샘플 파일만 올립니다.

아래 항목은 GitHub에 올리지 않습니다.

- 원본 이미지 데이터
- 실험 결과
- 모델 checkpoint
- 영상 파일
- 대용량 로그

대용량 디렉터리는 `.gitignore`에 포함되어 있습니다.

```text
data/
experiments/
checkpoints/
outputs/
```

GPU 서버에서 실험이 끝나면 다음 결과물만 미니PC 또는 외장하드로 동기화합니다.

- `control_log.csv`
- `collision_log.csv`
- `summary.json`
- 일부 샘플 이미지
- 필요한 checkpoint
  
## 🛠️ Installation & Prerequisites

본 레포지토리는 **CARLA 0.9.16** 버전을 사용합니다. CARLA Python API의 특성상 환경 제약이 엄격하므로 아래 내용을 반드시 확인해 주세요.

### 1. 필수 요구 사양
* **OS**: Ubuntu 20.04 이상 또는 Windows 10/11 (macOS 미지원)
* **Python**: `3.10`, `3.11`, `3.12` 중 하나 필수 (Python 3.9 이하 버전에서는 `carla==0.9.16` 설치 불가)

### 2. 설치 방법
가상환경을 생성한 후 의존성을 설치합니다.

```bash
# Python 3.10 권장 가상환경 생성
conda create -n carla-env python=3.10 -y
conda activate carla-env

# 의존성 설치
pip install -r requirements.txt
```
## 실행 순서

1. GitHub 저장소 구조 정리
2. GPU 서버 후보 결정: Azure Student / GCP 무료 크레딧 / vast.ai
3. GPU 서버에서 CARLA 서버 실행
4. Python client 접속 확인
5. front/rear camera 이미지 저장 확인
6. TCP baseline 실행
7. blindspot mask 생성
8. `RGB + mask` 4채널 입력 생성
9. modified TCP 4ch forward pass 확인
10. baseline TCP와 4ch TCP 실험 결과를 로그로 저장
11. 실험 결과를 미니PC 또는 외장하드로 동기화

## 26.05 현재 상태

이 저장소는 초기 개발 단계입니다.

- 기존 `segformer.py` 아이디어는 `prototype/segformer_initial_prototype.py`에 보존했습니다.
- CARLA closed-loop 실험, 원본 TCP repository 연동, 실제 SegFormer 학습 루프는 TODO로 남겨두었습니다.
- 우선 목표는 4채널 입력을 가진 TCP 파이프라인이 forward pass까지 도달하는 것입니다.
