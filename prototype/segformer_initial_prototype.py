''' carla 합성 데이터 활용 '''
import carla
import numpy as np
import cv2 # computer vision!
import math

def generate_synthetic_data():
    # 1. CARLA 클라이언트 연결
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    blueprint_library = world.get_blueprint_library()

    # 2. 차량(Ego), 가림막(트럭), 숨겨진 보행자 스폰 (위치 세팅은 생략/가정)
    ego_vehicle = world.spawn_actor(blueprint_library.filter('vehicle.tesla.model3')[0], ego_transform)
    truck = world.spawn_actor(blueprint_library.filter('vehicle.carlamotors.carlacola')[0], truck_transform)
    pedestrian = world.spawn_actor(blueprint_library.filter('walker.pedestrian.*')[0], ped_transform)

    # 3. Ego 차량에 RGB 카메라 부착
    camera_bp = blueprint_library.find('sensor.camera.rgb')
    camera = world.spawn_actor(camera_bp, carla.Transform(carla.Location(x=1.5, z=2.4)), attach_to=ego_vehicle)

    def process_image(image):
        # CARLA 이미지를 numpy 배열로 변환
        img = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        img = np.reshape(img, (image.height, image.width, 4))[:, :, :3]

        # --- [핵심 로직] 보행자가 트럭 뒤에 가려져 있는지 계산 ---
        # Ego 차량, 트럭, 보행자의 3차원 위치 좌표를 가져옴
        ego_loc = ego_vehicle.get_location()
        truck_loc = truck.get_location()
        ped_loc = pedestrian.get_location()

        # 보행자가 카메라 시야각(FOV) 내에 있고, 트럭 뒤에 위치하는지 기하학적 계산 (Ray-casting 등 활용)
        # 여기서는 논리적 흐름을 위해 함수로 추상화
        is_hidden = check_occlusion(ego_loc, truck_loc, ped_loc)

        label = 1.0 if is_hidden else 0.0

        # 이미지와 라벨(0 또는 1) 저장 (학습 데이터 구축)
        save_dataset(img, label, image.frame)

    # 카메라 콜백 등록 (프레임마다 이미지 찍기)
    camera.listen(lambda image: process_image(image))

    # 시뮬레이션 실행 (ex: 1000프레임)
    for _ in range(1000):
        world.tick()

def check_occlusion(ego_loc, truck_loc, ped_loc):
    # (구현 상세) 두 객체의 벡터 각도와 거리를 계산하여 보행자가 트럭의 Bounding Box 뒤에 있는지 판별
    # 시뮬레이터이므로 100% 정확한 정답을 얻을 수 있음
    distance_to_truck = ego_loc.distance(truck_loc)
    distance_to_ped = ego_loc.distance(ped_loc)
    return distance_to_ped > distance_to_truck # 예시 조건

''' 예측 모델 학습 '''
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import SegformerModel # HuggingFace 활용

# 1. 커스텀 데이터셋
class CarlaOcclusionDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels # 0.0 (없음) or 1.0 (있음)
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 이미지 로드 및 전처리
        image = load_image(self.image_paths[idx])
        if self.transform:
            image = self.transform(image)
        label = torch.tensor([self.labels[idx]], dtype=torch.float32)
        return image, label

# 2. 확률 예측 모델 정의
class DynamicHiddenObstaclePredictor(nn.Module):
    def __init__(self, model_type="b0"):
        super(DynamicHiddenObstaclePredictor, self).__init__()

        # 모델 타입에 따라 HuggingFace 가중치 다르게 로드
        if model_type == "b0":
            model_name = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"
        elif model_type == "base":
            # 비교를 위한 기본(Base) 혹은 더 큰 모델 예시
            model_name = "nvidia/segformer-b3-finetuned-cityscapes-1024-1024"
        elif model_type == "skip":
            # Skip connection 등 자율주행 특화 커스텀 가중치 (경로 수정 필요)
            # 여기서는 테스트를 위해 b0를 불러오되 구조가 다르다고 가정합니다.
            model_name = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"

        self.segformer = SegformerModel.from_pretrained(model_name)

        self.risk_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256 if model_type != "base" else 768, 64), # 모델별 hidden dimension 맞춤
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        outputs = self.segformer(x)
        features = outputs.last_hidden_state
        logits = self.risk_head(features)
        return features, logits

# ---------------------------------------------------------
# 2. TCP 컨트롤러 더미(Dummy) 함수 (실제 TCP 로직으로 대체 필요)
# ---------------------------------------------------------
def tcp_controller(features, risk_probability):
    """
    원래 TCP 모델이 들어가야 할 자리입니다.
    위험 확률(risk_probability)이 높으면 브레이크를 밟는 간단한 로직으로 임시 구현합니다.
    """
    risk_val = risk_probability.item()

    if risk_val > 0.7: # 가려진 보행자가 있을 확률이 70% 이상이면 급브레이크
        steer, throttle, brake = 0.0, 0.0, 1.0
    elif risk_val > 0.4: # 주의 구간
        steer, throttle, brake = 0.0, 0.2, 0.5
    else: # 안전 구간
        steer, throttle, brake = 0.0, 0.6, 0.0

    return steer, throttle, brake

# 3. 학습 루프
def train_model():
    model = DynamicHiddenObstaclePredictor().cuda()
    criterion = nn.BCEWithLogitsLoss() # 이진 분류(0 or 1)에 최적화된 손실 함수
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # DataLoader 가정
    dataloader = DataLoader(CarlaOcclusionDataset(paths, labels), batch_size=16, shuffle=True)

    model.train()
    for epoch in range(10):
        total_loss = 0
        for images, labels in dataloader:
            images, labels = images.cuda(), labels.cuda()

            optimizer.zero_grad()
            _, logits = model(images) # 예측

            loss = criterion(logits, labels) # 정답(CARLA가 준 GT)과 비교
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(dataloader):.4f}")

''' TCP 연결 '''
def run_autonomous_driving(camera_image):
    # 1. 인지 모델: 현재 프레임 분석
    features, logits = predictor(camera_image.cuda())

    # 확률값으로 변환 (Sigmoid)
    risk_probability = torch.sigmoid(logits)

    # 2. 제어 모델 (TCP): 시야 정보와 위험 확률을 동시 고려하여 주행 명령 생성
    # 확률이 높으면 TCP 내부 로직에 의해 감속(Throttle 저하, Brake 증가) 발생
    control_action = tcp_controller(features, risk_probability)

    steer, throttle, brake = control_action

    # 3. CARLA 차량 제어 명령 전송
    control = carla.VehicleControl()
    control.steer = float(steer)
    control.throttle = float(throttle)
    control.brake = float(brake)

    ego_vehicle.apply_control(control)

    return risk_probability.item()

# ---------------------------------------------------------
# 3. 메인 실행 및 모델 비교 루프 (SegFormer -> TCP -> CARLA)
# ---------------------------------------------------------
def evaluate_models_in_carla():
    print("🚗 CARLA 클라이언트 연결 시도 중...")
    try:
        client = carla.Client('localhost', 2000)
        client.set_timeout(10.0)
        world = client.get_world()
        print("✅ CARLA 연결 성공!")
    except Exception as e:
        print(f"❌ CARLA 연결 실패. 서버가 켜져 있는지 확인하세요: {e}")
        return

    # 비교할 3가지 모델 리스트
    models_to_test = ["b0", "base", "skip"]
    results = {}

    for m_type in models_to_test:
        print(f"\n==================================================")
        print(f"🤖 모델 세팅 및 평가 시작: [SegFormer-{m_type.upper()}]")
        print(f"==================================================")

        # 1. 해당 타입의 인지 모델 로드
        predictor = DynamicHiddenObstaclePredictor(model_type=m_type).cuda()
        predictor.eval() # 평가 모드

        # 2. CARLA 내 테스트를 위한 더미 센서 데이터 생성 (실제 카메라 연동 필요)
        # (기존 코드의 run_autonomous_driving은 콜백 내부에서 돌아가야 하므로 구조를 루프형으로 풉니다)

        total_risk_scores = []

        # 예시: 100 프레임 동안 주행 테스트
        for frame in range(100):
            world.tick() # CARLA 시뮬레이션 1스텝 진행

            # --- [데이터 수집] 실제로는 카메라 센서 콜백에서 이미지를 가져와야 함 ---
            # 테스트를 위해 임의의 더미 텐서(이미지) 생성 (Batch=1, Channel=3, H=512, W=1024)
            dummy_camera_image = torch.randn(1, 3, 512, 1024)

            with torch.noاکی_grad():
                # --- [1. 인지] SegFormer ---
                features, logits = predictor(dummy_camera_image.cuda())
                risk_probability = torch.sigmoid(logits)

                # --- [2. 제어] TCP 모델 ---
                steer, throttle, brake = tcp_controller(features, risk_probability)

                # --- [3. 행동] CARLA 차량 제어 (ego_vehicle 객체가 있다고 가정) ---
                # control = carla.VehicleControl(steer=steer, throttle=throttle, brake=brake)
                # ego_vehicle.apply_control(control)

            total_risk_scores.append(risk_probability.item())

            if frame % 20 == 0:
                print(f"Frame {frame:03d} | Risk Prob: {risk_probability.item():.4f} | TCP Command -> S: {steer:.2f}, T: {throttle:.2f}, B: {brake:.2f}")

        # 모델별 평균 위험도 판단 결과 저장
        avg_risk = sum(total_risk_scores) / len(total_risk_scores)
        results[m_type] = avg_risk
        print(f"🏁 [SegFormer-{m_type.upper()}] 평가 완료. 평균 위험도 예측치: {avg_risk:.4f}")

    print("\n === 최종 모델 비교 결과 ===")
    for m, score in results.items():
        print(f"- SegFormer {m.upper()} : {score:.4f}")

# 실행
if __name__ == "__main__":
    evaluate_models_in_carla()
