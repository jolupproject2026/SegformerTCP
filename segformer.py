# 에러 검증 필요
'''
from google.colab import drive
drive.mount('/content/drive')

# GPU가 정상적으로 할당되었는지 확인 필요

# CARLA 다운로드
!wget https://carla-releases.s3.eu-west-3.amazonaws.com/Linux/CARLA_0.9.13.tar.gz

# 압축 풀 폴더 생성 및 압축 해제
!mkdir carla
!tar -xf CARLA_0.9.13.tar.gz -C carla

!pip install carla==0.9.13

import os
import time

# 백그라운드에서 CARLA 서버 실행 (화면 렌더링 끄기, 소리 끄기)
os.system('nohup ./carla/CarlaUE4.sh -RenderOffScreen -nosound &')

# 서버가 완전히 켜질 때까지 15초 정도 대기
print("CARLA 서버 부팅 중...")
time.sleep(15)
print("서버 부팅 완료! 이제 파이썬 코드를 실행할 수 있습니다.")
'''
''' carla 합성 데이터 활용 '''
import carla
import numpy as np
import cv2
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
class HiddenObstaclePredictor(nn.Module):
    def __init__(self):
        super(HiddenObstaclePredictor, self).__init__()
        # 사전 학습된 SegFormer-B0 로드 (Feature Extractor 역할)
        self.segformer = SegformerModel.from_pretrained("nvidia/segformer-b0-finetuned-cityscapes-512-1024")

        # Segmentation 결과 맵을 바탕으로 단일 확률값을 뽑아내는 Head
        self.risk_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
            # BCEWithLogitsLoss를 사용할 것이므로 Sigmoid는 여기서 생략
        )

    def forward(self, x):
        outputs = self.segformer(x)
        # Segformer의 마지막 hidden state 활용
        features = outputs.last_hidden_state
        logits = self.risk_head(features)
        return features, logits

# 3. 학습 루프
def train_model():
    model = HiddenObstaclePredictor().cuda()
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
