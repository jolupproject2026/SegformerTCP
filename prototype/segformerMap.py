import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import SegformerForSemanticSegmentation, SegformerConfig

# =====================================================================
# 1. Ground Truth Occlusion Mask Generator (Offline / Training Time Only)
# =====================================================================
class GTOcclusionMaskGenerator:
    """
    미래 1초 동안 Ego Track 내에 튀어나오는 장애물을 추출하여 GT Mask 생성.
    * Bench2Drive/CARLA의 메타데이터(3D Bounding Box, Camera Calibration, Ego-motion) 활용
    """
    def __init__(self, img_h=512, img_w=1024, fov=90.0):
        self.img_h = img_h
        self.img_w = img_w
        self.fov = fov

    def generate_gt_mask(self, ego_future_poses, obstacle_3d_boxes, camera_intrinsics):
        """
        ego_future_poses: 미래 1초 간의 Ego-vehicle 3D Pos List (T=1.0s, e.g., 10~20 frames)
        obstacle_3d_boxes: 현재 프레임 내 주변 객체들의 3D Bounding Box 정보 (Location, Extent, Rotation)
        camera_intrinsics: 3D to 2D Camera Projection Matrix (3x3)
        
        Returns:
            gt_mask: (H, W) torch.Tensor - 사고 유발 픽셀 1.0, 나머지 0.0
        """
        gt_mask = np.zeros((self.img_h, self.img_w), dtype=np.float32)

        # 1. 미래 1초 내 Ego Trajectory Swept Volume(주행 영역) 계산
        # 2. Ego Track과 충돌/접촉 가능성이 있는 객체(Dynamic Crossing Object) 선발
        critical_obstacles = []
        for obs in obstacle_3d_boxes:
            if self._will_intersect_ego_track(ego_future_poses, obs):
                critical_obstacles.append(obs)

        # 3. 선발된 위험 객체의 3D BBox를 2D Image Plane으로 투영하여 Pixel Mask 생성
        for obs in critical_obstacles:
            mask_2d = self._project_3d_box_to_2d_mask(obs, camera_intrinsics)
            gt_mask = np.maximum(gt_mask, mask_2d)

        return torch.tensor(gt_mask, dtype=torch.float32).unsqueeze(0) # (1, H, W)

    def _will_intersect_ego_track(self, ego_future_poses, obstacle_box):
        """미래 1초 동안 객체와 Ego 궤적이 교차하는지 판별 (간이 기하학 거리 계산)"""
        obs_loc = np.array(obstacle_box['location'])
        for pose in ego_future_poses:
            ego_loc = np.array(pose['location'])
            # 1초 이내 임계 거리 (예: 2.0m) 이내 진입 시 사고 위험 객체로 판정
            if np.linalg.norm(obs_loc[:2] - ego_loc[:2]) < 2.0:
                return True
        return False

    def _project_3d_box_to_2d_mask(self, obs_box, K):
        """3D Bounding box 코너점을 2D 픽셀 영역으로 다각형 투영 (OpenCV fillPoly 활용)"""
        import cv2
        mask = np.zeros((self.img_h, self.img_w), dtype=np.float32)
        
        # 3D Bbox vertices (8 points) 생성 후 카메라 좌표계 변환 과정 (가상 요약)
        # pts_2d: (8, 2) 픽셀 좌표
        # convex_hull 후 fillPoly 수행
        pts_3d = obs_box.get('corners_3d', None)
        if pts_3d is not None:
            pts_2d = (K @ pts_3d.T).T
            pts_2d = pts_2d[:, :2] / pts_2d[:, 2:]
            pts_2d = pts_2d.astype(np.int32)
            cv2.fillConvexPoly(mask, cv2.convexHull(pts_2d), 1.0)
            
        return mask


# =====================================================================
# 2. SegFormer Danger Predictor & Red Highlighting Model (For Training & Inference)
# =====================================================================
class SegformerDangerSegmentor(nn.Module):
    """
    SegFormer 기반의 위험 요소 Segmentor.
    - 입력: RGB Image (B, 3, H, W)
    - 출력: 
        1) binary_logits: GT Mask와 비교하여 Loss 계산용 (B, 1, H, W)
        2) highlighted_rgb: RGB 이미지 상 위험 픽셀을 붉게(Red) 채색한 이미지 (B, 3, H, W)
    """
    def __init__(self, pretrained_model_name="nvidia/mit-b0", num_classes=1):
        super(SegformerDangerSegmentor, self).__init__()
        
        # Binary segmentation을 위한 1채널 세팅
        self.config = SegformerConfig.from_pretrained(pretrained_model_name)
        self.config.num_labels = num_classes
        
        self.segformer = SegformerForSemanticSegmentation.from_pretrained(
            pretrained_model_name,
            config=self.config,
            ignore_mismatched_sizes=True
        )

    def forward(self, rgb_images):
        """
        rgb_images: (B, 3, H, W), 값 범위 [0, 1] 또는 표준화 텐서
        """
        B, C, H, W = rgb_images.shape
        
        # SegFormer 전달
        outputs = self.segformer(pixel_values=rgb_images)
        logits = outputs.logits # (B, 1, H/4, W/4)
        
        # 원본 해상도 (H, W)로 Upsampling
        upsampled_logits = F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=False)
        pred_masks = torch.sigmoid(upsampled_logits) # (B, 1, H, W)
        
        # 붉은색 Highlighted 이미지 생성 (TCP 모델 입력용)
        highlighted_rgb = self._apply_red_overlay(rgb_images, pred_masks)
        
        return upsampled_logits, pred_masks, highlighted_rgb

    def _apply_red_overlay(self, rgb_images, masks, threshold=0.5, alpha=0.5):
        """
        예측된 Mask 영역 중 threshold 이상인 픽셀에 Red 채널을 강하게 부여
        """
        overlay_images = rgb_images.clone()
        binary_mask = (masks > threshold).float() # (B, 1, H, W)
        
        # Red Channel (Index 0) 강조, Green/Blue Channel 감쇠
        # overlay = (1 - alpha) * Original + alpha * Red_Color
        overlay_images[:, 0:1, :, :] = torch.where(
            binary_mask > 0.5, 
            overlay_images[:, 0:1, :, :] * (1 - alpha) + alpha * 1.0, 
            overlay_images[:, 0:1, :, :]
        )
        overlay_images[:, 1:3, :, :] = torch.where(
            binary_mask > 0.5, 
            overlay_images[:, 1:3, :, :] * (1 - alpha), 
            overlay_images[:, 1:3, :, :]
        )
        
        return overlay_images


# =====================================================================
# 3. Bench2Drive Mini Clip (DynamicObjectCrossing_Town02_Route13_Weather6) 학습/테스트 예시
# =====================================================================
def run_pipeline_demo():
    print("🚀 Pipeline Initializing...")
    
    # 1. 모델 및 GT 생성기 선언
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gt_generator = GTOcclusionMaskGenerator(img_h=512, img_w=1024)
    model = SegformerDangerSegmentor(pretrained_model_name="nvidia/mit-b0").to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # 2. Bench2Drive Mini 가상 데이터 로딩 (배치 크기 = 2 예시)
    # 실제 연결시 Bench2Drive 데이터셋 로더 구축 필요
    dataloader = DataLoader(CarlaOcclusionDataset(paths, labels), batch_size=16, shuffle=True)
    dummy_rgb = torch.rand(2, 3, 512, 1024).to(device) # RGB 입력
    
    # --- [학습 과정: Training Phase] ---
    model.train()
    optimizer.zero_grad()
    
    # GT Mask Generator를 활용해 정답 생성 (학습 시에만 연산)
    # (실제 데이터셋 매핑 필요: ego_future_poses, obstacle_3d_boxes 등)
    dummy_gt_mask = torch.randint(0, 2, (2, 1, 512, 1024)).float().to(device)
    
    # Forward Pass
    logits, pred_masks, highlighted_rgb = model(dummy_rgb)
    
    # Loss 계산 및 역전파
    loss = criterion(logits, dummy_gt_mask)
    loss.backward()
    optimizer.step()
    
    print(f"✅ [Training] Loss: {loss.item():.4f}")
    
    # --- [추론 및 TCP 전달 과정: Inference / Testing Phase] ---
    # 추론 시에는 GT Generator가 작동하지 않음!
    model.eval()
    with torch.no_grad():
        test_rgb = torch.rand(1, 3, 512, 1024).to(device)
        
        # SegFormer만 가동
        _, pred_masks, highlighted_rgb = model(test_rgb)
        
        # TCP 제어 모델로 들어갈 2가지 형태의 입력
        # 1) 원본 RGB (test_rgb)
        # 2) 사고 유발 요소 붉은색 표시 이미지 (highlighted_rgb)
        tcp_input = torch.cat([test_rgb, highlighted_rgb], dim=1) # (1, 6, H, W) Concatenate 전달
        
    print(f"✅ [Inference] Highlighting Completed. TCP Input Shape: {tcp_input.shape}")

if __name__ == "__main__":
    run_pipeline_demo()