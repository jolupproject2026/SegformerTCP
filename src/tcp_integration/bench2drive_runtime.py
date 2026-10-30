"""Bench2Drive TCP loading and camera-aligned RGB/occlusion preprocessing."""
from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from src.tcp_agent.modified_tcp_4ch import convert_tcp_first_conv_to_4ch

TCP_SHA256 = 'e6573ff1f8ea910b9a53eddfb68f69cac469bf5bfa253a516578f6126110b4fe'
TCP_SIZE = (256, 900)


def load_public_tcp(repo: Path, checkpoint: Path, four_channel=False):
    """Load the official pinned checkpoint strictly; no random missing weights."""
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != TCP_SHA256:
        raise ValueError('Checkpoint is not the verified public tcp_b2d.ckpt')
    repo = repo.resolve()
    sys.path.insert(0, str(repo))
    module = importlib.import_module('TCP.model')
    config = importlib.import_module('TCP.config')
    if not Path(module.__file__).resolve().is_relative_to(repo):
        raise RuntimeError('A different TCP package was already imported')
    # Full TCP weights replace the backbone, so do not download ImageNet weights.
    resnet = module.resnet34
    with patch.object(module, 'resnet34', lambda **kwargs: resnet(pretrained=False)):
        model = module.TCP(config.GlobalConfig())
    checkpoint_data = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = checkpoint_data['state_dict']
    state = {k.removeprefix('model.'): v for k,v in state.items()}
    model.load_state_dict(state, strict=True)
    if four_channel:
        convert_tcp_first_conv_to_4ch(model, 'perception.conv1')
    return model.eval()


def make_tcp_rgb(front_left, front, front_right):
    """Match the public agent's JPEG-20, crop, panorama and resize pipeline."""
    import cv2
    compressed=[]
    for rgb in (front_left,front,front_right):
        if rgb.shape != (900,1600,3) or rgb.dtype != np.uint8:
            raise ValueError('Expected uint8 RGB cameras of shape 900x1600x3')
        success, encoded=cv2.imencode('.jpg',rgb,[int(cv2.IMWRITE_JPEG_QUALITY),20])
        if not success: raise RuntimeError('JPEG encoding failed')
        compressed.append(cv2.imdecode(encoded,cv2.IMREAD_COLOR))
    panorama=np.concatenate([compressed[0][:,:1400],compressed[1][:,200:1400],compressed[2][:,200:]],axis=1)
    tensor=torch.from_numpy(panorama).permute(2,0,1).unsqueeze(0).float()
    # Public agent casts resized pixels back to uint8 before ToTensor.
    return F.interpolate(tensor,size=TCP_SIZE,mode='bilinear',align_corners=False).to(torch.uint8).float()/255.


def align_front_mask(mask):
    """Front occupies source panorama columns [1400,2600); sides have no mask prediction."""
    if tuple(mask.shape) != (1,1,900,1600):
        raise ValueError('Expected front mask shape 1x1x900x1600')
    left=torch.zeros_like(mask[:,:,:,:1400])
    panorama=torch.cat([left,mask[:,:,:,200:1400],left],dim=3)
    return F.interpolate(panorama,size=TCP_SIZE,mode='bilinear',align_corners=False).clamp(0,1)


def normalize_tcp_rgb(rgb):
    mean=rgb.new_tensor([.485,.456,.406]).view(1,3,1,1)
    std=rgb.new_tensor([.229,.224,.225]).view(1,3,1,1)
    return (rgb-mean)/std


def make_profile_state(speed_mps, device):
    """Explicit synthetic route context for runtime profiling, never a driving evaluation."""
    target=torch.tensor([[0.,-10.]],device=device)
    command=torch.tensor([[0.,0.,0.,1.,0.,0.]],device=device)
    speed=torch.tensor([[speed_mps/12.]],device=device)
    return torch.cat([speed,target,command],dim=1), target
