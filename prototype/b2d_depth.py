# 3d bbox보다 ray-OBB가 더 적합하다 판단함에 따라 depth.py는 사용하지 않음
import gzip, json, glob, os
import numpy as np
from PIL import Image

load = lambda f: json.load(gzip.open(f)) if f.endswith('.gz') else json.load(open(f))
clip = sorted(d for d in glob.glob('*') if os.path.isdir(f'{d}/anno'))[0]
files = sorted(glob.glob(f'{clip}/anno/*'))
i = len(files) // 2
ann = load(files[i])
sensor = ann['sensors']['CAM_FRONT']
print(f'clip={clip}  frame={i:05d}\n')

raw = np.array(Image.open(f'{clip}/camera/depth_front/{i:05d}.png'))
# camera 형태 확인 필요
if raw.ndim == 3:
    raw = raw[:, :, 0]
raw = raw.astype(np.float64)
H, W = raw.shape

DEC = {
    'logarithmic': lambda v: 1000.0 * np.exp((v / 255.0 - 1.0) * 5.70378),
    'linear':      lambda v: 1000.0 * v / 255.0,
}

def project(pts, s):
    K   = np.array(s['intrinsic'])
    W2C = np.array(s['world2cam'])
    pts = np.atleast_2d(pts)
    P   = np.concatenate([pts, np.ones((len(pts), 1))], 1)
    cam = (W2C @ P.T).T[:, :3]
    cv  = np.stack([cam[:, 1], -cam[:, 2], cam[:, 0]], 1)   # CARLA -> OpenCV
    uv  = (K @ cv.T).T
    return uv[:, :2] / np.clip(uv[:, 2:3], 1e-6, None), cv[:, 2]

cam_pos = np.array(sensor['location'])

for name, fn in DEC.items():
    m = fn(raw)
    print(f'===== {name} =====')
    print(f'  전체 {m.min():.1f} ~ {m.max():.1f} m')
    print(f'  상단 1/4 중앙값 {np.median(m[:H//4]):8.1f} m   (하늘이면 수백~1000)')
    print(f'  하단 1/8 중앙값 {np.median(m[-H//8:]):8.1f} m   (노면이면 3~15)')

    print('  --- actor별 (geo=기하거리, map=depth값) ---')
    ok = tot = 0
    for b in ann['bounding_boxes']:
        if b['class'] not in ('vehicle', 'walker'):
            continue
        uv, dz = project(np.array(b['center']), sensor)
        u, v = int(round(uv[0, 0])), int(round(uv[0, 1]))
        if dz[0] <= 0.5 or not (0 <= u < W and 0 <= v < H):
            continue
        geo = float(np.linalg.norm(np.array(b['center']) - cam_pos))
        dm  = float(m[v, u]); tot += 1
        rel = abs(dm - geo) / max(geo, 1e-6)
        tag = '보임' if rel < 0.10 else ('가려짐' if dm < geo else '?? 이상')
        if rel < 0.10: ok += 1
        print(f'    {b["class"]:<7} id={b["id"]:<5} geo={geo:7.1f}  map={dm:8.1f}  {tag}')
    print(f'  => 거리 일치 {ok}/{tot}\n')
