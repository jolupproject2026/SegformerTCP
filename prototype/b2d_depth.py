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
print(f'[depth PNG] shape={raw.shape} dtype={raw.dtype} min={raw.min()} max={raw.max()}\n')

def decode(a, order):
    a = a[:, :, :3].astype(np.float64)
    c0, c1, c2 = [a[:, :, k] for k in order]
    return 1000.0 * (c0 + c1 * 256 + c2 * 65536) / (256**3 - 1)

def project(pts, s):
    K   = np.array(s['intrinsic'])
    W2C = np.array(s['world2cam'])
    P   = np.concatenate([np.atleast_2d(pts), np.ones((len(np.atleast_2d(pts)), 1))], 1)
    cam = (W2C @ P.T).T[:, :3]
    cv  = np.stack([cam[:, 1], -cam[:, 2], cam[:, 0]], 1)   # CARLA -> OpenCV
    uv  = (K @ cv.T).T
    return uv[:, :2] / np.clip(uv[:, 2:3], 1e-6, None), cv[:, 2]

cam_pos = np.array(sensor['location'])
H, W = raw.shape[:2]

for order in [(0,1,2), (2,1,0)]:
    m = decode(raw, order)
    print(f"===== 채널순서 {order} =====")
    print(f"  범위 {m.min():.1f} ~ {m.max():.1f} m | 상단1/4 중앙값 {np.median(m[:H//4]):.0f}m (하늘≈1000) "
          f"| 하단1/8 중앙값 {np.median(m[-H//8:]):.1f}m (노면≈5~15)")

    print("  --- actor별 검증 (geo=기하 거리, map=depth값) ---")
    ok = 0; tot = 0
    for b in ann['bounding_boxes']:
        if b['class'] not in ('vehicle', 'walker'):
            continue
        uv, dz = project(np.array(b['center']), sensor)
        u, v = int(round(uv[0,0])), int(round(uv[0,1]))
        if dz[0] <= 0.5 or not (0 <= u < W and 0 <= v < H):
            continue
        geo = float(np.linalg.norm(np.array(b['center']) - cam_pos))
        dm  = float(m[v, u]); tot += 1
        tag = '일치(보임)' if abs(dm - geo) < 2.0 else ('가려짐?' if dm < geo else '이상')
        if abs(dm - geo) < 2.0: ok += 1
        print(f"    {b['class']:<7} id={b['id']:<5} geo={geo:6.1f}  map={dm:7.1f}  {tag}")
    print(f"  => 일치 {ok}/{tot}\n")
