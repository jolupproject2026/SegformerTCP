import gzip, json, glob, os
import numpy as np
from PIL import Image

load = lambda f: json.load(gzip.open(f)) if f.endswith('.gz') else json.load(open(f))
D_LOG = lambda v: 1000.0 * np.exp((v/255.0 - 1.0) * 5.70378)

def to_cam(pts, s):
    W2C = np.array(s['world2cam']); pts = np.atleast_2d(pts)
    P = np.concatenate([pts, np.ones((len(pts),1))], 1)
    c = (W2C @ P.T).T[:, :3]
    return np.stack([c[:,1], -c[:,2], c[:,0]], 1)      # CARLA -> OpenCV

def project(pts, s):
    cv = to_cam(pts, s); K = np.array(s['intrinsic'])
    uv = (K @ cv.T).T
    return uv[:,:2]/np.clip(uv[:,2:3],1e-6,None), cv[:,2], np.linalg.norm(cv,axis=1)

clip = 'AccidentTwoWays_Town12_Route1444_Weather0'
files = sorted(glob.glob(f'{clip}/anno/*'))

# ══ TEST 1: 지면 역투영 (actor 불필요, 수학적으로 결정적) ══
i = len(files)//2
s = load(files[i])['sensors']['CAM_FRONT']
raw = np.array(Image.open(f'{clip}/camera/depth_front/{i:05d}.png'))
if raw.ndim == 3: raw = raw[:,:,0]
m = D_LOG(raw.astype(float)); H, W = m.shape

K_inv = np.linalg.inv(np.array(s['intrinsic']))
C2W   = np.linalg.inv(np.array(s['world2cam']))

print('=== TEST 1: 지면 역투영 (하단 중앙 픽셀 -> 월드 z) ===')
print('  도로면이면 z ≈ 0 (±0.5) 이어야 함\n')
for frac in [0.98, 0.95, 0.90, 0.85, 0.80]:
    v = int(H*frac); u = W//2
    ray = K_inv @ np.array([u, v, 1.0])
    for mode, p_cv in [('Z-depth', ray*m[v,u]), ('radial', ray/np.linalg.norm(ray)*m[v,u])]:
        p_w = C2W @ np.array([p_cv[2], p_cv[0], -p_cv[1], 1.0])
        print(f'  v={v:>4} ({frac:.2f}H) depth={m[v,u]:6.1f}m [{mode:>7}] '
              f'world=({p_w[0]:8.1f},{p_w[1]:8.1f}, z={p_w[2]:6.2f})')
    print()

# ══ TEST 2: dz 기준으로 전 프레임 매칭률 ══
print('=== TEST 2: 전 프레임 가시성 분포 (dz 기준) ===')
tot = vis = occ = 0
per_frame = []
for f in files[::5]:
    a = load(f); s = a['sensors']['CAM_FRONT']
    n = int(f.split('/')[-1].split('.')[0])
    p = f'{clip}/camera/depth_front/{n:05d}.png'
    if not os.path.exists(p): continue
    r = np.array(Image.open(p));  r = r[:,:,0] if r.ndim==3 else r
    dm = D_LOG(r.astype(float))
    fv = fo = 0
    for b in a['bounding_boxes']:
        if b['class'] not in ('vehicle','walker') or 'world_cord' not in b: continue
        uv, dz, _ = project(np.array(b['world_cord']), s)
        if (dz<=0.5).all(): continue
        ok = dz>0.5; uv, dz = uv[ok], dz[ok]
        u0,v0 = uv[:,0].min(), uv[:,1].min(); u1,v1 = uv[:,0].max(), uv[:,1].max()
        u0,v0 = max(int(u0),0), max(int(v0),0); u1,v1 = min(int(u1),W), min(int(v1),H)
        if u1<=u0 or v1<=v0: continue
        dn = dz.min()
        if dn > 60: continue
        ratio = (dm[v0:v1,u0:u1] < dn - max(0.5,0.05*dn)).mean()
        tot += 1
        if ratio < 0.3: vis += 1; fv += 1
        elif ratio > 0.7: occ += 1; fo += 1
    per_frame.append((n, fv, fo))
print(f'  대상 actor {tot}개 (60m 이내)')
print(f'  거의 보임(occ<30%): {vis} ({vis/max(tot,1)*100:.0f}%)')
print(f'  거의 가려짐(occ>70%): {occ} ({occ/max(tot,1)*100:.0f}%)')
print('  프레임별 (보임/가려짐):', [f'{n}:{a}/{b}' for n,a,b in per_frame[:12]])

# ══ TEST 3: 시각 검증 이미지 저장 ══
rgb = np.array(Image.open(f'{clip}/camera/rgb_front/{i:05d}.png').convert('RGB'))
s = load(files[i])['sensors']['CAM_FRONT']
for b in load(files[i])['bounding_boxes']:
    if b['class'] not in ('vehicle','walker') or 'world_cord' not in b: continue
    uv, dz, _ = project(np.array(b['world_cord']), s)
    if (dz<=0.5).all(): continue
    uv = uv[dz>0.5]
    x0,y0 = max(int(uv[:,0].min()),0), max(int(uv[:,1].min()),0)
    x1,y1 = min(int(uv[:,0].max()),W-1), min(int(uv[:,1].max()),H-1)
    if x1<=x0 or y1<=y0: continue
    rgb[y0:y0+3, x0:x1] = [0,255,0]; rgb[y1-3:y1, x0:x1] = [0,255,0]
    rgb[y0:y1, x0:x0+3] = [0,255,0]; rgb[y0:y1, x1-3:x1] = [0,255,0]
Image.fromarray(rgb).save('/tmp/check_bbox.png')
d8 = (np.clip(m,0,80)/80*255).astype(np.uint8)
Image.fromarray(d8).save('/tmp/check_depth.png')
print('\n저장: /tmp/check_bbox.png  /tmp/check_depth.png')
