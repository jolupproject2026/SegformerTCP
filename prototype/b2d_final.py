# 3d bbox보다 ray-OBB가 더 적합하다 판단함에 따라 depth.py는 사용하지 않음
import gzip, json, glob, os
import numpy as np
from PIL import Image, ImageDraw

load = lambda f: json.load(gzip.open(f)) if f.endswith('.gz') else json.load(open(f))
clip    = 'AccidentTwoWays_Town12_Route1444_Weather0'
files   = sorted(glob.glob(f'{clip}/anno/*'))
rgb_dir = f'{clip}/camera/rgb_front'
ext     = sorted(os.listdir(rgb_dir))[0].split('.')[-1]
dpath   = lambda i: f'{clip}/camera/depth_front/{i:05d}.png'
rawimg  = lambda i: np.array(Image.open(dpath(i))).astype(np.float64)
ACTOR   = ('vehicle','walker')          # ego_vehicle 은 자동 제외

def project(pts, s):
    K, W2C = np.array(s['intrinsic'],float), np.array(s['world2cam'],float)
    pts = np.atleast_2d(np.asarray(pts,float))
    P = np.concatenate([pts, np.ones((len(pts),1))],1)
    c = (W2C @ P.T).T[:,:3]
    cv = np.stack([c[:,1], -c[:,2], c[:,0]],1)
    uv = (K @ cv.T).T
    return uv[:,:2]/np.clip(uv[:,2:3],1e-6,None), cv[:,2]

def box_frame(b):
    c = np.array(b['world_cord'], float)
    ex, ey, ez = c[4]-c[0], c[2]-c[0], c[1]-c[0]
    A = np.stack([ex,ey,ez]); L = np.linalg.norm(A,axis=1)
    return c[0]+0.5*(ex+ey+ez), A/np.clip(L[:,None],1e-9,None), L/2.0

def ray_hits(b, s, W, H, stride=1):
    """박스가 덮는 픽셀 + 그 픽셀에서의 박스 앞면 planar depth"""
    K   = np.array(s['intrinsic'],float)
    C2W = np.linalg.inv(np.array(s['world2cam'],float))
    Rc, Cw = C2W[:3,:3], C2W[:3,3]
    center, axes, half = box_frame(b)
    uv, dz = project(np.array(b['world_cord'],float), s)
    f = dz > 0.1
    if not f.any(): return None
    if f.all():
        u0=max(int(uv[f,0].min()),0); u1=min(int(np.ceil(uv[f,0].max())),W-1)
        v0=max(int(uv[f,1].min()),0); v1=min(int(np.ceil(uv[f,1].max())),H-1)
    else:
        u0,v0,u1,v1 = 0,0,W-1,H-1
    if u1<=u0 or v1<=v0: return None
    uu,vv = np.meshgrid(np.arange(u0,u1+1,stride), np.arange(v0,v1+1,stride))
    uu,vv = uu.ravel(), vv.ravel()
    dcv  = np.linalg.inv(K) @ np.stack([uu,vv,np.ones_like(uu)]).astype(float)
    dcam = np.stack([dcv[2], dcv[0], -dcv[1]])       # UE 카메라계, x=전방
    dw   = Rc @ dcam
    o, d = axes @ (Cw-center), axes @ dw
    tmin = np.full(uu.size,-np.inf); tmax = np.full(uu.size,np.inf)
    for k in range(3):
        par = np.abs(d[k])<1e-9; dk = np.where(par,1.0,d[k])
        t1,t2 = (-half[k]-o[k])/dk, (half[k]-o[k])/dk
        lo,hi = np.minimum(t1,t2), np.maximum(t1,t2)
        ins = abs(o[k])<=half[k]
        lo = np.where(par, -np.inf if ins else np.inf, lo)
        hi = np.where(par,  np.inf if ins else -np.inf, hi)
        tmin,tmax = np.maximum(tmin,lo), np.minimum(tmax,hi)
    hit = (tmax>=np.maximum(tmin,0.0)) & (tmax>0)
    if hit.sum()<4: return None
    return uu[hit], vv[hit], np.maximum(tmin[hit],0.1), (u0,v0,u1,v1)

# ---------- 1. 박스 축 순서 검증 ----------
a0 = load(files[40])
for b in a0['bounding_boxes']:
    if b['class'] in ACTOR:
        _,_,h = box_frame(b)
        print(f'world_cord 치수 {2*h[0]:.2f} x {2*h[1]:.2f} x {2*h[2]:.2f} m'
              f'   | anno extent*2 {2*np.array(b["extent"],float)}')
        break

# ---------- 2. 스케일 최빈값 확정 ----------
ratios = []
for i in range(0, len(files), 7):
    if not os.path.exists(dpath(i)): continue
    an = load(files[i]); s = an['sensors']['CAM_FRONT']
    R  = rawimg(i); H, W = R.shape
    for b in an['bounding_boxes']:
        if b['class'] not in ACTOR or 'world_cord' not in b: continue
        r = ray_hits(b, s, W, H, stride=3)
        if r is None: continue
        uu,vv,t,_ = r
        m = (t>5)&(t<60)
        if m.sum()<20: continue
        pv = R[vv[m],uu[m]]
        ok = pv > 0
        ratios.append(t[m][ok]/pv[ok])
ratios = np.concatenate(ratios)
hist, edge = np.histogram(ratios, bins=np.arange(0.4, 3.0, 0.01))
SCALE = float(edge[hist.argmax()] + 0.005)
print(f'\n샘플 픽셀 {len(ratios):,}개 | 비율 최빈값 SCALE = {SCALE:.3f} m/LSB '
      f'(봉우리 점유율 {hist.max()/len(ratios):.1%})')

# ---------- 3. 오버레이 ----------
M_ABS, M_REL = 1.5, 0.03          # 1 m 양자화 -> 1.5 m 하한 필수
os.makedirs('/tmp/ov', exist_ok=True)
for i in [40, 90, 140, 174]:
    an = load(files[i]); s = an['sensors']['CAM_FRONT']
    dm = rawimg(i) * SCALE; H, W = dm.shape
    im = Image.open(f'{rgb_dir}/{i:05d}.{ext}').convert('RGB')
    d  = ImageDraw.Draw(im); rows = []
    for b in an['bounding_boxes']:
        if b['class'] not in ACTOR or 'world_cord' not in b: continue
        r = ray_hits(b, s, W, H)
        if r is None: continue
        uu,vv,t,box = r
        if t.min() > 60: continue
        vis = float((dm[vv,uu] > t - np.maximum(M_ABS, M_REL*t)).mean())
        col = (0,255,0) if vis>0.7 else ((255,165,0) if vis>0.3 else (255,0,0))
        d.rectangle(list(box), outline=col, width=3)
        d.text((box[0]+4, box[1]+4), f'{vis:.2f}', fill=col)
        rows.append((float(np.median(t)), vis, b['id']))
    im.save(f'/tmp/ov/{i:05d}.png')
    v = np.array([x[1] for x in rows])
    print(f'\nframe {i:>3} | actor {len(v)}개  보임 {(v>0.7).sum()} / '
          f'부분 {((v>0.3)&(v<=0.7)).sum()} / 가려짐 {(v<=0.3).sum()}')
    for dist, vis, aid in sorted(rows)[:5]:
        print(f'    id={aid:<6} d={dist:5.1f}m  vis={vis:.2f}')
