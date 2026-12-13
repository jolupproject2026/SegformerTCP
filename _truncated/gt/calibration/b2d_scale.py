import gzip, json, glob, os
import numpy as np
from PIL import Image
load  = lambda f: json.load(gzip.open(f)) if f.endswith('.gz') else json.load(open(f))
clip  = 'AccidentTwoWays_Town12_Route1444_Weather0'
files = sorted(glob.glob(f'{clip}/anno/*'))
dpath = lambda i: f'{clip}/camera/depth_front/{i:05d}.png'

def project(pts, s):
    K, W2C = np.array(s['intrinsic'],float), np.array(s['world2cam'],float)
    P = np.concatenate([np.atleast_2d(pts), np.ones((len(np.atleast_2d(pts)),1))],1)
    c = (W2C @ P.T).T[:,:3]; cv = np.stack([c[:,1],-c[:,2],c[:,0]],1)
    uv = (K @ cv.T).T
    return uv[:,:2]/np.clip(uv[:,2:3],1e-6,None), cv[:,2]

def box_frame(b):
    c = np.array(b['world_cord'],float)
    ex,ey,ez = c[4]-c[0], c[2]-c[0], c[1]-c[0]
    A = np.stack([ex,ey,ez]); L = np.linalg.norm(A,axis=1)
    return c[0]+0.5*(ex+ey+ez), A/np.clip(L[:,None],1e-9,None), L/2.0

def ray_hits(b, s, W, H, stride=2):
    K = np.array(s['intrinsic'],float); C2W = np.linalg.inv(np.array(s['world2cam'],float))
    Rc, Cw = C2W[:3,:3], C2W[:3,3]
    center, axes, half = box_frame(b)
    uv, dz = project(np.array(b['world_cord'],float), s)
    if not (dz>0.1).all(): return None
    u0=max(int(uv[:,0].min()),0); u1=min(int(np.ceil(uv[:,0].max())),W-1)
    v0=max(int(uv[:,1].min()),0); v1=min(int(np.ceil(uv[:,1].max())),H-1)
    if u1<=u0 or v1<=v0: return None
    uu,vv = np.meshgrid(np.arange(u0,u1+1,stride), np.arange(v0,v1+1,stride))
    uu,vv = uu.ravel(), vv.ravel()
    dcv = np.linalg.inv(K) @ np.stack([uu,vv,np.ones_like(uu)]).astype(float)
    dw  = Rc @ np.stack([dcv[2], dcv[0], -dcv[1]])
    o,d = axes @ (Cw-center), axes @ dw
    tmin=np.full(uu.size,-np.inf); tmax=np.full(uu.size,np.inf)
    for k in range(3):
        par=np.abs(d[k])<1e-9; dk=np.where(par,1.0,d[k])
        t1,t2=(-half[k]-o[k])/dk,(half[k]-o[k])/dk
        lo,hi=np.minimum(t1,t2),np.maximum(t1,t2); ins=abs(o[k])<=half[k]
        lo=np.where(par,-np.inf if ins else np.inf,lo)
        hi=np.where(par, np.inf if ins else -np.inf,hi)
        tmin,tmax=np.maximum(tmin,lo),np.minimum(tmax,hi)
    h=(tmax>=np.maximum(tmin,0.))&(tmax>0)
    return (uu[h],vv[h],np.maximum(tmin[h],0.1)) if h.sum()>=30 else None

rows=[]
for i in range(0,len(files),3):
    if not os.path.exists(dpath(i)): continue
    an=load(files[i]); s=an['sensors']['CAM_FRONT']
    R=np.array(Image.open(dpath(i))).astype(np.float64); H,W=R.shape
    for b in an['bounding_boxes']:
        if b['class']!='vehicle' or 'world_cord' not in b: continue
        r=ray_hits(b,s,W,H)
        if r is None: continue
        uu,vv,t=r
        if t.min()<4 or t.min()>60: continue
        res = R[vv,uu]-t                      # SCALE=1.0 가정
        core = res[np.abs(res)<3.0]           # 가림/배경 제거, 표면 클러스터만
        if core.size < 20: continue
        rows.append((float(np.median(t)), float(np.median(core))))

t=np.array([r[0] for r in rows]); e=np.array([r[1] for r in rows])
print(f'박스 {len(t)}개\n')
print(f'{"거리구간":<12}{"n":>5}{"잔차중앙(m)":>13}')
for lo,hi in [(4,10),(10,15),(15,20),(20,30),(30,40),(40,60)]:
    m=(t>=lo)&(t<hi)
    if m.sum(): print(f'{f"{lo}-{hi}m":<12}{m.sum():>5}{np.median(e[m]):>13.3f}')
a,b0 = np.polyfit(t,e,1)
print(f'\n선형적합  잔차 = {a:+.5f}*t {b0:+.3f}')
print(f'  거리비례 성분 a = {a:+.4f}  ->  스케일오차라면 SCALE={1/(1+a):.3f}')
print(f'  고정 오프셋  b = {b0:+.3f} m  (OBB앞면-차체표면 간격)')
print('\n판정:', '스케일 오차 (a가 지배적)' if abs(a)>0.008 else
      '기하 편향 -> SCALE = 1.000 사용 권장')
