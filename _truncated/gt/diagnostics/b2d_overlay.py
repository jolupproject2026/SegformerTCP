# ray-OBB를 이용한 depth map 
import gzip, json, glob, os
import numpy as np
from PIL import Image, ImageDraw

load = lambda f: json.load(gzip.open(f)) if f.endswith('.gz') else json.load(open(f))
DEPTH_IS_EUCLIDEAN = False   # 화면 가장자리만 유독 가려짐으로 나오면 True

def decode_depth(path):
    a = np.array(Image.open(path))
    if a.ndim == 2:
        return 1000.0*np.exp((a.astype(np.float64)/255.0-1.0)*5.70378), 'log-gray'
    a = a[..., :3].astype(np.float64)
    if np.array_equal(a[...,0], a[...,1]) and np.array_equal(a[...,1], a[...,2]):
        return 1000.0*np.exp((a[...,0]/255.0-1.0)*5.70378), 'log-gray'
    norm = (a[...,0] + a[...,1]*256.0 + a[...,2]*65536.0)/(256.0**3-1.0)
    return 1000.0*norm, 'raw-24bit'

def project(pts, s):
    K, W2C = np.array(s['intrinsic'],float), np.array(s['world2cam'],float)
    pts = np.atleast_2d(np.asarray(pts,float))
    P = np.concatenate([pts, np.ones((len(pts),1))],1)
    c = (W2C @ P.T).T[:,:3]
    cv = np.stack([c[:,1], -c[:,2], c[:,0]],1)
    uv = (K @ cv.T).T
    return uv[:,:2]/np.clip(uv[:,2:3],1e-6,None), cv[:,2]

def box_frame(b):
    """world_cord 8코너 -> (중심, 단위축 3개, 반크기 3개)"""
    c = np.array(b['world_cord'], float)
    ex, ey, ez = c[4]-c[0], c[2]-c[0], c[1]-c[0]
    center = c[0] + 0.5*(ex+ey+ez)
    A = np.stack([ex,ey,ez]); L = np.linalg.norm(A,axis=1)
    return center, A/np.clip(L[:,None],1e-9,None), L/2.0

def visibility(b, s, dm, m_rel=0.03, m_abs=0.3):
    K   = np.array(s['intrinsic'],float)
    C2W = np.linalg.inv(np.array(s['world2cam'],float))
    Rc, Cw = C2W[:3,:3], C2W[:3,3]
    H, W = dm.shape
    center, axes, half = box_frame(b)

    uv, dz = project(np.array(b['world_cord'],float), s)
    front = dz > 0.1
    if not front.any(): return None
    if front.all():
        u0 = max(int(np.floor(uv[front,0].min())),0); u1 = min(int(np.ceil(uv[front,0].max())),W-1)
        v0 = max(int(np.floor(uv[front,1].min())),0); v1 = min(int(np.ceil(uv[front,1].max())),H-1)
    else:                       # 일부 코너가 카메라 뒤 -> 전체 화면 탐색
        u0,v0,u1,v1 = 0,0,W-1,H-1
    if u1<u0 or v1<v0: return None

    uu, vv = np.meshgrid(np.arange(u0,u1+1), np.arange(v0,v1+1))
    uu, vv = uu.ravel(), vv.ravel()
    pix  = np.stack([uu, vv, np.ones_like(uu)]).astype(float)
    dcv  = np.linalg.inv(K) @ pix                    # z성분 = 1
    dcam = np.stack([dcv[2], dcv[0], -dcv[1]])       # UE 카메라계 (x전방)
    dw   = Rc @ dcam                                 # t == planar depth

    o = axes @ (Cw - center)
    d = axes @ dw
    tmin = np.full(uu.size,-np.inf); tmax = np.full(uu.size, np.inf)
    for k in range(3):
        par = np.abs(d[k]) < 1e-9
        dk  = np.where(par, 1.0, d[k])
        t1, t2 = (-half[k]-o[k])/dk, (half[k]-o[k])/dk
        lo, hi = np.minimum(t1,t2), np.maximum(t1,t2)
        ins = abs(o[k]) <= half[k]
        lo = np.where(par, -np.inf if ins else np.inf, lo)
        hi = np.where(par,  np.inf if ins else -np.inf, hi)
        tmin, tmax = np.maximum(tmin,lo), np.minimum(tmax,hi)

    hit = (tmax >= np.maximum(tmin,0.0)) & (tmax > 0)
    if hit.sum() < 4: return None
    dnear = np.maximum(tmin[hit], 0.1)
    if DEPTH_IS_EUCLIDEAN:
        dnear = dnear * np.linalg.norm(dcam[:,hit], axis=0)
    dmap   = dm[vv[hit], uu[hit]]
    margin = np.maximum(m_abs, m_rel*dnear)
    return dict(vis=float((dmap > dnear-margin).mean()),
                npix=int(hit.sum()),
                res=float(np.median(dmap-dnear)),      # 진단용 잔차
                dist=float(np.median(dnear)),
                box=(u0,v0,u1,v1))

clip    = 'AccidentTwoWays_Town12_Route1444_Weather0'
files   = sorted(glob.glob(f'{clip}/anno/*'))
rgb_dir = f'{clip}/camera/rgb_front'
ext     = sorted(os.listdir(rgb_dir))[0].split('.')[-1]
os.makedirs('/tmp/ov', exist_ok=True)

for i in [40, 90, 140, 174]:
    a  = load(files[i]); s = a['sensors']['CAM_FRONT']
    dm, mode = decode_depth(f'{clip}/camera/depth_front/{i:05d}.png')
    im = Image.open(f'{rgb_dir}/{i:05d}.{ext}').convert('RGB')
    if im.size != (dm.shape[1], dm.shape[0]):
        print(f'  !! 해상도 불일치 rgb{im.size} vs depth{dm.shape[::-1]}')
    d = ImageDraw.Draw(im)

    rows = []
    for b in a['bounding_boxes']:
        if b['class'] not in ('vehicle','walker') or 'world_cord' not in b: continue
        uv, dz = project(np.array(b['world_cord']), s)
        if (dz<=0.5).all() or dz.min()>60: continue
        r = visibility(b, s, dm)
        if r is None: continue
        v = r['vis']
        col = (0,255,0) if v>0.7 else ((255,165,0) if v>0.3 else (255,0,0))
        d.rectangle(list(r['box']), outline=col, width=3)
        d.text((r['box'][0]+4, r['box'][1]+4), f'{v:.2f}', fill=col)
        rows.append(r)
    im.save(f'/tmp/ov/{i:05d}.png')

    v = np.array([r['vis'] for r in rows]) if rows else np.zeros(0)
    print(f'frame {i:>3} [{mode}] actor {len(v):>2}개 | '
          f'보임 {(v>0.7).sum()} / 부분 {((v>0.3)&(v<=0.7)).sum()} / 가려짐 {(v<=0.3).sum()}')
    for r in sorted(rows, key=lambda x: x['dist'])[:3]:
        print(f'    d={r["dist"]:6.1f}m  vis={r["vis"]:.2f}  '
              f'잔차(depth-표면)={r["res"]:+7.2f}m  px={r["npix"]}')
