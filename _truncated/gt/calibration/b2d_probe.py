import gzip, json, glob, os
import numpy as np
from PIL import Image

load = lambda f: json.load(gzip.open(f)) if f.endswith('.gz') else json.load(open(f))
clip  = 'AccidentTwoWays_Town12_Route1444_Weather0'
files = sorted(glob.glob(f'{clip}/anno/*'))
dpath = lambda i: f'{clip}/camera/depth_front/{i:05d}.png'

# ---------- 1. 원시 이미지 정보 ----------
im0 = Image.open(dpath(40))
a0  = np.array(im0)
print(f'PIL mode={im0.mode}  size={im0.size}  dtype={a0.dtype}  shape={a0.shape}')
print(f'  min={a0.min()}  max={a0.max()}  uniq={len(np.unique(a0))}')
if a0.ndim == 3:
    for k,n in enumerate('RGBA'[:a0.shape[2]]):
        c = a0[...,k]; print(f'  {n}: min={c.min():5d} max={c.max():5d} uniq={len(np.unique(c)):5d}')
    print('  R==G==B ?', np.array_equal(a0[...,0],a0[...,1]) and np.array_equal(a0[...,1],a0[...,2]))
if im0.mode == 'P':
    print('  !! 팔레트 이미지 -> convert("RGB") 필요')

# ---------- 2. anno 구조 ----------
a = load(files[40])
cls = {}
for b in a['bounding_boxes']: cls[b.get('class','?')] = cls.get(b.get('class','?'),0)+1
print('\nclass 분포:', cls)
print('bbox keys :', sorted(a['bounding_boxes'][0].keys()))

# ---------- 3. 후보 디코더 ----------
def build(arr, mode):
    A = arr.astype(np.float64)
    if mode == 'P': A = np.array(Image.open(dpath(40)).convert('RGB')).astype(np.float64)
    d = {}
    if A.ndim == 2:
        d['log_gray8']   = 1000*np.exp((A/255.0-1)*5.70378)
        d['linear_v=m']  = A.copy()
        d['linear_1000'] = 1000*A/255.0
        if A.max() > 255:
            d['u16_mm']    = A/1000.0
            d['u16_cm']    = A/100.0
            d['u16_div256']= A/256.0
            d['log_gray16']= 1000*np.exp((A/65535.0-1)*5.70378)
    else:
        R,G,B = A[...,0],A[...,1],A[...,2]
        d['raw24_RGB']  = 1000*(R+G*256+B*65536)/(256.0**3-1)
        d['raw24_BGR']  = 1000*(B+G*256+R*65536)/(256.0**3-1)
        d['log_gray8']  = 1000*np.exp((R/255.0-1)*5.70378)
        d['linear_v=m'] = R.copy()
        d['linear_1000']= 1000*R/255.0
    return d

def project(pts, s):
    K, W2C = np.array(s['intrinsic'],float), np.array(s['world2cam'],float)
    pts = np.atleast_2d(np.asarray(pts,float))
    P = np.concatenate([pts, np.ones((len(pts),1))],1)
    c = (W2C @ P.T).T[:,:3]
    cv = np.stack([c[:,1], -c[:,2], c[:,0]],1)
    uv = (K @ cv.T).T
    return uv[:,:2]/np.clip(uv[:,2:3],1e-6,None), cv[:,2]

# ---------- 4. 캘리브레이션 샘플 수집 ----------
samples = []   # (기하 거리, 박스 중앙패치 픽셀좌표, 프레임)
for i in range(0, len(files), 7):
    if not os.path.exists(dpath(i)): continue
    an = load(files[i]); s = an['sensors']['CAM_FRONT']
    for b in an['bounding_boxes']:
        if b.get('class') not in ('vehicle','walker') or 'world_cord' not in b: continue
        c  = np.array(b['world_cord'],float)
        uv, dz = project(c, s)
        if (dz<=0.5).any() or dz.min()>50 or dz.min()<5: continue   # ego/근접 제외
        cx, cy = uv[:,0].mean(), uv[:,1].mean()
        w  = uv[:,0].max()-uv[:,0].min(); h = uv[:,1].max()-uv[:,1].min()
        if w<25 or h<25: continue
        samples.append((float(dz.min()), i, cx, cy, w, h))
print(f'\n캘리브레이션 샘플 {len(samples)}개 (5~50m, 화면상 25px 이상)')

# ---------- 5. 채점 ----------
cache = {}
def get(i, name):
    if i not in cache:
        img = Image.open(dpath(i)); arr = np.array(img)
        cache[i] = build(arr, img.mode)
    return cache[i][name]

names = list(build(a0, im0.mode).keys())
print(f'\n{"디코더":<14}{"중앙값잔차":>10}{"|잔차|중앙":>11}{"상관 r":>9}{"잔차>-1m":>10}{"depth범위":>18}')
print('-'*74)
res = {}
for nm in names:
    g, m = [], []
    for (d, i, cx, cy, w, h) in samples:
        dm = get(i, nm); H, W = dm.shape
        x0,x1 = int(cx-w*0.1), int(cx+w*0.1); y0,y1 = int(cy-h*0.1), int(cy+h*0.1)
        x0,y0 = max(x0,0), max(y0,0); x1,y1 = min(x1,W), min(y1,H)
        if x1<=x0 or y1<=y0: continue
        g.append(d); m.append(float(np.median(dm[y0:y1, x0:x1])))
    if len(g) < 10: continue
    g, m = np.array(g), np.array(m); r = m-g
    dm0 = get(samples[0][1], nm)
    sc = (np.median(np.abs(r)), )
    res[nm] = np.median(np.abs(r))
    print(f'{nm:<14}{np.median(r):>10.2f}{np.median(np.abs(r)):>11.2f}'
          f'{np.corrcoef(g,m)[0,1]:>9.3f}{(r>-1).mean():>10.1%}'
          f'{f"{dm0.min():.1f}~{dm0.max():.1f}m":>18}')
if res:
    best = min(res, key=res.get)
    print(f'\n>>> 최적 디코더: {best}  (|잔차| 중앙값 {res[best]:.2f}m)')
