import gzip, json, glob, os, sys, collections
import numpy as np
from PIL import Image

def load(f):
    return json.load(gzip.open(f)) if f.endswith('.gz') else json.load(open(f))

clips = sorted(d for d in glob.glob('*') if os.path.isdir(os.path.join(d, 'anno')))
print(f'클립 {len(clips)}개 발견\n')

print(f'{"클립":<46} {"프레임":>5} {"veh(max/avg)":>13} {"wlk":>4} {"동적>=2":>8}')
print('-' * 82)

rows = []
for c in clips:
    files = sorted(glob.glob(f'{c}/anno/*'))
    if not files:
        continue
    veh, wlk = [], []
    for f in files:
        cnt = collections.Counter(b['class'] for b in load(f)['bounding_boxes'])
        veh.append(cnt.get('vehicle', 0))
        wlk.append(cnt.get('walker', 0))
    veh, wlk = np.array(veh), np.array(wlk)
    dyn = ((veh + wlk) >= 2).mean() * 100
    rows.append((c, len(files), veh, wlk, dyn))
    print(f'{c[:45]:<46} {len(files):>5} {veh.max():>6}/{veh.mean():>6.1f} {wlk.max():>4} {dyn:>7.0f}%')

# 가장 밀도 높은 클립으로 상세 검증
best = max(rows, key=lambda r: r[4])[0]
print(f'\n{"="*82}\n상세 검증 대상: {best}\n{"="*82}')

files = sorted(glob.glob(f'{best}/anno/*'))
mid_i = len(files) // 2
mid = load(files[mid_i])

w = [b for b in mid['bounding_boxes'] if b['class'] in ('walker', 'vehicle')]
print('\n[동적 actor 필드]')
if w:
    print('  ', sorted(w[0].keys()))
    print('   world_cord 존재:', 'world_cord' in w[0])
else:
    print('   중간 프레임에 동적 actor 없음')

print('\n[sensors]')
for k, v in mid['sensors'].items():
    print(f'  {k}: {sorted(v.keys()) if isinstance(v, dict) else type(v).__name__}')

print('\n[instance ID 매칭]')
png = f'{best}/camera/instance_front/{mid_i:05d}.png'
if os.path.exists(png):
    img = np.array(Image.open(png))[:, :, :3].astype(int)
    ids_img = set(np.unique((img[:, :, 1] << 8) | img[:, :, 2]).tolist()) - {0}
    ids_ann = {int(b['id']) for b in mid['bounding_boxes']}
    hit = ids_ann & ids_img
    print(f'  이미지 고유 ID: {len(ids_img)}개 / anno ID: {len(ids_ann)}개')
    print(f'  교집합: {len(hit)}개  -> {sorted(hit)[:15]}')
    print(f'  매칭률: {len(hit)/max(len(ids_ann),1)*100:.0f}%')
else:
    print('  파일 없음:', png)
