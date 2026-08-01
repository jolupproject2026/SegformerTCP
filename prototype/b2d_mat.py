import gzip, json, glob, os
import numpy as np
np.set_printoptions(precision=3, suppress=True)

load = lambda f: json.load(gzip.open(f)) if f.endswith('.gz') else json.load(open(f))
clip = 'AccidentTwoWays_Town12_Route1444_Weather0'
files = sorted(glob.glob(f'{clip}/anno/*'))
a = load(files[len(files)//2])
s = a['sensors']['CAM_FRONT']

W2C = np.array(s['world2cam'])
print('[world2cam]'); print(W2C)
print('\n[intrinsic]'); print(np.array(s['intrinsic']))
print('\n[cam2ego]'); print(np.array(s['cam2ego']))

print('\n===== 카메라 위치 후보 =====')
print('sensor.location      :', np.array(s['location']))
print('ego (anno x,y,theta) :', a['x'], a['y'], a['theta'])
print('-')
print('inv(W2C)[:3,3]       :', np.linalg.inv(W2C)[:3,3])
print('inv(W2C.T)[:3,3]     :', np.linalg.inv(W2C.T)[:3,3])
print('W2C[:3,3]            :', W2C[:3,3])
print('W2C.T[:3,3]          :', W2C.T[:3,3])

print('\n[rgb 확장자]', sorted(os.listdir(f'{clip}/camera/rgb_front'))[:2])
