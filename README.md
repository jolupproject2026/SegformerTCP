# SegformerTCP


## 순차적으로 실행 -> carla 환경 다운받기

`
from google.colab import drive
drive.mount('/content/drive')
`

### GPU가 정상적으로 할당되었는지 확인 필요

### CARLA 다운로드
`!wget https://carla-releases.s3.eu-west-3.amazonaws.com/Linux/CARLA_0.9.13.tar.gz`

### 압축 풀 폴더 생성 및 압축 해제
```python
!mkdir carla
!tar -xf CARLA_0.9.13.tar.gz -C carla

!pip install carla==0.9.13

import os
import time
```

### 백그라운드에서 CARLA 서버 실행 (화면 렌더링 끄기, 소리 끄기)
`os.system('nohup ./carla/CarlaUE4.sh -RenderOffScreen -nosound &')`

### 서버가 완전히 켜질 때까지 15초 정도 대기
```python
print("CARLA 서버 부팅 중...")
time.sleep(15)
print("서버 부팅 완료! 이제 파이썬 코드를 실행할 수 있습니다.")
```
