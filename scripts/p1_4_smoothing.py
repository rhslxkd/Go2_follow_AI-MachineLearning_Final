# 스무딩: 복원한 궤적의 이동량에 과거 프레임만 쓰는 지수 이동 평균(EMA)을 적용한다
#   문제: 위치 떨림은 작아도(거리의 약 1.4%), 프레임 간 차이로 속도를 구하면 fps 배로 커져 걷는 중 속도가 크게 출렁인다
#   과거 프레임만 쓰는 이유: 실행 중에는 미래 프레임을 쓸 수 없다
#   입력: data/processed/{name}_traj.npy, data/processed/{name}_target.npy
#   출력: data/processed/{name}_smooth.npy
import os
import sys
import numpy as np
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_3_trajectory import load, PROCESSED_DIR, CLIPS
NAME = "h_35_wide"
CHOSEN = 0.2    # EMA 시정수 (초)


def ema(x, tau, fps):
    """과거 프레임만 쓰는 지수 이동 평균: y[t] = y[t-1] + a (x[t] - y[t-1]), a = 1 - exp(-1 / (fps tau))"""
    if tau <= 0:
        return x.copy()
    a = 1 - np.exp(-1 / (fps * tau))
    y = np.empty_like(x)
    y[0] = x[0]
    for t in range(1, len(x)):
        y[t] = y[t - 1] + a * (x[t] - y[t - 1])
    return y


def main():
    frames, P3, P2, target, W, H, fps = load(NAME)
    traj = np.load(f"{PROCESSED_DIR}/{NAME}_traj.npy")
    root = (traj - target)[:, 0][:, [2, 0]] # 궤적 재생성에서 더한 이동량: [앞뒤, 좌우] (m)
    sm = np.stack([ema(root[:, 0], CHOSEN, fps), ema(root[:, 1], CHOSEN, fps)], 1)
    out = target.copy() # 제공 후처리 결과에, 스무딩한 이동량을 더함
    out[:, :, 2] += sm[:, 0][:, None]
    out[:, :, 0] += sm[:, 1][:, None]
    np.save(f"{PROCESSED_DIR}/{NAME}_smooth.npy", out)

    # 새로 찍은 클립에도 같은 강도(CHOSEN)로 적용: 이동량만 스무딩하고 자세는 그대로 둔다 (같은 카메라라 fps 도 같음)
    for path in sorted(glob(f"{PROCESSED_DIR}/*_traj.npy")):
        name = os.path.basename(path)[:-9]  # "{name}_traj.npy" 에서 이름만
        if name in CLIPS:
            continue
        clip, base = np.load(path), np.load(f"{PROCESSED_DIR}/{name}_target.npy")
        move = (clip - base)[:, 0][:, [2, 0]]   # 궤적 재생성에서 더한 이동량: [앞뒤, 좌우] (m)
        move = np.stack([ema(move[:, 0], CHOSEN, fps), ema(move[:, 1], CHOSEN, fps)], 1)
        base[:, :, 2] += move[:, 0][:, None]
        base[:, :, 0] += move[:, 1][:, None]
        np.save(f"{PROCESSED_DIR}/{name}_smooth.npy", base)
        print(f"{name}: 같은 강도({CHOSEN}초)로 스무딩 → {name}_smooth.npy")


if __name__ == "__main__":
    main()