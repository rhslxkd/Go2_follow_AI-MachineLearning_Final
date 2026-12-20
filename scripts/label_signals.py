# 라벨 초안용 신호: 속도, 몸통 yaw, 앞뒤 속도
#   라벨은 영상 전체를 보고 만드므로 미래 프레임까지 쓰는 '가운데 기준' 평활을 쓴다 (모델 입력과 다름)
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KP_DIR = os.path.join(ROOT, "data", "raw_keypoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
START_LINE = 1.0   # 위치 복원 때 뺀 값. 카메라 거리 = 저장 Z + 1.0


def centered(x, win, how="mean"):
    s = pd.Series(x).rolling(win, center=True, min_periods=1)
    return (s.median() if how == "median" else s.mean()).to_numpy()


def signals(name):
    z = np.load(f"{KP_DIR}/{name}.npz", allow_pickle=True)
    fps = float(z["fps"])
    d = z["data"].astype(float)
    frames = d[::33, 0].astype(int)            # 원본 영상의 프레임 번호
    P3 = d[:, 2:5].reshape(-1, 33, 3)          # MediaPipe 3D (엉덩이 원점)
    uv = z["uv"]                               # 화면 좌표 0~1
    traj = np.load(f"{PROC_DIR}/{name}_traj.npy")
    tgt = np.load(f"{PROC_DIR}/{name}_target.npy")
    move = (traj - tgt)[:, 0]                  # 위치 복원에서 더한 이동량
    X = centered(centered(move[:, 0], 9, "median"), 15)
    Z = centered(centered(move[:, 2] + START_LINE, 9, "median"), 15)   # 카메라~사람 거리 (m)
    vx, vz = np.gradient(X) * fps, np.gradient(Z) * fps
    v = centered(np.hypot(vx, vz), 15)         # 속도 (m/s)
    vz = centered(vz, 15)                      # 앞뒤 속도 (음수 = 카메라 쪽으로 옴)
    # 몸통 방향: 오른쪽→왼쪽 어깨·골반 벡터를 x-z 평면에서 본 각도. 왼쪽으로 돌면 커진다
    vec = (P3[:, 11] - P3[:, 12]) + (P3[:, 23] - P3[:, 24])
    yaw = np.degrees(np.unwrap(np.arctan2(vec[:, 2], vec[:, 0])))
    yaw = centered(yaw, 21)                    # 걸음마다 어깨가 흔들리는 것(약 1 Hz)을 0.7초로 누름
    rate = centered(np.gradient(yaw) * fps, 9) # 각속도 (deg/s), + = 왼쪽
    off = ((uv[:, :, 0] < 0) | (uv[:, :, 0] > 1) | (uv[:, :, 1] > 1)).any(1)   # 몸 일부가 화면 밖
    return dict(frames=frames, fps=fps, X=X, Z=Z, v=v, vz=vz, yaw=yaw, rate=rate, off=off,
                n_total=int(z["total_frames"]))
