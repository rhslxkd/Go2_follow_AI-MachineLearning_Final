# 궤적 재생성: 화면 속 몸통 크기로 사람의 위치(앞뒤 Z, 좌우 X)를 복원 (35 cm 광각)
#   입력: data/raw_keypoints/{name}.npz (data, uv, width, height, fps)
#         data/processed/{name}_target.npy (제공 후처리 결과)
#   출력: data/processed/{name}_traj.npy
import os
import numpy as np
import pandas as pd
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")

CLIPS = ["h_35_wide"]   # 보정용 클립: 1 m, 3 m, 5 m 지점에 멈춰 서는 영상
STOPS_GT = {"h_35_wide": [1.0, 3.0, 5.0]}   # 정지 지점의 카메라~사람 거리(m). 보정에는 3 m만 쓴다
CAL_STOP = 3.0  # 보정 지점: 몸 전체가 보이는 3 m (1 m는 어깨가 잘림)
START_LINE = 1.0    # 출발 위치(m). 궤적에서 0으로 둠
SHOULDERS, HIPS = [11, 12], [23, 24]
WIN = 15    # 0.5초 (30 fps)
STILL_TOL = 0.05    # 1초 동안 화면 속 몸통 크기 변화가 5% 미만이면 '정지'


def load(name):
    npz = np.load(f"{RAW_KEYPOINT_DIR}/{name}.npz", allow_pickle=True)
    data = npz["data"].astype(float)
    frames = data[::33, 0].astype(int)
    P3 = data[:, 2:5].reshape(-1, 33, 3)    # 3D 좌표 (m)
    W, H = int(npz["width"]), int(npz["height"])
    P2 = npz["uv"] * np.array([W, H])   # 2D 좌표 (px)
    target = np.load(f"{PROCESSED_DIR}/{name}_target.npy")
    assert len(frames) == len(P2) == len(target), "프레임 수 불일치"
    return frames, P3, P2, target, W, H, float(npz["fps"])


def torso_len(P):
    """어깨 중심 ~ 엉덩이 중심 길이 (프레임별)"""
    return np.linalg.norm(P[:, SHOULDERS].mean(1) - P[:, HIPS].mean(1), axis=1)


def find_stops(L2D):
    """화면 속 몸통 크기가 1초 동안 거의 안 변하는 구간 = 정지 (가장 긴 3개, 시간순)"""
    m = pd.Series(L2D).rolling(WIN, center=True, min_periods=5).median().to_numpy()
    change = np.full(len(m), np.inf)
    change[WIN:-WIN] = np.abs(m[2 * WIN:] - m[:-2 * WIN]) / m[WIN:-WIN]
    segs, start = [], None
    for i, s in enumerate(np.append(change < STILL_TOL, False)):
        if s and start is None:
            start = i
        elif not s and start is not None:
            if i - start >= 2 * WIN:    # 1초 이상 정지
                segs.append((start, i))
            start = None
    return sorted(sorted(segs, key=lambda s: s[1] - s[0])[-3:])


def main():
    for name in CLIPS:
        frames, P3, P2, target, W, H, fps = load(name)
        gts = STOPS_GT[name]
        L3D = np.median(torso_len(P3))  # 실제 몸통 길이: 변하지 않으므로 클립 중앙값
        L2D = torso_len(P2) # 화면 속 몸통 길이 (px)
        stops = find_stops(L2D)
        if len(stops) != len(gts):
            print(f"[확인] {name}: 정지 구간 {len(stops)}개 (예상 {len(gts)}개) → 보정 구간 확인 필요")
            if not stops:
                continue
        if len(stops) < len(gts):
            gts = gts[-len(stops):] # 가까운 정지가 검출 안 됐으면 먼 쪽부터 맞춤
        ci = gts.index(CAL_STOP)
        cal = slice(*stops[ci])

        # 몸통 방식: K = 거리 × 화면 속 몸통 길이
        K = np.median(CAL_STOP * L2D[cal])
        f = K / L3D # 초점거리 (px)
        Z = K / L2D # 앞뒤 거리 (m) = f·L3D/L2D
        X = (P2[:, HIPS, 0].mean(1) - W / 2) * Z / f    # 좌우 위치 (m), 화면 중심 기준
        print(f"{name}: 보정 → 초점거리 {f:.1f} px, 몸통 길이 {L3D:.3f} m, 거리 {Z.min():.2f}~{Z.max():.2f} m")

        traj = target.copy()    # 제공 후처리 결과에 위치만 더함
        traj[:, :, 0] += X[:, None]
        traj[:, :, 2] += (Z - START_LINE)[:, None]  # 출발 위치(1 m)를 0으로
        np.save(f"{PROCESSED_DIR}/{name}_traj.npy", traj)

        # 나머지 클립 전부: 보정을 다시 하지 않고 위에서 구한 K, f 만 적용 (같은 사람, 같은 카메라·렌즈·해상도라는 전제)
        names = sorted(os.path.basename(p)[:-4] for p in glob(f"{RAW_KEYPOINT_DIR}/*.npz"))
        for name in [n for n in names if n not in CLIPS]:
            frames, P3, P2, target, W, H, fps = load(name)
            Z = K / torso_len(P2)
            X = (P2[:, HIPS, 0].mean(1) - W / 2) * Z / f
            traj = target.copy()
            traj[:, :, 0] += X[:, None]
            traj[:, :, 2] += (Z - START_LINE)[:, None]
            np.save(f"{PROCESSED_DIR}/{name}_traj.npy", traj)
            print(f"{name}: 보정값 재사용 → 거리 {Z.min():.2f}~{Z.max():.2f} m, 좌우 {X.min():.2f}~{X.max():.2f} m, {len(Z) / fps:.1f} s")


if __name__ == "__main__":
    main()