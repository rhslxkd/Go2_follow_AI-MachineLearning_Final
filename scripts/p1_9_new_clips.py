# 12/14 새 테스트 영상(G·P·H)과 추가 영상(X) 전처리: p1_2(높이 보정) → p1_3(거리·좌우 복원) → p1_4(스무딩)
#   기존 A~F 결과는 건드리지 않고, 이름을 준 영상만 처리한다 (p1_2·p1_3·p1_4 의 함수를 그대로 쓴다)
#   거리 환산값 K (Z = K / 화면 속 몸통 길이):
#     본인(G·H·X): 기존 K 그대로 (h_35_wide 의 3 m 정지에서 구한 값. 같은 사람·카메라)
#     다른 사람(P): 이 사람의 몸통 길이가 다르므로 K 를 따로 구한다
#       → 모든 영상이 2 m 선에 서서 3초로 시작하므로, P 영상 5개의 시작 3초 화면 속 몸통 길이 중앙값 × 2 m
#       (보정 클립을 따로 찍지 못해 이 방법을 씀. 대신 P 의 시작 거리는 2 m 로 '맞춰진' 값이라 검증에 못 쓴다)
#   사용: python scripts/p1_9_new_clips.py
import os
import sys
import types
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.modules.setdefault("utils.viser_test", types.SimpleNamespace(PoseViser=None))   # p1_2 의 3D 뷰어는 안 띄운다
from scripts.p1_2_post_processing import load_raw_keypoints, create_height_corrected_target, export_unity_csv
from scripts.p1_3_trajectory import load, torso_len, CLIPS, CAL_STOP, START_LINE, HIPS, find_stops, STOPS_GT
from scripts.p1_4_smoothing import ema, CHOSEN

RAW = os.path.join(ROOT, "data", "raw_keypoints")
OUT = os.path.join(ROOT, "data", "processed")
SELF = [f"{p}{i}" for p in "GHX" for i in range(1, 6)]
OTHER = [f"P{i}" for i in range(1, 6)]
START = 90      # 시작 3초 (2 m 선에 서 있음)


def step1(name):
    raw = load_raw_keypoints(f"{RAW}/{name}.npz")
    np.save(f"{OUT}/{name}_raw.npy", raw)
    tgt = create_height_corrected_target(raw)
    np.save(f"{OUT}/{name}_target.npy", tgt)
    export_unity_csv(tgt, f"{OUT}/{name}_target.csv")


def own_K():
    """p1_3 와 같은 방법으로 본인 K, f 를 다시 구한다 (h_35_wide 의 3 m 정지)"""
    name = CLIPS[0]
    _, P3, P2, _, _, _, _ = load(name)
    gts, L3D, L2D = list(STOPS_GT[name]), np.median(torso_len(P3)), torso_len(P2)
    stops = find_stops(L2D)
    if len(stops) < len(gts):
        gts = gts[-len(stops):]
    s = stops[gts.index(CAL_STOP)]
    K = np.median(CAL_STOP * L2D[slice(*s)])
    return K, K / L3D


def step2(name, K, f):
    _, P3, P2, target, W, H, fps = load(name)
    Z = K / torso_len(P2)
    X = (P2[:, HIPS, 0].mean(1) - W / 2) * Z / f
    traj = target.copy()
    traj[:, :, 0] += X[:, None]
    traj[:, :, 2] += (Z - START_LINE)[:, None]
    np.save(f"{OUT}/{name}_traj.npy", traj)
    sm = target.copy()
    sm[:, :, 2] += ema(Z - START_LINE, CHOSEN, fps)[:, None]
    sm[:, :, 0] += ema(X, CHOSEN, fps)[:, None]
    np.save(f"{OUT}/{name}_smooth.npy", sm)
    return Z, X, fps


def main():
    names = [n for n in SELF + OTHER if os.path.exists(f"{RAW}/{n}.npz")]
    for n in names:
        step1(n)
    K, f = own_K()
    print(f"본인 K {K:.1f}, 초점거리 {f:.1f} px (h_35_wide 3 m 정지)")
    # P 전용 K: 시작 3초의 화면 속 몸통 길이 × 2 m, 3D 몸통 길이는 P 영상들의 중앙값
    L2 = np.median(np.concatenate([torso_len(load(n)[2])[:START] for n in OTHER if n in names]))
    L3 = np.median(np.concatenate([torso_len(load(n)[1]) for n in OTHER if n in names]))
    KP = 2.0 * L2
    fP = KP / L3
    print(f"P K {KP:.1f} (본인 K 의 {KP / K:.2f}배), 초점거리 {fP:.1f} px, P 3D 몸통 {L3:.3f} m")
    print(f"{'영상':4s} {'K':>5s} {'시작 3초 거리(m)':>16s} {'본인 K 로 쟀다면':>16s} {'최대 거리':>8s} {'좌우 범위':>14s} {'길이':>6s}")
    for n in names:
        kk, ff = (KP, fP) if n in OTHER else (K, f)
        Z, X, fps = step2(n, kk, ff)
        z0 = np.median(Z[:START])
        alt = np.median((K / torso_len(load(n)[2]))[:START]) if n in OTHER else z0
        print(f"{n:4s} {'P' if n in OTHER else '본인':>5s} {z0:16.2f} {alt:16.2f} {Z.max():8.2f} {X.min():+6.2f}~{X.max():+5.2f} {len(Z) / fps:5.1f}s")


if __name__ == "__main__":
    main()
