# 데이터셋: 영상마다 '프레임 단위 표'(입력 3종 + 라벨)를 만든다. 1초 창은 p3 에서 이 표로 자른다
#   라벨: data/labels/clips.csv (구간표) → 프레임마다 라벨. 제외는 -1
#   입력 (모두 33관절 × xyz):
#     raw    : MediaPipe 원본 3D (엉덩이 원점)  ← 제공 베이스라인 입력
#     traj   : 높이 보정 자세 + 복원한 위치(p1_3). 창의 마지막 프레임 위치를 원점으로 옮겨 '지난 1초 동안 얼마나 움직였나'를 담는다
#     smooth : traj 와 같고 위치에 과거만 쓰는 0.2초 EMA(p1_4)
#   분할: A~E = 학습(검증은 p3 에서 장소 단위로), F = 테스트 전용. 이름 첫 글자로 나눈다
#   출력: data/dataset/frames.npz, data/dataset/labels.json
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
KP_DIR = ROOT / "data" / "raw_keypoints"
PROC_DIR = ROOT / "data" / "processed"
# 라벨 세트: 환경변수 LABEL_SET 으로 고른다. 경로가 통째로 갈라져 두 세트의 결과가 섞이거나 덮어써지지 않는다
#   manual (기본) = clips_manual.csv : 30개 영상을 프레임 단위로 직접 다시 라벨  → data/dataset_manual, results_manual, checkpoints_manual  (보고서 본문)
#   auto          = clips.csv        : 신호 기반 자동 초안 + 사람 검수 7건      → data/dataset, results, checkpoints  (강건성 비교용)
#   예: LABEL_SET=auto python scripts/p3_train.py ...   (안 주면 manual)
LABEL_SET = os.environ.get("LABEL_SET", "manual")
assert LABEL_SET in ("auto", "manual"), f"LABEL_SET={LABEL_SET} (auto 또는 manual)"
_SUF = "" if LABEL_SET == "auto" else f"_{LABEL_SET}"
LABEL_CSV = ROOT / "data" / "labels" / ("clips.csv" if LABEL_SET == "auto" else f"clips_{LABEL_SET}.csv")
OUTPUT_DIR = ROOT / "data" / f"dataset{_SUF}"
RESULTS_DIR = ROOT / f"results{_SUF}"
CKPT_DIR = ROOT / f"checkpoints{_SUF}"

CLASSES = ["stop", "go", "left", "right", "back"]     # 혼동 행렬 축 순서도 이 순서
SEQ_LENGTH = 30
MAX_EXCLUDE = 10        # 창 안에 제외 프레임이 이보다 많으면 버림 (평가 창은 항상 이 값. 학습 창은 p3 --train_max_exclude 로 바꿀 수 있음)
# 학습 장소: 기본 A~E. 환경변수 TRAIN_PLACES 로 바꿀 수 있다 (실험 9: TRAIN_PLACES=ABCDEGH → 본인 데이터 7곳, P 로 채점)
TRAIN_PLACES = os.environ.get("TRAIN_PLACES", "ABCDE")
TEST_PLACES = "F"
assert not set(TRAIN_PLACES) & set(TEST_PLACES), "테스트 장소를 학습에 넣을 수 없음"
assert "P" not in TRAIN_PLACES, "P(다른 사람)는 테스트 전용"
NEW_TEST = "GPHX"   # 실험을 다 정한 뒤 찍은 테스트 (G: 본인·새 장소·다른 날, P: 다른 사람, H: 약점을 겨냥한 도전 세트, X: 대본 없는 자유 경로·데모용). 학습·검증·설정 선택에 쓰지 않음. p3_eval 로만 채점
HIPS = [23, 24]


def frame_labels(df, n):
    lab = np.full(n, -1, np.int64)
    for _, r in df.iterrows():
        if r["class"] in CLASSES:
            lab[r.start_frame:r.end_frame + 1] = CLASSES.index(r["class"])
    return lab


def load_clip(name):
    d = np.load(KP_DIR / f"{name}.npz", allow_pickle=True)["data"].astype(np.float32)
    raw = d[:, 2:5].reshape(-1, 33, 3)
    frames = d[::33, 0].astype(int)
    assert (frames == np.arange(len(frames))).all(), f"{name}: 빠진 프레임이 있음 → 라벨과 맞추는 코드 필요"
    traj = np.load(PROC_DIR / f"{name}_traj.npy").astype(np.float32)
    smooth = np.load(PROC_DIR / f"{name}_smooth.npy").astype(np.float32)
    # 엉덩이 중심 = 이 프레임의 위치. 창마다 마지막 프레임의 위치를 빼서 쓴다 (p3)
    root_t = traj[:, HIPS].mean(1)
    root_s = smooth[:, HIPS].mean(1)
    # 규칙 분류기용: 몸통 방향(카메라 기준, 0 = 카메라를 봄, ±180 = 등을 보임)
    vec = (raw[:, 11] - raw[:, 12]) + (raw[:, 23] - raw[:, 24])
    yaw = np.degrees(np.arctan2(vec[:, 2], vec[:, 0]))    # 등을 보이면 ±180 근처 (과제 클립으로 확인)
    return raw, traj, smooth, root_t, root_s, yaw.astype(np.float32)


def window_index(label, stride, max_exclude=MAX_EXCLUDE, horizon=0):
    """쓸 창들의 마지막 프레임 번호. 창은 [end-29, end], 정답은 label[end + horizon]
    정답 프레임이나 창의 마지막 프레임이 제외면 버리고, 창 안의 제외 프레임이 max_exclude 개를 넘어도 버린다
    horizon > 0 이면 '과거 1초로 horizon 프레임 뒤의 동작'을 맞히는 문제가 된다"""
    ends = np.arange(SEQ_LENGTH - 1, len(label) - horizon, stride)
    keep = [e for e in ends if label[e] >= 0 and label[e + horizon] >= 0
            and (label[e - SEQ_LENGTH + 1:e + 1] < 0).sum() <= max_exclude]
    return np.array(keep, int)


def make_windows(clip, ends, kind, yaw=False):
    """clip: frames.npz 에서 읽은 한 영상, kind: raw / traj / smooth → (N, 30, 99)
    yaw=True 면 프레임마다 '마지막 프레임 대비 몸통 방향(도)/90' 을 하나 더 붙인다 → (N, 30, 100)
      어깨·골반 좌표에 이미 있는 방향 정보를, 회전에 맞는 형태(지난 1초 동안 몸통이 몇 도 돌았나)로 꺼낸 것
      과거 프레임만 쓴다 (창 안의 30프레임). 라벨처럼 미래 프레임이나 기준값(15 deg/s)을 쓰지 않는다"""
    X = []
    for e in ends:
        w = clip[kind][e - SEQ_LENGTH + 1:e + 1].copy()
        if kind in ("traj", "smooth"):
            root = clip["root_" + kind][e]
            w[:, :, 0] -= root[0]   # 좌우
            w[:, :, 2] -= root[2]   # 앞뒤. 높이(y)는 p1_2 의 바닥 기준 그대로
        f = w.reshape(SEQ_LENGTH, 99)
        if yaw:
            y = clip["yaw"][e - SEQ_LENGTH + 1:e + 1]
            d = (y - y[-1] + 180.0) % 360.0 - 180.0     # 마지막 프레임 대비, -180~180
            f = np.concatenate([f, (d / 90.0)[:, None]], 1)
        X.append(f)
    return np.asarray(X, np.float32)


def build_dataset():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(LABEL_CSV)
    out, summary = {}, []
    for name in sorted(labels["clip"].unique()):
        raw, traj, smooth, root_t, root_s, yaw = load_clip(name)
        lab = frame_labels(labels[labels["clip"] == name], len(raw))
        for k, v in dict(raw=raw, traj=traj, smooth=smooth, root_traj=root_t, root_smooth=root_s,
                         yaw=yaw, label=lab).items():
            out[f"{name}/{k}"] = v
        split = "test" if name[0] in TEST_PLACES else ("new_test" if name[0] in NEW_TEST else "train")
        summary.append([name, split] + [(lab == i).sum() for i in range(len(CLASSES))] + [(lab < 0).sum()])
    np.savez_compressed(OUTPUT_DIR / "frames.npz", **out)
    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump({c: i for i, c in enumerate(CLASSES)}, f, indent=2)
    df = pd.DataFrame(summary, columns=["clip", "split"] + CLASSES + ["exclude"])
    print(df.groupby("split")[CLASSES + ["exclude"]].sum())
    print(f"라벨 세트 {LABEL_SET} ({LABEL_CSV.name}). 프레임 수 (창이 아니라 프레임). 저장:", OUTPUT_DIR / "frames.npz")


def load_frames():
    z = np.load(OUTPUT_DIR / "frames.npz")
    clips = {}
    for key in z.files:
        name, k = key.split("/")
        clips.setdefault(name, {})[k] = z[key]
    return clips


if __name__ == "__main__":
    build_dataset()
