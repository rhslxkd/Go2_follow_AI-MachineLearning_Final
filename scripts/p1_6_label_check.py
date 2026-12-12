# 라벨 확인 그림: 영상마다 라벨 띠 + 속도 + 몸통 각속도 + 구간 시작 프레임 캡처
#   사용: python scripts/p1_6_label_check.py [clips.csv 경로] [영상 이름 ...]
#   출력: data/labels/check/{name}.png
import os
import sys
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_signals import signals, ROOT
from p1_5_autolabel import V, R, R_TURN, label_order

COLORS = {"stop": "#9e9e9e", "go": "#4c78a8", "left": "#54a24b", "right": "#e45756",
          "back": "#b279a2", "exclude": "#f2f2f2"}
VID_DIR = os.path.join(ROOT, "data", "raw_videos")
OUT_DIR = os.path.join(ROOT, "data", "labels", "check")


def grab(cap, f, uv=None):
    """프레임 f 캡처. 관절 위치(uv)가 있으면 사람 주변만 잘라 크게 보여 준다"""
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    if not ok:
        return np.full((240, 135, 3), 255, np.uint8)
    if uv is not None:
        H, W = img.shape[:2]
        x0, y0 = np.clip(uv.min(0), 0, 1) * [W, H]
        x1, y1 = np.clip(uv.max(0), 0, 1) * [W, H]
        cx, cy, h = (x0 + x1) / 2, (y0 + y1) / 2, max(y1 - y0, 1) * 1.4
        w = h * 135 / 240
        a, b = int(max(cx - w / 2, 0)), int(min(cx + w / 2, W))
        c, d = int(max(cy - h / 2, 0)), int(min(cy + h / 2, H))
        img = img[c:d, a:b]
    return cv2.cvtColor(cv2.resize(img, (135, 240)), cv2.COLOR_BGR2RGB)


def draw(name, segs):
    s = signals(name)
    fr, fps = s["frames"], s["fps"]
    n = len(segs)
    fig = plt.figure(figsize=(max(14, 1.25 * n), 9.5))
    gs = fig.add_gridspec(4, n, height_ratios=[0.5, 1, 1, 1.6], hspace=0.45)
    ax0 = fig.add_subplot(gs[0, :])
    for _, g in segs.iterrows():
        ax0.axvspan(g.start_frame, g.end_frame + 1, color=COLORS[g["class"]], ec="k", lw=0.4)
        ax0.text((g.start_frame + g.end_frame) / 2, 0.5, g["class"], ha="center", va="center", fontsize=8)
        if isinstance(g.note, str) and g.note.startswith("turn_end="):
            ax0.axvline(int(g.note.split("=")[1].split(";")[0]), color="k", ls=":", lw=1)
    ax0.set_xlim(0, s["n_total"]); ax0.set_yticks([])
    ax0.set_title(f"{name}   script: {' - '.join(label_order(name))}", fontsize=10, loc="left")
    ax1 = fig.add_subplot(gs[1, :], sharex=ax0)
    ax1.plot(fr, s["v"], lw=1.2); ax1.axhline(V, color="r", ls="--", lw=0.8)
    ax1.set_ylabel("speed (m/s)"); ax1.set_ylim(0, 1.5)
    ax2 = fig.add_subplot(gs[2, :], sharex=ax0)
    ax2.plot(fr, s["rate"], lw=1.2, color="#333")
    for y, st in [(R_TURN, ":"), (-R_TURN, ":"), (R, "--"), (-R, "--")]:
        ax2.axhline(y, color="r", ls=st, lw=0.7)
    ax2.set_ylabel("torso yaw rate\n(deg/s, +left)"); ax2.set_ylim(-150, 150)
    ax2.set_xlabel(f"frame (fps {fps:.2f})")
    for a in (ax0, ax1, ax2):
        for _, g in segs.iterrows():
            a.axvline(g.start_frame, color="k", lw=0.4, alpha=0.5)
    cap = cv2.VideoCapture(f"{VID_DIR}/{name}.MOV")
    uv = np.load(f"{ROOT}/data/raw_keypoints/{name}.npz")["uv"]
    idx = {int(f): i for i, f in enumerate(fr)}
    for i, (_, g) in enumerate(segs.iterrows()):
        a = fig.add_subplot(gs[3, i])
        k = idx.get(int(g.start_frame) + 5, idx.get(int(g.start_frame)))
        a.imshow(grab(cap, int(g.start_frame) + 5, None if k is None else uv[k]))
        a.set_title(f"{g['class']}\n@{g.start_frame}", fontsize=8, color="k",
                    backgroundcolor=COLORS[g["class"]])
        a.axis("off")
    cap.release()
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(f"{OUT_DIR}/{name}.png", dpi=80, bbox_inches="tight")
    plt.close(fig)


def main():
    csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "labels", "clips_draft.csv")
    df = pd.read_csv(csv)
    names = sys.argv[2:] or list(dict.fromkeys(df["clip"]))
    for name in names:
        draw(name, df[df["clip"] == name].reset_index(drop=True))
        print("saved", name)


if __name__ == "__main__":
    main()
