# 회전 사건 단위 분석: 회전을 '알아챘나', '언제 알아챘나', '없는 회전을 불렀나'
#   프레임 재현율은 회전 구간의 첫 0.33초(증거가 아직 없는 구간)까지 세므로, 로봇에게 중요한 것을 따로 잰다
#   사용: python scripts/p5_events.py exp8_h0 exp8_h15 [--split val|test] [--k 3]
#   정의 (fps 29.99):
#     회전 사건 = 원래 라벨(clips.csv)에서 좌회전 또는 우회전이 이어지는 구간 [s, e]
#     감지 = 예측이 그 회전으로 k 프레임 연속 나온 첫 시각 t (t = 예측을 낸 프레임 = 창의 마지막 프레임)
#            찾는 범위: s - horizon - 15 ~ e + 15  (0.5초 일찍 ~ 구간이 끝나고 0.5초 뒤까지)
#     감지 시점 = t - s (초). 음수면 사람이 돌기 시작하기 전에 알아챈 것
#     가짜 회전 = 회전 예측이 k 프레임 이상 이어졌는데, 그 예측이 가리키는 시각(+horizon) ±0.5초 안에 같은 방향 회전이 없음
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_create_dataset import CLASSES, TRAIN_PLACES, TEST_PLACES, RESULTS_DIR, LABEL_SET, load_frames

ROOT = Path(__file__).resolve().parent.parent
FPS = 29.99
TURNS = ["left", "right"]


def segments(lab_names):
    """같은 라벨이 이어지는 구간 [(라벨, 시작, 끝)]"""
    out, a = [], 0
    for i in range(1, len(lab_names) + 1):
        if i == len(lab_names) or lab_names[i] != lab_names[a]:
            out.append((lab_names[a], a, i - 1))
            a = i
    return out


def analyze(pred_csv, clips, names, horizon, k):
    df = pd.read_csv(pred_csv)
    events, false_calls, minutes = [], 0, 0.0
    for n in names:
        lab = [CLASSES[v] if v >= 0 else "exclude" for v in clips[n]["label"]]
        T = len(lab)
        p = np.array(["none"] * T, dtype=object)
        g = df[df["clip"] == n]
        p[g["end_frame"].to_numpy()] = g["pred"].to_numpy()
        minutes += len(g) / FPS / 60
        # k 프레임 연속 같은 예측의 시작 시각들
        runs = [(c, a, b) for c, a, b in segments(list(p)) if c in TURNS and b - a + 1 >= k]
        true_ev = [(c, a, b) for c, a, b in segments(lab) if c in TURNS]
        for c, s, e in true_ev:
            lo, hi = max(0, s - horizon - 15), min(T - 1, e + 15)
            hits = [a + k - 1 for rc, a, b in runs if rc == c and lo <= a + k - 1 <= hi]
            events.append(dict(clip=n, cls=c, start=s, end=e, dur_s=(e - s + 1) / FPS,
                               detected=bool(hits), latency_s=(min(hits) - s) / FPS if hits else None))
        for rc, a, b in runs:   # 가짜 회전
            ta, tb = a + horizon, b + horizon
            if not any(c == rc and ta <= e + 15 and tb >= s - 15 for c, s, e in true_ev):
                false_calls += 1
    det = [e for e in events if e["detected"]]
    lat = np.array([e["latency_s"] for e in det]) if det else np.array([np.nan])
    return dict(n_events=len(events), event_recall=len(det) / max(len(events), 1),
                latency_median_s=float(np.median(lat)), latency_p25_s=float(np.percentile(lat, 25)),
                latency_p75_s=float(np.percentile(lat, 75)), early_ratio=float((lat < 0).mean()),
                false_per_min=false_calls / max(minutes, 1e-9), false_calls=false_calls, events=events)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--k", type=int, default=3, help="같은 회전 예측이 몇 프레임 연속이어야 '불렀다'고 볼지")
    args = ap.parse_args()
    clips = load_frames()
    places = TRAIN_PLACES if args.split == "val" else TEST_PLACES
    names = sorted(n for n in clips if n[0] in places)
    print(f"[{args.split}] 라벨 세트 {LABEL_SET}: 회전 사건 분석 (k={args.k} 프레임 연속, 시드 평균)")
    print(f"{'실험':16s} {'예측거리':>6s} {'사건 재현율':>10s} {'감지 시점 중앙값(초)':>18s} {'[25%, 75%]':>16s} {'미리 안 비율':>10s} {'가짜 회전/분':>11s}")
    for name in args.names:
        summ = json.load(open(RESULTS_DIR / name / "summary.json"))
        H = summ["args"].get("horizon", 0)
        rs = [analyze(RESULTS_DIR / name / f"seed{s}" / f"{args.split}_pred.csv", clips, names, H, args.k)
              for s in summ["args"]["seeds"]]
        m = lambda key: float(np.nanmean([r[key] for r in rs]))
        out = {key: m(key) for key in ["event_recall", "latency_median_s", "latency_p25_s", "latency_p75_s",
                                       "early_ratio", "false_per_min"]}
        out["n_events"] = rs[0]["n_events"]
        out["per_seed_events"] = [r["events"] for r in rs]
        json.dump(out, open(RESULTS_DIR / name / f"events_{args.split}.json", "w"), indent=1)
        print(f"{name:16s} {H / FPS:5.2f}s {out['event_recall']:10.2f} {out['latency_median_s']:18.2f} "
              f"   [{out['latency_p25_s']:+.2f}, {out['latency_p75_s']:+.2f}] {out['early_ratio']:10.2f} {out['false_per_min']:11.1f}")
    print(f"회전 사건 수: {out['n_events']}")


if __name__ == "__main__":
    main()
