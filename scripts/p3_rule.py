# 규칙 분류기: 학습 없이 속도와 몸통 각속도에 기준선만 긋는다 (학습 모델이 규칙보다 나은지 비교하는 기준)
#   학습 모델과 같은 창(과거 1초, 간격 1)과 같은 채점(검증 = A~E 전체, 테스트 = F)을 쓴다. 학습이 없으니 겹·시드가 없다
#   규칙 (과거 프레임만 씀):
#     v    = 최근 0.5초 동안 엉덩이 중심 이동 거리 / 0.5초   (복원 위치 traj)
#     rate = 최근 0.5초 동안 몸통 방향 변화 / 0.5초 (deg/s, + = 왼쪽)
#     돌아섬: 카메라를 보고 있고(|몸통 방향| < 90°) 움직이는 중(v > V), 또는 최근 1초에 90° 넘게 돎
#     좌·우회전: |rate| > R   /   직진: v > V   /   그 밖: 멈춤
#   기준값은 라벨 초안과 같은 값 (V = 0.3 m/s, R = 30 deg/s). 단 라벨은 미래까지 보는 가운데 평활 + 대본 순서 + 사람 검수를 거쳤고,
#   규칙은 과거 0.5초의 원시 차이만 본다 → 라벨을 그대로 베끼지는 못한다 (그래도 기준값을 공유하므로 규칙에 유리한 비교임을 밝힌다)
#   출력: results/rule/summary.json, results/rule/seed0/{val_pred.csv, test_pred.csv, metrics.json}  (p5_events, p6_figures 가 읽는 형식)
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_create_dataset import CLASSES, TRAIN_PLACES, TEST_PLACES, RESULTS_DIR, load_frames, window_index

ROOT = Path(__file__).resolve().parent.parent
FPS = 29.99
V, R = 0.3, 30.0
HALF = 15          # 0.5초
C = len(CLASSES)


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def rule_predict(clip, ends):
    root, yaw = clip["root_traj"], clip["yaw"]
    out = []
    for e in ends:
        v = np.hypot(*(root[e, [0, 2]] - root[e - HALF, [0, 2]])) / (HALF / FPS)
        rate = wrap(yaw[e] - yaw[e - HALF]) / (HALF / FPS)
        big = abs(wrap(yaw[e] - yaw[e - 29])) > 90
        if (abs(yaw[e]) < 90 and v > V) or big:
            out.append("back")
        elif rate > R:
            out.append("left")
        elif rate < -R:
            out.append("right")
        elif v > V:
            out.append("go")
        else:
            out.append("stop")
    return np.array([CLASSES.index(c) for c in out])


def scores(y, p):
    cm = np.zeros((C, C), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    rec = cm.diagonal() / np.maximum(cm.sum(1), 1)
    prec = cm.diagonal() / np.maximum(cm.sum(0), 1)
    f1 = np.where(rec + prec > 0, 2 * rec * prec / np.maximum(rec + prec, 1e-9), 0)
    return dict(macro_f1=float(f1.mean()), acc=float(np.trace(cm) / cm.sum()),
                recall={c: float(r) for c, r in zip(CLASSES, rec)}, cm=cm.tolist(), n=int(cm.sum()))


def run(clips, names, path):
    ys, ps = [], []
    with open(path, "w", encoding="utf-8") as f:
        f.write("clip,end_frame,true,pred,conf\n")
        for n in names:
            ends = window_index(clips[n]["label"], 1)
            y, p = clips[n]["label"][ends], rule_predict(clips[n], ends)
            for e, a, b in zip(ends, y, p):
                f.write(f"{n},{e},{CLASSES[a]},{CLASSES[b]},1.0\n")
            ys.append(y)
            ps.append(p)
    return scores(np.concatenate(ys), np.concatenate(ps))


def main():
    clips = load_frames()
    out = RESULTS_DIR / "rule"
    (out / "seed0").mkdir(parents=True, exist_ok=True)
    tr = sorted(n for n in clips if n[0] in TRAIN_PLACES)
    te = sorted(n for n in clips if n[0] in "F")
    val = run(clips, tr, out / "seed0" / "val_pred.csv")
    test = run(clips, te, out / "seed0" / "test_pred.csv")
    json.dump(dict(seed=0, val=val, test=test), open(out / "seed0" / "metrics.json", "w"), indent=1)
    summ = dict(args=dict(name="rule", seeds=[0], horizon=0, V=V, R=R),
                val_macro_f1=[val["macro_f1"], 0.0], val_acc=[val["acc"], 0.0],
                val_recall={c: [r, 0.0] for c, r in val["recall"].items()}, val_cm_sum=val["cm"],
                test_macro_f1=[test["macro_f1"], 0.0], test_acc=[test["acc"], 0.0],
                test_recall={c: [r, 0.0] for c, r in test["recall"].items()}, test_cm_sum=test["cm"])
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print("== rule (학습 없음) ==")
    print(f"val  macro-F1 {val['macro_f1']:.3f}  acc {val['acc']:.3f}")
    print("val  재현율 " + " ".join(f"{c} {r:.2f}" for c, r in val["recall"].items()))
    print(f"test macro-F1 {test['macro_f1']:.3f}  acc {test['acc']:.3f}")
    print("test 재현율 " + " ".join(f"{c} {r:.2f}" for c, r in test["recall"].items()))


if __name__ == "__main__":
    main()
