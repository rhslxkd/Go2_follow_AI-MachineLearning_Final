# P(다른 사람)를 '보정 없이' 채점한다: P 전용 거리 환산값 대신 본인 환산값(K, f)을 그대로 쓴 경우
#   질문: 시작 2 m 보정(P 전용 K) 없이, 처음 보는 사람에게 그대로 쓰면 점수가 얼마나 달라지나
#   기존 파일은 건드리지 않는다. P 의 traj·smooth 를 메모리에서만 본인 K 로 다시 만들어 채점한다 (재학습 없음)
#   사용: python scripts/p3_eval_p_ownK.py --name exp4_yaw
#   출력: results_manual/{name}/eval_P_ownK/seed{s}/test_pred.csv, metrics.json, summary.json, cm.png
#   확인 두 가지를 먼저 한다 (틀리면 멈춤):
#     1) P 전용 K 로 다시 만든 traj 가 저장된 traj 와 같은가 (이 스크립트의 계산이 p1_9 와 같은지)
#     2) 저장된 데이터로 채점하면 기존 eval_P 점수가 그대로 나오는가
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_create_dataset import CLASSES, RESULTS_DIR, CKPT_DIR, HIPS, load_frames
from p3_train import MODELS, windows, predict, scores, plot_cm
from p5_events import analyze
import scripts.p1_9_new_clips as n9
from scripts.p1_3_trajectory import load, torso_len, START_LINE
from scripts.p1_4_smoothing import ema, CHOSEN


def rebuild(name, K, f):
    """p1_9.step2 와 같은 계산. 저장하지 않고 돌려준다"""
    _, P3, P2, target, W, H, fps = load(name)
    Z = K / torso_len(P2)
    X = (P2[:, n9.HIPS, 0].mean(1) - W / 2) * Z / f
    traj = target.copy()
    traj[:, :, 0] += X[:, None]
    traj[:, :, 2] += (Z - START_LINE)[:, None]
    sm = target.copy()
    sm[:, :, 2] += ema(Z - START_LINE, CHOSEN, fps)[:, None]
    sm[:, :, 0] += ema(X, CHOSEN, fps)[:, None]
    return traj.astype(np.float32), sm.astype(np.float32), Z


def with_K(clips, names, K, f):
    out = dict(clips)
    start = {}
    for n in names:
        traj, sm, Z = rebuild(n, K, f)
        c = dict(clips[n])
        c["traj"], c["smooth"] = traj, sm
        c["root_traj"], c["root_smooth"] = traj[:, HIPS].mean(1), sm[:, HIPS].mean(1)
        out[n] = c
        start[n] = float(np.median(Z[:n9.START]))
    return out, start


def run_eval(name, run, clips, names, out=None):
    res = []
    for seed in run["seeds"]:
        ck = torch.load(CKPT_DIR / f"{name}_seed{seed}.pth", weights_only=False)
        X, y, meta = windows(clips, names, run["input"], 1, yaw=run.get("yaw", False), horizon=run.get("horizon", 0))
        model = MODELS[run["model"]](n_feat=X.shape[2])
        model.load_state_dict(ck["state"])
        model.eval()
        p = predict(model, ck["mu"], ck["sd"], X)
        sc = scores(y, p.argmax(1))
        if out is not None:
            d = out / f"seed{seed}"
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "test_pred.csv", "w", encoding="utf-8") as fh:
                fh.write("clip,end_frame,true,pred,conf," + ",".join(f"p_{c}" for c in CLASSES) + "\n")
                for (n, e), t, q in zip(meta, y, p):
                    fh.write(f"{n},{e},{CLASSES[t]},{CLASSES[q.argmax()]},{q.max():.3f}," + ",".join(f"{v:.3f}" for v in q) + "\n")
            ev = analyze(d / "test_pred.csv", clips, names, run.get("horizon", 0), 3)
            sc["events"] = {k: ev[k] for k in ["n_events", "event_recall", "latency_median_s", "false_per_min"]}
            json.dump(sc, open(d / "metrics.json", "w"), indent=1)
        res.append(sc)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="exp4_yaw")
    a = ap.parse_args()
    run = json.load(open(RESULTS_DIR / a.name / "summary.json"))["args"]
    clips = load_frames()
    names = sorted(n for n in clips if n[0] == "P")
    K, f = n9.own_K()
    L2 = np.median(np.concatenate([torso_len(load(n)[2])[:n9.START] for n in names]))
    L3 = np.median(np.concatenate([torso_len(load(n)[1]) for n in names]))
    KP = 2.0 * L2
    fP = KP / L3
    print(f"본인 K {K:.1f}, f {f:.1f} px  |  P 전용 K {KP:.1f} (본인의 {KP / K:.3f}배), f {fP:.1f} px")

    # 확인 1: P 전용 K 로 다시 만든 traj == 저장된 traj
    cal, start_cal = with_K(clips, names, KP, fP)
    diff = max(float(np.abs(cal[n]["traj"] - clips[n]["traj"]).max()) for n in names)
    print(f"확인 1) P 전용 K 로 다시 만든 traj 와 저장된 traj 의 최대 차이: {diff:.2e} m")
    assert diff < 1e-3, "이 스크립트의 계산이 저장된 전처리와 다름 → 멈춤"

    # 확인 2: 저장된 데이터로 채점 == 기존 eval_P
    old = [json.load(open(RESULTS_DIR / a.name / "eval_P" / f"seed{s}" / "metrics.json"))["macro_f1"] for s in run["seeds"]]
    base = run_eval(a.name, run, clips, names)
    print("확인 2) 기존 eval_P:", " ".join(f"{v:.4f}" for v in old), "| 지금 다시 채점:", " ".join(f"{r['macro_f1']:.4f}" for r in base))
    assert np.allclose(old, [r["macro_f1"] for r in base], atol=1e-6), "기존 eval_P 를 재현하지 못함 → 멈춤"

    # 본 실험: 본인 K 를 P 에 그대로
    own, start_own = with_K(clips, names, K, f)
    out = RESULTS_DIR / a.name / "eval_P_ownK"
    res = run_eval(a.name, run, own, names, out)
    m = lambda g: (float(np.mean([g(r) for r in res])), float(np.std([g(r) for r in res])))
    summ = dict(name=a.name, places="P", note="P 를 본인 환산값(K, f)으로 전처리해 채점 (보정 없음)", clips=names,
                K_own=K, f_own=f, K_P=KP, f_P=fP, start_dist_own_K=start_own, start_dist_P_K=start_cal,
                macro_f1=m(lambda r: r["macro_f1"]), acc=m(lambda r: r["acc"]),
                recall={c: m(lambda r, c=c: r["recall"][c]) for c in CLASSES},
                cm_sum=np.sum([r["cm"] for r in res], 0).tolist(),
                event_recall=m(lambda r: r["events"]["event_recall"]),
                latency_median_s=m(lambda r: r["events"]["latency_median_s"]),
                false_per_min=m(lambda r: r["events"]["false_per_min"]), n_events=res[0]["events"]["n_events"],
                macro_f1_calibrated=(float(np.mean(old)), float(np.std(old))))
    json.dump(summ, open(out / "summary.json", "w"), indent=1, ensure_ascii=False)
    plot_cm(summ["cm_sum"], f"{a.name} on P, own K (no calibration)\nmacro-F1 {summ['macro_f1'][0]:.3f}", out / "cm.png")

    print("\n시작 3초 거리(m, 실제 2 m):  " + "  ".join(f"{n} 보정 {start_cal[n]:.2f} / 본인 K {start_own[n]:.2f}" for n in names))
    print(f"\n{'':14s}{'macro-F1':>16s}   " + " ".join(f"{c:>6s}" for c in CLASSES) + "   (클래스별 재현율)")
    br = {c: np.mean([r["recall"][c] for r in base]) for c in CLASSES}
    print(f"{'보정 있음':10s}{np.mean(old):10.3f}±{np.std(old):.3f}   " + " ".join(f"{br[c]:6.2f}" for c in CLASSES))
    print(f"{'보정 없음':10s}{summ['macro_f1'][0]:10.3f}±{summ['macro_f1'][1]:.3f}   " + " ".join(f"{summ['recall'][c][0]:6.2f}" for c in CLASSES))
    print("시드별 (보정 있음 → 없음): " + "  ".join(f"{o:.3f} → {r['macro_f1']:.3f}" for o, r in zip(old, res)))
    print(f"회전 사건 {summ['n_events']}건: 재현율 {summ['event_recall'][0]:.2f}, 감지 시점 {summ['latency_median_s'][0]:+.2f}초, 가짜 회전 {summ['false_per_min'][0]:.1f}/분")
    print("저장:", out)


if __name__ == "__main__":
    main()
