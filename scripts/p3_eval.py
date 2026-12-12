# 저장된 모델로 채점만 한다 (다시 학습하지 않음). 실험을 다 정한 뒤 찍은 테스트(G, P)용
#   사용: python scripts/p3_eval.py --name exp8_h0 --places G P
#   checkpoints/{name}_seed{s}.pth 를 읽어, 이름이 places 로 시작하는 영상을 창 간격 1로 예측한다
#   출력: results/{name}/eval_{places}/seed{s}/test_pred.csv, summary.json (+ 회전 사건 분석)
#   주의: 이 결과를 보고 설정을 바꾸지 않는다. 바꾸면 이 영상들은 더 이상 테스트가 아니다
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_create_dataset import CLASSES, load_frames
from p3_train import MODELS, windows, predict, scores, plot_cm
from p5_events import analyze

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--places", nargs="+", required=True, help="영상 이름의 첫 글자 (예: G P, 또는 확인용 F)")
    a = ap.parse_args()
    run = json.load(open(ROOT / "results" / a.name / "summary.json"))["args"]
    clips = load_frames()
    names = sorted(n for n in clips if n[0] in "".join(a.places))
    assert names, f"{a.places} 로 시작하는 영상이 frames.npz 에 없음 → p2 를 먼저 돌릴 것"
    out = ROOT / "results" / a.name / f"eval_{''.join(a.places)}"
    print(f"{a.name} 를 {names} 로 채점 (재학습 없음)")
    res = []
    for seed in run["seeds"]:
        ck = torch.load(ROOT / "checkpoints" / f"{a.name}_seed{seed}.pth", weights_only=False)
        X, y, meta = windows(clips, names, run["input"], 1, yaw=run.get("yaw", False), horizon=run.get("horizon", 0))
        model = MODELS[run["model"]](n_feat=X.shape[2])
        model.load_state_dict(ck["state"])
        model.eval()
        p = predict(model, ck["mu"], ck["sd"], X)
        sc = scores(y, p.argmax(1))
        d = out / f"seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "test_pred.csv", "w", encoding="utf-8") as f:
            f.write("clip,end_frame,true,pred,conf," + ",".join(f"p_{c}" for c in CLASSES) + "\n")
            for (n, e), t, q in zip(meta, y, p):
                f.write(f"{n},{e},{CLASSES[t]},{CLASSES[q.argmax()]},{q.max():.3f}," + ",".join(f"{v:.3f}" for v in q) + "\n")
        ev = analyze(d / "test_pred.csv", clips, names, run.get("horizon", 0), 3)
        sc["events"] = {k: ev[k] for k in ["n_events", "event_recall", "latency_median_s", "false_per_min"]}
        json.dump(sc, open(d / "metrics.json", "w"), indent=1)
        res.append(sc)
        print(f"  seed {seed}: macro-F1 {sc['macro_f1']:.3f}")
    m = lambda f: (float(np.mean([f(r) for r in res])), float(np.std([f(r) for r in res])))
    summ = dict(name=a.name, places=a.places, clips=names, macro_f1=m(lambda r: r["macro_f1"]), acc=m(lambda r: r["acc"]),
                recall={c: m(lambda r, c=c: r["recall"][c]) for c in CLASSES},
                cm_sum=np.sum([r["cm"] for r in res], 0).tolist(),
                event_recall=m(lambda r: r["events"]["event_recall"]),
                latency_median_s=m(lambda r: r["events"]["latency_median_s"]),
                false_per_min=m(lambda r: r["events"]["false_per_min"]), n_events=res[0]["events"]["n_events"])
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    plot_cm(summ["cm_sum"], f"{a.name} on {''.join(a.places)} ({len(res)} seeds)\nmacro-F1 {summ['macro_f1'][0]:.3f}", out / "cm.png")
    print(f"\n== {a.name} → {''.join(a.places)} ==")
    print(f"macro-F1 {summ['macro_f1'][0]:.3f}±{summ['macro_f1'][1]:.3f}  acc {summ['acc'][0]:.3f}")
    print("재현율 " + " ".join(f"{c} {v[0]:.2f}" for c, v in summ["recall"].items()))
    print(f"회전 사건 {summ['n_events']}건: 재현율 {summ['event_recall'][0]:.2f}, 감지 시점 {summ['latency_median_s'][0]:+.2f}초, 가짜 회전 {summ['false_per_min'][0]:.1f}/분")


if __name__ == "__main__":
    main()
