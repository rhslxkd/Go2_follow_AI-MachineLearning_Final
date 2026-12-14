# 보고서용 그림과 실험 요약표 (results/ 의 결과만 읽는다. 학습하지 않음)
#   사용: python scripts/p6_figures.py
#   출력: results/experiments.md        실험 요약표 (한글, 보고서·시험 대비용)
#         results/figures/fig1_chain.png    실험 0→8 흐름: macro-F1(시드 점) + 클래스별 재현율
#         results/figures/fig2_cm_e0_e1.png 전후 혼동 행렬 나란히 + 차이 (입력 raw → traj)
#         results/figures/fig3_cm_e2_e3.png 전후 혼동 행렬 나란히 + 차이 (가중 손실)
#         results/figures/fig4_models.png   모델 6종 비교 (실험 5)
#         results/figures/fig5_turn_events.png 회전 사건: 감지 시점 분포 (0초 / 0.5초 뒤 / 규칙)
#         results/figures/fig6_timeline_F*.png 테스트 F 시간축: 정답 / 모델 예측 / 규칙 / 확신도, 틀린 곳 표시
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_create_dataset import CLASSES, TRAIN_PLACES, RESULTS_DIR, LABEL_SET, load_frames
from p5_events import analyze, FPS

ROOT = Path(__file__).resolve().parent.parent
RES = RESULTS_DIR
FIG = RES / "figures"
COL = {"stop": "#9e9e9e", "go": "#4c78a8", "left": "#54a24b", "right": "#e45756", "back": "#b279a2",
       "exclude": "#ffffff", "none": "#ffffff"}
FINAL = "exp4_yaw"       # 최종 모델 = E4 MLP (traj + 창 간격 5 + yaw, 정규화 없음). 수동 라벨에서 E5 6종 모두 이보다 낮음
AHEAD = "exp8_mlp_h15"   # 같은 모델로 정답을 0.5초 뒤 라벨로 (예측 시점 비교)

# (결과 폴더, 그림 이름, 바꾼 것, 채택)
CHAIN = [
    ("exp0_baseline", "E0 baseline", "베이스라인 (raw 입력, MLP, 창 간격 15)", "기준"),
    ("exp1_traj", "E1 traj", "입력 raw → traj (복원 위치, 창 마지막 프레임 기준)", "채택"),
    ("exp2_stride5", "E2 stride5", "학습 창 간격 15 → 5", "채택"),
    ("exp3_weighted", "E3 weighted", "클래스 가중 손실", "기각"),
    ("exp4_yaw", "E4 +yaw", "몸통 방향 특징 추가 (99 → 100)", "채택"),
    ("exp5_lstm", "E5 LSTM", "모델 MLP → LSTM (+입력 표준화)", "채택"),
    ("exp6_mirror", "E6 mirror", "좌우 반전 증강", "기각"),
    ("exp7_smooth", "E7 smooth", "입력 traj → smooth (0.2초 EMA)", "기각"),
]
if LABEL_SET == "manual":   # 수동 라벨 결과로 다시 내린 판정 (12/13). 자동 라벨 판정(위)과 E0~E4 는 같다
    CHAIN = [
        ("exp0_baseline", "E0 baseline", "베이스라인 (raw 입력, MLP, 창 간격 15)", "기준"),
        ("exp1_traj", "E1 traj", "입력 raw → traj (복원 위치, 창 마지막 프레임 기준)", "채택"),
        ("exp2_stride5", "E2 stride5", "학습 창 간격 15 → 5", "채택"),
        ("exp3_weighted", "E3 weighted", "클래스 가중 손실", "기각"),
        ("exp4_yaw", "E4 +yaw", "몸통 방향 특징 추가 (99 → 100)", "채택 (최종)"),
        ("exp5_lstm", "E5 LSTM", "모델 MLP → LSTM (+입력 표준화)", "기각"),
        ("exp6_mirror", "E6 mirror", "좌우 반전 증강 (LSTM 기준)", "기각"),
        ("exp7_smooth", "E7 smooth", "입력 traj → smooth (LSTM 기준)", "기각"),
    ]
elif LABEL_SET != "auto":
    CHAIN = [(a, b, c, "") for a, b, c, _ in CHAIN]
MODELS = [("mlp", "MLP"), ("cnn", "1D-CNN"), ("rnn", "RNN"), ("lstm", "LSTM"),
          ("lstm_attn", "LSTM+Attn"), ("transformer", "Transformer")]


def load(name):
    p = RES / name / "summary.json"
    if not p.exists():
        return None
    s = json.load(open(p))
    s["seed_f1"] = [json.load(open(RES / name / f"seed{k}" / "metrics.json"))["val"]["macro_f1"] for k in s["args"]["seeds"]]
    s["seed_test_f1"] = [json.load(open(RES / name / f"seed{k}" / "metrics.json"))["test"]["macro_f1"] for k in s["args"]["seeds"]]
    cm = np.array(s["val_cm_sum"], float)
    s["val_prec"] = {c: cm[i, i] / max(cm[:, i].sum(), 1) for i, c in enumerate(CLASSES)}
    return s


def params(name):
    p = RES / name / "log.txt"
    if p.exists():
        for line in open(p, encoding="utf-8"):
            if "파라미터" in line:
                return int(line.split("파라미터")[1].split("개")[0].replace(",", ""))
    return None


def fig_chain(S):
    rows = [(lbl, S[n]) for n, lbl, _, _ in CHAIN if S.get(n)]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(rows))
    for i, (lbl, s) in enumerate(rows):
        ax[0].scatter([i] * len(s["seed_f1"]), s["seed_f1"], color="#4c78a8", s=18, alpha=0.6)
        ax[0].errorbar(i, s["val_macro_f1"][0], yerr=s["val_macro_f1"][1], fmt="o", color="k", capsize=4)
    ax[0].set_xticks(x, [r[0] for r in rows], rotation=30)
    ax[0].set_ylabel("val macro-F1 (5 folds, dots = seeds)")
    ax[0].set_title("Experiment chain: macro-F1")
    ax[0].grid(axis="y", alpha=0.3)
    for c in CLASSES:
        ax[1].plot(x, [s["val_recall"][c][0] for _, s in rows], "o-", color=COL[c], label=c, lw=2 if c in ("left", "right") else 1.2)
    ax[1].set_xticks(x, [r[0] for r in rows], rotation=30)
    ax[1].set_ylim(0, 1)
    ax[1].set_ylabel("val recall (mean of seeds)")
    ax[1].set_title("Per-class recall: turns stay ~0.2-0.4")
    ax[1].legend(ncol=5, fontsize=8, loc="lower center")
    ax[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_chain.png", dpi=150)
    plt.close(fig)


def fig_cm_pair(S, a, b, la, lb, path):
    if not (S.get(a) and S.get(b)):
        return
    k = lambda n: len(S[n]["args"]["seeds"])
    A = np.array(S[a]["val_cm_sum"], float) / k(a)
    B = np.array(S[b]["val_cm_sum"], float) / k(b)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    for j, (M, t) in enumerate([(A, la), (B, lb)]):
        rn = M / np.maximum(M.sum(1, keepdims=True), 1)
        ax[j].imshow(rn, cmap="Blues", vmin=0, vmax=1)
        for r in range(len(CLASSES)):
            for c in range(len(CLASSES)):
                ax[j].text(c, r, f"{rn[r, c]:.2f}\n({M[r, c]:.0f})", ha="center", va="center", fontsize=7,
                           color="white" if rn[r, c] > 0.6 else "black")
        ax[j].set_title(t, fontsize=10)
    D = B - A
    G = np.where(np.eye(len(CLASSES), dtype=bool), D, -D)   # 좋아진 정도: 대각선은 늘면, 나머지(오류)는 줄면 +
    lim = max(np.abs(G).max(), 1)
    ax[2].imshow(G, cmap="RdYlGn", vmin=-lim, vmax=lim)
    for r in range(len(CLASSES)):
        for c in range(len(CLASSES)):
            ax[2].text(c, r, f"{D[r, c]:+.0f}", ha="center", va="center", fontsize=8)
    ax[2].set_title("change in windows (after - before)\ngreen = better, red = worse", fontsize=10)
    for a_ in ax:
        a_.set_xticks(range(len(CLASSES)), CLASSES, rotation=30)
        a_.set_yticks(range(len(CLASSES)), CLASSES)
        a_.set_xlabel("predicted")
    ax[0].set_ylabel("true")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_models(S):
    rows = [(lbl, S.get(f"exp5_{m}"), params(f"exp5_{m}")) for m, lbl in MODELS if S.get(f"exp5_{m}")]
    if not rows:
        return
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(rows))
    for i, (lbl, s, p) in enumerate(rows):
        ax[0].bar(i, s["val_macro_f1"][0], color="#c9d6ea")
        ax[0].scatter([i] * len(s["seed_f1"]), s["seed_f1"], color="k", s=14, zorder=3)
        ax[0].text(i, 0.52, f"{p/1000:.0f}k\nparams" if p else "", ha="center", fontsize=8)
    ax[0].set_xticks(x, [r[0] for r in rows], rotation=20)
    ax[0].set_ylim(0.5, 0.7)
    ax[0].set_ylabel("val macro-F1 (dots = seeds)")
    ax[0].set_title("E5: same input, 6 models")
    w = 0.2
    for j, (c, m) in enumerate([("left", "recall"), ("right", "recall"), ("left", "prec"), ("right", "prec")]):
        vals = [s["val_recall"][c][0] if m == "recall" else s["val_prec"][c] for _, s, _ in rows]
        ax[1].bar(x + (j - 1.5) * w, vals, w, color=COL[c], alpha=1.0 if m == "recall" else 0.45, label=f"{c} {m}")
    ax[1].set_xticks(x, [r[0] for r in rows], rotation=20)
    ax[1].set_ylim(0, 0.8)
    ax[1].set_title("turn recall / precision")
    ax[1].legend(fontsize=8, ncol=2)
    for a_ in ax:
        a_.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_models.png", dpi=150)
    plt.close(fig)


def event_stats(clips, names):
    out = {}
    for name, lbl in [(FINAL, "model, now (0 s)"), (AHEAD, "model, 0.5 s ahead"), ("rule", "rule (no learning)")]:
        if not (RES / name / "summary.json").exists():
            continue
        s = json.load(open(RES / name / "summary.json"))
        H = s["args"].get("horizon", 0)
        rs = [analyze(RES / name / f"seed{k}" / "val_pred.csv", clips, names, H, 3) for k in s["args"]["seeds"]]
        lat = [e["latency_s"] for r in rs for e in r["events"] if e["detected"]]
        out[name] = dict(label=lbl, lat=lat, recall=np.mean([r["event_recall"] for r in rs]),
                         fa=np.mean([r["false_per_min"] for r in rs]), n=rs[0]["n_events"],
                         med=float(np.median(lat)) if lat else float("nan"))
    return out


def fig_events(E):
    if not E:
        return
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, (k, e) in enumerate(E.items()):
        y = np.full(len(e["lat"]), i) + np.random.default_rng(0).uniform(-0.15, 0.15, len(e["lat"]))
        ax.scatter(e["lat"], y, s=16, alpha=0.6, color=["#4c78a8", "#54a24b", "#9e9e9e"][i])
        ax.plot([e["med"]] * 2, [i - 0.3, i + 0.3], color="k", lw=2)
        ax.text(1.55, i, f"detected {e['recall']:.0%} of {e['n']}\nfalse {e['fa']:.1f}/min", va="center", fontsize=8)
    ax.axvline(0, color="r", ls="--", lw=1)
    ax.text(0.03, -0.45, "turn onset", color="r", fontsize=8)
    ax.set_yticks(range(len(E)), [e["label"] for e in E.values()])
    ax.set_xlim(-1.1, 2.3)
    ax.set_xlabel("detection time relative to turn onset (s)   (< 0 = before)")
    ax.set_title("Turn events (val A-E, all seeds): when is the turn noticed? (black bar = median)", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_turn_events.png", dpi=150)
    plt.close(fig)


def fig_timelines(clips):
    mp = RES / FINAL / "seed0" / "test_pred.csv"
    if not mp.exists():
        return
    m = pd.read_csv(mp)
    rp = RES / "rule" / "seed0" / "test_pred.csv"
    r = pd.read_csv(rp) if rp.exists() else None
    for n in sorted(m["clip"].unique()):
        lab = clips[n]["label"]
        T = len(lab)
        truth = np.array([CLASSES[v] if v >= 0 else "exclude" for v in lab], dtype=object)
        def series(df):
            s = np.array(["none"] * T, dtype=object)
            g = df[df["clip"] == n]
            s[g["end_frame"].to_numpy()] = g["pred"].to_numpy()
            return s
        pm = series(m)
        conf = np.full(T, np.nan)
        g = m[m["clip"] == n]
        conf[g["end_frame"].to_numpy()] = g["conf"].to_numpy()
        rows = [("truth", truth), ("model (E4 MLP)", pm)] + ([("rule", series(r))] if r is not None else [])
        fig, ax = plt.subplots(2, 1, figsize=(13, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[len(rows), 1.4]))
        t = np.arange(T) / FPS
        for i, (lbl, s) in enumerate(rows):
            yy = len(rows) - 1 - i
            for k in range(T):
                if s[k] not in ("none", "exclude"):
                    ax[0].broken_barh([(t[k], 1 / FPS)], (yy - 0.4, 0.8), color=COL[s[k]], lw=0)
            if lbl != "truth":
                wrong = [k for k in range(T) if s[k] not in ("none",) and truth[k] in CLASSES and s[k] != truth[k]]
                ax[0].scatter(t[wrong], np.full(len(wrong), yy + 0.47), marker="|", color="r", s=12)
        ax[0].set_yticks(range(len(rows)), [r_[0] for r_ in rows][::-1])
        ax[0].set_ylim(-0.6, len(rows) - 0.3)
        ax[0].legend(handles=[Patch(color=COL[c], label=c) for c in CLASSES], ncol=5, fontsize=8,
                     loc="upper right", bbox_to_anchor=(1, 1.35))
        ax[0].set_title(f"{n} (test, never used in training): red ticks = wrong frames", fontsize=10, loc="left")
        ax[1].plot(t, conf, color="k", lw=1)
        ax[1].set_ylim(0, 1.05)
        ax[1].set_ylabel("confidence")
        ax[1].set_xlabel("time (s)")
        ax[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / f"fig6_timeline_{n}.png", dpi=150)
        plt.close(fig)


def write_md(S, E):
    L = ["# 실험 요약 (검증 = 장소 하나 빼기 5겹, 시드 3개 평균±편차 / 테스트 = F, 보고만)", "",
         "| 실험 | 바꾼 것 | 검증 macro-F1 | 시드별 | 멈춤 | 직진 | 좌 | 우 | 돌아섬 | 테스트 macro-F1 | 판정 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = CHAIN + [(f"exp5_{m}", f"E5 {lbl}", f"모델 {lbl} (E5 비교)", "") for m, lbl in MODELS if m != "lstm"] + \
           [("exp5_lstm_nonorm", "E5 LSTM no-norm", "LSTM, 입력 표준화 끔 (원인 분리)", ""),
            (AHEAD, "E8 0.5s", "최종 모델로 정답을 0.5초 뒤 라벨로 (macro-F1 비교 불가)", "확장"),
            ("exp8_h15", "E8 0.5s LSTM", "LSTM 으로 정답을 0.5초 뒤 라벨로", "확장"), ("rule", "rule", "규칙 분류기 (학습 없음)", "비교 기준")]
    for n, lbl, ch, ok in rows:
        s = S.get(n)
        if not s:
            continue
        rc = s["val_recall"]
        L.append(f"| {lbl} | {ch} | {s['val_macro_f1'][0]:.3f}±{s['val_macro_f1'][1]:.3f} | "
                 + " ".join(f"{v:.3f}" for v in s["seed_f1"]) + " | "
                 + " | ".join(f"{rc[c][0]:.2f}" for c in CLASSES)
                 + f" | {s['test_macro_f1'][0]:.3f}±{s['test_macro_f1'][1]:.3f} | {ok} |")
    if E:
        L += ["", "## 회전 사건 (검증 19건, k = 3프레임 연속)", "",
              "| 방식 | 사건 재현율 | 감지 시점 중앙값(초) | 가짜 회전/분 |", "|---|---|---|---|"]
        for e in E.values():
            L.append(f"| {e['label']} | {e['recall']:.2f} | {e['med']:+.2f} | {e['fa']:.1f} |")
    (RES / "experiments.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    names = [n for n, *_ in CHAIN] + [f"exp5_{m}" for m, _ in MODELS] + ["exp5_lstm_nonorm", "exp8_h0", "exp8_h15", AHEAD, "rule"]
    S = {n: load(n) for n in names}
    print("없는 결과:", [n for n, s in S.items() if s is None] or "없음")
    clips = load_frames()
    val_names = sorted(n for n in clips if n[0] in TRAIN_PLACES)
    E = event_stats(clips, val_names)
    fig_chain(S)
    fig_cm_pair(S, "exp0_baseline", "exp1_traj", "E0 baseline (raw)", "E1 traj", FIG / "fig2_cm_e0_e1.png")
    fig_cm_pair(S, "exp2_stride5", "exp3_weighted", "E2 stride 5", "E3 + weighted loss", FIG / "fig3_cm_e2_e3.png")
    fig_models(S)
    fig_events(E)
    fig_timelines(clips)
    write_md(S, E)
    print("저장:", sorted(p.name for p in FIG.glob("*.png")), f"+ {RES.name}/experiments.md")


if __name__ == "__main__":
    main()
