# 보고서용 그림과 실험 요약표 (results/ 의 결과만 읽는다. 학습하지 않음)
#   사용: python scripts/p6_figures.py
#   출력: results/experiments.md        실험 요약표
#         results/figures/fig1_chain.png    실험 0→4: macro-F1(시드 점) + 회전의 재현율·정밀도
#         results/figures/fig2_cm_e0_e1.png 전후 혼동 행렬 나란히 + 차이 (입력 raw → traj)
#         results/figures/fig3_cm_e2_e3_e4.png 실험 2 의 혼동 행렬 + 차이 두 개 (가중 손실 = 기각, yaw = 채택)
#         results/figures/fig4_models.png   모델 6종 비교 (실험 5): macro-F1 + 회전의 재현율·정밀도
#         results/figures/fig5_turn_events.png 회전 사건: 감지 시점 분포 (실험 4 / 실험 8 / 규칙)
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
    ("exp0_baseline", "실험 0 baseline", "베이스라인 (raw 입력, MLP, 창 간격 15)", "기준"),
    ("exp1_traj", "실험 1 traj", "입력 raw → traj (복원 위치, 창 마지막 프레임 기준)", "채택"),
    ("exp2_stride5", "실험 2 stride5", "학습 창 간격 15 → 5", "채택"),
    ("exp3_weighted", "실험 3 weighted", "클래스 가중 손실", "기각"),
    ("exp4_yaw", "실험 4 +yaw", "몸통 방향 특징 추가 (99 → 100)", "채택"),
    ("exp5_lstm", "실험 5 LSTM", "모델 MLP → LSTM (+입력 표준화)", "채택"),
    ("exp6_mirror", "실험 6 mirror", "좌우 반전 증강", "기각"),
    ("exp7_smooth", "실험 7 smooth", "입력 traj → smooth (0.2초 EMA)", "기각"),
]
if LABEL_SET == "manual":   # 수동 라벨 결과로 다시 내린 판정 (12/13). 자동 라벨 판정(위)과 E0~E4 는 같다
    CHAIN = [
        ("exp0_baseline", "실험 0 baseline", "베이스라인 (raw 입력, MLP, 창 간격 15)", "기준"),
        ("exp1_traj", "실험 1 traj", "입력 raw → traj (복원 위치, 창 마지막 프레임 기준)", "채택"),
        ("exp2_stride5", "실험 2 stride5", "학습 창 간격 15 → 5", "채택"),
        ("exp3_weighted", "실험 3 weighted", "클래스 가중 손실", "기각"),
        ("exp4_yaw", "실험 4 +yaw", "몸통 방향 특징 추가 (99 → 100)", "채택 (최종)"),
        ("exp5_lstm", "실험 5 LSTM", "모델 MLP → LSTM (+입력 표준화)", "기각"),
        ("exp6_mirror", "실험 6 mirror", "좌우 반전 증강 (LSTM 기준)", "기각"),
        ("exp7_smooth", "실험 7 smooth", "입력 traj → smooth (LSTM 기준)", "기각"),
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


# fig1 에 그릴 실험과 눈금 이름. 최종 모델을 고르기까지(실험 0~4)만 그린다. 실험 5~7 은 fig4 와 experiments.md 에 있다
FIG1 = {"exp0_baseline": "기준", "exp1_traj": "위치 복원", "exp2_stride5": "창 간격 5",
        "exp3_weighted": "가중 손실", "exp4_yaw": "yaw 추가"}
TURN = ("left", "right")


def korean_font():
    """그림에 한글을 쓰기 위한 글꼴. 설치된 것 중 첫 번째 (mac / windows / linux 순)"""
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    return next((f for f in ("AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP") if f in have), None)


def fig_chain(S):
    """왼쪽: 검증 macro-F1 (큰 점 = 시드 평균, 세로선 = 표준편차, 작은 점 = 시드). 오른쪽: 회전(left·right 평균)의 재현율과 정밀도.
    보고서에서 가로 17 cm 정도로 들어가므로 그 크기에서 글자가 읽히도록 작게 그린다"""
    rows = []
    for i, (n, _, _, verdict) in enumerate(CHAIN):   # CHAIN 의 순서 = 실험 번호
        if n in FIG1 and S.get(n):
            tag = " (최종)" if "최종" in verdict else " (기각)" if "기각" in verdict else ""
            rows.append((f"실험 {i}{tag}\n{FIG1[n]}", S[n]))
    blue, orange, ink, sub = "#257de0", "#f47230", "#191919", "#666666"
    font = korean_font()
    rc = {"axes.unicode_minus": False, **({"font.family": font} if font else {})}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(1, 2, figsize=(8.6, 2.2))
        x = np.arange(len(rows))
        for i, (_, s) in enumerate(rows):
            m, sd = s["val_macro_f1"]
            ax[0].scatter([i] * len(s["seed_f1"]), s["seed_f1"], color=blue, s=12, alpha=0.35, linewidths=0, zorder=2)
            ax[0].errorbar(i, m, yerr=sd, fmt="o", color=blue, ms=5.5, capsize=3.5, lw=1.6, zorder=3)
            ax[0].text(i + 0.14, m, f"{m:.3f}", va="center", ha="left", fontsize=9.5, color=ink, fontweight="bold")
        ax[0].set_title("검증 macro-F1 (큰 점 = 시드 평균, 세로선 = 표준편차)", fontsize=9, color=ink, loc="left")
        rec = [np.mean([s["val_recall"][c][0] for c in TURN]) for _, s in rows]   # 시드 평균 재현율을 left·right 로 평균
        pre = [np.mean([s["val_prec"][c] for c in TURN]) for _, s in rows]        # 시드를 합친 혼동행렬의 정밀도를 left·right 로 평균
        ax[1].plot(x, rec, "o-", color=blue, lw=1.8, ms=5)
        ax[1].plot(x, pre, "s-", color=orange, lw=1.8, ms=5)
        for i in x[-3:]:   # 숫자는 본문에서 비교하는 마지막 세 실험에만
            up = rec[i] > pre[i]
            ax[1].text(i, rec[i] + (0.04 if up else -0.04), f"{rec[i]:.2f}", ha="center", va="bottom" if up else "top", fontsize=9, color=ink)
            ax[1].text(i, pre[i] + (-0.04 if up else 0.04), f"{pre[i]:.2f}", ha="center", va="top" if up else "bottom", fontsize=9, color=ink)
        ax[1].text(x[-1] + 0.14, rec[-1], "재현율", va="center", fontsize=9.5, color=ink, fontweight="bold")
        ax[1].text(x[-1] + 0.14, pre[-1], "정밀도", va="center", fontsize=9.5, color=ink, fontweight="bold")
        ax[1].set_ylim(0, 0.68)
        ax[1].set_title("회전(left·right 평균)의 재현율과 정밀도", fontsize=9, color=ink, loc="left")
        for a in ax:
            a.set_xlim(-0.5, len(rows) - 0.15)
            a.set_xticks(x, [r[0] for r in rows], fontsize=8.5, color=ink)
            a.tick_params(axis="y", labelsize=8, colors=sub, length=0)
            a.tick_params(axis="x", length=0)
            a.grid(axis="y", color="#e6e6e6", lw=0.8)
            a.set_axisbelow(True)
            for side in ("top", "right", "left"):
                a.spines[side].set_visible(False)
            a.spines["bottom"].set_color("#bbbbbb")
        fig.tight_layout(w_pad=2)
        fig.savefig(FIG / "fig1_chain.png", dpi=220)
        plt.close(fig)


def fig_cm_pair(S, a, b, la, lb, path):
    if not (S.get(a) and S.get(b)):
        return
    k = lambda n: len(S[n]["args"]["seeds"])
    A = np.array(S[a]["val_cm_sum"], float) / k(a)
    B = np.array(S[b]["val_cm_sum"], float) / k(b)
    kr = {"fontfamily": korean_font()} if korean_font() else {}   # 제목만 한글
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    for j, (M, t) in enumerate([(A, la), (B, lb)]):
        rn = M / np.maximum(M.sum(1, keepdims=True), 1)
        ax[j].imshow(rn, cmap="Blues", vmin=0, vmax=1)
        for r in range(len(CLASSES)):
            for c in range(len(CLASSES)):
                ax[j].text(c, r, f"{rn[r, c]:.2f}\n({M[r, c]:.0f})", ha="center", va="center", fontsize=7,
                           color="white" if rn[r, c] > 0.6 else "black")
        ax[j].set_title(t, fontsize=10, **kr)
    D = B - A
    G = np.where(np.eye(len(CLASSES), dtype=bool), D, -D)   # 좋아진 정도: 대각선은 늘면, 나머지(오류)는 줄면 +
    lim = max(np.abs(G).max(), 1)
    ax[2].imshow(G, cmap="RdYlGn", vmin=-lim, vmax=lim)
    for r in range(len(CLASSES)):
        for c in range(len(CLASSES)):
            ax[2].text(c, r, f"{D[r, c]:+.0f}", ha="center", va="center", fontsize=8)
    ax[2].set_title("창 수 변화 (바꾼 뒤 - 바꾸기 전)\n초록 = 개선, 빨강 = 악화", fontsize=10, **kr)
    for a_ in ax:
        a_.set_xticks(range(len(CLASSES)), CLASSES, rotation=30)
        a_.set_yticks(range(len(CLASSES)), CLASSES)
        a_.set_xlabel("predicted")
    ax[0].set_ylabel("true")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_cm_two(S, base, a, b, lbase, la, lb, path):
    """같은 출발점(base)에서 두 가지를 따로 바꿨을 때: base 의 혼동 행렬 + 차이 두 개 (a - base, b - base). 두 차이는 같은 색 눈금"""
    if not (S.get(base) and S.get(a) and S.get(b)):
        return
    cm = lambda n: np.array(S[n]["val_cm_sum"], float) / len(S[n]["args"]["seeds"])
    A = cm(base)
    D = [cm(a) - A, cm(b) - A]
    good = [np.where(np.eye(len(CLASSES), dtype=bool), d, -d) for d in D]   # 좋아진 정도: 대각선은 늘면, 나머지(오류)는 줄면 +
    lim = max(max(np.abs(g).max() for g in good), 1)
    kr = {"fontfamily": korean_font()} if korean_font() else {}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    rn = A / np.maximum(A.sum(1, keepdims=True), 1)
    ax[0].imshow(rn, cmap="Blues", vmin=0, vmax=1)
    for r in range(len(CLASSES)):
        for c in range(len(CLASSES)):
            ax[0].text(c, r, f"{rn[r, c]:.2f}\n({A[r, c]:.0f})", ha="center", va="center", fontsize=7,
                       color="white" if rn[r, c] > 0.6 else "black")
    ax[0].set_title(lbase, fontsize=10, **kr)
    for j, (d, g, t) in enumerate(zip(D, good, (la, lb)), 1):
        ax[j].imshow(g, cmap="RdYlGn", vmin=-lim, vmax=lim)
        for r in range(len(CLASSES)):
            for c in range(len(CLASSES)):
                ax[j].text(c, r, f"{d[r, c]:+.0f}", ha="center", va="center", fontsize=8)
        ax[j].set_title(t + "\n창 수 변화. 초록 = 개선, 빨강 = 악화", fontsize=10, **kr)
    for a_ in ax:
        a_.set_xticks(range(len(CLASSES)), CLASSES, rotation=30)
        a_.set_yticks(range(len(CLASSES)), CLASSES)
        a_.set_xlabel("predicted")
    ax[0].set_ylabel("true")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_models(S):
    """실험 5. 왼쪽: 모델 6종의 검증 macro-F1 (막대 = 시드 평균, 점 = 시드, 점선 = 최종 모델). 오른쪽: 회전(left·right 평균)의 재현율과 정밀도"""
    rows = [(lbl, S.get(f"exp5_{m}"), params(f"exp5_{m}")) for m, lbl in MODELS if S.get(f"exp5_{m}")]
    if not rows:
        return
    blue, orange, ink, sub = "#257de0", "#f47230", "#191919", "#666666"
    font = korean_font()
    rc = {"axes.unicode_minus": False, **({"font.family": font} if font else {})}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(1, 2, figsize=(8.6, 2.2))
        x = np.arange(len(rows))
        for i, (lbl, s, p) in enumerate(rows):
            m = s["val_macro_f1"][0]
            ax[0].bar(i, m, 0.62, color="#b6d5f8")
            ax[0].scatter([i] * len(s["seed_f1"]), s["seed_f1"], color=blue, s=10, linewidths=0, zorder=3)
            ax[0].text(i, max(s["seed_f1"] + [m]) + 0.006, f"{m:.3f}", ha="center", va="bottom", fontsize=8.5, color=ink, fontweight="bold")
            ax[0].text(i, 0.506, f"{p/1000:.0f}k" if p else "", ha="center", va="bottom", fontsize=7.5, color=sub)
        if S.get(FINAL):   # 최종 모델(표준화 없는 MLP)의 점수를 기준선으로
            f = S[FINAL]["val_macro_f1"][0]
            ax[0].axhline(f, color=ink, lw=1, ls="--")
            ax[0].text(len(rows) - 0.45, f + 0.004, f"실험 4 (최종) {f:.3f}", ha="right", va="bottom", fontsize=8.5, color=ink)
        ax[0].set_ylim(0.5, 0.72)
        ax[0].set_title("실험 5: 모델 6종의 검증 macro-F1 (막대 안 = 파라미터 수)", fontsize=9, color=ink, loc="left")
        rec = [np.mean([s["val_recall"][c][0] for c in TURN]) for _, s, _ in rows]
        pre = [np.mean([s["val_prec"][c] for c in TURN]) for _, s, _ in rows]
        w = 0.34
        ax[1].bar(x - w / 2 - 0.02, rec, w, color=blue, label="재현율")
        ax[1].bar(x + w / 2 + 0.02, pre, w, color=orange, label="정밀도")
        ax[1].set_ylim(0, 0.6)
        ax[1].legend(fontsize=8.5, ncol=2, frameon=False, loc="upper right", borderaxespad=0)
        ax[1].set_title("회전(left·right 평균)의 재현율과 정밀도", fontsize=9, color=ink, loc="left")
        for a_ in ax:
            a_.set_xticks(x, [r[0].replace("+", "\n+") for r in rows], fontsize=8, color=ink)
            a_.tick_params(axis="y", labelsize=8, colors=sub, length=0)
            a_.tick_params(axis="x", length=0)
            a_.grid(axis="y", color="#e6e6e6", lw=0.8)
            a_.set_axisbelow(True)
            for side in ("top", "right", "left"):
                a_.spines[side].set_visible(False)
            a_.spines["bottom"].set_color("#bbbbbb")
        fig.tight_layout(w_pad=2)
        fig.savefig(FIG / "fig4_models.png", dpi=220)
        plt.close(fig)


def event_stats(clips, names):
    out = {}
    for name, lbl in [(FINAL, "실험 4\n(최종 모델)"), (AHEAD, "실험 8\n(0.5초 앞 예측)"), ("rule", "규칙 분류기\n(학습 없음)")]:
        if not (RES / name / "summary.json").exists():
            continue
        s = json.load(open(RES / name / "summary.json"))
        H = s["args"].get("horizon", 0)
        rs = [analyze(RES / name / f"seed{k}" / "val_pred.csv", clips, names, H, 3) for k in s["args"]["seeds"]]
        lat = [e["latency_s"] for r in rs for e in r["events"] if e["detected"]]
        out[name] = dict(label=lbl, lat=lat, recall=np.mean([r["event_recall"] for r in rs]),
                         fa=np.mean([r["false_per_min"] for r in rs]), n=rs[0]["n_events"],
                         med=float(np.mean([r["latency_median_s"] for r in rs])))     # 시드별 중앙값의 평균 (p5_events 와 같은 값)
    return out


def fig_events(E):
    if not E:
        return
    font = korean_font()
    with plt.rc_context({"font.family": font, "axes.unicode_minus": False} if font else {}):
        fig, ax = plt.subplots(figsize=(5.4, 2.5))
        for i, (k, e) in enumerate(E.items()):
            y = np.full(len(e["lat"]), i) + np.random.default_rng(0).uniform(-0.15, 0.15, len(e["lat"]))
            ax.scatter(e["lat"], y, s=18, alpha=0.6, color=["#257de0", "#f47230", "#9e9e9e"][i])
            ax.plot([e["med"]] * 2, [i - 0.3, i + 0.3], color="k", lw=2)
            ax.text(1.45, i, f"감지 {e['recall']:.0%} ({e['n']}건)\n가짜 {e['fa']:.1f}회/분", va="center", fontsize=9)
        ax.axvline(0, color="r", ls="--", lw=1)
        ax.text(0.03, len(E) - 0.52, "회전 시작", color="r", fontsize=9)
        ax.set_yticks(range(len(E)), [e["label"] for e in E.values()], fontsize=9)
        ax.set_xlim(-1.1, 2.7)
        ax.set_ylim(-0.6, len(E) - 0.3)
        ax.set_xlabel("회전 시작 기준 감지 시점 (초, 음수 = 시작 전)", fontsize=9)
        ax.set_title("회전 사건 (검증, 시드 3개). 점 = 사건, 검은 막대 = 중앙값", fontsize=10)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / "fig5_turn_events.png", dpi=200)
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
        rows = [("truth", truth), ("model (final)", pm)] + ([("rule", series(r))] if r is not None else [])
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
    rows = CHAIN + [(f"exp5_{m}", f"실험 5 {lbl}", f"모델 {lbl} (실험 5 비교)", "") for m, lbl in MODELS if m != "lstm"] + \
           [("exp5_lstm_nonorm", "실험 5 LSTM no-norm", "LSTM, 입력 표준화 끔 (원인 분리)", ""),
            (AHEAD, "실험 8 0.5s", "최종 모델로 정답을 0.5초 뒤 라벨로 (macro-F1 비교 불가)", "확장"),
            ("exp8_h15", "실험 8 0.5s LSTM", "LSTM 으로 정답을 0.5초 뒤 라벨로", "확장"), ("rule", "rule", "규칙 분류기 (학습 없음)", "비교 기준")]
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
        L += ["", f"## 회전 사건 (검증 {next(iter(E.values()))['n']}건, k = 3프레임 연속)", "",
              "| 방식 | 사건 재현율 | 감지 시점 중앙값(초) | 가짜 회전/분 |", "|---|---|---|---|"]
        for e in E.values():
            L.append(f"| {e['label'].replace(chr(10), ' ')} | {e['recall']:.2f} | {e['med']:+.2f} | {e['fa']:.1f} |")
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
    fig_cm_pair(S, "exp0_baseline", "exp1_traj", "실험 0 (기준)", "실험 1 (위치 복원)", FIG / "fig2_cm_e0_e1.png")
    fig_cm_two(S, "exp2_stride5", "exp3_weighted", "exp4_yaw", "실험 2 (창 간격 5)", "실험 2 → 3: 가중 손실 (기각)",
               "실험 2 → 4: yaw 추가 (채택)", FIG / "fig3_cm_e2_e3_e4.png")
    fig_models(S)
    fig_events(E)
    fig_timelines(clips)
    write_md(S, E)
    print("저장:", sorted(p.name for p in FIG.glob("*.png")), f"+ {RES.name}/experiments.md")


if __name__ == "__main__":
    main()
