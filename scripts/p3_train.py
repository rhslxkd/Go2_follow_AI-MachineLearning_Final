# 학습과 평가 (모든 실험이 같은 평가 방식을 쓴다)
#   검증: 장소 하나 빼기 5겹 (A~E 중 한 장소의 영상 5개를 통째로 검증에. 같은 영상·장소가 학습과 섞이지 않음)
#   테스트: F 5개 (학습·검증 어디에도 안 씀). 창 간격 1 = 매 프레임 예측 (로봇이 실제로 보는 방식)
#   지표: macro-F1 (클래스 불균형), 클래스별 재현율, 혼동 행렬 (행 = 정답, 열 = 예측, 순서 = labels.json)
#   사용 예: python scripts/p3_train.py --name exp0 --input raw --stride 15 --model mlp --seeds 0 1 2
#   출력: results/{name}/summary.json (시드 평균±편차), log.txt, cm_val.png, cm_test.png (시드 합산),
#         results/{name}/seed{s}/metrics.json, test_pred.csv, checkpoints/{name}_seed{s}.pth
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_create_dataset import (CLASSES, MAX_EXCLUDE, TRAIN_PLACES, TEST_PLACES, LABEL_SET, RESULTS_DIR, CKPT_DIR,
                               load_frames, window_index, make_windows)

ROOT = Path(__file__).resolve().parent.parent
C = len(CLASSES)


# ---------------- 모델 ----------------
class ActionMLP(nn.Module):
    """제공 베이스라인 그대로 (num_classes 만 5)"""
    def __init__(self, n_feat=99, num_classes=C):
        super().__init__()
        input_size = 30 * n_feat     # 베이스라인: 30 x 99 = 2970
        self.network = nn.Sequential(
            nn.Flatten(), nn.Linear(input_size, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, x):
        return self.network(x)


class ActionCNN(nn.Module):
    """1D-CNN: 시간축으로 5프레임짜리 필터를 밀며 짧은 패턴(걸음, 몸 틀기)을 찾는다.
    패턴이 창 안 어디에 있든 같은 필터로 찾고(가중치 공유), 마지막에 시간축 평균으로 하나로 모은다"""
    def __init__(self, n_feat=99, num_classes=C, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_feat, ch, 5, padding=2), nn.ReLU(),
            nn.Conv1d(ch, ch, 5, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(ch, num_classes))

    def forward(self, x):                   # x: (배치, 30, 특징)
        return self.net(x.transpose(1, 2))  # Conv1d 는 (배치, 특징, 시간) 을 받는다


class ActionRNN(nn.Module):
    """RNN: 프레임을 1번부터 30번까지 하나씩 읽으며 기억(hidden)을 갱신하고, 마지막 기억으로 분류한다"""
    def __init__(self, n_feat=99, num_classes=C, hidden=64):
        super().__init__()
        self.rnn = nn.RNN(n_feat, hidden, batch_first=True)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x):
        _, h = self.rnn(x)                  # h: 마지막 프레임까지 읽은 기억
        return self.head(h[-1])


class ActionLSTM(nn.Module):
    """LSTM: RNN 에 게이트(입력·망각·출력)를 더해, 무엇을 기억하고 잊을지 배운다 (긴 순서에서 기울기 소실 완화)"""
    def __init__(self, n_feat=99, num_classes=C, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1])


class ActionLSTMAttn(nn.Module):
    """LSTM + Attention: LSTM 이 프레임마다 낸 출력 30개에 '이 순간이 얼마나 중요한가' 점수를 매겨(softmax)
    가중합한 것으로 분류한다. 마지막 기억 하나만 쓰는 LSTM 과 달리, 회전이 시작된 순간 같은 특정 프레임에 집중할 수 있다"""
    def __init__(self, n_feat=99, num_classes=C, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.score = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x, return_attn=False):
        out, _ = self.lstm(x)                           # (배치, 30, hidden)
        a = torch.softmax(self.score(out).squeeze(-1), 1)   # (배치, 30): 프레임별 중요도, 합 1
        ctx = (a.unsqueeze(-1) * out).sum(1)            # 가중합
        logits = self.head(ctx)
        return (logits, a) if return_attn else logits


class ActionTransformer(nn.Module):
    """Transformer 인코더: 각 프레임이 창 안의 모든 프레임을 직접 참조한다(self-attention, 4개 head).
    순서 정보는 학습되는 위치 인코딩으로 넣는다. 프레임별 출력을 평균해 분류한다"""
    def __init__(self, n_feat=99, num_classes=C, d=64, heads=4, layers=2, seq=30):
        super().__init__()
        self.inp = nn.Linear(n_feat, d)
        self.pos = nn.Parameter(torch.zeros(1, seq, d))
        enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=128, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, num_classes)

    def forward(self, x):
        z = self.enc(self.inp(x) + self.pos)
        return self.head(z.mean(1))


MODELS = {"mlp": ActionMLP, "cnn": ActionCNN, "rnn": ActionRNN, "lstm": ActionLSTM,
          "lstm_attn": ActionLSTMAttn, "transformer": ActionTransformer}


# ---------------- 데이터 ----------------
def windows(clips, names, kind, stride, max_exclude=MAX_EXCLUDE, yaw=False, horizon=0):
    X, y, meta = [], [], []
    for n in names:
        ends = window_index(clips[n]["label"], stride, max_exclude, horizon)
        X.append(make_windows(clips[n], ends, kind, yaw))
        y.append(clips[n]["label"][ends + horizon])
        meta += [(n, int(e)) for e in ends]
    return np.concatenate(X), np.concatenate(y), meta


# 좌우 반전 증강: MediaPipe 33관절의 왼쪽·오른쪽 짝
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
            (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


def mirror(X, y):
    """학습 창을 거울에 비춘 창을 만든다 (좌회전 → 우회전 예시로 쓰기 위해)
    x 좌표 부호 반전 + 왼쪽·오른쪽 관절 맞바꾸기 + 몸통 각도 특징 부호 반전 + 라벨 좌↔우"""
    N, T, F = X.shape
    P = X[:, :, :99].reshape(N, T, 33, 3).copy()
    P[..., 0] *= -1
    perm = np.arange(33)
    for a, b in LR_PAIRS:
        perm[a], perm[b] = b, a
    P = P[:, :, perm]
    Xm = P.reshape(N, T, 99)
    if F == 100:     # --yaw: 위 두 조작을 하면 몸통 각도는 정확히 -1배가 된다
        Xm = np.concatenate([Xm, -X[:, :, 99:100]], 2)
    L, Rr = CLASSES.index("left"), CLASSES.index("right")
    ym = y.copy()
    ym[y == L], ym[y == Rr] = Rr, L
    return np.concatenate([X, Xm]).astype(np.float32), np.concatenate([y, ym])


def train_model(args, X, y, log, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    F = X.shape[2]
    model = MODELS[args.model](n_feat=F)
    log(f"    모델 {args.model}: 파라미터 {sum(p.numel() for p in model.parameters()):,}개")
    mu, sd = (X.mean((0, 1)), X.std((0, 1)) + 1e-6) if args.norm else (np.zeros(F, np.float32), np.ones(F, np.float32))
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    if args.loss == "weighted":   # 클래스별 창 수의 역수에 비례 (평균 1)
        cnt = np.bincount(y, minlength=C).astype(float)
        w = np.where(cnt > 0, cnt.sum() / np.maximum(cnt, 1) / C, 0.0)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    else:
        crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    g = torch.Generator().manual_seed(seed)
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(yt), generator=g)
        tot, correct = 0.0, 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            out = model(Xt[idx])
            loss = crit(out, yt[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            correct += (out.argmax(1) == yt[idx]).sum().item()
        if ep in (0, args.epochs - 1) or (ep + 1) % 10 == 0:
            log(f"    epoch {ep + 1:02d} train loss {tot / len(yt):.4f} acc {correct / len(yt):.3f}")
    model.eval()
    return model, mu, sd


@torch.no_grad()
def predict(model, mu, sd, X):
    p = torch.softmax(model(torch.tensor((X - mu) / sd, dtype=torch.float32)), 1).numpy()
    return p


def scores(y, pred):
    return dict(
        macro_f1=float(f1_score(y, pred, labels=range(C), average="macro", zero_division=0)),
        acc=float((y == pred).mean()),
        recall={c: float(r) for c, r in zip(CLASSES, recall_score(y, pred, labels=range(C), average=None, zero_division=0))},
        cm=confusion_matrix(y, pred, labels=range(C)).tolist(),
        n=int(len(y)))


def plot_cm(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(cm, float)
    rn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    for i in range(C):
        for j in range(C):
            ax.text(j, i, f"{rn[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=7,
                    color="white" if rn[i, j] > 0.6 else "black")
    ax.set_xticks(range(C), CLASSES, rotation=30)
    ax.set_yticks(range(C), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_once(args, seed, clips, out, log):
    """시드 하나로: 장소 하나 빼기 5겹 검증 + A~E 전부로 학습 → 테스트 F"""
    names = sorted(clips)
    train_names = [n for n in names if n[0] in TRAIN_PLACES]
    test_names = [n for n in names if n[0] in TEST_PLACES]

    # 1) 장소 하나 빼기 5겹 검증
    folds, yv_all, pv_all, val_rows = {}, [], [], []
    for place in TRAIN_PLACES:
        tr = [n for n in train_names if n[0] != place]
        va = [n for n in train_names if n[0] == place]
        assert not set(tr) & set(va)
        Xtr, ytr, _ = windows(clips, tr, args.input, args.stride, args.train_max_exclude, args.yaw, args.horizon)
        if args.mirror:
            Xtr, ytr = mirror(Xtr, ytr)
        Xva, yva, mva = windows(clips, va, args.input, 1, yaw=args.yaw, horizon=args.horizon)
        log(f"[seed {seed} fold {place}] train {len(ytr)} 창 {np.bincount(ytr, minlength=C).tolist()} / val {len(yva)} 창 (간격 1)")
        model, mu, sd = train_model(args, Xtr, ytr, log, seed)
        pva = predict(model, mu, sd, Xva)
        pv = pva.argmax(1)
        val_rows += [(n, e, yt_, p) for (n, e), yt_, p in zip(mva, yva, pva)]
        folds[place] = scores(yva, pv)
        log(f"  val macro-F1 {folds[place]['macro_f1']:.3f} acc {folds[place]['acc']:.3f}")
        yv_all.append(yva)
        pv_all.append(pv)
    val = scores(np.concatenate(yv_all), np.concatenate(pv_all))
    f1s = [f["macro_f1"] for f in folds.values()]
    val["fold_macro_f1_mean"], val["fold_macro_f1_sd"] = float(np.mean(f1s)), float(np.std(f1s))

    # 2) A~E 전부로 다시 학습 → 테스트 F (보고만 한다. 설정 선택에는 쓰지 않음)
    Xtr, ytr, _ = windows(clips, train_names, args.input, args.stride, args.train_max_exclude, args.yaw, args.horizon)
    if args.mirror:
        Xtr, ytr = mirror(Xtr, ytr)
    log(f"[seed {seed} final] train {len(ytr)} 창 {np.bincount(ytr, minlength=C).tolist()}")
    model, mu, sd = train_model(args, Xtr, ytr, log, seed)
    Xte, yte, meta = windows(clips, test_names, args.input, 1, yaw=args.yaw, horizon=args.horizon)
    t0 = time.perf_counter()
    pte = predict(model, mu, sd, Xte)
    ms = (time.perf_counter() - t0) / len(yte) * 1000
    test = scores(yte, pte.argmax(1))
    test["ms_per_window_cpu"] = ms

    # 시드별 저장
    sdir = out / f"seed{seed}"
    sdir.mkdir(exist_ok=True)
    torch.save(dict(state=model.state_dict(), mu=mu, sd=sd, args=vars(args), seed=seed, classes=CLASSES),
               CKPT_DIR / f"{args.name}_seed{seed}.pth")
    # 예측 저장: end_frame = 창의 마지막 프레임(예측을 내는 시각). true = 그 창의 정답(label[end + horizon])
    for fname, rows in [("test_pred.csv", [(n, e, yt_, p) for (n, e), yt_, p in zip(meta, yte, pte)]),
                        ("val_pred.csv", val_rows)]:
        with open(sdir / fname, "w", encoding="utf-8") as f:
            f.write("clip,end_frame,true,pred,conf," + ",".join(f"p_{c}" for c in CLASSES) + "\n")
            for n, e, yt_, p in rows:
                f.write(f"{n},{e},{CLASSES[yt_]},{CLASSES[p.argmax()]},{p.max():.3f}," + ",".join(f"{v:.3f}" for v in p) + "\n")
    json.dump(dict(seed=seed, val=val, folds=folds, test=test), open(sdir / "metrics.json", "w"), indent=1)
    log(f"  seed {seed}: val macro-F1 {val['macro_f1']:.3f} / test macro-F1 {test['macro_f1']:.3f}")
    return val, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--input", default="raw", choices=["raw", "traj", "smooth"])
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--model", default="mlp", choices=list(MODELS))
    ap.add_argument("--loss", default="ce", choices=["ce", "weighted"])
    ap.add_argument("--train_max_exclude", type=int, default=MAX_EXCLUDE,
                    help="학습 창에서 허용하는 제외 프레임 수. 검증·테스트 창은 항상 MAX_EXCLUDE(10) 로 고정")
    ap.add_argument("--yaw", action="store_true",
                    help="입력에 '마지막 프레임 대비 몸통 방향' 을 프레임마다 하나 더 붙인다 (99 → 100)")
    ap.add_argument("--horizon", type=int, default=0,
                    help="정답을 창 마지막 프레임에서 몇 프레임 뒤의 라벨로 둘지 (15 = 0.5초 뒤 예측)")
    ap.add_argument("--mirror", action="store_true",
                    help="학습 창에 좌우 반전 창을 더한다 (검증·테스트 창은 그대로)")
    ap.add_argument("--norm", action="store_true", help="입력 표준화 (학습 데이터의 평균·표준편차)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                    help="시드마다 처음부터 다시 학습해 평균·편차를 낸다 (같은 설정에서도 시드로 결과가 흔들리는 폭을 재기 위해)")
    args = ap.parse_args()

    out = RESULTS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(exist_ok=True)
    logf = open(out / "log.txt", "w", encoding="utf-8")

    def log(s):
        print(s)
        logf.write(s + "\n")

    log(f"라벨 세트: {LABEL_SET} → {RESULTS_DIR.name}/{args.name}, 학습 장소 {TRAIN_PLACES} (장소 하나 빼기 {len(TRAIN_PLACES)}겹), 테스트 {TEST_PLACES}")
    log(f"설정: {vars(args)}")
    clips = load_frames()
    vals, tests = [], []
    for seed in args.seeds:
        v, t = run_once(args, seed, clips, out, log)
        vals.append(v)
        tests.append(t)

    def ms(xs):
        return float(np.mean(xs)), float(np.std(xs))

    summ = dict(
        args=vars(args), label_set=LABEL_SET, train_places=TRAIN_PLACES,
        val_macro_f1=ms([v["macro_f1"] for v in vals]),
        val_acc=ms([v["acc"] for v in vals]),
        val_recall={c: ms([v["recall"][c] for v in vals]) for c in CLASSES},
        val_cm_sum=np.sum([v["cm"] for v in vals], 0).tolist(),
        test_macro_f1=ms([t["macro_f1"] for t in tests]),
        test_acc=ms([t["acc"] for t in tests]),
        test_recall={c: ms([t["recall"][c] for t in tests]) for c in CLASSES},
        test_cm_sum=np.sum([t["cm"] for t in tests], 0).tolist(),
        ms_per_window_cpu=float(np.mean([t["ms_per_window_cpu"] for t in tests])))
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    k = len(args.seeds)
    plot_cm(summ["val_cm_sum"], f"{args.name} val (5 folds x {k} seeds)\nmacro-F1 {summ['val_macro_f1'][0]:.3f}±{summ['val_macro_f1'][1]:.3f}", out / "cm_val.png")
    plot_cm(summ["test_cm_sum"], f"{args.name} test F ({k} seeds)\nmacro-F1 {summ['test_macro_f1'][0]:.3f}±{summ['test_macro_f1'][1]:.3f}", out / "cm_test.png")
    log(f"\n== {args.name} (시드 {args.seeds}, 평균±편차) ==")
    log(f"val  macro-F1 {summ['val_macro_f1'][0]:.3f}±{summ['val_macro_f1'][1]:.3f}  acc {summ['val_acc'][0]:.3f}")
    log("val  재현율 " + " ".join(f"{c} {m:.2f}±{s:.2f}" for c, (m, s) in summ["val_recall"].items()))
    log(f"test macro-F1 {summ['test_macro_f1'][0]:.3f}±{summ['test_macro_f1'][1]:.3f}  acc {summ['test_acc'][0]:.3f}  ({summ['ms_per_window_cpu']:.3f} ms/창, CPU)")
    log("test 재현율 " + " ".join(f"{c} {m:.2f}±{s:.2f}" for c, (m, s) in summ["test_recall"].items()))
    logf.close()


if __name__ == "__main__":
    main()
