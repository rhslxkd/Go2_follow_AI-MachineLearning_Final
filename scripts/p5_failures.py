# 실패 분석: 최종 모델의 예측 파일에서 실패 유형별 수치를 센다 (학습 없음)
#   사용: python scripts/p5_failures.py [--name exp4_yaw]
#   출력: results/failures.md
#   검증 = A~E 5겹 예측 (seed{s}/val_pred.csv), 테스트 = F (seed{s}/test_pred.csv), G·H·P·X (eval_{글자}/seed{s}/test_pred.csv)
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_create_dataset import CLASSES, RESULTS_DIR, load_frames
from p4_follow_sim import simulate_after, train_medians
from p5_events import TURNS, analyze, segments

K = 3            # 회전 예측이 K 프레임 이어져야 '불렀다' (p5_events 와 같음)
OBLIQUE = 20     # 몸통이 카메라 축에서 이 각도(도) 넘게 틀어진 채 걸으면 비스듬한 직진
TESTS = "FGHPX"


def truth_of(clip):
    return np.array([CLASSES[v] if v >= 0 else "exclude" for v in clip["label"]], dtype=object)


def pred_path(name, letter, seed):
    if letter in "ABCDE":
        return RESULTS_DIR / name / f"seed{seed}" / "val_pred.csv"
    if letter == "F":
        return RESULTS_DIR / name / f"seed{seed}" / "test_pred.csv"
    return RESULTS_DIR / name / f"eval_{letter}" / f"seed{seed}" / "test_pred.csv"


def frames(name, letters, seeds, clips):
    """예측 프레임 표 (시드를 이어 붙임) + 열: place, seed, pos(구간 안에서 몇 번째 프레임), prev(바로 앞 구간 라벨), off(카메라 축에서 틀어진 각도)"""
    rows = []
    for L in letters:
        for s in seeds:
            df = pd.read_csv(pred_path(name, L, s))
            df = df[df["clip"].str[0] == L].copy()
            df["place"], df["seed"] = L, s
            rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    pos, prev, off = {}, {}, {}
    for n in df["clip"].unique():
        lab = truth_of(clips[n])
        p, q = np.zeros(len(lab), int), np.array(["-"] * len(lab), dtype=object)
        seg = segments(list(lab))
        for i, (c, a, b) in enumerate(seg):
            p[a:b + 1] = np.arange(b - a + 1)
            q[a:b + 1] = seg[i - 1][0] if i else "-"
        pos[n], prev[n] = p, q
        off[n] = 180 - np.abs(clips[n]["yaw"])          # 0 = 카메라를 등지고 정면, 180 = 카메라를 마주 봄
    f = df["end_frame"].to_numpy()
    df["pos"] = [pos[n][t] for n, t in zip(df["clip"], f)]
    df["prev"] = [prev[n][t] for n, t in zip(df["clip"], f)]
    df["off"] = [off[n][t] for n, t in zip(df["clip"], f)]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="exp4_yaw")
    a = ap.parse_args()
    clips = load_frames()
    seeds = json.load(open(RESULTS_DIR / a.name / "summary.json"))["args"]["seeds"]
    out = [f"# 실패 분석 ({a.name}, 시드 {seeds})", ""]
    P = lambda s="": out.append(s)

    val = frames(a.name, "ABCDE", seeds, clips)
    tst = frames(a.name, TESTS, seeds, clips)
    turn = val[val["true"].isin(TURNS)]
    hit = turn["pred"] == turn["true"]

    P("## 1. 회전 구간 안에서 언제 맞히나 (검증, 프레임 재현율)")
    for lbl, m in [("처음 10프레임", turn["pos"] < 10), ("10~29프레임", (turn["pos"] >= 10) & (turn["pos"] < 30)), ("30프레임 이후", turn["pos"] >= 30)]:
        P(f"- {lbl}: {hit[m].mean():.2f} ({m.sum()}프레임)")
    P()

    P("## 2. 알아챈 회전의 예측이 끊기나 (검증, 회전 사건 × 시드)")
    cnt, n_ev = [], 0
    names = sorted(n for n in clips if n[0] in "ABCDE")
    for s in seeds:
        df = pd.read_csv(pred_path(a.name, "A", s))
        for e in analyze(pred_path(a.name, "A", s), clips, names, 0, K)["events"]:
            n_ev += 1
            if not e["detected"]:
                continue
            g = df[df["clip"] == e["clip"]]
            p = np.array(["none"] * len(clips[e["clip"]]["label"]), dtype=object)
            p[g["end_frame"].to_numpy()] = g["pred"].to_numpy()
            win = p[max(0, e["start"] - 15):e["end"] + 16]          # 감지를 찾는 범위와 같음
            cnt.append(sum(1 for c, x, y in segments(list(win)) if c == e["cls"]))
    cnt = np.array(cnt)
    P(f"- 사건 {n_ev}개 중 알아챈 것 {len(cnt)}개: 예측이 한 덩어리 {(cnt == 1).sum()}, 두 조각 이상 {(cnt >= 2).sum()} ({(cnt >= 2).mean():.0%})")
    P()

    P("## 3. 틀릴 때의 확신도 (테스트 F)")
    F = tst[tst["place"] == "F"]
    w = F["pred"] != F["true"]
    P(f"- 틀린 프레임 평균 {F['conf'][w].mean():.2f}, 맞은 프레임 평균 {F['conf'][~w].mean():.2f}")
    P(f"- 틀린 프레임 중 확신도 0.5 미만: {(F['conf'][w] < 0.5).mean():.1%}")
    P()

    P("## 4. 가짜 회전이 어디서 나오나 (테스트 G)")
    tot = in_go = 0
    for s in seeds:
        df = pd.read_csv(pred_path(a.name, "G", s))
        for n in sorted(df["clip"].unique()):
            lab = truth_of(clips[n])
            p = np.array(["none"] * len(lab), dtype=object)
            g = df[df["clip"] == n]
            p[g["end_frame"].to_numpy()] = g["pred"].to_numpy()
            ev = [(c, s0, e0) for c, s0, e0 in segments(list(lab)) if c in TURNS]
            for c, x, y in segments(list(p)):
                if c in TURNS and y - x + 1 >= K and not any(c == tc and x <= e0 + 15 and y >= s0 - 15 for tc, s0, e0 in ev):
                    tot += 1
                    in_go += int((lab[x:y + 1] == "go").all())
    P(f"- 가짜 회전 {tot}건 (시드 {len(seeds)}개 합), 그중 정답이 전부 go 인 구간: {in_go}건 ({in_go / max(tot, 1):.0%})")
    P()

    P(f"## 5. 비스듬한 직진 (go 프레임 중 몸통이 카메라 축에서 {OBLIQUE}° 넘게 틀어진 것)")
    for lbl, d in [("검증 A~E", val), ("테스트 F·G·H·P·X", tst)] + [(f"테스트 {L}", tst[tst["place"] == L]) for L in "FGH"]:
        go = d[d["true"] == "go"]
        ob = go["off"] > OBLIQUE
        t = go["pred"].isin(TURNS)
        P(f"- {lbl}: 회전으로 본 비율 정면 {t[~ob].mean():.1%} / 비스듬 {t[ob].mean():.1%} (go 중 비스듬한 비중 {ob.mean():.0%})")
    P()

    P("## 6. 카메라 쪽으로 걸어오는 직진 (테스트 X)")
    go = tst[(tst["place"] == "X") & (tst["true"] == "go")]
    for n in sorted(go["clip"].unique()):
        g = go[go["clip"] == n]
        toward = g["off"] > 90
        P(f"- {n}: back 으로 본 비율, 카메라 쪽 {(g['pred'][toward] == 'back').mean():.0%} / 멀어지는 쪽 {(g['pred'][~toward] == 'back').mean():.0%}")
    P()

    P("## 7. 회전 직전 동작에 따라 (테스트 F·G·H·P·X)")
    ev = []
    for L in TESTS:
        names = sorted(n for n in clips if n[0] == L)
        for s in seeds:
            for e in analyze(pred_path(a.name, L, s), clips, names, 0, K)["events"]:
                lab = truth_of(clips[e["clip"]])
                ev.append(dict(prev=lab[e["start"] - 1], det=e["detected"], seed=s))
    ev = pd.DataFrame(ev)
    tt = tst[tst["true"].isin(TURNS)]
    for prv, lbl in [("go", "걷다가 돈 회전"), ("stop", "멈췄다가 돈 회전")]:
        e, f = ev[ev["prev"] == prv], tt[tt["prev"] == prv]
        P(f"- {lbl}: {len(e) // len(seeds)}건, 감지 {e['det'].sum()}/{len(e)} ({e['det'].mean():.0%}), "
          f"프레임 재현율 {(f['pred'] == f['true']).mean():.2f}, stop 으로 본 비율 {(f['pred'] == 'stop').mean():.0%}")
    n_tr = [truth_of(clips[n])[s0 - 1] for n in clips if n[0] in "ABCDE" for c, s0, e0 in segments(list(truth_of(clips[n]))) if c in TURNS]
    P(f"- 학습(A~E)의 회전 {len(n_tr)}건 중 멈췄다가 돈 것: {n_tr.count('stop')}건")
    P()

    P("## 8. stop 을 back 으로 본 비율 (세트별)")
    P("- " + ", ".join(f"{L} {((d['pred'] == 'back').mean()):.1%}" for L in TESTS for d in [tst[(tst['place'] == L) & (tst['true'] == 'stop')]]))
    P()

    P("## 9. 라벨만으로 재생한 회전량 (따라가기 after, + = 왼쪽)")
    v_go, w_turn = train_medians(clips)
    P(f"- 학습 영상에서 잰 값: 직진 {v_go:.3f} m/s, 회전 {w_turn:.1f}°/s")
    for n in ["F2", "F3"]:
        c = clips[n]
        T = len(c["label"])
        lab = truth_of(c)
        lab[lab == "exclude"] = "stop"
        res = [f"정답 라벨 {-np.degrees(simulate_after(c, lab, np.ones(T), v_go, w_turn)[2][-1, 2]):+.0f}°"]
        for s in seeds:
            g = pd.read_csv(pred_path(a.name, "F", s))
            g = g[g["clip"] == n]
            pred, conf = np.array(["-"] * T, dtype=object), np.zeros(T)
            pred[g["end_frame"].to_numpy()] = g["pred"].to_numpy()
            conf[g["end_frame"].to_numpy()] = g["conf"].to_numpy()
            res.append(f"시드 {s} {-np.degrees(simulate_after(c, pred, conf, v_go, w_turn)[2][-1, 2]):+.0f}°")
        P(f"- {n}: " + ", ".join(res))

    text = "\n".join(out) + "\n"
    (RESULTS_DIR / "failures.md").write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
