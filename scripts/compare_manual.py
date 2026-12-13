# 수동 라벨(data/labels/manual/*.csv) vs 자동 초안+검수 라벨(clips.csv) 비교
#   사용: python scripts/compare_manual.py            (manual 폴더에 있는 영상 전부)
#   출력: 영상별 프레임 일치율, 회전·돌아섬 구간마다 시작·끝 프레임 차이 (수동 - 자동, + = 자동이 일찍 잡음)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LABS = ["exclude", "stop", "go", "left", "right", "back"]


def frames(df, n):
    a = np.full(n, "exclude", object)
    for _, r in df.iterrows():
        a[int(r.start_frame):int(r.end_frame) + 1] = r["class"]
    return a


def segs(a, cls):
    out, s = [], None
    for i, v in enumerate(list(a) + [None]):
        if v == cls and s is None:
            s = i
        elif v != cls and s is not None:
            out.append((s, i - 1))
            s = None
    return out


def main():
    auto = pd.read_csv(ROOT / "data" / "labels" / "clips.csv")
    files = sorted((ROOT / "data" / "labels" / "manual").glob("*.csv"))
    if len(sys.argv) > 1:
        files = [f for f in files if f.stem in sys.argv[1:]]
    rows, agree, total = [], 0, 0
    cm = pd.DataFrame(0, index=LABS, columns=LABS)
    for f in files:
        man = pd.read_csv(f)
        name = f.stem
        n = int(max(man.end_frame.max(), auto[auto["clip"] == name].end_frame.max())) + 1
        m, a = frames(man, n), frames(auto[auto["clip"] == name], n)
        both = (m != "exclude") & (a != "exclude")
        agree += (m[both] == a[both]).sum()
        total += both.sum()
        for x, y in zip(a, m):
            cm.loc[y, x] += 1
        print(f"{name}: 프레임 일치 {(m[both] == a[both]).mean():.3f} ({both.sum()} 프레임, 둘 다 라벨 있는 곳)")
        for cls in ["left", "right", "back"]:
            ms, as_ = segs(m, cls), segs(a, cls)
            used = set()
            for s, e in ms:
                cand = [(j, t) for j, t in enumerate(as_) if j not in used and t[0] <= e and t[1] >= s]
                if not cand:
                    print(f"   {cls:5s} 수동 {s}-{e}: 자동에 같은 구간 없음")
                    rows.append(dict(clip=name, cls=cls, d_start=np.nan, d_end=np.nan, matched=False))
                    continue
                j, (as0, ae0) = cand[0]
                used.add(j)
                print(f"   {cls:5s} 수동 {s}-{e} / 자동 {as0}-{ae0}  시작차 {s - as0:+d}  끝차 {e - ae0:+d}")
                rows.append(dict(clip=name, cls=cls, d_start=s - as0, d_end=e - ae0, matched=True))
            for j, (s, e) in enumerate(as_):
                if j not in used:
                    print(f"   {cls:5s} 자동 {s}-{e}: 수동에 같은 구간 없음")
                    rows.append(dict(clip=name, cls=cls, d_start=np.nan, d_end=np.nan, matched=False))
    if not rows:
        print("비교할 수동 라벨이 없음")
        return
    df = pd.DataFrame(rows)
    print(f"\n전체 프레임 일치 {agree / max(total, 1):.3f}")
    for grp, g in [("좌·우회전", df[df.cls.isin(["left", "right"])]), ("돌아섬", df[df.cls == "back"])]:
        g = g[g.matched]
        if len(g):
            print(f"{grp} {len(g)}개: 시작차 평균 {g.d_start.mean():+.1f} (|평균| {g.d_start.abs().mean():.1f}, 최대 {g.d_start.abs().max():.0f}) "
                  f"/ 끝차 평균 {g.d_end.mean():+.1f} (|평균| {g.d_end.abs().mean():.1f}, 최대 {g.d_end.abs().max():.0f}) 프레임")
    print(f"짝 없는 구간 {(~df.matched).sum()}개")
    print("\n혼동 (행 = 수동, 열 = 자동, 프레임 수)")
    print(cm.loc[(cm.sum(1) > 0), (cm.sum(0) > 0)].to_string())
    out = ROOT / "data" / "labels" / "manual_compare.csv"
    df.to_csv(out, index=False)
    print(f"저장: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
