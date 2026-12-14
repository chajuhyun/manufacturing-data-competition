"""저감 시나리오 Level 5 - 불확실성: 가정 하나가 아니라 범위로 (몬테카를로, 재배분_엔진.py 사용)

모르는 가정 세 개(이동 범위, 이동 비율 alpha, 이동 단위 u)를 범위에서 무작위로 뽑아 엔진을 반복 실행하고, 결과(달성 가능한 최저 최고점)의 분포를 본다.
  이동 범위: +-30, 45, 60, 90, 120분 중 같은 확률
  이동 비율 alpha: 25%, 50%, 75%, 100% 중 같은 확률
  이동 단위 u: 25% 확률로 연속, 75% 확률로 실제 점프 크기 분포(정상 가동일 점프 +20 이상 1,572건)에서 뽑은 값
결과: 최저 최고점의 10, 50, 90분위, 감소율의 범위, 상한 200 달성 확률, 어느 가정이 결과를 가장 크게 좌우하는지(스피어만 상관).

사용: python 불확실성.py [뽑는 횟수, 기본 300]        출력: 불확실성_결과/*.csv, 불확실성_결과/불확실성_리포트.md
      python 불확실성.py --test 자체 검증

한계: 범위와 확률은 우리가 정한 가정이다(데이터로 확인할 수 없다). 같은 확률로 뽑은 분포이므로 '가능성이 높은 값'이 아니라 '가정이 흔들리면 결과가 어느 정도 흔들리는가'를 본다.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "불확실성_결과"
spec = importlib.util.spec_from_file_location("eng", HERE / "재배분_엔진.py")
eng = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eng)

WINDOWS = [2, 3, 4, 6, 8]                  # 15분 슬롯 수 = +-30, 45, 60, 90, 120분
ALPHAS = [0.25, 0.5, 0.75, 1.0]
P_CONT = 0.25                              # u를 연속(None)으로 둘 확률
THR = 20


def draw(rng, jumps):
    """가정 한 세트를 뽑는다. u는 연속이거나 점프 크기 분포의 정수 값"""
    w = int(rng.choice(WINDOWS))
    a = float(rng.choice(ALPHAS))
    u = None if rng.random() < P_CONT else int(round(float(rng.choice(jumps))))
    return w, a, u


def test():
    jumps = np.array([30.0, 30.0, 30.0])
    rng = np.random.default_rng(0)
    for _ in range(50):
        w, a, u = draw(rng, jumps)
        assert w in WINDOWS and a in ALPHAS and (u is None or u == 30)
    rng = np.random.default_rng(1)
    us = [draw(rng, jumps)[2] for _ in range(2000)]
    frac = np.mean([x is None for x in us])
    assert abs(frac - P_CONT) < 0.05                       # 연속 확률이 설계대로
    print("자체 검증 3/3 PASS")


def main(n_draw=300):
    OUT.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(eng.SRC, parse_dates=["datetime15"]).sort_values("datetime15").reset_index(drop=True)
    d = q["demand15"].to_numpy(float)
    dates = q["datetime15"].dt.strftime("%Y-%m-%d").to_numpy()
    bounds = eng._day_bounds(dates)
    base_max = float(np.nanmax(d))
    normal = ((q["unreliable_day"] == 0) & (q["day_state"] == "정상가동")).to_numpy(bool) & np.isfinite(d)
    same = np.r_[False, dates[1:] == dates[:-1]]
    dif = np.where(same, d - np.r_[np.nan, d[:-1]], np.nan)
    jumps = dif[np.isfinite(dif) & (dif >= THR) & normal & np.r_[False, normal[:-1]]]
    print(f"입력 {eng.SRC.name}: 최고점 {base_max:.0f}, 점프 {len(jumps)}건(분위 {np.percentile(jumps, [25, 50, 75, 90])}), 뽑는 횟수 {n_draw}")
    rng = np.random.default_rng(0)
    rows = []
    for k in range(n_draw):
        w, a, u = draw(rng, jumps)
        c = eng.lowest_cap(d, dates, w, a, u, None, lo=150, bounds=bounds)
        _, info = eng.redistribute(d, dates, c, w, a, u, None, bounds=bounds)
        rows.append(dict(이동범위_분=w * 15, 이동비율=a, 이동단위=0 if u is None else u, 연속=u is None, 최저상한=c, 새최고점=round(info["new_max"], 1)))
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{n_draw}")
    t = pd.DataFrame(rows)
    t["감소율"] = 1 - t["새최고점"] / base_max
    t.to_csv(OUT / "T1_뽑은_가정과_결과.csv", index=False, encoding="utf-8-sig")

    pq = lambda x: dict(p10=round(float(np.percentile(x, 10)), 1), p50=round(float(np.percentile(x, 50)), 1), p90=round(float(np.percentile(x, 90)), 1))
    rows = [dict(구분="전체", 횟수=len(t), **{f"새최고점_{k}": v for k, v in pq(t.새최고점).items()},
                 **{f"감소율_{k}": f"{np.percentile(t.감소율, p):.1%}" for k, p in (("p10", 10), ("p50", 50), ("p90", 90))}, 상한200달성확률=f"{(t.새최고점 <= 200).mean():.0%}")]
    for lab, sub in (("이동 단위 연속", t[t.연속]), ("이동 단위 덩어리", t[~t.연속])):
        rows.append(dict(구분=lab, 횟수=len(sub), **{f"새최고점_{k}": v for k, v in pq(sub.새최고점).items()},
                         **{f"감소율_{k}": f"{np.percentile(sub.감소율, p):.1%}" for k, p in (("p10", 10), ("p50", 50), ("p90", 90))}, 상한200달성확률=f"{(sub.새최고점 <= 200).mean():.0%}"))
    for w in sorted(t.이동범위_분.unique()):
        sub = t[t.이동범위_분 == w]
        rows.append(dict(구분=f"이동 범위 ±{w}분", 횟수=len(sub), **{f"새최고점_{k}": v for k, v in pq(sub.새최고점).items()},
                         **{f"감소율_{k}": f"{np.percentile(sub.감소율, p):.1%}" for k, p in (("p10", 10), ("p50", 50), ("p90", 90))}, 상한200달성확률=f"{(sub.새최고점 <= 200).mean():.0%}"))
    for al in sorted(t.이동비율.unique()):
        sub = t[t.이동비율 == al]
        rows.append(dict(구분=f"이동 비율 {al:.0%}", 횟수=len(sub), **{f"새최고점_{k}": v for k, v in pq(sub.새최고점).items()},
                         **{f"감소율_{k}": f"{np.percentile(sub.감소율, p):.1%}" for k, p in (("p10", 10), ("p50", 50), ("p90", 90))}, 상한200달성확률=f"{(sub.새최고점 <= 200).mean():.0%}"))
    t2 = pd.DataFrame(rows)
    t2.to_csv(OUT / "T2_결과분포.csv", index=False, encoding="utf-8-sig")

    cor = pd.DataFrame({"가정": ["이동 범위", "이동 비율", "이동 단위(연속은 0)"],
                        "스피어만상관(새최고점)": [round(float(t[["이동범위_분", "새최고점"]].corr(method="spearman").iloc[0, 1]), 2),
                                           round(float(t[["이동비율", "새최고점"]].corr(method="spearman").iloc[0, 1]), 2),
                                           round(float(t[["이동단위", "새최고점"]].corr(method="spearman").iloc[0, 1]), 2)]})
    cor.to_csv(OUT / "T3_가정별_영향.csv", index=False, encoding="utf-8-sig")

    def md(df):
        cols = list(df.columns)
        return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for _, r in df.iterrows()])

    L = ["# 불확실성(Level 5) 결과 (자동 생성)", "",
         f"- 입력: `{eng.SRC.name}`, 현재 최고점 {base_max:.0f}. 가정(이동 범위 ±30~120분, 이동 비율 25~100%, 이동 단위 연속 25% 또는 점프 분포)을 {n_draw}번 뽑았다.", "",
         "## 결과 분포(새 최고점 = 달성 가능한 최저 최고점)", md(t2), "", "## 어느 가정이 결과를 좌우하나(스피어만 상관, 부호는 값이 클수록 새 최고점이 높아짐=효과 작음)", md(cor), "",
         "## 주의", "- 범위와 확률은 우리가 정한 가정이다. '가능성이 높은 값'이 아니라 가정이 흔들릴 때 결과의 폭을 본 것이다.",
         "- 최고점 222는 독립된 두 날에서만 나온 값이다. 감소율은 이 두 날에 의존한다."]
    (OUT / "불확실성_리포트.md").write_text("\n".join(L), encoding="utf-8")
    print(md(t2))
    print(md(cor))
    print(f"-> {OUT}")


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
