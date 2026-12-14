# -*- coding: utf-8 -*-
"""
04_peak_conditions.py
최대전력 피크가 발생하는 주요 조건 분석 (3단계)

  1단계  조건별 피크 확률과 향상도(lift)
         "이 조건에서는 평소보다 피크가 몇 배 자주 나는가?"를 조건 하나씩 본다.
  2단계  로지스틱 회귀 (여러 조건을 동시에)
         "다른 조건이 같을 때, 이 조건 하나가 피크 가능성을 몇 배 높이는가?"
         조건끼리 겹치는 효과(예: 더운 날 = 생산량 많은 날)를 분리한다. 상호작용도 검정.
  3단계  얕은 의사결정나무 → 위험조건표
         사람이 바로 읽을 수 있는 규칙으로 정리하고, 학습 기간(1~7월)에서 찾은 규칙이
         테스트 기간(8~9월)에서도 통하는지 확인한다.

[분석 데이터]
  - 15분 단위 데이터(02_preprocess.py 결과), 의심 날짜(7/13·15) 제외
  - 복제된 날은 그룹당 하루만 사용(고유 패턴). 같은 전력 곡선이 여러 번 세어지는 것을 막는다.
  - 피크 = 학습 기간 15분 전력 상위 5% 이상 (테스트 정보가 섞이지 않게 학습 기간으로만 정함)
  - '높은 피크' = 상위 1% 이상. 요금을 정하는 건 가장 높은 피크라서 함께 본다.

필요 라이브러리: pandas, numpy, matplotlib, scikit-learn, statsmodels
  (Jupyter: %pip install statsmodels scikit-learn)

실행(터미널):  python 04_peak_conditions.py --prep prep --out peak_cond
실행(Jupyter): %run 04_peak_conditions.py --prep prep --out peak_cond
"""
import argparse
import os
import warnings

import matplotlib

try:
    get_ipython  # noqa: F821
    IN_NOTEBOOK = True
except NameError:
    IN_NOTEBOOK = False
if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
PAL = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
OUT = "peak_cond"

# ------------------------------------------------------------------
# 운영 구간 정의
#   패턴 EDA에서 주간가동일의 92~99%가 같은 시각에 전력이 떨어졌다가 다시 오르는 것을 확인했다.
#   데이터에 휴식 시간표는 없으므로 '전력 패턴에서 도출한 정지·재가동 시점(휴식으로 추정)'이다.
# ------------------------------------------------------------------
BREAK_SLOTS = ["10:00", "12:00", "12:15", "12:30", "12:45", "15:00", "17:00", "17:15"]
RESTART_SLOTS = ["10:15", "10:30", "13:00", "13:15", "15:15", "15:30", "17:30", "17:45"]
PREP_SLOTS = ["07:00", "07:15", "07:30", "07:45"]          # 기동 준비: 설비가 하나씩 켜지며 오르는 중
MORNING_SLOTS = ["08:00", "08:15", "08:30", "08:45"]       # 아침 기동 직후: 설비가 본격 가동되는 첫 1시간
WEEKDAY_KR = ["월", "화", "수", "목", "금", "토", "일"]


def set_korean_font():
    for name in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR",
                 "Noto Sans CJK JP", "Noto Sans CJK SC"]:
        if name in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figs", f"{name}.png"), dpi=150, bbox_inches="tight")
    if IN_NOTEBOOK:
        plt.show()
    plt.close(fig)


def save_table(df, name):
    df.to_csv(os.path.join(OUT, "tables", f"{name}.csv"), encoding="utf-8-sig")


def section(title):
    print("\n" + "=" * 76 + f"\n{title}\n" + "=" * 76)


def wilson(k, n, z=1.96):
    """비율의 95% 신뢰구간(윌슨 방식). 표본이 작을 때도 0~1 밖으로 나가지 않는다."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return max(c - h, 0.0), min(c + h, 1.0)


def day_bootstrap_lift(pop, col, levels, n_boot=1000, seed=0):
    """날짜 단위 부트스트랩으로 향상도의 95% 신뢰구간을 구한다.
    같은 날의 15분 구간들은 함께 움직이므로 구간을 하나하나 독립으로 보면 신뢰구간이 지나치게 좁아진다.
    그래서 '날짜'를 통째로 다시 뽑는(복원추출) 방식으로 불확실성을 계산한다."""
    dates = pop["date"].unique()
    idx = {d: i for i, d in enumerate(dates)}
    di = pop["date"].map(idx).values
    D = len(dates)
    Kt = np.bincount(di, weights=pop["peak"].values, minlength=D)
    Nt = np.bincount(di, minlength=D).astype(float)
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, D))
    draws = rng.integers(0, D, size=(n_boot, D))
    for b in range(n_boot):
        W[b] = np.bincount(draws[b], minlength=D)
    base_b = (W @ Kt) / (W @ Nt)
    out = {}
    for lv in levels:
        m = (pop[col] == lv).values
        K = np.bincount(di[m], weights=pop["peak"].values[m], minlength=D)
        N = np.bincount(di[m], minlength=D).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            lift_b = ((W @ K) / (W @ N)) / base_b
        out[lv] = np.nanpercentile(lift_b, [2.5, 97.5])
    return out


def day_bootstrap_rate(sub, n_boot=1000, seed=0):
    """조건에 해당하는 구간들의 피크 비율을 날짜 단위로 다시 뽑아 95% 신뢰구간을 구한다."""
    g = sub.groupby("date")["peak"].agg(["sum", "size"])
    k, n = g["sum"].values, g["size"].values.astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(g), size=(n_boot, len(g)))
    rates = k[draws].sum(axis=1) / n[draws].sum(axis=1)
    return np.percentile(rates, [2.5, 97.5])


def plot_daily_spread(work, base, out_name, lift_tbl):
    """질문 B를 '피크 비율(%)'로 직접 보여주는 그림.
    - 작은 점 하나 = 하루 (그날 그 조건에 해당하는 15분 구간 중 피크 비율)
    - 검은 점과 선 = 조건 전체의 피크 비율과 날짜 단위 95% 신뢰구간
    - 세로 점선 = 가동 시간대 평균(기준)
    신뢰구간이 점선 오른쪽에 완전히 있으면 '위험', 왼쪽에 있으면 '안전', 점선을 걸치면 '차이 없음'."""
    groups = [("기온", "기온구간", ["20℃ 미만", "20~25℃", "25~28℃", "28℃ 이상"]),
              ("생산량", "생산량구간", ["0", "하", "중", "상"]),
              ("요일", "요일", ["월", "화", "수", "목", "금", "주말"]),
              ("휴무 다음 날", "휴무다음날", [0, 1])]
    rows, verdicts = [], []
    for gname, col, levels in groups:
        for lv in levels:
            sub = work[work[col] == lv]
            per_day = sub.groupby("date")["peak"].agg(["mean", "size"])
            per_day = per_day[per_day["size"] >= 4]["mean"] * 100     # 그 조건 구간이 1시간 이상인 날만
            name_ = str(lv) if col != "휴무다음날" else ("휴무 다음 날" if lv else "그 외")
            r = lift_tbl[(lift_tbl["조건 묶음"] == gname) & (lift_tbl["조건"] == name_)].iloc[0]
            # 향상도 그림과 판정이 같도록, 향상도의 날짜 단위 신뢰구간을 피크 비율(%) 단위로 바꿔 쓴다
            lo, hi = r["향상도 하한"] * base * 100, r["향상도 상한"] * base * 100
            rate = sub["peak"].mean() * 100
            verdict = "위험" if lo > base * 100 else ("안전" if hi < base * 100 else "차이 없음")
            name = str(lv) if col != "휴무다음날" else ("휴무 다음 날" if lv else "그 외")
            rows.append((gname, name, per_day.values, rate, lo, hi, verdict, sub["date"].nunique()))
            verdicts.append({"조건 묶음": gname, "조건": name, "피크 비율(%)": round(rate, 1),
                             "95% 하한": round(lo, 1), "95% 상한": round(hi, 1),
                             "일수": sub["date"].nunique(), "판정": verdict})
    fig, ax = plt.subplots(figsize=(11, 9))
    rng = np.random.default_rng(1)
    y = 0
    yt, yl = [], []
    color = {"위험": PAL[3], "안전": PAL[0], "차이 없음": "#7F7F7F"}
    for i, (gname, name, days, rate, lo, hi, verdict, nd) in enumerate(rows[::-1]):
        ax.scatter(days, y + rng.uniform(-0.25, 0.25, len(days)), s=10, color=color[verdict], alpha=0.35)
        ax.plot([lo, hi], [y, y], color="black", lw=2)
        ax.scatter([rate], [y], color="black", s=40, zorder=3)
        ax.text(103, y, f"{verdict} ({nd}일)", va="center", fontsize=9, color=color[verdict], fontweight="bold")
        yt.append(y); yl.append(f"{gname} | {name}")
        y += 1
    ax.axvline(base * 100, color="black", ls="--", lw=1)
    ax.text(base * 100, y - 0.3, f" 가동 시간대 평균 {base:.1%}", fontsize=9)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=9)
    ax.set_xlim(-2, 125)
    ax.set_xlabel("피크 비율(%)  — 작은 점: 하루치 값, 검은 점: 전체 값, 검은 선: 날짜 단위 95% 신뢰구간")
    ax.set_title("가동 중 조건별 피크 비율: 검은 선이 점선을 완전히 벗어나야 '평소와 다르다'고 판단\n"
                 "→ 기온만 확실히 갈리고, 생산량·요일·휴무 다음 날은 날마다 들쭉날쭉해 평소와 구분되지 않는다")
    save_fig(fig, out_name)
    return pd.DataFrame(verdicts)


# ------------------------------------------------------------------
# 0. 조건 변수 만들기
#    연속값(생산량, 기온)은 사람이 읽을 수 있는 구간으로 나눈다.
#    구간 경계는 학습 기간 데이터로만 정한다.
# ------------------------------------------------------------------
def build_conditions(q, prev_off):
    q = q.copy()
    q["hhmm"] = q["timestamp"].dt.strftime("%H:%M")
    hour = q["timestamp"].dt.hour

    # 운영 구간: 하루를 서로 겹치지 않는 8개 구간으로 나눈다
    q["운영구간"] = np.select(
        [q["hhmm"].isin(PREP_SLOTS), q["hhmm"].isin(MORNING_SLOTS), q["hhmm"].isin(BREAK_SLOTS),
         q["hhmm"].isin(RESTART_SLOTS), hour.between(9, 11), hour.between(13, 17), hour >= 18],
        ["기동준비", "아침기동직후", "휴식", "재기동직후", "오전근무", "오후근무", "저녁야간"], default="새벽")

    # 주간 가동 시간대(8:00~17:59, 휴식 제외): 전력 패턴상 설비가 본격 가동되는 시간.
    #   사람의 정규 근무시간(인건비 1.0인 9~17시)과는 다르다. 8시대는 인건비 1.5인 조기 가동 시간이다.
    #   피크의 97%가 이 시간대에 생기고, 새벽·기동준비·휴식에는 피크가 0건이다.
    q["주간가동시간대"] = q["운영구간"].isin(["아침기동직후", "오전근무", "재기동직후", "오후근무"]).astype(int)

    q["요일"] = q["weekday"].map(lambda d: WEEKDAY_KR[d] if d < 5 else "주말")

    # 휴무 다음 날: '달력상 바로 전날'이 비가동일인 날 (예: 일요일에 쉬고 맞는 월요일, 연휴 다음 날)
    #   주의: 고유 패턴만 남긴 데이터는 날짜가 군데군데 빠져 있어서, 여기서 shift(1)을 하면
    #   '바로 전날'이 아니라 '남아 있는 이전 날짜'를 보게 된다. 그래서 전체 달력으로 미리 계산한
    #   prev_off(main에서 전달)를 사용한다.
    q["휴무다음날"] = q["date"].map(prev_off).fillna(0).astype(int)

    # 생산량 구간: 0 / 하 / 중 / 상. 경계는 학습 기간 주간가동일 8~17시 생산량(0 제외)의 3등분 지점
    ref = q[(q["split"] == "train") & (q["day_type"] == "주간가동일") & (q["생산량"] > 0)
            & q["timestamp"].dt.hour.between(8, 17)]["생산량"]
    c1, c2 = ref.quantile([1 / 3, 2 / 3])
    q["생산량구간"] = np.select([q["생산량"] == 0, q["생산량"] <= c1, q["생산량"] <= c2],
                                ["0", "하", "중"], default="상")
    print(f"생산량 구간 경계(학습 기간): 하 <= {c1:.0f} < 중 <= {c2:.0f} < 상")

    # 기온 구간: 패턴 EDA에서 20℃ 아래는 기온 효과가 없고 그 위에서 커지는 것을 확인했다
    q["기온구간"] = pd.cut(q["기온"], [-50, 20, 25, 28, 50], right=False,
                          labels=["20℃ 미만", "20~25℃", "25~28℃", "28℃ 이상"]).astype(str)
    q["고온"] = (q["기온"] >= 25).astype(int)
    return q


# ------------------------------------------------------------------
# 1단계: 조건별 피크 확률과 향상도
# ------------------------------------------------------------------
def stage1(q, thr, thr_hi):
    section("1단계: 조건별 피크 확률과 향상도(lift)")
    # 향상도는 '어디와 비교하는가(비교 기준 집단)'에 따라 의미가 달라진다.
    # 질문마다 비교 기준을 따로 정하고, 향상도 = (조건의 피크 비율) / (그 기준 집단의 피크 비율)로 계산한다.
    #   질문 A "하루 중 언제 위험한가?"        → 기준: 주간가동일 하루 전체
    #   질문 B "가동 중에는 무엇이 더 위험한가?" → 기준: 주간가동일 주간 가동 시간대
    #           (요일·휴무 다음 날·생산량·기온은 가동 시간끼리 비교해야 공정하다.
    #            하루 전체로 보면 피크가 0건인 새벽·휴식이 섞여 값이 희석된다)
    #   그래서 향상도 1은 '그 기준 집단의 평균 수준'을 뜻하고, 다른 질문의 막대와는 직접 비교하지 않는다.
    #   향상도의 신뢰구간은 날짜 단위 부트스트랩으로 구한다(같은 날 구간끼리 비슷하기 때문).
    #   '95% 하한/상한'(피크 비율)은 구간 단위 윌슨 구간이라 참고용이다.
    allday = q[q["day_type"] == "주간가동일"]
    work = allday[allday["주간가동시간대"] == 1]
    questions = {
        "A. 하루 중 언제": (allday, [("운영 구간", "운영구간", ["새벽", "기동준비", "아침기동직후", "오전근무", "휴식",
                                                         "재기동직후", "오후근무", "저녁야간"])]),
        "B. 가동 중 무엇이": (work, [("기온", "기온구간", ["20℃ 미만", "20~25℃", "25~28℃", "28℃ 이상"]),
                                  ("생산량", "생산량구간", ["0", "하", "중", "상"]),
                                  ("요일", "요일", ["월", "화", "수", "목", "금", "주말"]),
                                  ("휴무 다음 날", "휴무다음날", [0, 1])]),
    }
    print(f"가동 상태별 피크 비율: " + ", ".join(
        f"{t} {q.loc[q['day_type'] == t, 'peak'].mean():.1%}" for t in ["주간가동일", "야간마감일", "비가동일"]))

    rows = []
    for qname, (pop, groups) in questions.items():
        base, base_hi = pop["peak"].mean(), pop["peak_hi"].mean()
        print(f"\n■ 질문 {qname} — 비교 기준: {'주간가동일 하루 전체' if qname.startswith('A') else '주간가동일 주간 가동 시간대'}"
              f" (피크 비율 {base:.1%}, 높은 피크 비율 {base_hi:.1%})")
        for gname, col, levels in groups:
            boot = day_bootstrap_lift(pop, col, levels)
            for lv in levels:
                sub = pop[pop[col] == lv]
                n, k = len(sub), int(sub["peak"].sum())
                lo, hi = wilson(k, n)
                rows.append({"질문": qname, "조건 묶음": gname,
                             "조건": str(lv) if col != "휴무다음날" else ("휴무 다음 날" if lv else "그 외"),
                             "구간 수": n, "일수": sub["date"].nunique(), "피크 비율": k / n,
                             "95% 하한": lo, "95% 상한": hi, "기준 피크 비율": base, "향상도": (k / n) / base,
                             "향상도 하한": boot[lv][0], "향상도 상한": boot[lv][1],
                             "높은 피크 향상도": sub["peak_hi"].mean() / base_hi})
    tbl = pd.DataFrame(rows)
    show = tbl.copy()
    for c in ["피크 비율", "95% 하한", "95% 상한"]:
        show[c] = (show[c] * 100).round(1)
    for c in ["향상도", "향상도 하한", "향상도 상한", "높은 피크 향상도"]:
        show[c] = show[c].round(2)
    for (qn, g), sub in show.groupby(["질문", "조건 묶음"], sort=False):
        print(f"\n[{qn} | {g}]")
        print(sub.drop(columns=["질문", "조건 묶음", "기준 피크 비율"]).set_index("조건").to_string())
    save_table(tbl.set_index(["질문", "조건 묶음", "조건"]), "1_condition_lift")

    # 조건 묶음별 '영향의 크기': 묶음 안에서 가장 위험한 조건과 가장 안전한 조건의 향상도 차이
    rng = tbl[tbl["질문"].str.startswith("B")].groupby("조건 묶음", sort=False)["향상도"].agg(["min", "max"])
    rng["최대/최소"] = rng["max"] / rng["min"]
    print("\n[가동 중 조건 묶음별 영향 크기] 최대/최소가 클수록 그 조건 묶음이 피크를 크게 가른다")
    print(rng.round(2).to_string())
    save_table(rng.round(3), "1_group_effect_size")

    # 요일 x 운영구간 교차표: '같은 시간대끼리' 요일을 비교한다 (칸 = 피크 비율 %, 괄호 = 구간 수)
    cross = work.pivot_table(index="요일", columns="운영구간", values="peak", aggfunc="mean") * 100
    cnt = work.pivot_table(index="요일", columns="운영구간", values="peak", aggfunc="size")
    order_r = ["월", "화", "수", "목", "금", "주말"]
    order_c = ["아침기동직후", "오전근무", "재기동직후", "오후근무"]
    cross, cnt = cross.reindex(index=order_r, columns=order_c), cnt.reindex(index=order_r, columns=order_c)
    print("\n[요일 x 운영구간 피크 비율(%), 괄호 = 구간 수]")
    print(cross.round(1).astype(str).add(" (").add(cnt.fillna(0).astype(int).astype(str)).add(")").to_string())
    save_table(cross.round(2), "1_weekday_x_slot_peak_rate")

    # 그림: 질문별로 패널을 나눈다. 패널마다 1 = 그 패널의 비교 기준 평균
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1, 1.4]})
    for ax, (qname, title) in zip(axes, [("A. 하루 중 언제", "A. 하루 중 언제 위험한가?\n(기준: 주간가동일 하루 전체 평균)"),
                                         ("B. 가동 중 무엇이", "B. 가동 중에는 무엇이 더 위험한가?\n(기준: 주간가동일 주간 가동 시간대 평균)")]):
        d = tbl[tbl["질문"] == qname].iloc[::-1]
        y = np.arange(len(d))
        err = np.vstack([d["향상도"] - d["향상도 하한"], d["향상도 상한"] - d["향상도"]])
        # 색: 신뢰구간 전체가 1보다 크면 빨강(확실히 위험), 1보다 작으면 파랑(확실히 안전), 1을 걸치면 회색(차이 불확실)
        colors = [PAL[3] if lo_ > 1 else (PAL[0] if hi_ < 1 else "#B0B0B0")
                  for lo_, hi_ in zip(d["향상도 하한"], d["향상도 상한"])]
        ax.barh(y, d["향상도"], xerr=err, color=colors, ecolor="grey", capsize=2)
        ax.axvline(1, color="black", lw=1)
        labels = d["조건"] if qname.startswith("A") else d["조건 묶음"] + " | " + d["조건"]
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("향상도 (1 = 기준 평균, 선 = 날짜 단위 95% 신뢰구간)\n빨강: 확실히 높음 / 파랑: 확실히 낮음 / 회색: 차이 불확실")
    fig.suptitle("조건별 피크 향상도: 시간대로는 아침 기동 직후·오전 근무, 가동 중에는 기온이 피크를 가장 크게 가른다",
                 fontweight="bold")
    save_fig(fig, "1_condition_lift")

    # 질문 B를 피크 비율(%)과 하루치 분포로 다시 그린 그림 + 판정표
    verdict = plot_daily_spread(work, work["peak"].mean(), "1_condition_daily_spread", tbl[tbl["질문"].str.startswith("B")])
    print("\n[가동 중 조건별 판정] 신뢰구간이 평균보다 완전히 높으면 '위험', 완전히 낮으면 '안전', 걸치면 '차이 없음'")
    print(verdict.set_index(["조건 묶음", "조건"]).to_string())
    save_table(verdict.set_index(["조건 묶음", "조건"]), "1_condition_verdict")
    return tbl


# ------------------------------------------------------------------
# 2단계: 로지스틱 회귀
#   대상: 주간가동일(학습 기간, 고유 패턴). 피크는 사실상 주간가동일에만 생긴다.
#   결과는 '오즈비'로 읽는다. 오즈비 2 = 다른 조건이 같을 때 피크 오즈가 2배.
#   15분 구간끼리는 서로 독립이 아니다(같은 날 구간은 비슷함). 그래서 표준오차를 '날짜' 단위로
#   묶어서 계산(클러스터 강건 표준오차)한다. 이렇게 안 하면 효과가 실제보다 확실해 보인다.
# ------------------------------------------------------------------
def stage2(q):
    section("2단계: 로지스틱 회귀 (다른 조건을 통제한 효과)")
    # 대상을 '주간가동일의 주간 가동 시간대'으로 좁힌다. 새벽·휴식처럼 피크가 0건인 구간을 넣으면
    # 회귀가 '확률 0'을 맞추려다 계수가 무한대로 발산한다(완전 분리). 그 구간들은 1단계 표로 설명한다.
    d = q[(q["day_type"] == "주간가동일") & (q["split"] == "train") & (q["주간가동시간대"] == 1)].copy()
    d["date_id"] = d["date"].factorize()[0]
    # 상호작용용 0/1 변수: '두 조건이 동시에 맞을 때 추가로 생기는 효과'를 보기 위함
    d["재기동x고온"] = ((d["운영구간"] == "재기동직후") & (d["고온"] == 1)).astype(int)
    d["아침기동x고온"] = ((d["운영구간"] == "아침기동직후") & (d["고온"] == 1)).astype(int)
    d["재기동x생산량상"] = ((d["운영구간"] == "재기동직후") & (d["생산량구간"] == "상")).astype(int)
    share = d["peak"].sum() / q[(q["split"] == "train")]["peak"].sum()
    print(f"분석 대상: 학습 기간 주간가동일 주간 가동 시간대 {d['date'].nunique()}일, {len(d):,}구간, "
          f"피크 {int(d['peak'].sum())}개 (학습 기간 전체 피크의 {share:.0%})")

    base_formula = ("peak ~ C(운영구간, Treatment('오후근무')) + C(요일, Treatment('수'))"
                    " + 휴무다음날 + C(생산량구간, Treatment('하')) + C(기온구간, Treatment('20℃ 미만'))")
    results = {}
    for name, f in [("주효과 모형", base_formula),
                    ("상호작용 모형", base_formula + " + 재기동x고온 + 아침기동x고온 + 재기동x생산량상")]:
        m = smf.logit(f, data=d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d["date_id"]})
        results[name] = m
        print(f"\n[{name}]  의사 R² = {m.prsquared:.3f}")

    def rename(name):
        if name.startswith("C("):                      # C(운영구간, Treatment('오후근무'))[T.오전근무]
            var = name[2:name.index(",")]
            lv = name[name.index("[T.") + 3:-1]
            return f"{var}: {lv}"
        if "x" in name and not name.startswith("C("):   # 상호작용 항
            return "상호작용: " + name.replace("x", " x ")
        return name

    def tidy(m):
        ci = m.conf_int()
        t = pd.DataFrame({"오즈비": np.exp(m.params), "95% 하한": np.exp(ci[0]), "95% 상한": np.exp(ci[1]),
                          "p값": m.pvalues}).drop(index="Intercept")
        t.index = [rename(i) for i in t.index]
        return t

    # ---- 요일을 시간대별로 쪼개 봐야 하는가? (요일 x 시간대 상호작용 검정) ----
    #  '월요일 오전', '월요일 오후'처럼 칸을 30개로 나눠 하나씩 보면, 칸마다 날짜가 5~14일뿐이라
    #  우연히 튀는 칸이 생기기 쉽다(다중비교 문제). 그래서 칸을 하나씩 보기 전에
    #  '시간대별 피크 패턴이 요일마다 다른가?'를 한 번에 묻는 검정(왈드 검정)을 먼저 한다.
    #  p값이 작으면(< 0.05) '요일마다 패턴이 다르다', 크면 '요일을 쪼갤 근거가 없다'.
    d["반일"] = np.where(d["운영구간"].isin(["아침기동직후", "오전근무"]), "오전", "오후")
    wd_levels = ["월", "화", "목", "금", "주말"]
    tests = {}
    for name, inner, levels in [("요일 x 오전/오후", "반일", ["오후"]),
                                ("요일 x 운영구간", "운영구간", ["아침기동직후", "오전근무", "재기동직후"])]:
        cols = []
        for w_ in wd_levels:
            for lv in levels:
                c = f"ix_{w_}_{lv}"
                d[c] = ((d["요일"] == w_) & (d[inner] == lv)).astype(int)
                cols.append(c)
        mi = smf.logit(base_formula + " + " + " + ".join(cols), data=d).fit(
            disp=0, cov_type="cluster", cov_kwds={"groups": d["date_id"]})
        wt = mi.wald_test(", ".join(f"{c} = 0" for c in cols), scalar=True)
        tests[name] = (len(cols), float(wt.statistic), float(wt.pvalue))
        sig = mi.pvalues[cols][mi.pvalues[cols] < 0.05]
        print(f"\n[상호작용 검정] {name}: 항 {len(cols)}개, 왈드 카이제곱 {wt.statistic:.2f}, p = {wt.pvalue:.3f}"
              + (f"  → 개별로 유의한 칸: " + ", ".join(f"{k[3:]}(오즈비 {np.exp(mi.params[k]):.2f})" for k in sig.index)
                 if len(sig) else ""))
    save_table(pd.DataFrame(tests, index=["항 수", "왈드 카이제곱", "p값"]).T.round(4), "2_weekday_interaction_tests")

    # 학습 기간에서 보인 요일별 시간대 패턴이 테스트 기간에도 나타나는가 (재현성 확인)
    allw = q[(q["day_type"] == "주간가동일") & (q["주간가동시간대"] == 1)]
    for sp, lab in [("train", "학습 1~7월"), ("test", "테스트 8~9월")]:
        t = allw[allw["split"] == sp].pivot_table(index="요일", columns="운영구간", values="peak", aggfunc="mean")
        t = t.reindex(index=["월", "화", "수", "목", "금", "주말"],
                      columns=["아침기동직후", "오전근무", "재기동직후", "오후근무"]) * 100
        days = allw[allw["split"] == sp].groupby("요일")["date"].nunique()
        print(f"\n[{lab}] 요일 x 운영구간 피크 비율(%), 요일별 일수 {days.to_dict()}")
        print(t.round(0).to_string())

    main = tidy(results["주효과 모형"])
    inter = tidy(results["상호작용 모형"])
    print("\n주효과 모형 (기준: 오후근무, 수요일, 생산량 하, 20℃ 미만):")
    print(main.round(3).to_string())
    print("\n상호작용 항(상호작용 모형):")
    print(inter[inter.index.str.startswith("상호작용")].round(3).to_string())
    save_table(main.round(4), "2_logit_main_effects")
    save_table(inter.round(4), "2_logit_interaction")

    # 그림: 오즈비 숲그림(forest plot). 로그 축이라 1을 기준으로 좌우 대칭으로 읽는다.
    t = main.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    y = np.arange(len(t))
    sig = t["p값"] < 0.05
    ax.errorbar(t["오즈비"], y, xerr=[t["오즈비"] - t["95% 하한"], t["95% 상한"] - t["오즈비"]],
                fmt="none", ecolor="grey", capsize=2)
    ax.scatter(t["오즈비"], y, color=np.where(sig, PAL[3], PAL[0]), zorder=3)
    ax.axvline(1, color="black", lw=1)
    ax.set_xscale("log")
    ax.set_yticks(y); ax.set_yticklabels(t.index, fontsize=9)
    ax.set_xlabel("오즈비 (로그 축, 1보다 크면 피크 가능성 증가, 빨간 점 = 유의수준 5%에서 유의)")
    ax.set_title("다른 조건을 통제한 효과: 고온과 아침 기동 직후·오전 근무가 피크 가능성을 키운다")
    save_fig(fig, "2_logit_forest")
    return main, inter


# ------------------------------------------------------------------
# 3단계: 얕은 의사결정나무 → 위험조건표
#   나무는 '피크 비율이 크게 갈리는 조건'을 차례로 골라 데이터를 나눈다.
#   깊이를 3으로 제한해 규칙이 사람이 읽을 수 있을 만큼 짧게 만든다.
#   잎(마지막 칸) 하나가 규칙 하나다. 학습 기간에서 만들고, 테스트 기간에 같은 규칙을 적용해 확인한다.
# ------------------------------------------------------------------
def stage3(q):
    section("3단계: 위험조건표 (깊이 3 의사결정나무)")
    d = q[(q["day_type"] == "주간가동일") & (q["주간가동시간대"] == 1)].copy()
    feats = pd.get_dummies(d["운영구간"], prefix="", prefix_sep="").astype(int)
    feats["주말"] = (d["요일"] == "주말").astype(int)
    feats["휴무다음날"] = d["휴무다음날"]
    feats["생산량"] = d["생산량"].fillna(0)
    feats["기온"] = d["기온"]
    tr, te = d["split"] == "train", d["split"] == "test"

    min_leaf = int(0.05 * tr.sum())            # 잎마다 학습 구간의 5% 이상 → 너무 작은 우연한 규칙 방지
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=min_leaf, random_state=42)
    tree.fit(feats[tr], d.loc[tr, "peak"])

    t = tree.tree_
    names = list(feats.columns)
    binary = {c for c in names if c not in ("생산량", "기온")}

    # 나무의 각 잎까지 내려가는 조건을 모은다. 같은 숫자 변수(예: 기온)가 여러 번 나오면
    # 하나의 범위('23.3℃ < 기온 <= 25.8℃')로 합쳐 읽기 쉽게 만든다.
    def describe(node, conds):
        if t.children_left[node] == -1:
            return {node: conds}
        f, thr = names[t.feature[node]], t.threshold[node]
        out = describe(t.children_left[node], conds + [(f, "<=", thr)])
        out.update(describe(t.children_right[node], conds + [(f, ">", thr)]))
        return out

    def to_text(conds):
        parts, bounds = [], {}
        for f, op, v in conds:
            if f in binary:
                parts.append(f if op == ">" else f"{f} 아님")
            else:
                lo, hi = bounds.get(f, (None, None))
                bounds[f] = (max(lo, v) if (op == ">" and lo is not None) else (v if op == ">" else lo),
                             min(hi, v) if (op == "<=" and hi is not None) else (v if op == "<=" else hi))
        for f, (lo, hi) in bounds.items():
            u = "℃" if f == "기온" else ""
            if lo is not None and hi is not None:
                parts.insert(0, f"{lo:.1f}{u} < {f} <= {hi:.1f}{u}")
            elif lo is not None:
                parts.insert(0, f"{f} > {lo:.1f}{u}")
            else:
                parts.insert(0, f"{f} <= {hi:.1f}{u}")
        # '오전근무'처럼 긍정 조건이 있으면 같은 줄의 '~ 아님' 조건은 자명하므로 생략
        if any(p in binary for p in parts):
            parts = [p for p in parts if not p.endswith(" 아님")]
        return " + ".join(parts)

    rules = {leaf: to_text(c) for leaf, c in describe(0, []).items()}
    leaf_tr = pd.Series(tree.apply(feats[tr]), index=feats[tr].index)
    leaf_te = pd.Series(tree.apply(feats[te]), index=feats[te].index)
    ptr, pte = d.loc[tr, "peak"], d.loc[te, "peak"]
    rows = []
    for leaf, path in rules.items():
        mtr, mte = leaf_tr == leaf, leaf_te == leaf
        rows.append({"규칙(주간가동일 주간 가동 시간대에서)": path,
                     "학습 구간 수": int(mtr.sum()), "학습 피크 확률": ptr[mtr].mean(),
                     "학습 피크 중 비중": ptr[mtr].sum() / ptr.sum(),
                     "테스트 구간 수": int(mte.sum()), "테스트 피크 확률": pte[mte].mean() if mte.any() else np.nan,
                     "테스트 피크 중 비중": pte[mte].sum() / pte.sum() if mte.any() else np.nan})
    tbl = pd.DataFrame(rows).sort_values("학습 피크 확률", ascending=False).reset_index(drop=True)
    tbl.index = [f"규칙 {i + 1}" for i in range(len(tbl))]
    show = tbl.copy()
    for c in ["학습 피크 확률", "학습 피크 중 비중", "테스트 피크 확률", "테스트 피크 중 비중"]:
        show[c] = (show[c] * 100).round(1)
    pd.set_option("display.max_colwidth", 80)
    print(f"대상: 주간가동일 주간 가동 시간대(8~18시, 휴식 제외). 잎 최소 크기 {min_leaf}구간")
    print(f"이 구간의 피크 비율: 학습 {ptr.mean():.1%}, 테스트 {pte.mean():.1%}")
    print(show.to_string())
    save_table(tbl, "3_risk_rules")

    # 학습-테스트 규칙 일치도: 학습에서 위험 순서가 테스트에서도 유지되는가
    if tbl["테스트 구간 수"].eq(0).any():
        print("※ 테스트 구간 수가 0인 규칙은 테스트 기간(8~9월)에 해당 조건(예: 낮은 기온)이 없어 검증할 수 없음")
    rank_corr = tbl["학습 피크 확률"].rank().corr(tbl["테스트 피크 확률"].rank())
    print(f"\n규칙별 피크 확률의 학습-테스트 순위 상관: {rank_corr:.2f} (1에 가까울수록 테스트에서도 같은 순서)")

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(tbl))
    ax.bar(x - 0.2, tbl["학습 피크 확률"] * 100, 0.4, color=PAL[0], label="학습 1~7월")
    ax.bar(x + 0.2, tbl["테스트 피크 확률"] * 100, 0.4, color=PAL[3], label="테스트 8~9월")
    ax.set_xticks(x); ax.set_xticklabels(tbl.index)
    ax.set_ylabel("피크 확률(%)")
    ax.set_title("위험조건 규칙별 피크 확률: 학습에서 찾은 위험 순서가 테스트에서도 유지되는가")
    ax.legend()
    save_fig(fig, "3_risk_rules_train_test")
    return tbl


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="prep")
    ap.add_argument("--out", default="peak_cond")
    args, _ = ap.parse_known_args()
    OUT = args.out
    os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    set_korean_font()
    pd.set_option("display.width", 220)

    q = pd.read_csv(os.path.join(args.prep, "data_15min.csv"), parse_dates=["timestamp", "datetime", "date"])
    q = q[q["use_for_model"] == 1]
    thr = q.loc[q["split"] == "train", "power"].quantile(0.95)
    thr_hi = q.loc[q["split"] == "train", "power"].quantile(0.99)
    # 휴무 다음 날 판단은 빠진 날짜가 없는 전체 달력으로 먼저 계산한다
    cal = q.groupby("date")["day_type"].first().asfreq("D")
    prev_off = (cal.shift(1) == "비가동일").astype(int)
    q = q[q["dup_first"] == 1].copy()              # 고유 패턴만
    q["peak"] = (q["power"] >= thr).astype(int)
    q["peak_hi"] = (q["power"] >= thr_hi).astype(int)
    print(f"피크 기준 {thr:.0f}(학습 상위 5%), 높은 피크 기준 {thr_hi:.0f}(학습 상위 1%)")
    print(f"분석 데이터(고유 패턴): {q['date'].nunique()}일, {len(q):,}구간")

    q = build_conditions(q, prev_off)
    stage1(q, thr, thr_hi)
    stage2(q)
    stage3(q)
    print(f"\n결과 저장 위치: {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
