"""저감 시나리오(판정형 초안)를 위한 EDA - 14개 방향

목적: 판정형 초안이 답해야 할 질문에 대한 근거를 데이터로 미리 본다.
  (1) 얼마나, 얼마나 자주 넘치나(상한 대비)  (2) 언제·어떤 모양으로 넘치나  (3) 옮길 빈틈이 있나  (4) 상한·이동 범위에 얼마나 민감한가
사용: python 저감_EDA.py          (먼저 전처리 코드를 실행해 quarter_clean.csv가 있어야 함. 이동 계산은 ../데이터분석/재배분_엔진.py 의 redistribute(최대유량)를 재사용)
출력: Level1_판정형 초안_EDA_결과/그림/*.png, 표/*.csv, README_EDA.md (모듈별 질문·파일·핵심 수치)

주의: 이 코드는 '해석'을 하지 않는다. 숫자와 그림을 만들고, 같이 볼 질문만 적는다. 7/13·7/15(오염일)는 NaN이라 자동 제외된다.
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "데이터전처리" / "원본 데이터 오류고치기 결과" / "quarter_clean.csv"
ENGINE = ROOT / "데이터분석" / "재배분_엔진.py"
OUT = HERE / "Level1_판정형 초안_EDA_결과"
FIG, TAB = OUT / "그림", OUT / "표"
for p in (OUT, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

CAP, CAP2 = 200, 190                       # 기본 상한, 보조 상한
CAPS_SHOW = [210, 205, 200, 195, 190, 180]
SEG_ORDER = ["새벽", "기동준비", "아침기동직후", "오전근무", "재기동직후", "휴식", "오후근무", "저녁야간"]
WORK_SEGS = ["아침기동직후", "오전근무", "재기동직후", "오후근무"]
REST_SLOTS = [40, 48, 49, 50, 51, 60, 68, 69]       # 10:00, 12:00~12:45, 15:00, 17:00~17:15 (slot=hour*4+quarter-1)
Q_COLORS = {"1분기(1~3월)": "#4C78A8", "2분기(4~6월)": "#F58518", "3분기(7~9/14)": "#E45756"}

spec = importlib.util.spec_from_file_location("engine", ENGINE)
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)           # redistribute, segment 재사용

HL = {}                                    # 모듈별 핵심 수치(README에 기록)


def hl(key, text):
    HL.setdefault(key, []).append(text)


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=110)
    plt.close(fig)


def save_tab(df, name, index=False):
    df.to_csv(TAB / f"{name}.csv", index=index, encoding="utf-8-sig")


# ============================ 데이터 준비 ============================
q = pd.read_csv(SRC, parse_dates=["datetime15"]).sort_values("datetime15").reset_index(drop=True)
q["date"] = pd.to_datetime(q["date"])
d = q["demand15"].to_numpy(float)
n = len(d)
dates = q["date"].dt.strftime("%Y-%m-%d").to_numpy()
q["slot"] = q["hour"] * 4 + q["quarter"] - 1
q["t"] = q["datetime15"].dt.strftime("%H:%M")
q["seg"] = q["t"].map(engine.segment)
q["month"] = q["datetime15"].dt.month
q["win"] = np.select([q.month <= 3, q.month <= 6], ["1분기(1~3월)", "2분기(4~6월)"], "3분기(7~9/14)")
q["weekday"] = q["date"].dt.dayofweek
valid = np.isfinite(d)
slot = q["slot"].to_numpy()
BASE_MAX = float(np.nanmax(d))
g = q.groupby("date")
day = pd.DataFrame({"day_max": g["demand15"].max(), "day_total": g["demand15"].sum(min_count=1), "state": g["day_state"].first(),
                    "unrel": g["unreliable_day"].first(), "dup_size": g["dup_size"].first(), "first": g["is_first_of_group"].first(),
                    "weekday": g["weekday"].first(), "month": g["month"].first(), "win": g["win"].first()})
day["temp_work"] = q[q.hour.between(9, 16)].groupby("date")["temp"].mean()
day["prod_day"] = q[q.quarter == 1].groupby("date")["prod"].sum(min_count=1)
day["ok"] = (day.unrel == 0) & day.day_max.notna()
day["normal"] = day.ok & (day.state == "정상가동")
day["dup"] = day.dup_size > 1


def over_idx(cap):
    return np.where(d > cap)[0]


def episodes(cap):
    """연속(15분 간격, 같은 날)으로 cap을 넘는 구간 묶음"""
    idx = over_idx(cap)
    rows, start = [], 0
    for k in range(1, len(idx) + 1):
        if k == len(idx) or idx[k] != idx[k - 1] + 1 or dates[idx[k]] != dates[idx[k - 1]]:
            seg_idx = idx[start:k]
            ex = d[seg_idx] - cap
            pk = seg_idx[int(np.argmax(ex))]
            rows.append(dict(시작=q.loc[seg_idx[0], "datetime15"], 길이_슬롯=len(seg_idx), 최대초과=round(float(ex.max()), 1),
                             초과합=round(float(ex.sum()), 1), 최고점=round(float(d[pk]), 1), 최고점시각=q.loc[pk, "t"], 구간=q.loc[pk, "seg"],
                             분기=q.loc[pk, "win"], 복제일=bool(day.loc[q.loc[pk, "date"], "dup"])))
            start = k
    return pd.DataFrame(rows)


# ============================ 01 부하지속곡선 ============================
def m01():
    v = np.sort(d[valid])[::-1]
    pct = np.arange(1, len(v) + 1) / len(v) * 100
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for a, xmax in zip(ax, (100, 5)):
        a.plot(pct, v, color="#333")
        for c in CAPS_SHOW:
            a.axhline(c, ls="--", lw=0.8, color="#E45756" if c == CAP else "#999")
            a.text(xmax * 0.98, c + 1, str(c), ha="right", fontsize=8)
        a.set_xlim(0, xmax)
        a.set_xlabel("상위 몇 % (15분 슬롯)")
        a.set_ylabel("15분 값")
    ax[0].set_title("부하지속곡선 (전체)")
    ax[1].set_title("확대: 상위 5%")
    ax[1].set_ylim(140, BASE_MAX + 5)
    save_fig(fig, "01_부하지속곡선")
    qs = [50, 75, 90, 95, 99, 99.5, 99.9, 100]
    save_tab(pd.DataFrame({"분위(%)": qs, "값": [round(float(np.percentile(v, p)), 1) for p in qs]}), "01_분위수")
    rows = [dict(상한=c, 초과슬롯=int((v > c).sum()), 비율_퍼센트=round((v > c).mean() * 100, 3)) for c in range(170, 223, 2)]
    save_tab(pd.DataFrame(rows), "01_상한별_초과비율")
    hl("01", f"상한 200 초과 슬롯 {int((v > 200).sum())}개 = 전체의 {(v > 200).mean() * 100:.2f}%, 상위 1% 경계값 {np.percentile(v, 99):.0f}, 최고점 {v[0]:.0f}")


# ============================ 02 일별 최고점 ============================
def m02():
    x = day[day.ok]
    fig, ax = plt.subplots(3, 1, figsize=(13, 11), gridspec_kw={"height_ratios": [2, 1.3, 1.3]})
    ax[0].plot(x.index, x.day_max, color="#bbb", lw=0.8, zorder=1)
    for w, c in Q_COLORS.items():
        s = x[x.win == w]
        ax[0].scatter(s.index[~s.dup], s.day_max[~s.dup], s=14, color=c, label=w, zorder=2)
        ax[0].scatter(s.index[s.dup], s.day_max[s.dup], s=22, facecolors="none", edgecolors=c, zorder=2)
    for c in (CAP, CAP2):
        ax[0].axhline(c, ls="--", color="#E45756" if c == CAP else "#999", lw=0.9)
    ax[0].set_title("일별 최고점 (채운 점=복제 없음, 빈 원=복제된 날)")
    ax[0].legend(ncol=3, fontsize=8)
    nm = x[x.normal]
    ax[1].hist(nm.day_max.dropna(), bins=np.arange(100, 226, 4), color="#4C78A8")
    for c in (CAP, CAP2):
        ax[1].axvline(c, ls="--", color="#E45756")
    ax[1].set_title("정상 가동일의 일 최고점 분포")
    mm = sorted(nm.month.unique())
    ax[2].boxplot([nm[nm.month == m_].day_max.dropna() for m_ in mm], tick_labels=[f"{m_}월" for m_ in mm])
    ax[2].axhline(CAP, ls="--", color="#E45756")
    ax[2].set_title("정상 가동일 일 최고점: 월별")
    save_fig(fig, "02_일별최고점")
    rows = []
    for m_, s in nm.groupby("month"):
        rows.append(dict(월=m_, 정상가동일=len(s), 중앙값=round(s.day_max.median(), 1), p90=round(s.day_max.quantile(.9), 1), 최대=s.day_max.max(),
                         초과일_200=int((s.day_max > CAP).sum()), 초과일_비율=f"{(s.day_max > CAP).mean() * 100:.0f}%",
                         복제제외_초과일=int(((s.day_max > CAP) & (s["first"] == 1)).sum())))
    t = pd.DataFrame(rows)
    save_tab(t, "02_월별_일최고점")
    hl("02", f"정상 가동일 {len(nm)}일 중 일 최고점 > 200인 날 {int((nm.day_max > CAP).sum())}일 ({(nm.day_max > CAP).mean() * 100:.0f}%), 월별 초과일: {dict(zip(t['월'], t['초과일_200']))}")


# ============================ 03 초과분·에피소드 ============================
def m03():
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for r, cap in enumerate((CAP, CAP2)):
        ex = d[over_idx(cap)] - cap
        ep = episodes(cap)
        ax[r, 0].hist(ex, bins=20, color="#4C78A8")
        ax[r, 0].set_title(f"상한 {cap}: 슬롯별 초과 크기 (n={len(ex)})")
        ax[r, 1].hist(ep["길이_슬롯"], bins=np.arange(0.5, ep["길이_슬롯"].max() + 1.5, 1), color="#F58518")
        ax[r, 1].set_title(f"상한 {cap}: 연속 초과 길이(15분 슬롯 수), 에피소드 {len(ep)}개")
        ax[r, 2].scatter(ep["길이_슬롯"], ep["최대초과"], s=18, color="#E45756")
        ax[r, 2].set_xlabel("길이(슬롯)")
        ax[r, 2].set_ylabel("최대 초과")
        ax[r, 2].set_title("에피소드: 길이 vs 최대 초과")
        save_tab(ep, f"03_에피소드_상한{cap}")
        if cap == CAP:
            hl("03", f"상한 200: 초과 슬롯 {len(ex)}개, 초과 크기 중앙값 {np.median(ex):.1f} 최대 {ex.max():.0f}; 에피소드 {len(ep)}개, 길이 중앙값 {ep['길이_슬롯'].median():.0f}슬롯 최대 {ep['길이_슬롯'].max()}슬롯, 초과합 최대 {ep['초과합'].max():.0f}")
    save_fig(fig, "03_초과분_에피소드")


# ============================ 04 일 프로파일·슬롯 분포 ============================
def m04():
    nrm = q[(q.day_state == "정상가동") & (q.unreliable_day == 0) & valid]
    st = nrm.groupby("slot")["demand15"].agg(평균="mean", p10=lambda s: s.quantile(.1), 중앙=lambda s: s.quantile(.5), p90=lambda s: s.quantile(.9),
                                             p99=lambda s: s.quantile(.99), 최대="max")
    st["초과_200"] = nrm[nrm.demand15 > CAP].groupby("slot").size().reindex(st.index, fill_value=0)
    st["초과_190"] = nrm[nrm.demand15 > CAP2].groupby("slot").size().reindex(st.index, fill_value=0)
    st["시각"] = [f"{s // 4:02d}:{(s % 4) * 15:02d}" for s in st.index]
    save_tab(st.round(1).reset_index(), "04_슬롯별_통계")
    fig, ax = plt.subplots(3, 1, figsize=(14, 13))
    ax[0].fill_between(st.index, st.p10, st.p90, color="#4C78A8", alpha=0.25, label="10~90분위")
    ax[0].plot(st.index, st["중앙"], color="#4C78A8", label="중앙값")
    ax[0].plot(st.index, st["평균"], color="#333", ls=":", label="평균")
    for s in REST_SLOTS:
        ax[0].axvspan(s - 0.5, s + 0.5, color="#F58518", alpha=0.25)
    for c in (CAP, CAP2):
        ax[0].axhline(c, ls="--", color="#E45756" if c == CAP else "#999")
    ax[0].set_title("정상 가동일 평균 일 프로파일 (주황=추정 휴식 슬롯)")
    ax[0].legend(fontsize=8)
    w = 0.4
    ax[1].bar(st.index - w / 2, st["초과_200"], width=w, color="#E45756", label="> 200")
    ax[1].bar(st.index + w / 2, st["초과_190"], width=w, color="#F58518", label="> 190")
    ax[1].set_title("슬롯별 상한 초과 횟수 (정상 가동일)")
    ax[1].legend(fontsize=8)
    for a in ax[:2]:
        a.set_xticks(range(0, 96, 4))
        a.set_xticklabels([f"{h:02d}" for h in range(24)])
        a.set_xlabel("시")
    hm = nrm.pivot_table(index="month", columns="slot", values="demand15", aggfunc="mean")
    im = ax[2].imshow(hm.values, aspect="auto", cmap="YlOrRd", extent=[-0.5, 95.5, hm.index.max() + 0.5, hm.index.min() - 0.5])
    ax[2].set_xticks(range(0, 96, 4))
    ax[2].set_xticklabels([f"{h:02d}" for h in range(24)])
    ax[2].set_title("월 × 슬롯 평균 전력 (정상 가동일)")
    fig.colorbar(im, ax=ax[2])
    save_fig(fig, "04_일프로파일_슬롯")
    top = st.sort_values("초과_200", ascending=False).head(5)
    hl("04", "상한 200 초과가 많은 슬롯: " + ", ".join(f"{r.시각}({int(r['초과_200'])})" for _, r in top.iterrows()))


# ============================ 05 운영 구간 × 월 ============================
def m05():
    nrm = (q.day_state == "정상가동") & (q.unreliable_day == 0) & valid
    t = pd.DataFrame(index=SEG_ORDER)
    for cap in (CAP, CAP2):
        c = q[nrm & (d > cap)].pivot_table(index="seg", columns="month", values="demand15", aggfunc="size", fill_value=0).reindex(SEG_ORDER, fill_value=0)
        c.columns = [f"{cap}초과_{m_}월" for m_ in c.columns]
        t = t.join(c)
    t["슬롯수"] = q[nrm].groupby("seg").size().reindex(SEG_ORDER)
    t["평균전력"] = q[nrm].groupby("seg")["demand15"].mean().reindex(SEG_ORDER).round(1)
    t["p90"] = q[nrm].groupby("seg")["demand15"].quantile(.9).reindex(SEG_ORDER).round(1)
    t = t.fillna(0)
    save_tab(t.reset_index().rename(columns={"index": "구간"}), "05_구간x월")
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    cols = [c for c in t.columns if c.startswith(f"{CAP}초과_")]
    t[cols].plot(kind="bar", stacked=True, ax=ax[0], colormap="viridis")
    ax[0].set_title(f"운영 구간별 상한 {CAP} 초과 슬롯 (월별 누적)")
    ax[0].tick_params(axis="x", rotation=30)
    ax[1].bar(SEG_ORDER, t["평균전력"], color="#4C78A8", label="평균")
    ax[1].scatter(SEG_ORDER, t["p90"], color="#E45756", label="p90", zorder=3)
    ax[1].tick_params(axis="x", rotation=30)
    ax[1].set_title("구간별 평균·p90 전력 (정상 가동일)")
    ax[1].legend()
    save_fig(fig, "05_구간x월")
    s = t[cols].sum(axis=1)
    hl("05", "상한 200 초과의 구간별 분포: " + ", ".join(f"{k} {int(v)}" for k, v in s.items() if v > 0))


# ============================ 06 요일·가동 상태 ============================
def m06():
    x = day[day.ok]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    nm = x[x.normal]
    ax[0].boxplot([nm[nm.weekday == w].day_max.dropna() for w in range(7)], tick_labels=list("월화수목금토일"))
    ax[0].axhline(CAP, ls="--", color="#E45756")
    ax[0].set_title("정상 가동일 일 최고점: 요일")
    order = ["휴무", "부분가동", "정상가동"]
    ax[1].boxplot([x[x.state == s].day_max.dropna() for s in order], tick_labels=order)
    ax[1].axhline(CAP, ls="--", color="#E45756")
    ax[1].set_title("가동 상태별 일 최고점 (전체 날)")
    r = nm.groupby("weekday").apply(lambda s: pd.Series({"정상가동일": len(s), "초과일": int((s.day_max > CAP).sum())}), include_groups=False)
    r["비율"] = r["초과일"] / r["정상가동일"]
    ax[2].bar(list("월화수목금토일")[: len(r)], r["비율"], color="#E45756")
    ax[2].set_title("요일별 초과일 비율 (정상 가동일)")
    save_fig(fig, "06_요일_가동상태")
    save_tab(r.reset_index(), "06_요일별_초과일")
    ct = pd.crosstab(x.state, x.day_max > CAP)
    ct.columns = ["초과아님", "초과일"] if ct.shape[1] == 2 else ct.columns
    save_tab(ct.reset_index(), "06_가동상태별_초과일")
    hl("06", f"요일별 초과일 비율: {dict(zip('월화수목금토일', (r['비율'] * 100).round(0).astype(int)))}")


# ============================ 07 연속성(국면) ============================
def m07():
    cal = day.reindex(pd.date_range(day.index.min(), day.index.max()))
    ov = (cal.day_max > CAP) & cal.normal
    nm = cal.normal.fillna(False)
    prev_ok = nm & nm.shift(1, fill_value=False)
    po = ov.shift(1, fill_value=False)
    tr = pd.DataFrame({"어제 초과": [bool(a) for a in (True, False)]})
    rows = []
    for a in (True, False):
        s = prev_ok & (po == a)
        rows.append(dict(어제_초과=a, 표본일수=int(s.sum()), 오늘_초과일=int((ov & s).sum()), 오늘_초과확률=round(float((ov & s).sum() / max(s.sum(), 1)), 3)))
    trans = pd.DataFrame(rows)
    save_tab(trans, "07_전이표_전체")
    uniq = cal["first"] == 1
    rows2 = []
    for a in (True, False):
        s = prev_ok & (po == a) & uniq & uniq.shift(1, fill_value=False)
        rows2.append(dict(어제_초과=a, 표본일수=int(s.sum()), 오늘_초과일=int((ov & s).sum()), 오늘_초과확률=round(float((ov & s).sum() / max(s.sum(), 1)), 3)))
    save_tab(pd.DataFrame(rows2), "07_전이표_복제제외")
    # 연속 초과일 런
    runs, start = [], None
    flag = ov.fillna(False).to_numpy()
    idx = cal.index
    for k in range(len(flag) + 1):
        if k < len(flag) and flag[k] and start is None:
            start = k
        if (k == len(flag) or not flag[k]) and start is not None:
            runs.append(dict(시작=idx[start].date(), 길이_일=k - start, 구간최고점=cal.day_max.iloc[start:k].max()))
            start = None
    runs = pd.DataFrame(runs)
    save_tab(runs, "07_연속초과일_런")
    ser = cal.day_max.where(cal.normal)
    ac = [ser.autocorr(lag=k) for k in range(1, 11)]
    save_tab(pd.DataFrame({"lag(일)": range(1, 11), "자기상관": np.round(ac, 3)}), "07_일최고점_자기상관")
    fig, ax = plt.subplots(3, 1, figsize=(13, 11), gridspec_kw={"height_ratios": [2, 1, 1]})
    z = cal.loc["2021-07-01":]
    ax[0].plot(z.index, z.day_max, color="#999", lw=0.8)
    ax[0].scatter(z.index[ov.loc[z.index]], z.day_max[ov.loc[z.index]], color="#E45756", s=24, label="상한 200 초과일")
    ax[0].axhline(CAP, ls="--", color="#E45756")
    ax[0].set_title("7월~9/14 일 최고점 (빨강=초과일)")
    ax[0].legend()
    ax[1].bar(range(1, 11), ac, color="#4C78A8")
    ax[1].set_title("정상 가동일 일 최고점 자기상관 (lag 일)")
    ax[2].bar(["어제 초과 → 오늘 초과", "어제 초과 아님 → 오늘 초과"], [r["오늘_초과확률"] for r in rows], color=["#E45756", "#4C78A8"])
    for i, r in enumerate(rows):
        ax[2].text(i, r["오늘_초과확률"], f"{r['오늘_초과일']}/{r['표본일수']}", ha="center", va="bottom")
    ax[2].set_ylim(0, max(r["오늘_초과확률"] for r in rows) * 1.2)
    ax[2].set_title("전이 확률 (정상 가동일 연속, 복제 포함)")
    save_fig(fig, "07_연속성")
    hl("07", f"전날 초과 → 오늘 초과 {rows[0]['오늘_초과일']}/{rows[0]['표본일수']} ({rows[0]['오늘_초과확률'] * 100:.0f}%), 아님 → {rows[1]['오늘_초과일']}/{rows[1]['표본일수']} ({rows[1]['오늘_초과확률'] * 100:.0f}%); 연속 초과일 런 {len(runs)}개, 최장 {int(runs['길이_일'].max()) if len(runs) else 0}일")


# ============================ 08 초과 주변 프로파일(이벤트 스터디) ============================
def m08():
    W = 12
    items = []
    for i in over_idx(CAP):
        lo, hi = i - W, i + W
        if lo < 0 or hi >= n or dates[lo] != dates[hi] or np.isnan(d[lo:hi + 1]).any():
            continue
        pre = float(np.nanmean(d[i - 4:i]))
        items.append((i, d[lo:hi + 1], "급상승형(직전 1시간 평균<150)" if pre < 150 else "지속형(직전 1시간 평균>=150)", pre))
    x = np.arange(-W, W + 1) * 15
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    rows = []
    for a, typ in zip(ax, ["급상승형(직전 1시간 평균<150)", "지속형(직전 1시간 평균>=150)"]):
        arr = np.array([it[1] for it in items if it[2] == typ])
        if len(arr) == 0:
            continue
        for row in arr[:40]:
            a.plot(x, row, color="#bbb", lw=0.6)
        a.plot(x, arr.mean(axis=0), color="#E45756", lw=2, label="평균")
        a.fill_between(x, np.percentile(arr, 25, axis=0), np.percentile(arr, 75, axis=0), color="#E45756", alpha=0.2, label="25~75분위")
        a.axhline(CAP, ls="--", color="#333")
        a.axvline(0, color="#333", lw=0.5)
        a.set_title(f"{typ}  n={len(arr)}")
        a.set_xlabel("초과 슬롯 기준 상대 시각(분)")
        a.legend(fontsize=8)
        rows.append(dict(유형=typ, 개수=len(arr), 직전1시간평균=round(float(arr[:, W - 4:W].mean()), 1), 초과슬롯평균=round(float(arr[:, W].mean()), 1),
                         직후1시간평균=round(float(arr[:, W + 1:W + 5].mean()), 1)))
    ax[0].set_ylabel("15분 값")
    save_fig(fig, "08_초과주변_프로파일")
    save_tab(pd.DataFrame(rows), "08_유형별_요약")
    det = pd.DataFrame([dict(시각=q.loc[it[0], "datetime15"], 구간=q.loc[it[0], "seg"], 값=d[it[0]], 직전1시간평균=round(it[3], 1), 유형=it[2]) for it in items])
    save_tab(det, "08_초과슬롯_유형목록")
    hl("08", "유형 분포: " + ", ".join(f"{r['유형'].split('(')[0]} {r['개수']}" for r in rows) + f" (창 +-3시간 안에 결측·날짜 경계가 없는 {len(items)}개 기준)")


# ============================ 09 빈틈/이동 가능성 ============================
def m09():
    out = {}
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    for a, cap in zip(ax, (CAP, CAP2)):
        rows = []
        for i in over_idx(cap):
            r = dict(시각=q.loc[i, "datetime15"], 값=d[i], 초과=round(d[i] - cap, 1), 구간=q.loc[i, "seg"])
            for Wn in (4, 8, 12):
                js = [j for j in range(max(0, i - Wn), min(n, i + Wn + 1)) if j != i and valid[j] and dates[j] == dates[i]]
                r[f"빈틈합_{Wn * 15}분"] = round(float(np.clip(cap - d[js], 0, None).sum()), 1)
            js = [j for j in range(i - slot[i] % 4, i - slot[i] % 4 + 4) if j != i and valid[j]]     # 같은 시간 안 다른 15분 슬롯
            r["같은시간_빈틈"] = round(float(np.clip(cap - d[js], 0, None).sum()), 1)
            rows.append(r)
        t = pd.DataFrame(rows)
        for Wn in (4, 8, 12):
            t[f"비율_{Wn * 15}분"] = (t[f"빈틈합_{Wn * 15}분"] / t["초과"]).round(1)
        save_tab(t, f"09_빈틈_상한{cap}")
        for Wn, c in zip((4, 8, 12), ("#E45756", "#F58518", "#4C78A8")):
            v = np.sort(np.clip(t[f"비율_{Wn * 15}분"].to_numpy(), 0, 30))
            a.plot(v, np.arange(1, len(v) + 1) / len(v), label=f"+-{Wn * 15}분", color=c)
        a.axvline(1, ls="--", color="#333")
        a.set_xlim(0, 30)
        a.set_xlabel("빈틈 합 / 초과량 (1 미만이면 개별 판정상 못 옮김, 30 이상은 30으로 표시)")
        a.set_ylabel("누적 비율")
        a.set_title(f"상한 {cap}: 초과 슬롯 {len(t)}개의 빈틈/초과 비율")
        a.legend()
        out[cap] = t
    save_fig(fig, "09_빈틈_이동가능성")
    t = out[CAP2]
    hl("09", f"상한 190: 개별 판정(빈틈 공유 미반영)에서 비율<1인 슬롯 +-60분 {int((t['비율_60분'] < 1).sum())}개, +-120분 {int((t['비율_120분'] < 1).sum())}개 / {len(t)}개; 같은 시간 안에 빈틈이 있는 슬롯 {(t['같은시간_빈틈'] > 0).mean() * 100:.0f}%")


# ============================ 10 상한 x 이동범위 민감도 (엔진) ============================
def m10():
    caps = list(range(176, 217, 2))
    wins = [1, 2, 3, 4, 6, 8, 12, 16]
    rows = []
    for cap in caps:
        for w in wins:
            _, info = engine.redistribute(d, dates, cap, w)
            rows.append(dict(상한=cap, 이동범위_분=w * 15, 못옮긴양=round(info["residual"], 1), 새최고점=round(info["new_max"], 1),
                             감소율=round((info["new_max"] - BASE_MAX) / BASE_MAX * 100, 2)))
    t = pd.DataFrame(rows)
    save_tab(t, "10_상한x이동범위")
    p_red = t.pivot(index="상한", columns="이동범위_분", values="감소율")
    p_res = t.pivot(index="상한", columns="이동범위_분", values="못옮긴양")
    fig, ax = plt.subplots(1, 3, figsize=(17, 6))
    for a, p, title, cm in zip(ax[:2], (p_red, p_res), ("최고점 감소율(%, 음수일수록 큼)", "못 옮긴 양(0이 달성)"), ("viridis", "magma_r")):
        im = a.imshow(p.values, aspect="auto", cmap=cm)
        a.set_xticks(range(len(p.columns)))
        a.set_xticklabels(p.columns)
        a.set_yticks(range(len(p.index)))
        a.set_yticklabels(p.index)
        a.set_xlabel("이동 범위(분)")
        a.set_ylabel("상한")
        a.set_title(title)
        fig.colorbar(im, ax=a)
    low = t[t["못옮긴양"] < 1e-9].groupby("이동범위_분")["상한"].min()
    ax[2].plot(low.index, low.values, marker="o", color="#E45756")
    ax[2].set_xlabel("이동 범위(분)")
    ax[2].set_ylabel("달성 가능한 최저 상한(격자 2단위)")
    ax[2].set_title("이동 범위별 달성 가능한 최저 상한")
    save_fig(fig, "10_민감도_상한x이동범위")
    save_tab(low.reset_index().rename(columns={"상한": "달성가능_최저상한(2단위 격자)"}), "10_이동범위별_최저상한")
    hl("10", "달성 가능한 최저 상한(2단위 격자): " + ", ".join(f"{int(k)}분 {int(v)}" for k, v in low.items()))


# ============================ 11 변화율(램프) ============================
def m11():
    dd = np.full(n, np.nan)
    same = np.r_[False, dates[1:] == dates[:-1]]
    dd[1:] = d[1:] - d[:-1]
    dd[~same] = np.nan
    q["ramp"] = dd
    ov = np.zeros(n, bool)
    ov[over_idx(CAP)] = True
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    ax[0].hist(dd[np.isfinite(dd)], bins=np.arange(-100, 101, 5), color="#4C78A8", alpha=0.7, density=True, label="전체 슬롯")
    ax[0].hist(dd[ov & np.isfinite(dd)], bins=np.arange(-100, 101, 5), color="#E45756", alpha=0.6, density=True, label=f"상한 {CAP} 초과 슬롯")
    ax[0].set_title("직전 15분 대비 변화량")
    ax[0].legend()
    m_by = q.groupby("slot")["ramp"].mean()
    ax[1].bar(m_by.index, m_by.values, color=["#E45756" if v > 10 else "#4C78A8" for v in m_by.values])
    ax[1].set_xticks(range(0, 96, 8))
    ax[1].set_xticklabels([f"{h:02d}" for h in range(0, 24, 2)])
    ax[1].set_title("슬롯별 평균 변화량 (빨강: +10 초과)")
    ax[2].scatter(d[ov], dd[ov], s=14, color="#E45756")
    ax[2].set_xlabel("초과 슬롯 값")
    ax[2].set_ylabel("직전 15분 대비 변화")
    ax[2].set_title("초과 슬롯: 값 vs 변화량")
    save_fig(fig, "11_램프_변화율")
    top = q.loc[np.argsort(-np.nan_to_num(dd, nan=-999))[:30], ["datetime15", "seg", "demand15", "ramp"]]
    save_tab(top, "11_상승폭_상위30")
    save_tab(pd.DataFrame({"분위": [1, 5, 25, 50, 75, 95, 99], "변화량": np.nanpercentile(dd, [1, 5, 25, 50, 75, 95, 99]).round(1)}), "11_변화량_분위수")
    hl("11", f"초과 슬롯의 직전 대비 변화량 중앙값 {np.nanmedian(dd[ov]):+.1f} (전체 슬롯 {np.nanmedian(dd):+.1f}); 변화량 +30 이상 슬롯 {int((dd >= 30).sum())}개")


# ============================ 12 기온·생산량 ============================
def m12():
    x = day[day.normal].dropna(subset=["temp_work"])
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for w, c in Q_COLORS.items():
        s = x[x.win == w]
        ax[0].scatter(s.temp_work[~s.dup], s.day_max[~s.dup], color=c, s=18, label=w)
        ax[0].scatter(s.temp_work[s.dup], s.day_max[s.dup], facecolors="none", edgecolors=c, s=26)
    ax[0].axhline(CAP, ls="--", color="#E45756")
    ax[0].set_xlabel("9~17시 평균 기온")
    ax[0].set_ylabel("일 최고점")
    ax[0].set_title("기온 vs 일 최고점 (빈 원=복제된 날)")
    ax[0].legend(fontsize=8)
    xp = day[day.normal].dropna(subset=["prod_day"])
    ax[1].scatter(xp.prod_day, xp.day_max, s=16, color="#4C78A8")
    ax[1].axhline(CAP, ls="--", color="#E45756")
    ax[1].set_xlabel("일 생산량 합(계획값)")
    ax[1].set_title("일 생산량 vs 일 최고점")
    wk = q[(q.day_state == "정상가동") & (q.unreliable_day == 0) & q.seg.isin(WORK_SEGS) & valid]
    o = wk.demand15 > CAP
    ax[2].scatter(np.log1p(wk["prod"][~o]), wk.demand15[~o], s=3, color="#bbb", alpha=0.5)
    ax[2].scatter(np.log1p(wk["prod"][o]), wk.demand15[o], s=14, color="#E45756", label=f"> {CAP}")
    ax[2].set_xlabel("log(1+시간 생산량(계획값))")
    ax[2].set_ylabel("15분 값")
    ax[2].set_title("근무 구간 슬롯: 생산량 vs 전력")
    ax[2].legend()
    save_fig(fig, "12_기온_생산량")
    rows = []
    for name, s in [("전체", x), ("3분기", x[x.win == "3분기(7~9/14)"]), ("복제 제외", x[x["first"] == 1])]:
        rows.append(dict(대상=name, 일수=len(s), 기온_스피어만=round(s.day_max.corr(s.temp_work, method="spearman"), 2),
                         생산량_스피어만=round(s.day_max.corr(s.prod_day, method="spearman"), 2)))
    save_tab(pd.DataFrame(rows), "12_상관_일단위")
    wk = wk.copy()
    wk["기온구간"] = pd.cut(wk.temp, [-50, 20, 25, 28, 50], labels=["<20", "20~25", "25~28", "28+"])
    wk["초과"] = wk.demand15 > CAP
    pv = wk.pivot_table(index="기온구간", columns="month", values="초과", aggfunc=["sum", "size"], observed=True)
    save_tab(pv.reset_index(), "12_기온구간x월_초과")
    r = wk.groupby("기온구간", observed=True)["초과"].agg(["sum", "size", "mean"]).round(4).reset_index()
    save_tab(r, "12_기온구간_초과비율")
    hl("12", "일 단위 스피어만(전체): 기온 " + f"{rows[0]['기온_스피어만']}, 생산량 {rows[0]['생산량_스피어만']}; 기온 28+ 구간 초과 비율 {r[r['기온구간'] == '28+']['mean'].iloc[0] * 100:.1f}%")


# ============================ 13 복제·상위 목록 ============================
def m13():
    top = np.argsort(-np.nan_to_num(d, nan=-1))[:50]
    t = pd.DataFrame({"시각": q.loc[top, "datetime15"].values, "값": d[top], "구간": q.loc[top, "seg"].values, "요일": q.loc[top, "weekday"].values,
                      "기온": q.loc[top, "temp"].values, "생산량(계획)": q.loc[top, "prod"].values, "직전슬롯": d[np.maximum(top - 1, 0)],
                      "복제일": day.loc[q.loc[top, "date"].values, "dup"].values, "복제그룹크기": day.loc[q.loc[top, "date"].values, "dup_size"].values})
    save_tab(t, "13_상위50_슬롯")
    x = day[day.ok].sort_values("day_max", ascending=False).head(25)
    save_tab(x[["day_max", "state", "win", "weekday", "temp_work", "prod_day", "dup_size"]].reset_index(), "13_상위25_일")
    rows = []
    for w, s in day[day.ok].groupby("win"):
        rows.append(dict(분기=w, 전체_최고점=s.day_max.max(), 복제제외_최고점=s[s["first"] == 1].day_max.max(), 초과일_전체=int((s.day_max > CAP).sum()),
                         초과일_복제제외=int(((s.day_max > CAP) & (s["first"] == 1)).sum()), 정상가동일=int(s.normal.sum())))
    qt = pd.DataFrame(rows)
    save_tab(qt, "13_분기별_복제영향")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    xs = day[day.ok]
    for k, (w, c) in enumerate(Q_COLORS.items()):
        s = xs[xs.win == w]
        ax[0].scatter(np.full((~s.dup).sum(), k) + np.random.default_rng(0).uniform(-.15, .15, (~s.dup).sum()), s.day_max[~s.dup], color=c, s=12)
        ax[0].scatter(np.full(s.dup.sum(), k + 0.3) + np.random.default_rng(1).uniform(-.1, .1, s.dup.sum()), s.day_max[s.dup], facecolors="none", edgecolors=c, s=18)
    ax[0].set_xticks([0.15, 1.15, 2.15])
    ax[0].set_xticklabels(list(Q_COLORS))
    ax[0].axhline(CAP, ls="--", color="#E45756")
    ax[0].set_title("분기별 일 최고점: 복제 없음(채움) vs 복제(빈 원)")
    ax[1].bar(range(len(qt)), qt["전체_최고점"], width=0.35, label="전체")
    ax[1].bar(np.arange(len(qt)) + 0.35, qt["복제제외_최고점"], width=0.35, label="복제 제외")
    ax[1].set_xticks(np.arange(len(qt)) + 0.17)
    ax[1].set_xticklabels(qt["분기"])
    ax[1].set_ylim(150, 230)
    ax[1].legend()
    ax[1].set_title("분기 최고점: 복제 포함 vs 제외")
    save_fig(fig, "13_복제_상위목록")
    hl("13", f"분기 최고점(전체 → 복제 제외): " + ", ".join(f"{r['분기'][:3]} {r['전체_최고점']:.0f}→{r['복제제외_최고점']:.0f}" for _, r in qt.iterrows()) + f"; 상위 50 슬롯 중 복제일 {int(t['복제일'].sum())}개")


# ============================ 14 상한 선택 곡선 ============================
def m14():
    rows = []
    for cap in range(170, 224, 2):
        ov = d > cap
        hk = q.loc[ov, "date"].dt.strftime("%Y-%m-%d") + "-" + q.loc[ov, "hour"].astype(str)
        days_all = q.loc[ov, "date"].nunique()
        rows.append(dict(상한=cap, 초과슬롯=int(ov.sum()), 관리시간=hk.nunique(), 관리필요_날=days_all,
                         관리필요_날_3분기=q.loc[ov & (q.win == "3분기(7~9/14)").to_numpy(), "date"].nunique(),
                         관리필요_날_복제제외=q.loc[ov & (q.is_first_of_group == 1).to_numpy(), "date"].nunique(),
                         감소폭_퍼센트=round((BASE_MAX - cap) / BASE_MAX * 100, 1)))
    t = pd.DataFrame(rows)
    save_tab(t, "14_상한선택곡선")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    ax[0].plot(t["상한"], t["관리시간"], marker="o", color="#4C78A8")
    ax[0].set_title("상한별 관리 시간")
    ax[0].set_xlabel("상한")
    ax[1].plot(t["상한"], t["관리필요_날"], marker="o", label="전체")
    ax[1].plot(t["상한"], t["관리필요_날_3분기"], marker="o", label="3분기")
    ax[1].plot(t["상한"], t["관리필요_날_복제제외"], marker="o", label="복제 제외")
    ax[1].legend()
    ax[1].set_title("상한별 관리가 필요한 날 수")
    ax[1].set_xlabel("상한")
    ax[2].plot(t["관리시간"], t["감소폭_퍼센트"], marker="o", color="#E45756")
    ax[2].set_xlabel("관리 시간")
    ax[2].set_ylabel("최고점 감소폭(%, 상한 기준)")
    ax[2].set_title("관리 시간 대비 감소폭(상한 기준, 이동 성공 가정)")
    for _, r in t.iterrows():
        if r["상한"] in (210, 200, 190):
            ax[2].annotate(str(int(r["상한"])), (r["관리시간"], r["감소폭_퍼센트"]))
    save_fig(fig, "14_상한선택곡선")
    r = t.set_index("상한")
    hl("14", f"상한 200: 관리 시간 {r.loc[200, '관리시간']}, 관리 필요한 날 {r.loc[200, '관리필요_날']}(복제 제외 {r.loc[200, '관리필요_날_복제제외']}); 상한 190: 관리 시간 {r.loc[190, '관리시간']}, 날 {r.loc[190, '관리필요_날']}")


MODULES = [
    ("01", "부하지속곡선", "15분 값 중 상한을 넘는 비율은? 상한 후보 근처의 분포는?", ["01_부하지속곡선.png", "01_분위수.csv", "01_상한별_초과비율.csv"], "상한 선택의 기준이 되는 분포. 상위 1% 경계와 상한 200이 어디쯤인가?", m01),
    ("02", "일별 최고점", "일 최고점은 언제·얼마나 높은가? 복제일은?", ["02_일별최고점.png", "02_월별_일최고점.csv"], "초과일이 7월에 몰리나? 복제일(빈 원)이 높은 값에 많은가?", m02),
    ("03", "초과분·에피소드", "넘는 양은 얼마나 작나? 한 번 넘으면 얼마나 이어지나?", ["03_초과분_에피소드.png", "03_에피소드_상한200.csv", "03_에피소드_상한190.csv"], "초과가 대부분 단발인가 연속인가? (옮길 양과 ESS 규모의 기초)", m03),
    ("04", "일 프로파일·슬롯", "어느 15분 슬롯에 몰리나? 휴식 슬롯은 정말 낮은가?", ["04_일프로파일_슬롯.png", "04_슬롯별_통계.csv"], "휴식 슬롯(주황)의 전력은? 초과가 8시 근처에 몰리나?", m04),
    ("05", "운영 구간×월", "구간별·월별로 어디서 넘나?", ["05_구간x월.png", "05_구간x월.csv"], "구간별 비중이 월(여름)에 따라 달라지나?", m05),
    ("06", "요일·가동 상태", "요일이나 가동 상태가 초과를 가르나?", ["06_요일_가동상태.png", "06_요일별_초과일.csv", "06_가동상태별_초과일.csv"], "요일 차이가 있나? 부분 가동일에도 초과가 있나?", m06),
    ("07", "연속성(국면)", "초과일이 연속으로 나타나나?", ["07_연속성.png", "07_전이표_전체.csv", "07_전이표_복제제외.csv", "07_연속초과일_런.csv", "07_일최고점_자기상관.csv"], "어제 초과가 오늘 초과 확률을 높이나? 복제 제외해도 유지되나?", m07),
    ("08", "초과 주변 프로파일", "초과 슬롯 앞뒤 3시간은 어떤 모양인가?", ["08_초과주변_프로파일.png", "08_유형별_요약.csv", "08_초과슬롯_유형목록.csv"], "급상승형과 지속형의 앞뒤 빈틈은 어떻게 다른가? 뾰족한가 평평한가?", m08),
    ("09", "빈틈·이동 가능성", "초과 슬롯 근처에 옮길 빈틈이 얼마나 있나?", ["09_빈틈_이동가능성.png", "09_빈틈_상한200.csv", "09_빈틈_상한190.csv"], "빈틈이 모자란 슬롯은 어디인가? 같은 시간 안 이동은 얼마나 가능한가?", m09),
    ("10", "상한×이동범위 민감도", "상한과 이동 범위를 바꾸면 결과가 어떻게 달라지나?", ["10_민감도_상한x이동범위.png", "10_상한x이동범위.csv", "10_이동범위별_최저상한.csv"], "이동 범위가 몇 분이면 충분한가? 어디서 효과가 꺾이나?", m10),
    ("11", "변화율(램프)", "초과 직전에 급상승하나?", ["11_램프_변화율.png", "11_상승폭_상위30.csv", "11_변화량_분위수.csv"], "기동 시각에만 급상승하나? 초과 슬롯은 직전에 얼마나 올랐나?", m11),
    ("12", "기온·생산량", "기온·생산량(계획값)이 최고점과 관계가 있나?", ["12_기온_생산량.png", "12_상관_일단위.csv", "12_기온구간_초과비율.csv", "12_기온구간x월_초과.csv"], "기온 효과가 월을 통제해도 남나? 생산량은 정말 가르지 못하나?", m12),
    ("13", "복제·상위 목록", "가장 높은 값들은 복제의 영향을 받나?", ["13_복제_상위목록.png", "13_상위50_슬롯.csv", "13_상위25_일.csv", "13_분기별_복제영향.csv"], "분기 최고점이 독립 사례인가? 상위 슬롯에 복제일이 얼마나 섞였나?", m13),
    ("14", "상한 선택 곡선", "상한을 어디에 두면 관리 부담 대비 효과가 좋은가?", ["14_상한선택곡선.png", "14_상한선택곡선.csv"], "관리 시간이 급증하는 지점은? 복제 제외 시 달라지나?", m14),
]


def main():
    print(f"입력 {SRC.name}: {n:,}슬롯, 유효 {int(valid.sum()):,}, 최고점 {BASE_MAX:.0f}, 정상 가동일 {int(day.normal.sum())}일")
    for key, name, _, _, _, fn in MODULES:
        fn()
        print(f"[{key}] {name} 완료")
    L = ["# 저감 시나리오 판정형 초안을 위한 EDA - 결과 안내 (자동 생성)", "",
         f"- 입력: `{SRC.name}` ({n:,} 슬롯, 유효 {int(valid.sum()):,}), 현재 최고점 {BASE_MAX:.0f}, 정상 가동일 {int(day.normal.sum())}일",
         f"- 기본 상한 {CAP}, 보조 상한 {CAP2}. 오염일(7/13·15)은 NaN이라 제외. 이 문서는 해석 없이 **숫자와 같이 볼 질문**만 담는다.", "",
         "| # | 방향 | 답하려는 질문 | 파일(그림/표) |", "|---|---|---|---|"]
    for key, name, quest, files, _, _ in MODULES:
        L.append(f"| {key} | {name} | {quest} | " + ", ".join(f"`{f}`" for f in files) + " |")
    L += ["", "## 모듈별 핵심 수치와 같이 볼 질문", ""]
    for key, name, _, files, look, _ in MODULES:
        L += [f"### {key}. {name}"] + [f"- 수치: {s}" for s in HL.get(key, ["(없음)"])] + [f"- **같이 볼 질문**: {look}", ""]
    L += ["## 주의", "- 상한 대비 초과는 모두 '15분 값' 기준이다. 전력 단위는 미확인이라 상대값으로만 해석한다.",
          "- 복제된 날(빈 원)은 독립 표본이 아니다. 해석할 때 '복제 제외' 표를 같이 본다.",
          "- 09번은 슬롯별 개별 판정이라 빈틈 공유를 반영하지 않는다. 공유까지 반영한 결과는 10번(엔진)을 본다.",
          "- 08번 유형은 15분 슬롯 단위(직전 1시간 평균 150 기준)라 이전의 시간 단위 분류(급상승 29/지속 47)와 개수가 다르다.",
          "- 정상 가동일은 일 총전력 1,500 이상(day_state) 기준이라 이전 EDA(1,800 기준)와 1~2일 차이가 날 수 있다."]
    (OUT / "README_EDA.md").write_text("\n".join(L), encoding="utf-8")
    print(f"그림 {len(list(FIG.glob('*.png')))}개, 표 {len(list(TAB.glob('*.csv')))}개 -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
