"""저감 시나리오 Level 0(역추정)을 위한 EDA - 14개 방향

목적: 전력 수준에서 '가동 상태'와 '점프(덩어리) 크기'를 뽑아 Level 2~6 엔진에 넣을 값(이동 단위 u, 풀가동 증분, 가정 범위)을 만들기 전에,
      그 값들이 데이터에서 안정적으로 나오는지(군집이 뚜렷한가, 임계값에 민감한가, 월·기온·복제에 흔들리는가)를 먼저 본다.
사용: python 역추정_EDA.py        (먼저 전처리 코드를 실행해 quarter_clean.csv가 있어야 함. 구간 이름은 ../데이터분석/Level1_판정형_초안.py 의 segment 재사용)
출력: 역추정_EDA_결과/그림/*.png, 역추정_EDA_결과/표/*.csv, 역추정_EDA_결과/README_EDA.md (모듈별 질문·파일·핵심 수치)

주의: 이 코드는 '해석'을 하지 않는다. 숫자와 그림을 만들고, 같이 볼 질문만 적는다. 7/13·7/15(오염일)는 NaN이라 자동 제외된다.
      상태·점프는 공장 전체 합산 전력에서 추정한 것이라 '어느 설비인지'는 알 수 없다(군집과 분포일 뿐, 설비 정보가 아님).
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
ENGINE = ROOT / "데이터분석" / "Level1_판정형_초안.py"
OUT, FIG, TAB = HERE / "Level0_역추정_EDA_결과", HERE / "Level0_역추정_EDA_결과" / "그림", HERE / "Level0_역추정_EDA_결과" / "표"
for p in (OUT, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

CAP = 200
THR = 20                                   # 점프(급상승) 기준: 직전 15분 대비 +20 이상
STATES = ["대기", "중간", "풀가동"]
S_COLORS = ["#9AA5B1", "#F2C14E", "#D1495B"]
SEG_ORDER = ["새벽", "기동준비", "아침기동직후", "오전근무", "재기동직후", "휴식", "오후근무", "저녁야간"]
Q_COLORS = {"1분기(1~3월)": "#4C78A8", "2분기(4~6월)": "#F58518", "3분기(7~9/14)": "#E45756"}

spec = importlib.util.spec_from_file_location("engine", ENGINE)
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)           # segment 재사용(Level1_판정형_초안.py)

HL = {}


def hl(key, text):
    HL.setdefault(key, []).append(text)


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=110)
    plt.close(fig)


def save_tab(df, name, index=False):
    df.to_csv(TAB / f"{name}.csv", index=index, encoding="utf-8-sig")


def qtl(x, ps=(5, 25, 50, 75, 90, 95)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {f"p{p}": round(float(np.percentile(x, p)), 1) for p in ps} if len(x) else {}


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
valid = np.isfinite(d)
slot = q["slot"].to_numpy()
seg = q["seg"].to_numpy()
g = q.groupby("date")
day = pd.DataFrame({"day_max": g["demand15"].max(), "state": g["day_state"].first(), "unrel": g["unreliable_day"].first(),
                    "dup_size": g["dup_size"].first(), "first": g["is_first_of_group"].first(), "win": g["win"].first(),
                    "month": g["month"].first()})
day["temp_work"] = q[q.hour.between(9, 16)].groupby("date")["temp"].mean()
day["prod_day"] = q[q.quarter == 1].groupby("date")["prod"].sum(min_count=1)
day["ok"] = (day.unrel == 0) & day.day_max.notna()
day["normal"] = day.ok & (day.state == "정상가동")
day["keep"] = (day.dup_size <= 1) | (day["first"] == 1)       # 복제 그룹은 대표 1일만
nm = q["date"].map(day.normal).to_numpy(bool) & valid            # 정상 가동일의 유효 슬롯
keep = q["date"].map(day.keep).to_numpy(bool)

same = np.r_[False, dates[1:] == dates[:-1]]                      # 직전 슬롯이 같은 날
dprev = np.r_[np.nan, d[:-1]]
dif = np.where(same, d - dprev, np.nan)                           # 직전 15분 대비 변화
q["dif"] = dif


def kmeans1d(x, k, it=200):
    c = np.quantile(x, (np.arange(k) + 0.5) / k)
    for _ in range(it):
        lab = np.abs(x[:, None] - c[None, :]).argmin(1)
        nc = np.array([x[lab == j].mean() if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(nc, c):
            break
        c = nc
    lab = np.abs(x[:, None] - c[None, :]).argmin(1)
    return c, float(((x - c[lab]) ** 2).sum()), lab


C3, _, _ = kmeans1d(d[nm], 3)
T_LO, T_HI = (C3[0] + C3[1]) / 2, (C3[1] + C3[2]) / 2           # 상태 경계 = 군집 중심의 중간점
st = np.where(valid, np.digitize(np.nan_to_num(d), [T_LO, T_HI]), -1)   # -1 = 결측
q["state"] = st
FULL_LV, MID_LV = float(np.median(d[nm & (st == 2)])), float(np.median(d[nm & (st == 1)]))
INC = FULL_LV - MID_LV                                            # 풀가동 증분(중앙값 기준)
up = np.isfinite(dif) & (dif >= THR) & nm & np.r_[False, nm[:-1]]
down = np.isfinite(dif) & (dif <= -THR) & nm & np.r_[False, nm[:-1]]
JUMP = dif[up]


# ============================ 01 수준 분포·군집 ============================
def m01():
    x = d[nm]
    ks = range(1, 7)
    res = [kmeans1d(x, k) for k in ks]
    inertia = [r[1] for r in res]
    tab = pd.DataFrame({"k": list(ks), "관성": [round(v, 0) for v in inertia],
                        "직전_k대비_감소율": [np.nan] + [round(1 - inertia[i] / inertia[i - 1], 3) for i in range(1, 6)]})
    save_tab(tab, "01_군집수별_관성")
    lv = pd.DataFrame({"상태": STATES, "군집중심": np.round(C3, 1), "중앙값": [round(float(np.median(x[st[nm] == j])), 1) for j in range(3)],
                       "표준편차": [round(float(x[st[nm] == j].std()), 1) for j in range(3)],
                       "비중": [round(float((st[nm] == j).mean()), 3) for j in range(3)]})
    save_tab(lv, "01_상태별_수준")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].hist(x, bins=90, color="#7A8BA3")
    for c in C3:
        ax[0].axvline(c, color="k", ls="--", lw=1)
    for t in (T_LO, T_HI):
        ax[0].axvline(t, color="r", lw=1)
    ax[0].set(title="정상 가동일 15분 전력 분포 (검은 점선=군집 중심, 빨강=경계)", xlabel="15분 전력", ylabel="슬롯 수")
    ax[1].plot(list(ks), inertia, "o-")
    ax[1].set(title="군집 수별 관성(꺾이는 곳이 적정 수)", xlabel="군집 수 k", ylabel="관성")
    save_fig(fig, "01_수준분포_군집")
    hl("01", f"3군집 중심 {', '.join(f'{c:.0f}' for c in C3)}, 경계 {T_LO:.0f} / {T_HI:.0f}, 비중 {', '.join(f'{v:.0%}' for v in lv['비중'])}")
    hl("01", "k별 관성 감소율 " + ", ".join(f"k={k}: {v:.0%}" for k, v in zip(ks[1:], tab['직전_k대비_감소율'].iloc[1:])))


# ============================ 02 임계값 민감도 ============================
def m02():
    pairs = [(f"군집중점({T_LO:.0f}/{T_HI:.0f})", T_LO, T_HI), ("50/120", 50, 120), ("60/130", 60, 130), ("70/140", 70, 140), ("80/150", 80, 150), ("40/110", 40, 110)]
    base = st.copy()
    rows = []
    for name, lo, hi in pairs:
        s = np.where(valid, np.digitize(np.nan_to_num(d), [lo, hi]), -1)
        r = dict(경계=name, 변경슬롯비율=round(float((s[nm] != base[nm]).mean()), 3))
        for j, sn in enumerate(STATES):
            m = nm & (s == j)
            r[f"{sn}_비중"] = round(float(m.sum() / nm.sum()), 3)
            r[f"{sn}_중앙값"] = round(float(np.median(d[m])), 1)
        r["풀가동증분"] = round(r["풀가동_중앙값"] - r["중간_중앙값"], 1)
        rows.append(r)
    tab = pd.DataFrame(rows)
    save_tab(tab, "02_경계값_민감도")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(tab["경계"], tab["풀가동증분"], color="#D1495B")
    ax.set(title="경계값에 따른 풀가동 증분(풀가동 중앙값 - 중간 중앙값)", ylabel="증분")
    plt.setp(ax.get_xticklabels(), rotation=20)
    save_fig(fig, "02_경계값_민감도")
    hl("02", f"풀가동 증분은 경계에 따라 {tab['풀가동증분'].min():.0f}~{tab['풀가동증분'].max():.0f} (기본 {INC:.0f})")


# ============================ 03 상태×운영구간 ============================
def m03():
    sub = q[nm & (seg != "")].copy()
    ct = pd.crosstab(sub["seg"], sub["state"], normalize="index").reindex(SEG_ORDER)
    ct.columns = [STATES[int(c)] for c in ct.columns]
    save_tab(ct.round(3), "03_구간별_상태비중", index=True)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    bottom = np.zeros(len(ct))
    for j, sn in enumerate(STATES):
        if sn in ct:
            ax.bar(ct.index, ct[sn], bottom=bottom, color=S_COLORS[j], label=sn)
            bottom += ct[sn].to_numpy()
    ax.legend()
    ax.set(title="운영 구간별 가동 상태 비중(정상 가동일)", ylabel="비중")
    plt.setp(ax.get_xticklabels(), rotation=20)
    save_fig(fig, "03_구간별_상태비중")
    for s_ in ("오전근무", "오후근무", "휴식", "재기동직후"):
        if s_ in ct.index:
            hl("03", f"{s_}: " + ", ".join(f"{c} {ct.loc[s_, c]:.0%}" for c in ct.columns))


# ============================ 04 상태 지속시간 ============================
def m04():
    rows = []
    for j, sn in enumerate(STATES):
        i = 0
        while i < n:
            if nm[i] and st[i] == j:
                k = i
                while k + 1 < n and nm[k + 1] and st[k + 1] == j and dates[k + 1] == dates[i]:
                    k += 1
                rows.append(dict(상태=sn, 길이=k - i + 1, 시작=q.loc[i, "t"]))
                i = k + 1
            else:
                i += 1
    runs = pd.DataFrame(rows)
    sm = runs.groupby("상태")["길이"].describe(percentiles=[.25, .5, .75, .9]).round(1).reindex(STATES)
    save_tab(sm, "04_상태_연속길이", index=True)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for j, sn in enumerate(STATES):
        v = runs[runs.상태 == sn]["길이"]
        ax.hist(v.clip(upper=24), bins=np.arange(0.5, 25.5), alpha=.55, color=S_COLORS[j], label=f"{sn} (중앙 {v.median():.0f})")
    ax.legend()
    ax.set(title="같은 상태가 이어지는 길이(15분 슬롯, 24 이상은 24로 묶음)", xlabel="연속 슬롯 수", ylabel="횟수")
    save_fig(fig, "04_상태_연속길이")
    for sn in STATES:
        v = runs[runs.상태 == sn]["길이"]
        hl("04", f"{sn}: 연속 구간 {len(v)}개, 중앙 {v.median():.0f}슬롯, 90분위 {v.quantile(.9):.0f}슬롯")


# ============================ 05 점프 크기 분포 ============================
def m05():
    tab = pd.DataFrame([dict(구분="전체", 건수=len(JUMP), **qtl(JUMP))])
    sg = pd.Series(seg[up])
    for s_, grp in pd.Series(JUMP).groupby(sg.values):
        tab.loc[len(tab)] = dict(구분=s_, 건수=len(grp), **qtl(grp))
    save_tab(tab, "05_점프크기_분위수")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].hist(JUMP, bins=np.arange(THR, 125, 2.5), color="#D1495B")
    for p in (25, 50, 75, 90):
        ax[0].axvline(np.percentile(JUMP, p), color="k", ls=":", lw=1)
    ax[0].set(title=f"점프(직전 15분 대비 +{THR} 이상) 크기 분포, 점선=25/50/75/90분위", xlabel="점프 크기", ylabel="건수")
    order = [s_ for s_ in SEG_ORDER if (sg == s_).sum() >= 5]
    ax[1].boxplot([JUMP[sg.values == s_] for s_ in order], tick_labels=order, showfliers=False)
    ax[1].set(title="구간별 점프 크기", ylabel="점프 크기")
    plt.setp(ax[1].get_xticklabels(), rotation=25)
    save_fig(fig, "05_점프크기_분포")
    hl("05", f"점프 {len(JUMP)}건, " + ", ".join(f"{k} {v}" for k, v in qtl(JUMP, (25, 50, 75, 90)).items()))


# ============================ 06 상태 전이와 점프 ============================
def m06():
    a, b = st[:-1], st[1:]
    ok = nm[:-1] & nm[1:] & same[1:]
    cnt = pd.crosstab(pd.Series(a[ok]).map(dict(enumerate(STATES))), pd.Series(b[ok]).map(dict(enumerate(STATES)))).reindex(index=STATES, columns=STATES, fill_value=0)
    save_tab(cnt, "06_상태전이_건수", index=True)
    save_tab(cnt.div(cnt.sum(axis=1), axis=0).round(3), "06_상태전이_확률", index=True)
    rows = []
    for i_, sa in enumerate(STATES):
        for j_, sb in enumerate(STATES):
            m = ok & (a == i_) & (b == j_)
            v = (d[1:] - d[:-1])[m]
            if i_ != j_ and len(v):
                rows.append(dict(전이=f"{sa}→{sb}", 건수=len(v), **qtl(v, (25, 50, 75))))
    tr = pd.DataFrame(rows)
    save_tab(tr, "06_전이유형별_변화량")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    im = ax[0].imshow(cnt.div(cnt.sum(axis=1), axis=0).to_numpy(), cmap="Reds", vmin=0, vmax=1)
    ax[0].set_xticks(range(3), STATES)
    ax[0].set_yticks(range(3), STATES)
    for i_ in range(3):
        for j_ in range(3):
            ax[0].text(j_, i_, f"{cnt.iloc[i_, j_]}", ha="center", va="center")
    ax[0].set(title="직전 → 현재 상태 전이 (색=행 비율, 숫자=건수)", xlabel="현재", ylabel="직전")
    vals = [(d[1:] - d[:-1])[ok & (a == STATES.index(t.split("→")[0])) & (b == STATES.index(t.split("→")[1]))] for t in tr["전이"]]
    ax[1].boxplot(vals, tick_labels=tr["전이"], showfliers=False)
    ax[1].axhline(0, color="gray", lw=.6)
    ax[1].set(title="전이 유형별 변화량", ylabel="15분 변화량")
    plt.setp(ax[1].get_xticklabels(), rotation=25)
    save_fig(fig, "06_상태전이")
    stay = np.trace(cnt.to_numpy()) / cnt.to_numpy().sum()
    hl("06", f"직전과 같은 상태 유지 {stay:.0%}")
    for _, r in tr.iterrows():
        hl("06", f"{r['전이']}: {r['건수']}건, 변화량 중앙 {r['p50']}")


# ============================ 07 상승·하락 대칭성 ============================
def m07():
    dn = -dif[down]
    ps = np.arange(5, 100, 5)
    tab = pd.DataFrame({"분위": ps, "상승점프": np.percentile(JUMP, ps).round(1), "하락점프": np.percentile(dn, ps).round(1)})
    save_tab(tab, "07_상승하락_분위수")
    dsum = pd.DataFrame({"up": pd.Series(np.where(up, dif, 0)).groupby(dates).sum(), "dn": pd.Series(np.where(down, -dif, 0)).groupby(dates).sum()})
    dsum.index = pd.to_datetime(dsum.index)
    dsum = dsum[day.normal.reindex(dsum.index).fillna(False).to_numpy(bool)]
    save_tab(dsum.round(1), "07_일별_상승하락_합", index=True)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(tab["상승점프"], tab["하락점프"], "o-")
    lim = [0, max(tab["상승점프"].max(), tab["하락점프"].max()) + 5]
    ax[0].plot(lim, lim, "k--", lw=.8)
    ax[0].set(title="분위 대응(QQ): 상승 점프 vs 하락 점프", xlabel="상승 점프", ylabel="하락 점프")
    ax[1].scatter(dsum["up"], dsum["dn"], s=12, alpha=.6)
    ax[1].plot(lim_ := [0, dsum.max().max()], lim_, "k--", lw=.8)
    ax[1].set(title="하루 상승 점프 합 vs 하락 점프 합", xlabel="상승 합", ylabel="하락 합")
    save_fig(fig, "07_상승하락_대칭")
    hl("07", f"상승 {len(JUMP)}건(중앙 {np.median(JUMP):.0f}) / 하락 {len(dn)}건(중앙 {np.median(dn):.0f})")
    hl("07", f"일별 상승 합 대비 하락 합 중앙 비 {float((dsum['dn'] / dsum['up'].replace(0, np.nan)).median()):.2f}")


# ============================ 08 점프 기준 민감도 ============================
def m08():
    rows = []
    for thr in (10, 15, 20, 25, 30, 40):
        m = np.isfinite(dif) & (dif >= thr) & nm & np.r_[False, nm[:-1]]
        rows.append(dict(기준=thr, 건수=int(m.sum()), **qtl(dif[m], (25, 50, 75, 90))))
    tab = pd.DataFrame(rows)
    save_tab(tab, "08_점프기준_민감도")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].bar(tab["기준"].astype(str), tab["건수"], color="#7A8BA3")
    ax[0].set(title="점프 기준별 건수", xlabel="기준(이상)", ylabel="건수")
    for c in ("p25", "p50", "p75", "p90"):
        ax[1].plot(tab["기준"].astype(str), tab[c], "o-", label=c)
    ax[1].legend()
    ax[1].set(title="점프 기준별 크기 분위수", xlabel="기준(이상)", ylabel="크기")
    save_fig(fig, "08_점프기준_민감도")
    hl("08", "기준 " + " / ".join(f"{r.기준}: {r.건수}건 중앙 {r.p50}" for r in tab.itertuples()))


# ============================ 09 시각별 점프 ============================
def m09():
    cnt = np.bincount(slot[up], minlength=96)
    med = np.array([np.median(dif[up & (slot == s_)]) if (up & (slot == s_)).any() else np.nan for s_ in range(96)])
    nday = int(day.normal.sum())
    tab = pd.DataFrame({"슬롯": range(96), "시각": [f"{s_ // 4:02d}:{(s_ % 4) * 15:02d}" for s_ in range(96)], "점프건수": cnt,
                        "일중비율": (cnt / nday).round(3), "크기중앙": np.round(med, 1)})
    save_tab(tab, "09_시각별_점프")
    fig, ax = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
    ax[0].bar(range(96), cnt / nday, color="#D1495B")
    ax[0].set(title="시각별 점프가 발생한 날의 비율", ylabel="정상 가동일 중 비율")
    ax[1].bar(range(96), np.nan_to_num(med), color="#4C78A8")
    ax[1].set(title="시각별 점프 크기(중앙)", ylabel="크기", xlabel="15분 슬롯(0=00:00)")
    ax[1].set_xticks(range(0, 96, 8), [f"{h:02d}:00" for h in range(0, 24, 2)])
    save_fig(fig, "09_시각별_점프")
    top = tab.sort_values("점프건수", ascending=False).head(8)
    hl("09", "점프 많은 시각 " + ", ".join(f"{r.시각}({r.일중비율:.0%}, 중앙 {r.크기중앙})" for r in top.itertuples()))


# ============================ 10 풀가동·중간 수준의 안정성 ============================
def m10():
    rows = []
    for key, col in (("월", q["month"]), ("분기", q["win"]), ("기온구간", pd.cut(q["temp"], [-99, 10, 20, 25, 28, 99], labels=["10미만", "10~20", "20~25", "25~28", "28이상"]))):
        for lab, idx in pd.Series(np.arange(n)).groupby(col.to_numpy(), observed=True):
            idx = idx.to_numpy()
            f, m_ = d[idx][nm[idx] & (st[idx] == 2)], d[idx][nm[idx] & (st[idx] == 1)]
            if len(f) >= 10 and len(m_) >= 10:
                rows.append(dict(기준=key, 구분=str(lab), 중간=round(float(np.median(m_)), 1), 풀가동=round(float(np.median(f)), 1),
                                 증분=round(float(np.median(f) - np.median(m_)), 1), 풀가동_n=len(f)))
    tab = pd.DataFrame(rows)
    save_tab(tab, "10_수준_안정성")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for a, key in zip(ax, ("월", "분기", "기온구간")):
        t = tab[tab.기준 == key]
        a.plot(t["구분"], t["중간"], "o-", color=S_COLORS[1], label="중간")
        a.plot(t["구분"], t["풀가동"], "o-", color=S_COLORS[2], label="풀가동")
        a.set(title=f"{key}별 상태 수준(중앙값)")
    ax[0].legend()
    ax[0].set_ylabel("15분 전력")
    save_fig(fig, "10_수준_안정성")
    for key in ("월", "분기", "기온구간"):
        t = tab[tab.기준 == key]
        hl("10", f"{key}별 증분 {t['증분'].min():.0f}~{t['증분'].max():.0f} (풀가동 {t['풀가동'].min():.0f}~{t['풀가동'].max():.0f})")


# ============================ 11 일 단위 상태 구성 ============================
def m11():
    s_ = pd.Series(st)
    dd = pd.DataFrame({"n_full": (s_ == 2).groupby(dates).sum(), "n_mid": (s_ == 1).groupby(dates).sum(), "n_idle": (s_ == 0).groupby(dates).sum()})
    dd.index = pd.to_datetime(dd.index)
    dd = dd.join(day[["temp_work", "prod_day", "win", "normal"]])
    dd = dd[dd.normal.fillna(False).astype(bool)]
    save_tab(dd.drop(columns="normal").round(2), "11_일별_상태구성", index=True)
    cor = dd[["n_full", "n_mid", "n_idle", "temp_work", "prod_day"]].corr(method="spearman").round(3)
    save_tab(cor, "11_상태구성_상관_spearman", index=True)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for w, c in Q_COLORS.items():
        s = dd[dd.win == w]
        ax[0].scatter(s["temp_work"], s["n_full"], s=14, alpha=.7, color=c, label=w)
        ax[1].scatter(s["prod_day"], s["n_full"], s=14, alpha=.7, color=c)
    ax[0].legend()
    ax[0].set(title="가동 중 기온 vs 풀가동 슬롯 수", xlabel="9~16시 평균 기온", ylabel="하루 풀가동 슬롯 수")
    ax[1].set(title="생산량(계획값) vs 풀가동 슬롯 수", xlabel="일 생산량", ylabel="하루 풀가동 슬롯 수")
    save_fig(fig, "11_일별_상태구성")
    hl("11", f"정상 가동일 {len(dd)}일, 하루 풀가동 슬롯 중앙 {dd['n_full'].median():.0f}개(범위 {dd['n_full'].min():.0f}~{dd['n_full'].max():.0f})")
    hl("11", f"풀가동 슬롯 수와 기온 상관 {cor.loc['n_full', 'temp_work']:.2f}, 생산량 상관 {cor.loc['n_full', 'prod_day']:.2f} (Spearman)")


# ============================ 12 초과분 vs 풀가동 증분 ============================
def m12():
    rows, ov_all = [], {}
    for cap in (210, 200, 190, 180):
        m = nm & (d > cap)
        ov = d[m] - cap
        ov_all[cap] = ov
        r = dict(상한=cap, 초과슬롯=int(m.sum()), 초과합=round(float(ov.sum()), 1), **{f"초과_{k}": v for k, v in qtl(ov, (50, 90)).items()})
        ratio = ov / INC
        r.update(증분대비_중앙=round(float(np.median(ratio)), 3), 증분대비_p90=round(float(np.percentile(ratio, 90)), 3), 증분대비_최대=round(float(ratio.max()), 3))
        rows.append(r)
    tab = pd.DataFrame(rows)
    save_tab(tab, "12_초과분_증분대비")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for cap, c in zip((210, 200, 190, 180), ("#4C78A8", "#F58518", "#E45756", "#72B7B2")):
        ax.hist(ov_all[cap] / INC * 100, bins=np.arange(0, 140, 5), alpha=.5, color=c, label=f"상한 {cap}")
    ax.legend()
    ax.set(title=f"초과분이 풀가동 증분({INC:.0f})의 몇 %인가", xlabel="초과분 / 증분 (%)", ylabel="슬롯 수")
    save_fig(fig, "12_초과분_증분대비")
    for r in tab.itertuples():
        hl("12", f"상한 {r.상한}: 초과 {r.초과슬롯}슬롯, 증분 대비 중앙 {r.증분대비_중앙:.0%}, 90분위 {r.증분대비_p90:.0%}, 최대 {r.증분대비_최대:.0%}")


# ============================ 13 이동 단위 u 사전 지표 ============================
def m13():
    """초과 슬롯마다 '필요한 덩어리 수'와 '이웃 빈틈에 들어갈 수 있는 덩어리 수'(개별 판정, 공유 미반영 = 낙관적)"""
    rows = []
    for cap in (200, 190):
        idx = np.where(nm & (d > cap))[0]
        for w in (2, 4, 8):
            for u in (0, 20, 30, 40, 56):
                ok, waste = 0, []
                for i in idx:
                    nb = [j for j in range(max(0, i - w), min(n, i + w + 1)) if j != i and dates[j] == dates[i] and np.isfinite(d[j])]
                    gap = np.clip(cap - d[nb], 0, None)
                    ov = d[i] - cap
                    if u == 0:
                        ok += gap.sum() >= ov
                    else:
                        need = int(np.ceil(ov / u))
                        ok += int(np.floor(gap / u).sum()) >= need
                        waste.append(need * u - ov)
                rows.append(dict(상한=cap, 이동범위_분=w * 15, 이동단위u="연속" if u == 0 else u, 초과슬롯=len(idx), 개별판정_가능=int(ok),
                                 가능비율=round(ok / len(idx), 3), 올림낭비_중앙=round(float(np.median(waste)), 1) if waste else np.nan))
    tab = pd.DataFrame(rows)
    save_tab(tab, "13_이동단위_사전판정")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for a, cap in zip(ax, (200, 190)):
        t = tab[tab.상한 == cap]
        for w, c in zip((30, 60, 120), ("#4C78A8", "#F58518", "#E45756")):
            tt = t[t.이동범위_분 == w]
            a.plot(tt["이동단위u"].astype(str), tt["가능비율"], "o-", color=c, label=f"±{w}분")
        a.set(title=f"상한 {cap}: 이동 단위별 개별 판정 가능 비율", xlabel="이동 단위 u")
    ax[0].legend()
    ax[0].set_ylabel("가능 비율(낙관적 상한)")
    save_fig(fig, "13_이동단위_사전판정")
    for cap in (200, 190):
        t = tab[(tab.상한 == cap) & (tab.이동범위_분 == 60)]
        hl("13", f"상한 {cap}, ±60분: " + ", ".join(f"u={r.이동단위u} {r.가능비율:.0%}" for r in t.itertuples()) + " (공유 미반영, 낙관적)")


# ============================ 14 복제 영향·대표일 ============================
def m14():
    base = qtl(JUMP, (25, 50, 75, 90))
    j_keep = dif[up & keep]
    kp = qtl(j_keep, (25, 50, 75, 90))
    tab = pd.DataFrame([dict(구분="전체", 건수=len(JUMP), **base), dict(구분="복제 대표일만", 건수=len(j_keep), **kp)])
    lvl = pd.DataFrame([dict(구분="전체", 풀가동=round(float(np.median(d[nm & (st == 2)])), 1), 중간=round(MID_LV, 1)),
                        dict(구분="복제 대표일만", 풀가동=round(float(np.median(d[nm & (st == 2) & keep])), 1), 중간=round(float(np.median(d[nm & (st == 1) & keep])), 1))])
    lvl["증분"] = lvl["풀가동"] - lvl["중간"]
    save_tab(tab, "14_복제영향_점프")
    save_tab(lvl, "14_복제영향_수준")
    # 대표일(초과 있는 날 3개 + 없는 날 3개)에 상태 색칠
    rng = np.random.RandomState(0)
    over_days = list(day.index[day.normal & (day.day_max > CAP)])
    ok_days = list(day.index[day.normal & (day.day_max <= 180)])
    pick = list(rng.choice(over_days, 3, replace=False)) + list(rng.choice(ok_days, 3, replace=False))
    fig, ax = plt.subplots(2, 3, figsize=(15, 7), sharey=True)
    for a, dstr in zip(ax.ravel(), pick):
        m = np.where(dates == str(pd.Timestamp(dstr).date()))[0]
        a.plot(slot[m], d[m], color="k", lw=.8)
        for j in range(3):
            mm = m[st[m] == j]
            a.scatter(slot[mm], d[mm], s=14, color=S_COLORS[j], label=STATES[j], zorder=3)
        a.axhline(CAP, color="r", ls=":", lw=1)
        a.set(title=str(pd.Timestamp(dstr).date()) + f" (일최고 {day.loc[dstr, 'day_max']:.0f})")
        a.set_xticks(range(0, 96, 16), [f"{h:02d}" for h in range(0, 24, 4)])
    ax[0, 0].legend()
    save_fig(fig, "14_대표일_상태색칠")
    hl("14", f"점프 중앙 전체 {base['p50']} / 복제 대표일만 {kp['p50']}, 90분위 {base['p90']} / {kp['p90']}")
    hl("14", f"풀가동 증분 전체 {lvl['증분'].iloc[0]:.0f} / 복제 대표일만 {lvl['증분'].iloc[1]:.0f}")


MODULES = [
    ("01", "수준 분포·군집", "전력 수준이 정말 몇 덩어리로 나뉘나?", ["01_수준분포_군집.png", "01_군집수별_관성.csv", "01_상태별_수준.csv"], "3군집이 뚜렷한가(관성이 k=3에서 꺾이나)? 대기/중간/풀가동 수준은?", m01),
    ("02", "경계값 민감도", "상태를 가르는 경계를 바꾸면 증분이 흔들리나?", ["02_경계값_민감도.png", "02_경계값_민감도.csv"], "풀가동 증분이 경계에 상관없이 비슷한가?", m02),
    ("03", "상태×운영 구간", "상태가 운영 시간표와 맞아떨어지나?", ["03_구간별_상태비중.png", "03_구간별_상태비중.csv"], "휴식은 대기·중간, 근무는 풀가동이 많나? 시간표 추정이 맞나?", m03),
    ("04", "상태 지속시간", "한 상태가 얼마나 이어지나?", ["04_상태_연속길이.png", "04_상태_연속길이.csv"], "풀가동이 길게 이어지나, 짧게 끊기나? (이동 시 지연 허용치의 근거)", m04),
    ("05", "점프 크기 분포", "한 번에 뛰는 크기는 얼마인가?", ["05_점프크기_분포.png", "05_점프크기_분위수.csv"], "크기가 한 값에 모이나 넓게 퍼지나? 구간별로 다른가?", m05),
    ("06", "상태 전이", "상태는 어떻게 바뀌고, 바뀔 때 얼마나 뛰나?", ["06_상태전이.png", "06_상태전이_건수.csv", "06_상태전이_확률.csv", "06_전이유형별_변화량.csv"], "중간→풀가동 점프가 풀가동 증분과 맞나?", m06),
    ("07", "상승·하락 대칭", "올라간 만큼 내려가나?", ["07_상승하락_대칭.png", "07_상승하락_분위수.csv", "07_일별_상승하락_합.csv"], "상승/하락 점프 크기가 같은가? (덩어리가 켜졌다 꺼진다는 가정 검증)", m07),
    ("08", "점프 기준 민감도", "점프 기준(+20)을 바꾸면 크기 분포가 달라지나?", ["08_점프기준_민감도.png", "08_점프기준_민감도.csv"], "이동 단위 u(중앙)가 기준과 무관하게 안정적인가?", m08),
    ("09", "시각별 점프", "점프는 정해진 시각에 반복되나?", ["09_시각별_점프.png", "09_시각별_점프.csv"], "기동·재기동 시각에 점프가 몰리나? (기동 분산 레버의 근거)", m09),
    ("10", "수준 안정성", "상태 수준이 월·기온에 따라 변하나?", ["10_수준_안정성.png", "10_수준_안정성.csv"], "여름에 풀가동 수준이 올라가나? 증분은 고정값으로 써도 되나?", m10),
    ("11", "일 단위 상태 구성", "하루 풀가동 슬롯 수가 기온·생산량과 관계 있나?", ["11_일별_상태구성.png", "11_일별_상태구성.csv", "11_상태구성_상관_spearman.csv"], "풀가동이 오래 이어지는 날은 어떤 날인가?", m11),
    ("12", "초과분 vs 풀가동 증분", "초과분은 풀가동 증분의 몇 %인가?", ["12_초과분_증분대비.png", "12_초과분_증분대비.csv"], "출력 몇 %만 낮추면 초과가 해소되나? (레버 필요 조건)", m12),
    ("13", "이동 단위 사전 판정", "이동 단위 u를 키우면 이동 가능 비율이 얼마나 줄어드나?", ["13_이동단위_사전판정.png", "13_이동단위_사전판정.csv"], "u가 몇부터 이동 범위 ±60분이 모자라나? (엔진 결과와 대조할 기준)", m13),
    ("14", "복제 영향·대표일", "복제일이 점프·수준 추정을 왜곡하나? 상태 분류가 실제 날에서 자연스러운가?", ["14_대표일_상태색칠.png", "14_복제영향_점프.csv", "14_복제영향_수준.csv"], "복제 대표일만 써도 u·증분이 같은가? 색칠한 상태가 직관과 맞나?", m14),
]


def main():
    print(f"입력 {SRC.name}: {n:,}슬롯, 정상 가동일 유효 슬롯 {int(nm.sum()):,}, 경계 {T_LO:.0f}/{T_HI:.0f}, 풀가동 증분 {INC:.0f}, 점프 {len(JUMP)}건")
    for key, name, _, _, _, fn in MODULES:
        fn()
        print(f"[{key}] {name} 완료")
    L = ["# 저감 시나리오 Level 0(역추정)을 위한 EDA - 결과 안내 (자동 생성)", "",
         f"- 입력: `{SRC.name}` ({n:,} 슬롯), 정상 가동일 {int(day.normal.sum())}일의 유효 슬롯 {int(nm.sum()):,}개로 상태·점프를 추정",
         f"- 상태 경계는 3군집 중심의 중간점({T_LO:.0f} / {T_HI:.0f}), 점프 기준은 직전 15분 대비 +{THR} 이상, 기본 상한 {CAP}. 오염일(7/13·15)은 NaN이라 제외.",
         "- 이 문서는 해석 없이 **숫자와 같이 볼 질문**만 담는다.", "",
         "| # | 방향 | 답하려는 질문 | 파일(그림/표) |", "|---|---|---|---|"]
    for key, name, quest, files, _, _ in MODULES:
        L.append(f"| {key} | {name} | {quest} | " + ", ".join(f"`{f}`" for f in files) + " |")
    L += ["", "## 모듈별 핵심 수치와 같이 볼 질문", ""]
    for key, name, _, files, look, _ in MODULES:
        L += [f"### {key}. {name}"] + [f"- 수치: {s}" for s in HL.get(key, ["(없음)"])] + [f"- **같이 볼 질문**: {look}", ""]
    L += ["## 주의",
          "- 상태·점프는 공장 전체 합산 전력에서 뽑은 군집과 분포다. 설비 한 대의 점프인지 여러 대 합인지는 알 수 없다.",
          "- 상태 비중·수준은 정상 가동일(일 총전력 1,500 이상) 기준이다. 부분 가동일은 제외했다.",
          "- 13번은 슬롯별 개별 판정이라 이웃 빈틈의 공유를 반영하지 않는 낙관적 값이다. 공유까지 반영한 값은 최대유량 엔진(Level 2)에서 계산한다.",
          "- 점프 건수·분위수는 +20 기준이다. 기준을 바꾸면 달라지므로 08번을 함께 본다."]
    (OUT / "README_EDA.md").write_text("\n".join(L), encoding="utf-8")
    print(f"그림 {len(list(FIG.glob('*.png')))}개, 표 {len(list(TAB.glob('*.csv')))}개 -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
