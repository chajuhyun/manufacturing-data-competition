"""재가동 분산 관점을 위한 점프 분석 - 시각별 점프 크기 프로파일 (8개 방향)

목적: '몇 시에 얼마짜리 덩어리가 켜지는가'를 구체적으로 만든다. 어떤 설비인지는 알 수 없으므로(공장 전체 합산) 설비를 식별하지 않고,
      현장에 물어볼 질문(13:00에 켜지는 42짜리는 무엇인가, 순서대로 켤 수 있나, 몇 분까지 미룰 수 있나)의 근거만 만든다.
사용: python 점프프로파일_EDA.py     (먼저 전처리 코드를 실행해 quarter_clean.csv가 있어야 함)
출력: 점프프로파일_EDA_결과/그림/*.png, 점프프로파일_EDA_결과/표/*.csv, 점프프로파일_EDA_결과/README_EDA.md

주의: 이 코드는 '해석'을 하지 않는다. 숫자와 그림을 만들고, 같이 볼 질문만 적는다. 7/13, 7/15(오염일)는 NaN이라 자동 제외된다.
      점프 = 같은 날 직전 15분 대비 +20 이상. 재가동 시각 = 정상 가동일 중 절반 이상에서 점프가 일어나는 15분 슬롯(데이터에서 정한다).
"""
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
OUT, FIG, TAB = HERE / "점프프로파일_EDA_결과", HERE / "점프프로파일_EDA_결과" / "그림", HERE / "점프프로파일_EDA_결과" / "표"
for p in (OUT, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

THR = 20
FREQ_MIN = 0.5                                     # 재가동 시각: 정상 가동일의 절반 이상에서 점프가 일어나는 슬롯
REST_PAIRS = [("10:00", "10:15"), ("12:00", "13:00"), ("15:00", "15:15"), ("17:00", "17:30")]   # (휴식 시작, 재가동). 분석.pdf 시간표
HL = {}


def hl(key, text):
    HL.setdefault(key, []).append(text)


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=110)
    plt.close(fig)


def save_tab(df, name, index=False):
    df.to_csv(TAB / f"{name}.csv", index=index, encoding="utf-8-sig")


def tlabel(s):
    return f"{s // 4:02d}:{(s % 4) * 15:02d}"


def sidx(t):
    h, m = t.split(":")
    return int(h) * 4 + int(m) // 15


def qtl(x, ps=(25, 50, 75)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {f"p{p}": round(float(np.percentile(x, p)), 1) for p in ps} if len(x) else {}


# ============================ 데이터 준비 ============================
q = pd.read_csv(SRC, parse_dates=["datetime15"]).sort_values("datetime15").reset_index(drop=True)
d = q["demand15"].to_numpy(float)
n = len(d)
dates = q["datetime15"].dt.strftime("%Y-%m-%d").to_numpy()
slot = (q["datetime15"].dt.hour * 4 + q["datetime15"].dt.minute // 15).to_numpy()
q["month"] = q["datetime15"].dt.month
win = np.select([q.month <= 3, q.month <= 6], ["1분기", "2분기"], "3분기")
dayinfo = q.groupby(dates).agg(unrel=("unreliable_day", "first"), state=("day_state", "first"), dup=("dup_size", "first"), first=("is_first_of_group", "first"))
dayinfo["normal"] = (dayinfo.unrel == 0) & (dayinfo.state == "정상가동")
dayinfo["keep"] = (dayinfo.dup <= 1) | (dayinfo["first"] == 1)
nm = pd.Series(dates).map(dayinfo.normal).to_numpy(bool) & np.isfinite(d)
keep = pd.Series(dates).map(dayinfo.keep).to_numpy(bool)
nday = int(dayinfo.normal.sum())
same = np.r_[False, dates[1:] == dates[:-1]]
prev = np.r_[np.nan, d[:-1]]
dif = np.where(same, d - prev, np.nan)
jump = np.isfinite(dif) & (dif >= THR) & nm & np.r_[False, nm[:-1]]
freq = np.array([(jump & (slot == s)).sum() / nday for s in range(96)])
R = [s for s in range(96) if freq[s] >= FREQ_MIN]               # 재가동 시각 슬롯
RT = [tlabel(s) for s in R]
dd = pd.DataFrame({"date": dates, "slot": slot, "d": d, "dif": dif, "nm": nm, "win": win, "keep": keep})


def at(s, col="dif"):
    """슬롯 s의 값을 날짜별로(정상 가동일만)"""
    m = dd[(dd.slot == s) & dd.nm]
    return m.set_index("date")[col]


# ============================ 01 시각별 점프 크기 ============================
def m01():
    rows = []
    for s in R:
        x = at(s)
        j = x[x >= THR]
        rows.append(dict(시각=tlabel(s), 정상일수=len(x), 점프발생률=round(len(j) / len(x), 3), **{f"변화량_{k}": v for k, v in qtl(x).items()},
                         점프크기_중앙=round(float(j.median()), 1), 점프크기_p25=round(float(j.quantile(.25)), 1), 점프크기_p75=round(float(j.quantile(.75)), 1),
                         점프크기_표준편차=round(float(j.std()), 1)))
    t = pd.DataFrame(rows)
    save_tab(t, "01_시각별_점프크기")
    fig, ax = plt.subplots(figsize=(12, 4.8))
    data = [at(s).dropna().to_numpy() for s in R]
    ax.boxplot(data, tick_labels=RT, showfliers=False)
    ax.axhline(THR, color="r", ls=":", lw=1)
    ax.axhline(0, color="gray", lw=.6)
    ax.set(title="재가동 시각별 직전 15분 대비 변화량(정상 가동일, 빨강=점프 기준 +20)", ylabel="변화량")
    save_fig(fig, "01_시각별_점프크기")
    hl("01", f"재가동 시각 {len(R)}개: " + ", ".join(f"{r.시각}(발생 {r.점프발생률:.0%}, 점프 중앙 {r.점프크기_중앙})" for r in t.itertuples()))


# ============================ 02 시각별 크기 분포 ============================
def m02():
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.5), sharex=True)
    for a, s in zip(ax.ravel(), R[:8]):
        x = at(s)
        x = x[x >= THR].to_numpy()
        a.hist(x, bins=np.arange(THR, 90, 2.5), color="#D1495B")
        a.axvline(np.median(x), color="k", ls="--", lw=1)
        a.set_title(f"{tlabel(s)} (n={len(x)}, 중앙 {np.median(x):.0f})")
    save_fig(fig, "02_시각별_크기분포")
    pooled = np.concatenate([at(s)[at(s) >= THR].to_numpy() for s in R])
    save_tab(pd.DataFrame([dict(구분="전체 재가동 시각", 건수=len(pooled), **qtl(pooled, (10, 25, 50, 75, 90)))]), "02_재가동시각_점프크기_전체")
    hl("02", f"재가동 시각 전체 점프 {len(pooled)}건, " + ", ".join(f"{k} {v}" for k, v in qtl(pooled, (10, 25, 50, 75, 90)).items()))


# ============================ 03 크기의 배수 구조 ============================
def m03():
    x = np.concatenate([at(s)[at(s) >= THR].to_numpy() for s in R])
    bs = np.arange(4, 24.5, 0.5)                     # b가 점프 크기의 퍼짐(약 20-60)보다 크면 모든 값이 한 위상에 몰려 R이 커지는 가짜 신호가 생기므로 20 안팎까지만 본다
    Rb = np.array([abs(np.mean(np.exp(2j * np.pi * x / b))) for b in bs])
    rnd = 0.886 / np.sqrt(len(x))                     # 위상이 무작위일 때 Rb의 평균 크기(Rayleigh)
    t = pd.DataFrame({"기본크기_b": bs, "주기성_R": Rb.round(3), "무작위_기대": round(rnd, 3), "배율": (Rb / rnd).round(1)})
    save_tab(t, "03_배수구조_주기성")
    top = t.sort_values("주기성_R", ascending=False).head(10)
    save_tab(top, "03_배수구조_상위10")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(bs, Rb)
    ax[0].axhline(rnd, color="r", ls=":", label=f"무작위 기대 {rnd:.3f}")
    ax[0].legend()
    ax[0].set(title="점프 크기가 b의 배수에 몰리는 정도(클수록 배수 구조)", xlabel="기본 크기 b", ylabel="주기성 R(0-1)")
    ax[1].hist(x, bins=np.arange(THR, 90, 1), color="#7A8BA3")
    ax[1].set(title="재가동 시각 점프 크기(1단위 구간)", xlabel="점프 크기", ylabel="건수")
    save_fig(fig, "03_배수구조")
    b0 = top.iloc[0]
    hl("03", "b를 60까지 늘리면 R이 커지는 것은 점프 크기가 20-60 안에 모여 있기 때문(가짜 신호)이라 b는 24 이하로 제한했다")
    hl("03", f"주기성이 가장 큰 b={b0.기본크기_b:g} (R={b0.주기성_R}, 무작위 기대 {rnd:.3f}의 {b0.배율}배). 상위 5개: " + ", ".join(f"{r.기본크기_b:g}({r.주기성_R})" for r in top.head(5).itertuples()))
    hl("03", f"점프 크기 값은 정수에 가깝다(소수 {float((x % 1 != 0).mean()):.0%}). 정수 b에서 주기성이 높게 나오는 것은 값의 단위 때문일 수 있다.")


# ============================ 04 휴식 직전 하락과 재가동 상승 ============================
def m04():
    rows = []
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.2))
    for a, (rs, rt) in zip(ax, REST_PAIRS):
        s0, s1 = sidx(rs), sidx(rt)
        drop = at(s0, "dif")                                         # 휴식 시작 슬롯의 변화량(보통 음수)
        rest_lv = dd[(dd.slot >= s0) & (dd.slot < s1) & dd.nm].groupby("date")["d"].mean()   # 휴식 중 평균 수준
        before = at(s0 - 1, "d")
        after = at(s1, "d")
        depth = (before - rest_lv).dropna()                          # 휴식으로 내려간 깊이
        reb = (after - rest_lv).dropna()                             # 재가동으로 올라간 높이
        both = pd.concat([depth, reb], axis=1, keys=["깊이", "재가동"]).dropna()
        c = both.corr().iloc[0, 1] if len(both) > 3 else np.nan
        sp = both.corr(method="spearman").iloc[0, 1] if len(both) > 3 else np.nan
        rows.append(dict(휴식=f"{rs}-{rt}", 일수=len(both), 깊이_중앙=round(float(both.깊이.median()), 1), 재가동높이_중앙=round(float(both.재가동.median()), 1),
                         재가동_대_깊이=round(float((both.재가동 / both.깊이.replace(0, np.nan)).median()), 2), 상관_피어슨=round(float(c), 2), 상관_스피어만=round(float(sp), 2)))
        a.scatter(both.깊이, both.재가동, s=12, alpha=.6)
        lim = [min(both.min()), max(both.max())]
        a.plot(lim, lim, "k--", lw=.8)
        a.set(title=f"{rs} 휴식 -> {rt} 재가동 (r={c:.2f})", xlabel="내려간 깊이", ylabel="올라간 높이")
    t = pd.DataFrame(rows)
    save_tab(t, "04_휴식깊이_재가동높이")
    save_fig(fig, "04_휴식깊이_재가동높이")
    for r in t.itertuples():
        hl("04", f"{r.휴식}: 깊이 중앙 {r.깊이_중앙}, 재가동 높이 중앙 {r.재가동높이_중앙}(깊이의 {r.재가동_대_깊이}배), 상관 {r.상관_피어슨}")


# ============================ 05 점프 직전 수준과 점프 크기 ============================
def m05():
    rows = []
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.5))
    for a, s in zip(ax.ravel(), R[:8]):
        pre, post, dfv = at(s - 1, "d"), at(s, "d"), at(s, "dif")
        both = pd.concat([pre, post, dfv], axis=1, keys=["직전", "직후", "점프"]).dropna()
        j = both[both.점프 >= THR]
        c = j[["직전", "점프"]].corr().iloc[0, 1] if len(j) > 3 else np.nan
        rows.append(dict(시각=tlabel(s), 점프일수=len(j), 직전_중앙=round(float(j.직전.median()), 1), 직후_중앙=round(float(j.직후.median()), 1),
                         점프_중앙=round(float(j.점프.median()), 1), 직전과점프_상관=round(float(c), 2)))
        a.scatter(j.직전, j.점프, s=10, alpha=.6)
        a.set(title=f"{tlabel(s)} (r={c:.2f})", xlabel="직전 수준", ylabel="점프 크기")
    t = pd.DataFrame(rows)
    save_tab(t, "05_직전수준_점프크기")
    save_fig(fig, "05_직전수준_점프크기")
    hl("05", "시각별 직전 -> 직후 수준(중앙): " + ", ".join(f"{r.시각} {r.직전_중앙:.0f}->{r.직후_중앙:.0f}" for r in t.itertuples()))
    hl("05", "직전 수준이 낮을수록 점프가 큰가(상관 음수)?: " + ", ".join(f"{r.시각} {r.직전과점프_상관}" for r in t.itertuples()))


# ============================ 06 날짜별 점프 크기의 동행 ============================
def m06():
    X = pd.concat([at(s).where(lambda v: v >= THR) for s in R], axis=1, keys=RT)
    cor = X.corr(method="spearman", min_periods=20).round(2)
    save_tab(cor, "06_시각간_점프크기_상관", index=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cor.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(RT)), RT, rotation=45)
    ax.set_yticks(range(len(RT)), RT)
    for i in range(len(RT)):
        for j in range(len(RT)):
            if np.isfinite(cor.iloc[i, j]):
                ax.text(j, i, f"{cor.iloc[i, j]:.1f}", ha="center", va="center", fontsize=7)
    ax.set_title("같은 날 시각별 점프 크기의 상관(스피어만)")
    save_fig(fig, "06_시각간_점프크기_상관")
    off = cor.to_numpy()[~np.eye(len(RT), dtype=bool)]
    hl("06", f"시각 사이 점프 크기 상관의 중앙 {np.nanmedian(off):.2f} (범위 {np.nanmin(off):.2f}~{np.nanmax(off):.2f})")


# ============================ 07 초과 슬롯은 어느 재가동 때문인가 ============================
def m07():
    rows = []
    for cap in (200, 190):
        over = np.flatnonzero(nm & (d > cap))
        trig, size = [], []
        for i in over:
            hit = [(j, dif[j]) for j in (i, i - 1, i - 2) if j >= 0 and dates[j] == dates[i] and jump[j]]
            if hit:
                j, v = hit[0]                                       # 가장 가까운(최근) 점프
                trig.append(tlabel(slot[j]))
                size.append(v)
            else:
                trig.append("점프 직후 아님")
                size.append(np.nan)
        t = pd.DataFrame({"원인점프시각": trig, "점프크기": size})
        g = t.groupby("원인점프시각").agg(초과슬롯=("점프크기", "size"), 점프크기_중앙=("점프크기", "median")).sort_values("초과슬롯", ascending=False)
        g["비중"] = (g.초과슬롯 / len(over)).round(3)
        g.insert(0, "상한", cap)
        rows.append(g.reset_index())
    t = pd.concat(rows)
    save_tab(t, "07_초과슬롯_원인점프시각")
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for a, cap in zip(ax, (200, 190)):
        g = t[t.상한 == cap].head(10)
        a.bar(g["원인점프시각"], g["초과슬롯"], color="#D1495B")
        a.set(title=f"상한 {cap} 초과 슬롯을 만든 점프 시각(직전 30분 안)", ylabel="초과 슬롯 수")
        plt.setp(a.get_xticklabels(), rotation=30)
    save_fig(fig, "07_초과슬롯_원인점프시각")
    for cap in (200, 190):
        g = t[t.상한 == cap].head(5)
        hl("07", f"상한 {cap}: " + ", ".join(f"{r.원인점프시각}({r.초과슬롯}개, {r.비중:.0%})" for r in g.itertuples()))


# ============================ 08 점프 크기의 안정성 ============================
def m08():
    rows = []
    for s in R:
        x = dd[(dd.slot == s) & dd.nm & (dd.dif >= THR)]
        for lab, sub in (("전체", x), ("1분기", x[x.win == "1분기"]), ("2분기", x[x.win == "2분기"]), ("3분기", x[x.win == "3분기"]), ("복제 대표일만", x[x.keep])):
            if len(sub) >= 5:
                rows.append(dict(시각=tlabel(s), 구분=lab, 건수=len(sub), **qtl(sub.dif), 변동계수=round(float(sub.dif.std() / sub.dif.mean()), 2)))
    t = pd.DataFrame(rows)
    save_tab(t, "08_점프크기_안정성")
    top = [s for s in R if s in [sidx(x) for x in ("07:30", "10:15", "13:00", "17:30")]]
    fig, ax = plt.subplots(1, len(top), figsize=(4 * len(top), 4.2), sharey=True)
    ax = np.atleast_1d(ax)
    for a, s in zip(ax, top):
        data = [dd[(dd.slot == s) & dd.nm & (dd.dif >= THR) & (dd.win == w)].dif.to_numpy() for w in ("1분기", "2분기", "3분기")]
        a.boxplot(data, tick_labels=["1분기", "2분기", "3분기"], showfliers=False)
        a.set_title(f"{tlabel(s)} 점프 크기")
    save_fig(fig, "08_점프크기_안정성")
    full = t[t.구분 == "전체"].set_index("시각")
    kp = t[t.구분 == "복제 대표일만"].set_index("시각")
    hl("08", "시각별 점프 크기 변동계수(전체): " + ", ".join(f"{k} {v:.2f}" for k, v in full["변동계수"].items()))
    both = full.join(kp, lsuffix="_전체", rsuffix="_대표", how="inner")
    hl("08", "복제 대표일만 쓰면 중앙값: " + ", ".join(f"{k} {r.p50_전체:g}->{r.p50_대표:g}" for k, r in both.iterrows()))


MODULES = [
    ("01", "시각별 점프 크기", "재가동 시각이 몇 개이고 시각마다 얼마나 뛰나?", ["01_시각별_점프크기.png", "01_시각별_점프크기.csv"], "시각마다 크기가 다른가? 거의 매일 일어나는 시각은?", m01),
    ("02", "시각별 크기 분포", "각 시각의 크기가 한 값에 모이나 퍼지나?", ["02_시각별_크기분포.png", "02_재가동시각_점프크기_전체.csv"], "시각별로 봉우리가 하나인가 둘인가?", m02),
    ("03", "크기의 배수 구조", "점프 크기가 어떤 값의 배수로 모이나(덩어리 몇 개가 켜지나)?", ["03_배수구조.png", "03_배수구조_주기성.csv", "03_배수구조_상위10.csv"], "배수 구조가 무작위 기대보다 뚜렷한가? 정수 단위 때문은 아닌가?", m03),
    ("04", "휴식 깊이와 재가동 높이", "내려간 만큼 다시 올라가나?(같은 부하가 꺼졌다 켜지나)", ["04_휴식깊이_재가동높이.png", "04_휴식깊이_재가동높이.csv"], "휴식으로 내려간 깊이와 재가동 높이가 같은 날 함께 움직이나?", m04),
    ("05", "직전 수준과 점프 크기", "켜지기 전 수준이 낮을수록 점프가 큰가?", ["05_직전수준_점프크기.png", "05_직전수준_점프크기.csv"], "중간 -> 풀가동 점프(약 34)가 증분(56)보다 작은 이유는?", m05),
    ("06", "날짜별 점프 크기의 동행", "같은 날 시각 사이 점프 크기가 함께 움직이나?", ["06_시각간_점프크기_상관.png", "06_시각간_점프크기_상관.csv"], "그날 가동 강도가 모든 재가동의 크기를 함께 정하나?", m06),
    ("07", "초과 슬롯의 원인 점프", "상한 초과 슬롯은 어느 재가동 때문에 생겼나?", ["07_초과슬롯_원인점프시각.png", "07_초과슬롯_원인점프시각.csv"], "재가동 분산이 겨냥할 시각은 어디인가?", m07),
    ("08", "점프 크기의 안정성", "크기가 분기와 복제일에 흔들리나?", ["08_점프크기_안정성.png", "08_점프크기_안정성.csv"], "엔진에 넣을 덩어리 크기를 시각별로 써도 되나?", m08),
]


def main():
    print(f"입력 {SRC.name}: {n:,}슬롯, 정상 가동일 {nday}일, 재가동 시각 {len(R)}개: {', '.join(RT)}")
    for key, name, _, _, _, fn in MODULES:
        fn()
        print(f"[{key}] {name} 완료")
    L = ["# 재가동 분산 관점을 위한 점프 분석 - 결과 안내 (자동 생성)", "",
         f"- 입력: `{SRC.name}`, 정상 가동일 {nday}일. 점프는 같은 날 직전 15분 대비 +{THR} 이상. 재가동 시각은 정상 가동일의 {FREQ_MIN:.0%} 이상에서 점프가 일어나는 슬롯: {', '.join(RT)}.",
         "- 이 문서는 해석 없이 **숫자와 같이 볼 질문**만 담는다. 설비를 식별하지 않는다(공장 전체 합산 데이터).", "",
         "| # | 방향 | 답하려는 질문 | 파일(그림/표) |", "|---|---|---|---|"]
    for key, name, quest, files, _, _ in MODULES:
        L.append(f"| {key} | {name} | {quest} | " + ", ".join(f"`{f}`" for f in files) + " |")
    L += ["", "## 모듈별 핵심 수치와 같이 볼 질문", ""]
    for key, name, _, files, look, _ in MODULES:
        L += [f"### {key}. {name}"] + [f"- 수치: {s}" for s in HL.get(key, ["(없음)"])] + [f"- **같이 볼 질문**: {look}", ""]
    L += ["## 주의", "- 점프 크기는 공장 전체 합산 전력의 변화량이다. 설비 한 대인지 여러 대 합인지 알 수 없다.",
          "- 점프 직후에 초과가 났다고 해서 점프가 초과의 원인이라고 단정할 수 없다(07번은 '직전 30분 안에 점프가 있었다'는 시간 관계다).",
          "- 03번의 배수 구조는 값이 정수에 가까워서 생기는 효과와 구분해서 읽는다."]
    (OUT / "README_EDA.md").write_text("\n".join(L), encoding="utf-8")
    print(f"그림 {len(list(FIG.glob('*.png')))}개, 표 {len(list(TAB.glob('*.csv')))}개 -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
