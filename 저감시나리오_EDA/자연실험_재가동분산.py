"""재가동 분산의 자연 실험 - 이미 일어난 날에서 '분산해서 켠 날'과 '몰아서 켠 날'의 피크를 비교한다

질문: 재가동 때 전력이 한 슬롯에 몰려 오른 날은, 여러 슬롯에 나뉘어 오른 날보다 켠 직후 피크(오버슈트)가 더 높은가?
      그렇다면 '분산하면 피크가 낮아진다'는 가정이 관측으로 일부 뒷받침된다. 아니면 그 가정은 데이터가 지지하지 않는다.
정의(재가동 이벤트마다, 정상 가동일마다):
  직전 수준 L0     = 재가동 직전 슬롯 값
  안정 수준 plateau = 램프 뒤 몇 슬롯의 평균(켠 직후가 지난 뒤 올라서 머무는 수준)
  상승폭 R          = plateau - L0 (R < 25면 그날은 재가동이 없었던 것으로 보고 제외)
  오버슈트 O        = 램프 구간 최대값 - plateau  (켜질 때 순간적으로 안정 수준보다 얼마나 더 튀었나. 음수면 튀지 않음)
  몰림 정도 C       = min(램프 구간에서 한 슬롯에 오른 최대 상승, R) / R  (1이면 순상승의 전부가 한 슬롯에 올랐다, 작으면 나눠서 올랐다)
                      상승이 R보다 크게 튄 경우(오버슈트)를 C에 반영하지 않도록 R로 상한을 둔다. 상한이 없으면 큰 튐이 C와 O를 기계적으로 함께 키워서
                      관계가 부풀려진다(원래 정의는 '몰림_원래' 열로 남겨 민감도로 본다).
분석: (a) C를 고정 기준(분산 0.6 미만, 중간, 몰림 0.9 이상)으로 나눠 O와 상한 초과 비율 비교 (b) O ~ C + L0 + plateau + 기온 + 분기 회귀(이벤트 고정효과) (c) 날짜 단위 부트스트랩 신뢰구간
      (d) 복제 대표일만 쓴 결과, (e) 분산했다면(몰린 날의 C를 분산 날 중앙값으로 낮췄다면) 오버슈트가 얼마나 줄었을지(반사실 추정)

사용: python 자연실험_재가동분산.py          출력: 자연실험_결과/그림, 표, README_결과.md
      python 자연실험_재가동분산.py --test   (가짜 데이터로 기울기를 되찾는지 확인)

한계: 관찰이지 실험이 아니다. 분산해서 켠 날은 우연이 아니라 그날 운영 사정(켜는 설비 수, 순서)이 달랐을 수 있다. 직전 수준, 안정 수준, 기온, 분기를 통제했지만
      통제 못 한 요인이 남는다. 표본이 작다(정상 가동일 168일, 복제 대표일은 더 적다). 인과가 아니라 관찰이라고 쓴다.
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
SRC = HERE.parent / "데이터전처리" / "원본 데이터 오류고치기 결과" / "quarter_clean.csv"
OUT, FIG, TAB = HERE / "자연실험_결과", HERE / "자연실험_결과" / "그림", HERE / "자연실험_결과" / "표"
for p in (OUT, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

MIN_RISE = 25
# (이름, 직전 슬롯, 램프 슬롯 범위(포함), 안정 수준 슬롯 범위(포함)). 슬롯 = 시*4 + 분/15
EVENTS = {
    "아침 기동(07:30-08:45)": (29, range(30, 36), range(36, 40)),
    "10:15 재가동": (40, range(41, 45), range(45, 48)),
    "점심 재가동(12:45-13:45)": (50, range(51, 56), range(56, 60)),
    "15:15 재가동": (60, range(61, 65), range(65, 68)),
}
B_DRAW = 1000


def event_table(slotvals, dates, normal_days, temp, quarter, keep):
    """slotvals: (날짜 수, 96) 배열. 이벤트 x 날짜 지표 표를 만든다"""
    rows = []
    for ev, (pre, ramp, plat) in EVENTS.items():
        for i, day in enumerate(dates):
            if not normal_days[i]:
                continue
            v = slotvals[i]
            r_idx, p_idx = list(ramp), list(plat)
            vals = np.r_[v[pre], v[r_idx], v[p_idx]]
            if not np.all(np.isfinite(vals)):
                continue
            L0 = v[pre]
            plateau = float(np.mean(v[p_idx]))
            R = plateau - L0
            if R < MIN_RISE:
                continue
            steps = np.diff(np.r_[v[pre], v[r_idx]])
            rows.append(dict(이벤트=ev, 날짜=day, L0=L0, plateau=plateau, 상승폭=R, 오버슈트=float(np.max(v[r_idx]) - plateau), 램프최대=float(np.max(v[r_idx])),
                             몰림=float(min(np.max(steps), R) / R), 몰림_원래=float(np.max(steps) / R), 기온=temp[i], 분기=quarter[i], 대표일=bool(keep[i])))
    return pd.DataFrame(rows)


def design(df):
    """이벤트 고정효과(이벤트 평균 빼기) + 분기 더미를 쓴 설계 행렬. 열: 몰림, L0, plateau, 기온, 분기2, 분기3"""
    X = pd.DataFrame({"몰림": df["몰림"], "L0": df["L0"], "plateau": df["plateau"], "기온": df["기온"].fillna(df["기온"].mean()),
                      "q2": (df["분기"] == "2분기").astype(float), "q3": (df["분기"] == "3분기").astype(float)})
    y = df["오버슈트"].copy()
    ev = df["이벤트"]
    X = X - X.groupby(ev).transform("mean")           # 이벤트별 평균을 빼서 이벤트 고정효과를 넣는다
    y = y - y.groupby(ev).transform("mean")
    return X.to_numpy(float), y.to_numpy(float)


def slope(df):
    """몰림 계수: 몰림이 1(전부 한 슬롯) 커질 때 오버슈트가 얼마나 커지는가"""
    if len(df) < 15:
        return np.nan
    X, y = design(df)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(beta[0])


def bootstrap(df, rng, n=B_DRAW):
    """날짜 단위 복원추출 부트스트랩"""
    days = df["날짜"].unique()
    groups = {d: g for d, g in df.groupby("날짜")}
    out = []
    for _ in range(n):
        pick = rng.choice(days, len(days), replace=True)
        out.append(slope(pd.concat([groups[d] for d in pick])))
    return np.array(out)


def test():
    """오버슈트 = 8 * 몰림 + 잡음으로 만든 가짜 데이터에서 기울기 8을 되찾는지"""
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"이벤트": rng.choice(["a", "b"], n), "날짜": np.arange(n), "L0": rng.normal(100, 10, n), "plateau": rng.normal(165, 5, n),
                       "몰림": rng.uniform(0.3, 1.0, n), "기온": rng.normal(15, 8, n), "분기": rng.choice(["1분기", "2분기", "3분기"], n)})
    df["오버슈트"] = 8 * df["몰림"] + rng.normal(0, 2, n)
    b = slope(df)
    assert abs(b - 8) < 1.0, b
    df["오버슈트"] = rng.normal(0, 2, n)               # 관계가 없으면 0 근처
    assert abs(slope(df)) < 1.5
    print("자체 검증 2/2 PASS")


def main():
    q = pd.read_csv(SRC, parse_dates=["datetime15"]).sort_values("datetime15").reset_index(drop=True)
    q["date"] = q["datetime15"].dt.strftime("%Y-%m-%d")
    q["slot"] = q["datetime15"].dt.hour * 4 + q["datetime15"].dt.minute // 15
    piv = q.pivot(index="date", columns="slot", values="demand15")
    dates = piv.index.to_numpy()
    slotvals = piv.to_numpy(float)
    dinfo = q.groupby("date").agg(unrel=("unreliable_day", "first"), state=("day_state", "first"), dup=("dup_size", "first"), first=("is_first_of_group", "first"),
                                  month=("month", "first"))
    normal = ((dinfo.unrel == 0) & (dinfo.state == "정상가동")).reindex(dates).to_numpy(bool)
    keep = ((dinfo.dup <= 1) | (dinfo["first"] == 1)).reindex(dates).to_numpy(bool)
    month = dinfo.month.reindex(dates).to_numpy()
    quarter = np.where(month <= 3, "1분기", np.where(month <= 6, "2분기", "3분기"))
    tmp = q[q.hour.between(9, 16)].groupby("date")["temp"].mean().reindex(dates).to_numpy(float)
    df = event_table(slotvals, dates, normal, tmp, quarter, keep)
    df.to_csv(TAB / "01_이벤트별_지표.csv", index=False, encoding="utf-8-sig")
    print(f"정상 가동일 {int(normal.sum())}일, 재가동 이벤트 {len(df)}건 ({df.groupby('이벤트').size().to_dict()})")

    # (a) 몰림 정도별 오버슈트와 상한 초과 발생률 (고정 기준: 분산 C<0.6, 중간 0.6-0.9, 몰림 0.9 이상)
    def grp(c):
        return "분산(C<0.6)" if c < 0.6 else ("중간(0.6-0.9)" if c < 0.9 else "몰림(C>=0.9)")
    df["몰림구분"] = df["몰림"].map(grp)
    rows = []
    for ev, g in df.groupby("이벤트"):
        for lab in ("분산(C<0.6)", "중간(0.6-0.9)", "몰림(C>=0.9)"):
            sub = g[g["몰림구분"] == lab]
            if len(sub) == 0:
                continue
            rows.append(dict(이벤트=ev, 구분=lab, 건수=len(sub), 몰림_중앙=round(float(sub["몰림"].median()), 2), 오버슈트_중앙=round(float(sub["오버슈트"].median()), 1),
                             오버슈트_평균=round(float(sub["오버슈트"].mean()), 1), 상승폭_중앙=round(float(sub["상승폭"].median()), 1),
                             램프최대_중앙=round(float(sub["램프최대"].median()), 1), **{"램프최대 200 초과 비율": f"{(sub['램프최대'] > 200).mean():.0%}", "램프최대 190 초과 비율": f"{(sub['램프최대'] > 190).mean():.0%}"}))
    t_a = pd.DataFrame(rows)
    t_a.to_csv(TAB / "02_몰림_구분별_오버슈트.csv", index=False, encoding="utf-8-sig")

    # (b)(c)(d) 회귀 + 부트스트랩: 전체, 복제 대표일만, 이벤트별
    rng = np.random.default_rng(0)
    rows = []
    for lab, sub in (("전체(이벤트 고정효과)", df), ("복제 대표일만", df[df["대표일"]])):
        b = bootstrap(sub, rng)
        rows.append(dict(구분=lab, 건수=len(sub), 몰림계수=round(slope(sub), 1), 신뢰구간_하=round(float(np.nanpercentile(b, 2.5)), 1), 신뢰구간_상=round(float(np.nanpercentile(b, 97.5)), 1),
                         구간이0을포함="예" if np.nanpercentile(b, 2.5) <= 0 <= np.nanpercentile(b, 97.5) else "아니오"))
    for ev, g in df.groupby("이벤트"):
        if len(g) < 30:
            continue
        b = bootstrap(g, rng, 500)
        rows.append(dict(구분=f"이벤트: {ev}", 건수=len(g), 몰림계수=round(slope(g), 1), 신뢰구간_하=round(float(np.nanpercentile(b, 2.5)), 1), 신뢰구간_상=round(float(np.nanpercentile(b, 97.5)), 1),
                         구간이0을포함="예" if np.nanpercentile(b, 2.5) <= 0 <= np.nanpercentile(b, 97.5) else "아니오"))
    d2 = df.copy()
    d2["몰림"] = d2["몰림_원래"]                       # 민감도: 상한 없는 원래 정의(기계적 관계가 섞여 부풀려진다)
    b = bootstrap(d2, rng, 500)
    rows.append(dict(구분="(민감도) 원래 정의 C, 전체", 건수=len(d2), 몰림계수=round(slope(d2), 1), 신뢰구간_하=round(float(np.nanpercentile(b, 2.5)), 1),
                     신뢰구간_상=round(float(np.nanpercentile(b, 97.5)), 1), 구간이0을포함="예" if np.nanpercentile(b, 2.5) <= 0 <= np.nanpercentile(b, 97.5) else "아니오"))
    t_b = pd.DataFrame(rows)
    t_b.to_csv(TAB / "03_회귀_몰림계수.csv", index=False, encoding="utf-8-sig")

    # (e) 반사실: 몰린 날(C>=0.9)이 같은 이벤트의 분산 날(C<0.6) 중앙값만큼 나눴다면
    beta = slope(df)
    rows = []
    for ev, g in df.groupby("이벤트"):
        high, low = g[g["몰림구분"] == "몰림(C>=0.9)"], g[g["몰림구분"] == "분산(C<0.6)"]
        if len(high) < 5 or len(low) < 5:
            rows.append(dict(이벤트=ev, 몰린날수=len(high), 분산날수=len(low), 비고="한쪽 표본이 5건 미만이라 계산하지 않음"))
            continue
        target = float(low["몰림"].median())
        red = beta * (high["몰림"] - target)
        rows.append(dict(이벤트=ev, 몰린날수=len(high), 분산날수=len(low), 분산목표_몰림=round(target, 2), 몰린날_몰림_중앙=round(float(high["몰림"].median()), 2),
                         오버슈트_예상감소_중앙=round(float(red.median()), 1), 오버슈트_예상감소_최대=round(float(red.max()), 1), 비고=""))
    t_e = pd.DataFrame(rows)
    t_e.to_csv(TAB / "04_반사실_예상감소.csv", index=False, encoding="utf-8-sig")

    # 그림
    n_ev = df["이벤트"].nunique()
    fig, ax = plt.subplots(1, n_ev, figsize=(4.2 * n_ev, 4), sharey=True)
    ax = np.atleast_1d(ax)
    for a, (ev, g) in zip(ax, df.groupby("이벤트")):
        a.scatter(g["몰림"], g["오버슈트"], s=14, alpha=.6)
        if len(g) > 5:
            m, c = np.polyfit(g["몰림"], g["오버슈트"], 1)
            xs = np.array([g["몰림"].min(), g["몰림"].max()])
            a.plot(xs, m * xs + c, "r-", lw=1.2)
        a.axhline(0, color="gray", lw=.6)
        a.set(title=f"{ev} (n={len(g)})", xlabel="몰림 정도 C(1=한 슬롯에 몰림)")
    ax[0].set_ylabel("오버슈트(램프 최대 - 안정 수준)")
    fig.tight_layout()
    fig.savefig(FIG / "01_몰림_vs_오버슈트.png", dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.errorbar(range(len(t_b)), t_b["몰림계수"], yerr=[t_b["몰림계수"] - t_b["신뢰구간_하"], t_b["신뢰구간_상"] - t_b["몰림계수"]], fmt="o", capsize=4)
    ax.axhline(0, color="r", ls=":", lw=1)
    ax.set_xticks(range(len(t_b)), [s.replace("이벤트: ", "") for s in t_b["구분"]], rotation=20, ha="right")
    ax.set(title="몰림 계수와 95% 신뢰구간(양수 = 몰릴수록 오버슈트 큼)", ylabel="오버슈트 증가량(몰림 1 증가당)")
    fig.tight_layout()
    fig.savefig(FIG / "02_몰림계수_신뢰구간.png", dpi=110)
    plt.close(fig)

    def md(d):
        c = list(d.columns)
        return "\n".join(["| " + " | ".join(c) + " |", "|" + "---|" * len(c)] + ["| " + " | ".join(str(v) for v in r) + " |" for _, r in d.iterrows()])

    L = ["# 재가동 분산 자연 실험 - 결과 안내 (자동 생성)", "",
         f"- 정상 가동일 {int(normal.sum())}일에서 재가동 이벤트 {len(df)}건(이벤트별 {df.groupby('이벤트').size().to_dict()}). 오버슈트 O = 램프 구간 최대 - 안정 수준, 몰림 C = 한 슬롯 최대 상승 / 총 상승.", "",
         "## 몰림 정도별 오버슈트와 상한 초과 발생률", md(t_a), "", "## 회귀(몰림 계수와 95% 신뢰구간)", md(t_b), "", "## 반사실: 몰린 날이 분산했다면", md(t_e), "",
         "## 주의", "- 관찰이지 실험이 아니다. 분산해서 켠 날은 그날 운영 사정이 달랐을 수 있다. 직전 수준, 안정 수준, 기온, 분기를 통제했지만 통제 못 한 요인이 남는다.",
         "- 표본이 작고 복제일이 섞여 있다. 복제 대표일만 쓴 결과를 같이 본다. 신뢰구간이 0을 포함하면 효과가 있다고 말하지 않는다."]
    (OUT / "README_결과.md").write_text("\n".join(L), encoding="utf-8")
    print(md(t_a))
    print(md(t_b))
    print(md(t_e))
    print(f"-> {OUT}")


if __name__ == "__main__":
    test() if "--test" in sys.argv else main()
