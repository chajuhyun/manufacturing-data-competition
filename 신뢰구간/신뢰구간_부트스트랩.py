"""예측 성능의 신뢰구간(부트스트랩) - 모델 간 차이가 우연인지, 지표를 얼마나 믿을 수 있는지 본다

입력: 팀원 ML 파이프라인의 결과 `ML/models/test_predictions.csv.gz`(06), `ML/alarm/test_alarms.csv.gz`(07). 테스트 구간 8/1~9/14(45일, 복제 없음)만 쓴다.
방법: 날짜를 단위로 다시 뽑는다(같은 날의 15분 슬롯은 서로 독립이 아니므로 슬롯 단위로 뽑지 않는다).
      기본은 7일 블록 부트스트랩(이웃한 날의 상관을 보존, 보수적)이고, 비교용으로 날짜 단위(블록 1일)도 같이 낸다. 뽑는 횟수 2,000.
      같은 뽑기에서 모든 모델을 동시에 계산하므로(짝지은 부트스트랩) '모델 A - 모델 B'의 차이 구간이 가능하다.
지표: MAE, 피크(179 이상) 구간 MAE, F1, 재현율, 정밀도(06의 경보 기준), 높은 피크(194 이상) 탐지율(07의 경보).
사용: python 신뢰구간_부트스트랩.py          출력: 신뢰구간_결과/표, 그림, README_결과.md
      python 신뢰구간_부트스트랩.py --test   (합성 데이터로 구간이 맞는지 확인)

한계: 날짜가 45개뿐이라 구간 자체가 넓고 불안정하다(블록 7일이면 독립 블록은 약 6개). 가정 없이 날짜 구조만 반영한 것이며 계절(분포 이동)의 영향은 구간에 들어 있지 않다.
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
ML = HERE.parent / "ML"
OUT, FIG, TAB = HERE / "신뢰구간_결과", HERE / "신뢰구간_결과" / "그림", HERE / "신뢰구간_결과" / "표"
for p_ in (OUT, FIG, TAB):
    p_.mkdir(parents=True, exist_ok=True)

B, BLOCK, SEED = 2000, 7, 0
HZ = [1, 2, 4, 8, 16, 32, 48, 64, 96]
HZ_LAB = {1: "15분", 2: "30분", 4: "1시간", 8: "2시간", 16: "4시간", 32: "8시간", 48: "12시간", 64: "16시간", 96: "24시간"}
MODELS = ["베이스라인(1주 전)", "참고선(직전 값)", "단순 보정값", "시계열회귀 생산량 제외", "시계열회귀 생산량 포함", "RF 생산량 제외", "RF 생산량 포함", "LGBM 생산량 제외", "LGBM 생산량 포함"]
HIGH = 194
ALARMS = ["LGBM 예상값 경보 생산량 포함", "LGBM 상한값 경보 생산량 포함", "LGBM 상한값 경보(피크 가중) 생산량 포함"]


def weights(n, block, b, rng):
    """날짜 n개를 길이 block의 블록 단위로 복원추출한 횟수 행렬(b x n). 각 행의 합은 n"""
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(b, nb))
    w = np.zeros((b, n))
    for i in range(b):
        idx = (starts[i][:, None] + np.arange(block)).ravel()[:n]
        w[i] = np.bincount(idx, minlength=n)
    return w


def ci(x, lo=2.5, hi=97.5):
    return float(np.nanpercentile(x, lo)), float(np.nanpercentile(x, hi))


def day_matrix(df, cols_fn, days):
    """날짜별 합계 행렬(날짜 x 열). cols_fn(df)는 합산할 열들의 DataFrame을 반환"""
    c = cols_fn(df)
    c["day"] = df["target_date"].values
    return c.groupby("day").sum().reindex(days).fillna(0.0)


def test():
    rng = np.random.default_rng(1)
    w = weights(45, 7, 200, rng)
    assert np.allclose(w.sum(axis=1), 45) and w.shape == (200, 45)          # 각 뽑기가 날짜 45개를 채운다
    s = np.full((45, 2), [3.0, 1.0])                                         # 날마다 오차 합 3, 개수 1 -> MAE는 항상 3
    t = w @ s
    mae = t[:, 0] / t[:, 1]
    assert np.allclose(mae, 3.0)                                             # 상수 데이터면 구간 폭이 0
    s = np.c_[rng.normal(5, 1, 45), np.ones(45)]
    est = s[:, 0].sum() / 45
    t = weights(45, 1, 2000, rng) @ s
    lo, hi = ci(t[:, 0] / t[:, 1])
    assert lo < est < hi and (hi - lo) < 1.0                                 # 점추정이 구간 안, 구간이 상식적인 폭
    print("자체 검증 3/3 PASS")


def main():
    pred = pd.read_csv(ML / "models" / "test_predictions.csv.gz", parse_dates=["target_time", "target_date"])
    alm = pd.read_csv(ML / "alarm" / "test_alarms.csv.gz", parse_dates=["target_time", "target_date"])
    days = np.sort(pred["target_date"].unique())
    n = len(days)
    print(f"테스트 {n}일, 슬롯×거리 {len(pred):,}줄. 블록 {BLOCK}일 부트스트랩 {B}회")
    rng = np.random.default_rng(SEED)
    Wb, Wi = weights(n, BLOCK, B, rng), weights(n, 1, B, rng)

    # ---------- 수치 지표: 모델 x 예측 거리 ----------
    rows, diff_rows, f1_rows = [], [], []
    boot_mae = {}                                   # (거리, 모델) -> 블록 부트스트랩 MAE 분포(차이 계산용)
    for h in HZ:
        d = pred[pred["horizon"] == h]
        peak = d["peak"].to_numpy() == 1
        cols = {}
        for m in MODELS:
            err = (d["power"] - d[m]).abs()
            lab = d[f"{m} 경보"].to_numpy() == 1
            cols[m] = pd.DataFrame({"abs": err.values, "n": 1.0, "pabs": np.where(peak, err.values, 0.0), "pn": peak.astype(float),
                                    "tp": (lab & peak).astype(float), "fp": (lab & ~peak).astype(float), "fn": (~lab & peak).astype(float)})
            S = day_matrix(d, lambda x, c=cols[m]: c.copy(), days).to_numpy()
            for tag, W in (("블록7일", Wb), ("날짜", Wi)):
                T = W @ S
                mae = T[:, 0] / T[:, 1]
                pmae = T[:, 2] / np.where(T[:, 3] > 0, T[:, 3], np.nan)
                prec = T[:, 4] / np.where(T[:, 4] + T[:, 5] > 0, T[:, 4] + T[:, 5], np.nan)
                rec = T[:, 4] / np.where(T[:, 4] + T[:, 6] > 0, T[:, 4] + T[:, 6], np.nan)
                f1 = 2 * T[:, 4] / np.where(2 * T[:, 4] + T[:, 5] + T[:, 6] > 0, 2 * T[:, 4] + T[:, 5] + T[:, 6], np.nan)
                tot = S.sum(axis=0)
                pt = dict(mae=tot[0] / tot[1], pmae=tot[2] / tot[3], prec=tot[4] / (tot[4] + tot[5]), rec=tot[4] / (tot[4] + tot[6]), f1=2 * tot[4] / (2 * tot[4] + tot[5] + tot[6]))
                if tag == "블록7일":
                    boot_mae[(h, m)] = mae
                    rows.append(dict(예측거리=HZ_LAB[h], 모델=m, MAE=pt["mae"], MAE_하=ci(mae)[0], MAE_상=ci(mae)[1], 피크MAE=pt["pmae"], 피크MAE_하=ci(pmae)[0], 피크MAE_상=ci(pmae)[1]))
                    f1_rows.append(dict(예측거리=HZ_LAB[h], 모델=m, F1=pt["f1"], F1_하=ci(f1)[0], F1_상=ci(f1)[1], 재현율=pt["rec"], 재현율_하=ci(rec)[0], 재현율_상=ci(rec)[1],
                                        정밀도=pt["prec"], 정밀도_하=ci(prec)[0], 정밀도_상=ci(prec)[1]))
                else:
                    rows[-1].update({"MAE_하(날짜단위)": ci(mae)[0], "MAE_상(날짜단위)": ci(mae)[1]})
    t1 = pd.DataFrame(rows)
    t1.to_csv(TAB / "T1_MAE_신뢰구간.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(f1_rows).to_csv(TAB / "T3_F1_재현율_정밀도_신뢰구간.csv", index=False, encoding="utf-8-sig")

    # ---------- 모델 간 차이(짝지은 부트스트랩): LGBM 생산량 포함 - 다른 모델 ----------
    ref = "LGBM 생산량 포함"
    for h in HZ:
        for m in MODELS:
            if m == ref:
                continue
            dm = boot_mae[(h, ref)] - boot_mae[(h, m)]
            lo, hi = ci(dm)
            pt = t1[(t1["예측거리"] == HZ_LAB[h]) & (t1["모델"] == ref)]["MAE"].iloc[0] - t1[(t1["예측거리"] == HZ_LAB[h]) & (t1["모델"] == m)]["MAE"].iloc[0]
            diff_rows.append(dict(예측거리=HZ_LAB[h], 비교모델=m, MAE차이_LGBM포함_빼기_비교=pt, 하=lo, 상=hi, 구간이0을포함="예" if lo <= 0 <= hi else "아니오",
                                  LGBM이_더_낮을_확률=float((dm < 0).mean())))
    t2 = pd.DataFrame(diff_rows)
    t2.to_csv(TAB / "T2_MAE차이_신뢰구간.csv", index=False, encoding="utf-8-sig")

    # ---------- 경보: 높은 피크(194 이상) 탐지율과 F1 ----------
    arows, adiff = [], []
    boot_det = {}
    for h in HZ:
        d = alm[alm["horizon"] == h]
        hp = (d["power"].to_numpy() >= HIGH)
        peak = d["peak"].to_numpy() == 1
        for m in ALARMS:
            lab = d[m].to_numpy() == 1
            S = day_matrix(d, lambda x: pd.DataFrame({"hp": hp.astype(float), "hd": (hp & lab).astype(float), "tp": (lab & peak).astype(float),
                                                      "fp": (lab & ~peak).astype(float), "fn": (~lab & peak).astype(float)}), days).to_numpy()
            T = Wb @ S
            det = T[:, 1] / np.where(T[:, 0] > 0, T[:, 0], np.nan)
            f1 = 2 * T[:, 2] / np.where(2 * T[:, 2] + T[:, 3] + T[:, 4] > 0, 2 * T[:, 2] + T[:, 3] + T[:, 4], np.nan)
            boot_det[(h, m)] = det
            tot = S.sum(axis=0)
            arows.append(dict(예측거리=HZ_LAB[h], 경보=m, 높은피크수=int(tot[0]), 탐지율=tot[1] / tot[0], 탐지율_하=ci(det)[0], 탐지율_상=ci(det)[1],
                              F1=2 * tot[2] / (2 * tot[2] + tot[3] + tot[4]), F1_하=ci(f1)[0], F1_상=ci(f1)[1]))
        a, b = ALARMS[2], ALARMS[0]
        dd = boot_det[(h, a)] - boot_det[(h, b)]
        pt = [r for r in arows if r["예측거리"] == HZ_LAB[h] and r["경보"] == a][0]["탐지율"] - [r for r in arows if r["예측거리"] == HZ_LAB[h] and r["경보"] == b][0]["탐지율"]
        adiff.append(dict(예측거리=HZ_LAB[h], 비교="상한값(피크 가중) - 예상값", 탐지율차이=pt, 하=ci(dd)[0], 상=ci(dd)[1], 구간이0을포함="예" if ci(dd)[0] <= 0 <= ci(dd)[1] else "아니오"))
    t4 = pd.DataFrame(arows)
    t4.to_csv(TAB / "T4_경보_탐지율_신뢰구간.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(adiff).to_csv(TAB / "T5_경보_탐지율_차이.csv", index=False, encoding="utf-8-sig")

    # ---------- 경보 리드타임: 높은 피크마다 '가장 이르게 몇 시간 전에 경보가 울렸나' (07의 정의와 같음) ----------
    hpd = alm[alm["power"] >= HIGH].copy()
    lrows = []
    lead_boot = {}
    for m in ALARMS:
        x = hpd.assign(h_hr=hpd["horizon"] / 4).assign(l=lambda q: q["h_hr"].where(q[m] == 1)).groupby("target_time").agg(lead=("l", "max"), day=("target_date", "first"))
        x["lead"] = x["lead"].fillna(0.0)
        S = pd.DataFrame({"n": 1.0, "g1": (x["lead"] >= 1).astype(float), "g4": (x["lead"] >= 4).astype(float), "g24": (x["lead"] >= 24).astype(float)}, index=x.index)
        S = S.groupby(x["day"].values).sum().reindex(days).fillna(0.0).to_numpy()
        T = Wb @ S
        tot = S.sum(axis=0)
        for k, lab in ((1, "1시간 이상 전"), (2, "4시간 이상 전"), (3, "하루 전(24시간)")):
            v = T[:, k] / np.where(T[:, 0] > 0, T[:, 0], np.nan)
            lead_boot[(m, lab)] = v
            lrows.append(dict(경보=m, 기준=lab, 높은피크수=int(tot[0]), 탐지율=tot[k] / tot[0], 하=ci(v)[0], 상=ci(v)[1]))
    t6 = pd.DataFrame(lrows)
    t6.to_csv(TAB / "T6_경보_리드타임_신뢰구간.csv", index=False, encoding="utf-8-sig")
    drows = []
    for lab in ("1시간 이상 전", "4시간 이상 전", "하루 전(24시간)"):
        dd = lead_boot[(ALARMS[2], lab)] - lead_boot[(ALARMS[0], lab)]
        pt = t6[(t6["경보"] == ALARMS[2]) & (t6["기준"] == lab)]["탐지율"].iloc[0] - t6[(t6["경보"] == ALARMS[0]) & (t6["기준"] == lab)]["탐지율"].iloc[0]
        drows.append(dict(기준=lab, 탐지율차이=pt, 하=ci(dd)[0], 상=ci(dd)[1], 구간이0을포함="예" if ci(dd)[0] <= 0 <= ci(dd)[1] else "아니오"))
    pd.DataFrame(drows).to_csv(TAB / "T7_경보_리드타임_차이.csv", index=False, encoding="utf-8-sig")
    print(t6.round(3).to_string(index=False))
    print(pd.DataFrame(drows).round(3).to_string(index=False))

    # ---------- 그림 ----------
    x = np.arange(len(HZ))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for m, c in (("베이스라인(1주 전)", "#7F7F7F"), ("단순 보정값", "#8172B3"), ("시계열회귀 생산량 포함", "#DA8BC3"), ("RF 생산량 포함", "#DD8452"), ("LGBM 생산량 포함", "#C44E52")):
        g = t1[t1["모델"] == m].set_index("예측거리").loc[[HZ_LAB[h] for h in HZ]]
        ax[0].plot(x, g["MAE"], "o-", color=c, label=m)
        ax[0].fill_between(x, g["MAE_하"], g["MAE_상"], color=c, alpha=.18)
    ax[0].set_xticks(x, [HZ_LAB[h] for h in HZ])
    ax[0].set(title="예측 거리별 MAE와 95% 신뢰구간(7일 블록)", xlabel="예측 거리", ylabel="MAE")
    ax[0].legend(fontsize=8)
    for m, c in (("베이스라인(1주 전)", "#7F7F7F"), ("단순 보정값", "#8172B3"), ("시계열회귀 생산량 포함", "#DA8BC3"), ("RF 생산량 포함", "#DD8452"), ("LGBM 생산량 제외", "#4C72B0")):
        g = t2[t2["비교모델"] == m].set_index("예측거리").loc[[HZ_LAB[h] for h in HZ]]
        ax[1].plot(x, g["MAE차이_LGBM포함_빼기_비교"], "o-", color=c, label=f"vs {m}")
        ax[1].fill_between(x, g["하"], g["상"], color=c, alpha=.15)
    ax[1].axhline(0, color="k", lw=.8)
    ax[1].set_xticks(x, [HZ_LAB[h] for h in HZ])
    ax[1].set(title="LGBM(생산량 포함) MAE - 비교 모델 MAE(음수 = LGBM이 더 좋음)", xlabel="예측 거리", ylabel="MAE 차이")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "01_MAE_신뢰구간과_모델차이.png", dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for m, c in zip(ALARMS, ("#7F7F7F", "#4C72B0", "#C44E52")):
        g = t4[t4["경보"] == m].set_index("예측거리").loc[[HZ_LAB[h] for h in HZ]]
        ax.plot(x, g["탐지율"], "o-", color=c, label=m.replace(" 생산량 포함", ""))
        ax.fill_between(x, g["탐지율_하"], g["탐지율_상"], color=c, alpha=.18)
    ax.set_xticks(x, [HZ_LAB[h] for h in HZ])
    ax.set(title="높은 피크(194 이상) 탐지율과 95% 신뢰구간(7일 블록)", xlabel="예측 거리", ylabel="탐지율", ylim=(0, 1.05))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "02_높은피크_탐지율_신뢰구간.png", dpi=110)
    plt.close(fig)

    def md(df, digits=2):
        c = list(df.columns)
        return "\n".join(["| " + " | ".join(c) + " |", "|" + "---|" * len(c)] + ["| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in r) + " |" for _, r in df.iterrows()])

    sel = t1[t1["모델"].isin(["베이스라인(1주 전)", "시계열회귀 생산량 포함", "RF 생산량 포함", "LGBM 생산량 제외", "LGBM 생산량 포함"]) & t1["예측거리"].isin(["15분", "1시간", "4시간", "24시간"])][["예측거리", "모델", "MAE", "MAE_하", "MAE_상"]]
    L = ["# 예측 성능 신뢰구간 (자동 생성)", "", f"- 테스트 {n}일(8/1~9/14), 7일 블록 부트스트랩 {B}회. 날짜 단위(블록 1일) 구간은 T1에 같이 있다.", "",
         "## MAE 신뢰구간(발췌)", md(sel), "", "## LGBM(생산량 포함) - 다른 모델의 MAE 차이(구간이 0을 포함하면 차이가 불확실)", md(t2[t2["비교모델"].isin(["시계열회귀 생산량 포함", "RF 생산량 포함", "LGBM 생산량 제외", "단순 보정값"])][["예측거리", "비교모델", "MAE차이_LGBM포함_빼기_비교", "하", "상", "구간이0을포함"]]), "",
         "## 경보의 높은 피크 탐지율 차이(상한값 피크 가중 - 예상값)", md(pd.DataFrame(adiff)), "",
         "## 주의", "- 날짜가 45개뿐이라 구간이 넓고 불안정하다. 계절(분포 이동)의 영향은 구간에 들어 있지 않다."]
    (OUT / "README_결과.md").write_text("\n".join(L), encoding="utf-8")
    print(md(sel))
    print(md(t2[t2["비교모델"].isin(["시계열회귀 생산량 포함", "RF 생산량 포함", "LGBM 생산량 제외", "단순 보정값", "베이스라인(1주 전)"]) & t2["예측거리"].isin(["15분", "1시간", "4시간", "24시간"])][["예측거리", "비교모델", "MAE차이_LGBM포함_빼기_비교", "하", "상", "구간이0을포함"]]))
    print(md(pd.DataFrame(adiff)))
    print(f"-> {OUT}")


if __name__ == "__main__":
    test() if "--test" in sys.argv else main()
