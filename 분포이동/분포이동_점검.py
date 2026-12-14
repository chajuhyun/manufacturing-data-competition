"""학습(1~6월)·검증(7월)·테스트(8/1~9/14)의 분포 차이 점검 (분포 이동)
질문: 테스트 성능이 학습 때와 같은 조건에서 나온 것인가? 계절 때문에 입력·정답의 분포가 달라졌나?
방법: 15분 전(horizon=1) 줄 = 목표 슬롯 하나당 한 줄로 구간별 분포 비교 + 학습 대 테스트를 구분하는 분류기(AUC) + 기온 구간별 피크 비율
출력: 분포이동_결과/*.csv, README_결과.md, 그림
복제(is_dup) 줄은 제외한다.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
H = Path(__file__).resolve().parent; OUT = H / "분포이동_결과"; OUT.mkdir(exist_ok=True)
F = H.parent / "ML" / "features" / "features_unified.csv.gz"
PEAK = 179

def ks(a, b):
    """두 표본의 KS 통계량(누적분포 최대 차이)"""
    a, b = np.sort(a), np.sort(b); g = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, g, "right") / len(a) - np.searchsorted(b, g, "right") / len(b)).max())

def test():
    r = np.random.default_rng(0); x = r.normal(size=2000)
    assert ks(x, x) == 0 and ks(x, x + 5) > 0.95 and ks(x, r.normal(size=2000)) < 0.1
    print("자체 검증 PASS")

def main():
    d = pd.read_csv(F, usecols=["target_time", "power", "split", "is_dup", "horizon", "temp_now", "prod", "day_type_target", "t_hour", "t_month"], parse_dates=["target_time"])
    d = d[(d["horizon"] == 1) & (d["is_dup"] == 0)].copy()
    print(d["split"].value_counts().to_dict())
    d["peak"] = d["power"] >= PEAK; d["날짜"] = d["target_time"].dt.date
    sp = [s for s in ["train", "valid", "test"] if s in set(d["split"])]
    # ---- T1 구간별 분포 요약 ----
    rows = []
    for s in sp:
        g = d[d["split"] == s]; dm = g.groupby("날짜").agg(mx=("power", "max"), tmax=("temp_now", "max"))
        rows.append(dict(구간=s, 날짜수=g["날짜"].nunique(), 슬롯수=len(g), 전력_평균=g["power"].mean(), 전력_p95=g["power"].quantile(.95), 전력_최대=g["power"].max(),
                         피크비율=g["peak"].mean(), 기온_평균=g["temp_now"].mean(), 기온_일최고_평균=dm["tmax"].mean(), 기온25이상_날비율=(dm["tmax"] >= 25).mean(),
                         생산량_평균=g["prod"].mean()))
    t1 = pd.DataFrame(rows); t1.to_csv(OUT / "T1_구간별_분포.csv", index=False, encoding="utf-8-sig")
    print(t1.round(3).to_string(index=False))
    # ---- T2 학습 대 테스트 KS ----
    tr, te = d[d["split"] == "train"], d[d["split"] == "test"]
    t2 = pd.DataFrame([dict(변수=c, 학습_평균=tr[c].mean(), 테스트_평균=te[c].mean(), KS=ks(tr[c].dropna().to_numpy(float), te[c].dropna().to_numpy(float)),
                            테스트가_학습범위밖_비율=float(((te[c] < tr[c].min()) | (te[c] > tr[c].max())).mean())) for c in ["power", "temp_now", "prod"]])
    t2.to_csv(OUT / "T2_학습vs테스트_KS.csv", index=False, encoding="utf-8-sig"); print(t2.round(3).to_string(index=False))
    # ---- T3 기온 구간별 피크 비율(학습 대 테스트): 관계가 유지되는가 ----
    bins = [-50, 15, 20, 25, 28, 50]; labs = ["<15", "15~20", "20~25", "25~28", "28+"]
    d["기온구간"] = pd.cut(d["temp_now"], bins, labels=labs, right=False)
    rows = []
    for lab in labs:
        r = dict(기온구간=lab)
        for s, nm in (("train", "학습"), ("valid", "검증"), ("test", "테스트")):
            g = d[(d["split"] == s) & (d["기온구간"] == lab)]
            r[f"{nm}_슬롯"] = len(g); r[f"{nm}_피크비율"] = g["peak"].mean() if len(g) else np.nan
        rows.append(r)
    t3 = pd.DataFrame(rows); t3.to_csv(OUT / "T3_기온구간별_피크비율.csv", index=False, encoding="utf-8-sig"); print(t3.round(3).to_string(index=False))
    # ---- T4 학습 대 테스트 분류기(AUC): 입력만으로 두 구간이 얼마나 구분되나 ----
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    X = pd.concat([tr, te]); y = np.r_[np.zeros(len(tr)), np.ones(len(te))]
    feats = ["temp_now", "prod", "t_hour"]
    oof = np.zeros(len(X)); grp = X["날짜"].astype(str).to_numpy()
    for a, b in GroupKFold(5).split(X, y, grp):
        m = lgb.LGBMClassifier(n_estimators=100, learning_rate=.05, num_leaves=15, verbose=-1).fit(X.iloc[a][feats], y[a]); oof[b] = m.predict_proba(X.iloc[b][feats])[:, 1]
    auc = roc_auc_score(y, oof)
    imp = pd.Series(lgb.LGBMClassifier(n_estimators=100, learning_rate=.05, num_leaves=15, verbose=-1).fit(X[feats], y).feature_importances_, feats)
    pd.DataFrame({"AUC": [auc]}).to_csv(OUT / "T4_구분분류기_AUC.csv", index=False); print("학습/테스트 구분 AUC(날짜 단위 교차검증) =", round(auc, 3), imp.to_dict())
    # ---- 그림 ----
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for s, nm, c in (("train", "학습(1~6월)", "#4C72B0"), ("valid", "검증(7월)", "#55A868"), ("test", "테스트(8~9월)", "#C44E52")):
        g = d[d["split"] == s]
        ax[0].hist(g["temp_now"].dropna(), bins=30, density=True, alpha=.45, label=nm, color=c)
        ax[1].hist(g["power"].dropna(), bins=40, density=True, alpha=.45, label=nm, color=c)
    ax[0].set_title("기온 분포"); ax[1].set_title("전력(15분 최대수요) 분포"); ax[0].legend()
    x = np.arange(len(labs)); w = .27
    for i, (nm, c) in enumerate((("학습", "#4C72B0"), ("검증", "#55A868"), ("테스트", "#C44E52"))):
        ax[2].bar(x + (i - 1) * w, t3[f"{nm}_피크비율"].fillna(0) * 100, w, label=nm, color=c)
    ax[2].set_xticks(x, labs); ax[2].set_title("기온 구간별 피크(179 이상) 비율(%)"); ax[2].legend()
    plt.tight_layout(); plt.savefig(OUT / "01_분포이동.png", dpi=130)
    (OUT / "README_결과.md").write_text("# 분포 이동 점검 (자동 생성)\n\n## 구간별 분포\n" + t1.round(3).to_csv(index=False) + "\n\n## 학습 대 테스트\n" + t2.round(3).to_csv(index=False)
        + "\n\n## 기온 구간별 피크 비율\n" + t3.round(3).to_csv(index=False) + f"\n\n구분 분류기 AUC = {auc:.3f}\n", encoding="utf-8")

if __name__ == "__main__":
    test() if "--test" in sys.argv else main()
