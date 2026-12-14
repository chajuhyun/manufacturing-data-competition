# -*- coding: utf-8 -*-
"""
06_models.py
모델 학습과 비교: 05에서 만든 통합 문제지로 모델을 학습하고, 예측 거리별 성능을 비교한다.

[비교하는 방법]
  베이스라인        1주 전 같은 시각 값을 그대로 예측값으로 (모든 예측 거리에 똑같이 쓸 수 있는 단순 방법)
  참고선            직전 값을 그대로 예측값으로 (가까운 거리에서만 강한 단순 방법)
  단순 보정값      1주 전 같은 시각 값 + (지금 값 - 지난주 같은 시각 값). 통합 모델의 '출발점'
  LightGBM 통합     예측 거리를 변수로 넣은 모델 하나로 15분~24시간을 모두 예측
                    - 생산량 포함 / 생산량 제외 두 버전
                    - 정답을 직접 맞히지 않고 '단순 보정값이 얼마나 틀릴지(잔차)'를 학습해 보정한다.
                      트리 모델은 '직전 값을 그대로 따라가는' 규칙을 잘 못 배워서, 출발점을 주고
                      차이만 배우게 하는 편이 짧은 예측 거리에서 훨씬 정확했다(검증 기간 비교).
                    - 오차 기준은 MAE(절댓값). 여름휴가처럼 드문 예외일에 크게 휘둘리지 않는다.
  시계열 회귀       전형적인 시계열 모형인 '회귀 + 자기회귀 오차(AR)' 모형. SARIMAX 계열(오차가 ARIMA인 회귀)이다.
  (GLS-AR)          전력 = 달력·운영 구간·1주 전 값으로 설명되는 부분 + 그 나머지(오차)가 직전 오차를 따라가는 부분
                    - 오차가 AR(2): 지금의 오차가 15분 전·30분 전 오차와 이어진다고 본다
                    - 예측: 회귀 부분 + '지금 오차'를 예측 거리만큼 앞으로 굴린 값
                    - 추정: 일반화 최소제곱(GLS)을 반복 적용(최대우도 대비 수십 배 빠르고 결과가 안정적)
                    - 대상 시각의 기온은 미리 알 수 없어 넣지 않는다. 생산량 포함 / 제외 두 버전
  랜덤 포레스트     LightGBM과 같은 변수·같은 출발점(잔차 학습)·같은 복제 가중치로 학습한 비교 모델
                    - 생산량 포함 / 생산량 제외 두 버전
                    - 트리를 독립적으로 여러 개 만들어 평균내는 방식(LightGBM은 트리를 순서대로 쌓아 오차를 줄여 감)

[무엇을 예측하나]
  회귀: 15분 최대수요전력 값
  분류: 피크 여부(학습 기간 상위 5%, 179 이상).
        회귀 예측값이 '경보 기준'을 넘으면 피크로 판정한다. 경보 기준은 검증 기간(7월)에서
        F1이 가장 크게 나오는 값으로 정한다(예측값은 실제보다 낮게 나오는 경향이 있어 179보다 낮게 잡힘).

[학습·검증·테스트 나누기]
  테스트   : 예측 대상이 8/1~9/14 (복제가 없는 기간). 마지막 평가에만 사용.
  검증     : 예측 대상이 7/1~7/31. 학습을 언제 멈출지(트리 개수)와 분류 임계값을 정하는 데 사용.
  학습     : 예측 대상이 1/1~6/30. 단, 검증 기간 날짜와 '같은 복제 그룹'인 날은 빼서
             같은 전력 곡선이 학습과 검증에 동시에 들어가지 않게 한다(묶음 검증).
  최종 모델: 정해진 트리 개수로 1/1~7/31 전체를 다시 학습해 테스트에 적용.

실행(터미널):  python 06_models.py --features features --prep prep --out models
실행(Jupyter): %run 06_models.py --features features --prep prep --out models
필요 라이브러리: lightgbm, scikit-learn, statsmodels (Jupyter: %pip install lightgbm statsmodels)
"""
import argparse
import json
import os
import time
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
import lightgbm as lgb
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

warnings.filterwarnings("ignore")
PAL = {"베이스라인(1주 전)": "#7F7F7F", "참고선(직전 값)": "#BBBBBB", "단순 보정값": "#8172B3",
       "RF 생산량 제외": "#55A868", "RF 생산량 포함": "#DD8452",
       "시계열회귀 생산량 제외": "#937860", "시계열회귀 생산량 포함": "#DA8BC3",
       "LGBM 생산량 제외": "#4C72B0", "LGBM 생산량 포함": "#C44E52"}
OUT = "models"
SEED = 42
VAL_START, TEST_START = pd.Timestamp("2021-07-01"), pd.Timestamp("2021-08-01")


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


def section(title):
    print("\n" + "=" * 76 + f"\n{title}\n" + "=" * 76)


# ------------------------------------------------------------------
# 평가 지표
#   MAE        : 평균적으로 몇만큼 틀리는가 (작을수록 좋음)
#   RMSE       : 크게 틀린 경우를 더 무겁게 본 오차 (작을수록 좋음)
#   피크 MAE   : 실제 피크(179 이상) 구간에서만 계산한 MAE. 요금에 직결되는 구간의 정확도
#   F1         : 피크를 잘 잡으면서(재현율) 헛경보도 적은가(정밀도)를 함께 본 점수 (평가표 지정)
#   재현율     : 실제 피크 중 맞힌 비율. 놓친 피크(FN)가 많으면 낮아진다
#   정밀도     : 피크라고 경보한 것 중 실제 피크 비율. 헛경보(FP)가 많으면 낮아진다
#   PR-AUC     : 경보 기준을 바꿔 가며 본 재현율·정밀도의 종합 점수 (피크가 드물 때 적합)
# ------------------------------------------------------------------
def metrics(y, pred, peak, score=None, label=None, thr=179.0):
    out = {"MAE": np.mean(np.abs(y - pred)), "RMSE": np.sqrt(np.mean((y - pred) ** 2))}
    m = peak == 1
    out["피크 MAE"] = np.mean(np.abs(y[m] - pred[m])) if m.any() else np.nan
    lab = (pred >= thr).astype(int) if label is None else label
    out["F1"] = f1_score(peak, lab, zero_division=0)
    out["재현율"] = recall_score(peak, lab, zero_division=0)
    out["정밀도"] = precision_score(peak, lab, zero_division=0)
    s = pred if score is None else score
    out["PR-AUC"] = average_precision_score(peak, s) if peak.sum() else np.nan
    return out


def by_horizon(df, pred_col, score_col=None, label_col=None, thr=179.0):
    rows = {}
    for h, g in df.groupby("horizon"):
        g = g[g[pred_col].notna()]
        if g.empty:                       # 예측값이 없는 예측 거리는 건너뜀
            continue
        rows[h] = metrics(g["power"].values, g[pred_col].values, g["peak"].values,
                          None if score_col is None else g[score_col].values,
                          None if label_col is None else g[label_col].values, thr)
    return pd.DataFrame(rows).T


# ------------------------------------------------------------------
# LightGBM
# ------------------------------------------------------------------
# deterministic + force_row_wise: 여러 CPU로 나눠 계산해도 항상 같은 순서로 계산해 같은 결과를 낸다(재현성)
LGB_PARAMS = dict(objective="l1", learning_rate=0.03, num_leaves=63, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=SEED,
                  n_jobs=-1, verbose=-1, deterministic=True, force_row_wise=True)


def anchor(x, fallback):
    """통합 모델의 출발점: 1주 전 같은 시각 + 오늘의 차이. 없으면 직전 값 -> 1주 전 값 -> 학습 중앙값 순으로 대체."""
    return x["anchor_1w_adjusted"].fillna(x["p_now"]).fillna(x["lag_1w_same_slot"]).fillna(fallback)


def fit_lgb(Xtr, rtr, wtr, Xva, rva, Xall, rall, wall):
    """잔차(정답 - 출발점)를 학습한다. 검증 기간으로 트리 개수를 정한 뒤 1~7월 전체로 다시 학습.
    w: 복제 가중치. 같은 전력 곡선이 n일에 복사돼 있으면 그 날들은 각각 1/n만큼만 반영."""
    m = lgb.LGBMRegressor(n_estimators=3000, **LGB_PARAMS)
    m.fit(Xtr, rtr, sample_weight=wtr, eval_set=[(Xva, rva)], eval_metric="l1",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    best = m.best_iteration_ or 100
    final = lgb.LGBMRegressor(n_estimators=best, **LGB_PARAMS).fit(Xall, rall, sample_weight=wall)
    return m, final, best


RF_PARAMS = dict(n_estimators=100, max_depth=16, min_samples_leaf=20, max_features=0.5,
                 max_samples=0.2, random_state=SEED, n_jobs=-1)


def fit_rf(Xtr, rtr, wtr, Xall, rall, wall):
    """랜덤 포레스트: LightGBM과 같은 잔차를 학습. 트리 개수는 고정(100개)이라 검증용·최종용 두 번 학습한다.
    max_samples=0.2: 트리마다 학습 데이터의 20%만 뽑아 써서 학습 시간을 줄이고 트리끼리 다양성을 높인다."""
    m = RandomForestRegressor(**RF_PARAMS).fit(Xtr, rtr, sample_weight=wtr)
    final = RandomForestRegressor(**RF_PARAMS).fit(Xall, rall, sample_weight=wall)
    return m, final


# ------------------------------------------------------------------
# 시계열 회귀 (회귀 + AR(2) 오차, GLS 추정)
# ------------------------------------------------------------------
TS_BREAK = ["10:00", "12:00", "12:15", "12:30", "12:45", "15:00", "17:00", "17:15"]
TS_RESTART = ["10:15", "10:30", "13:00", "13:15", "15:15", "15:30", "17:30", "17:45"]


def ts_design(q, y, train_mask, with_prod):
    """대상 시각에 미리 알 수 있는 설명변수만으로 회귀 부분을 만든다."""
    hh = q["timestamp"].dt.strftime("%H:%M")
    hr = q["timestamp"].dt.hour
    E = pd.DataFrame(index=q.index)
    lag = y.shift(672)                                           # 1주 전 같은 시각
    E["lag_1w_missing"] = lag.isna().astype(int)
    slot_med = y[train_mask].groupby(q["slot"]).median()          # 1주 전 값이 없으면 학습 기간 같은 시각 중앙값
    E["lag_1w"] = lag.fillna(pd.Series(slot_med.reindex(q["slot"]).values, index=q.index))
    for k in range(1, 5):                                        # 하루 주기 모양(푸리에 항), 주말은 따로
        for f, fn in [("sin", np.sin), ("cos", np.cos)]:
            v = fn(2 * np.pi * k * q["slot"] / 96)
            E[f"{f}{k}"] = v
            E[f"{f}{k}_주말"] = v * q["is_weekend"]
    E["주말"] = q["is_weekend"]
    E["공휴일"] = q["holiday"]
    E["기동준비"] = hh.isin(["07:00", "07:15", "07:30", "07:45"]).astype(int)
    E["아침기동직후"] = hh.isin(["08:00", "08:15", "08:30", "08:45"]).astype(int)
    E["휴식"] = hh.isin(TS_BREAK).astype(int)
    E["재기동직후"] = hh.isin(TS_RESTART).astype(int)
    E["주간가동시간대"] = (hr.between(8, 17) & ~hh.isin(TS_BREAK)).astype(int)
    if with_prod:
        E["생산량_log"] = q["prod_log"].fillna(0)
        E["생산량_0"] = q["prod_zero"].fillna(1)
    return sm.add_constant(E)


def ts_fit(X, y, mask):
    """회귀 계수와 AR(2) 오차 계수를 반복 GLS로 함께 추정한다."""
    rows = mask & y.notna()
    model = sm.GLSAR(y[rows].values, X[rows].values, rho=2)
    res = model.iterative_fit(maxiter=10)
    return res.params, model.rho


def ts_forecast(X, y, beta, rho, o_idx, t_idx, h):
    """예측 = 대상 시각의 회귀 부분 + 기준 시각의 오차를 AR(2)로 h구간 앞으로 굴린 값."""
    reg = X.values @ beta
    e = (y.values - reg)
    e0 = np.nan_to_num(e)                                         # 오차를 모르면 0(회귀 부분만 사용)
    e1 = np.nan_to_num(np.r_[np.nan, e[:-1]])
    prev, cur = e1, e0                                            # (e_{o-1}, e_o)
    steps = {}
    for k in range(1, int(h.max()) + 1):
        nxt = rho[0] * cur + rho[1] * prev
        steps[k] = nxt
        prev, cur = cur, nxt
    err = np.array([steps[hh][oo] for hh, oo in zip(h, o_idx)])
    return reg[t_idx] + err


def best_alarm_threshold(y_peak, pred):
    """검증 기간에서 F1이 가장 큰 경보 기준(예측값 기준)을 찾는다. 테스트 정보는 쓰지 않는다."""
    grid = np.arange(140, 201, 1.0)
    f1s = [f1_score(y_peak, (pred >= g).astype(int), zero_division=0) for g in grid]
    return float(grid[int(np.argmax(f1s))])


# ------------------------------------------------------------------
def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--prep", default="prep")
    ap.add_argument("--out", default="models")
    args, _ = ap.parse_known_args()
    OUT = args.out
    for sub in ["figs", "tables", "saved"]:
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    set_korean_font()
    pd.set_option("display.width", 220)
    np.random.seed(SEED)

    lists = json.load(open(os.path.join(args.features, "feature_lists.json"), encoding="utf-8"))
    thr = lists["peak_threshold"]
    d = pd.read_csv(os.path.join(args.features, "features_unified.csv.gz"),
                    parse_dates=["origin_time", "target_time", "target_date"])
    d = d[d["target_ok"] == 1].reset_index(drop=True)

    # ---------------- 학습/검증/테스트 나누기 ----------------
    test = d[d["target_date"] >= TEST_START]
    val = d[(d["target_date"] >= VAL_START) & (d["target_date"] < TEST_START)]
    val_groups = set(val["dup_group"].unique())
    fit = d[(d["target_date"] < VAL_START) & ~d["dup_group"].isin(val_groups)]   # 묶음 검증
    full = d[d["target_date"] < TEST_START]
    # 복제 가중치: 같은 복제 그룹의 날짜 수로 나눈다
    n_days = d.groupby("dup_group")["target_date"].nunique()
    d["w"] = 1.0 / d["dup_group"].map(n_days)
    fit, full = d.loc[fit.index], d.loc[full.index]
    section("데이터 나누기")
    print(f"학습(1~6월, 검증과 같은 복제 그룹 제외) {len(fit):,}줄 / 검증(7월) {len(val):,}줄 / "
          f"최종 학습(1~7월) {len(full):,}줄 / 테스트(8/1~9/14) {len(test):,}줄")
    print(f"피크 기준 {thr:.0f}, 피크 비율: 학습 {full['peak'].mean():.1%}, 테스트 {test['peak'].mean():.1%}")

    fallback = float(full["power"].median())
    preds = test[["origin_time", "target_time", "target_date", "horizon", "power", "peak",
                  "dup_group", "day_type_target"]].copy()
    preds["베이스라인(1주 전)"] = test["lag_1w_same_slot"].values
    preds["참고선(직전 값)"] = test["p_now"].values
    preds["단순 보정값"] = anchor(test, fallback).values
    val_preds = val[["origin_time", "target_time", "horizon", "power", "peak"]].copy()
    summary, alarm = {}, {}

    # ---------------- LightGBM 통합 모델 ----------------
    for tag, cols in [("생산량 제외", lists["no_prod"]), ("생산량 포함", lists["with_prod"])]:
        name = f"LGBM {tag}"
        section(f"{name}: 변수 {len(cols)}개")
        t0 = time.time()
        a_fit, a_val, a_full, a_test = (anchor(x, fallback) for x in (fit, val, full, test))
        m_val, final, n_tree = fit_lgb(fit[cols], fit["power"] - a_fit, fit["w"],
                                       val[cols], val["power"] - a_val,
                                       full[cols], full["power"] - a_full, full["w"])
        vpred = np.clip(a_val + m_val.predict(val[cols]), 0, None)
        alarm[name] = best_alarm_threshold(val["peak"].values, vpred)
        preds[name] = np.clip(a_test.values + final.predict(test[cols]), 0, None)
        val_preds[name] = vpred
        summary[name] = {"트리 수": n_tree, "경보 기준(예측값)": alarm[name],
                         "검증 MAE": float(np.mean(np.abs(val["power"] - vpred)))}
        final.booster_.save_model(os.path.join(OUT, "saved", f"lgbm_{'prod' if '포함' in tag else 'noprod'}.txt"))
        print(f"  트리 {n_tree}개, 검증 MAE {summary[name]['검증 MAE']:.2f}, "
              f"경보 기준 {alarm[name]:.0f} (검증 기간 F1 최대), {time.time() - t0:.0f}초")
        imp = pd.Series(final.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
        (imp / imp.sum()).round(4).to_csv(os.path.join(OUT, "tables", f"importance_{tag}.csv"),
                                          encoding="utf-8-sig")
        print("  보정에 많이 쓰인 변수(정보 이득 비중) 상위 8:",
              ", ".join(f"{k} {v:.0%}" for k, v in (imp / imp.sum()).head(8).items()))

    # ---------------- 랜덤 포레스트 (비교 모델) ----------------
    for tag, cols in [("생산량 제외", lists["no_prod"]), ("생산량 포함", lists["with_prod"])]:
        name = f"RF {tag}"
        section(f"{name}: 변수 {len(cols)}개")
        t0 = time.time()
        a_fit, a_val, a_full, a_test = (anchor(x, fallback) for x in (fit, val, full, test))
        m_val, final = fit_rf(fit[cols], fit["power"] - a_fit, fit["w"],
                              full[cols], full["power"] - a_full, full["w"])
        vpred = np.clip(a_val + m_val.predict(val[cols]), 0, None)
        alarm[name] = best_alarm_threshold(val["peak"].values, vpred)
        preds[name] = np.clip(a_test.values + final.predict(test[cols]), 0, None)
        val_preds[name] = vpred
        summary[name] = {"트리 수": RF_PARAMS["n_estimators"], "경보 기준(예측값)": alarm[name],
                         "검증 MAE": float(np.mean(np.abs(val["power"] - vpred)))}
        print(f"  검증 MAE {summary[name]['검증 MAE']:.2f}, 경보 기준 {alarm[name]:.0f}, {time.time() - t0:.0f}초")

    # ---------------- 시계열 회귀 (GLS-AR) ----------------
    q = pd.read_csv(os.path.join(args.prep, "data_15min.csv"), parse_dates=["timestamp"])
    q = q.sort_values("timestamp").reset_index(drop=True)
    y = q["power"].where(q["suspect_day"] == 0).astype(float)
    pos = pd.Series(np.arange(len(q)), index=q["timestamp"])
    for tag, with_prod in [("생산량 제외", False), ("생산량 포함", True)]:
        name = f"시계열회귀 {tag}"
        section(name)
        t0 = time.time()
        out = {}
        for part, frame, end in [("val", val, VAL_START), ("test", test, TEST_START)]:
            mask = (q["timestamp"] < end)                     # 검증용은 6월까지, 테스트용은 7월까지로 추정
            X = ts_design(q, y, mask, with_prod)
            beta, rho = ts_fit(X, y, mask)
            o_idx = pos.reindex(frame["origin_time"]).values
            t_idx = pos.reindex(frame["target_time"]).values
            out[part] = np.clip(ts_forecast(X, y, beta, rho, o_idx, t_idx, frame["horizon"].values), 0, None)
            if part == "test":
                coef = pd.Series(beta, index=X.columns)
        alarm[name] = best_alarm_threshold(val["peak"].values, out["val"])
        preds[name] = out["test"]
        val_preds[name] = out["val"]
        summary[name] = {"AR 계수": [float(r) for r in rho], "경보 기준(예측값)": alarm[name],
                         "검증 MAE": float(np.mean(np.abs(val["power"].values - out["val"])))}
        coef.round(3).to_csv(os.path.join(OUT, "tables", f"ts_coefficients_{tag}.csv"), encoding="utf-8-sig")
        print(f"  AR 계수 {rho.round(3)}, 검증 MAE {summary[name]['검증 MAE']:.2f}, 경보 기준 {alarm[name]:.0f}, "
              f"{time.time() - t0:.0f}초")

    # ---------------- 성능 계산 ----------------
    section("테스트 기간 성능 (8/1~9/14)")
    models = ["베이스라인(1주 전)", "참고선(직전 값)", "단순 보정값", "시계열회귀 생산량 제외", "시계열회귀 생산량 포함",
              "RF 생산량 제외", "RF 생산량 포함", "LGBM 생산량 제외", "LGBM 생산량 포함"]
    res = []
    for mname in models:
        a_thr = alarm.get(mname, thr)                  # 학습 모델은 검증 기간에서 정한 경보 기준, 단순 방법은 179
        preds[f"{mname} 경보"] = (preds[mname] >= a_thr).astype(float).where(preds[mname].notna())
        tb = by_horizon(preds, mname, label_col=f"{mname} 경보", thr=thr)
        tb["모델"] = mname
        res.append(tb)
    res = pd.concat(res).reset_index().rename(columns={"index": "예측거리"})
    res["예측거리(시간)"] = res["예측거리"] / 4
    res.to_csv(os.path.join(OUT, "tables", "test_metrics_by_horizon.csv"), index=False, encoding="utf-8-sig")

    def show(metric, title, digits=1):
        tbl = res.pivot_table(index="모델", columns="예측거리(시간)", values=metric).reindex(models)
        print(f"\n[{title}]  열 = 예측 거리(시간)")
        print(tbl.round(digits).to_string())
        return tbl
    reg_tbl = show("MAE", "MAE: 평균 절대오차, 작을수록 좋음")
    show("피크 MAE", "피크 MAE: 실제 피크 구간에서의 평균 절대오차")
    f1_tbl = show("F1", "F1: 피크 판정 점수, 클수록 좋음 (학습 모델은 검증 기간에서 정한 경보 기준 사용)", 3)
    show("재현율", "재현율: 실제 피크 중 미리 잡아낸 비율", 3)
    show("정밀도", "정밀도: 피크 경보 중 실제 피크였던 비율", 3)
    base = reg_tbl.loc["베이스라인(1주 전)"]
    best = reg_tbl.loc[models[3:]]
    print("\n[베이스라인 대비 MAE 개선율(%)]")
    print(((1 - best / base) * 100).round(1).to_string())

    # ---------------- 그림 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for mname in models:
        s = reg_tbl.loc[mname].dropna()
        if len(s) == 1:
            axes[0].scatter(s.index, s.values, color=PAL[mname], s=60, zorder=4, label=mname)
        else:
            axes[0].plot(s.index, s.values, marker="o", color=PAL[mname], lw=2, label=mname,
                         ls="--" if mname.startswith(("베이스", "참고", "단순")) else "-")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(reg_tbl.columns); axes[0].set_xticklabels([f"{x:g}" for x in reg_tbl.columns])
    axes[0].set_xlabel("예측 거리(시간)"); axes[0].set_ylabel("MAE (작을수록 좋음)")
    axes[0].set_title("예측 거리별 오차 (테스트 8/1~9/14)")
    axes[0].legend(fontsize=8)
    for mname in models:
        s = f1_tbl.loc[mname]
        axes[1].plot(s.index, s.values, marker="o", color=PAL[mname], lw=2, label=mname,
                     ls="--" if mname.startswith(("베이스", "참고", "단순")) else "-")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(f1_tbl.columns); axes[1].set_xticklabels([f"{x:g}" for x in f1_tbl.columns])
    axes[1].set_xlabel("예측 거리(시간)"); axes[1].set_ylabel("F1 (클수록 좋음)")
    axes[1].set_title("예측 거리별 피크 판정 점수 (F1)")
    axes[1].legend(fontsize=8)
    save_fig(fig, "metrics_by_horizon")

    # ---------------- 저장 ----------------
    preds.to_csv(os.path.join(OUT, "test_predictions.csv.gz"), index=False, encoding="utf-8-sig", compression="gzip")
    val_preds.to_csv(os.path.join(OUT, "val_predictions.csv.gz"), index=False, encoding="utf-8-sig", compression="gzip")
    summary["피크 기준"] = thr
    with open(os.path.join(OUT, "model_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n저장 완료: {os.path.abspath(OUT)} (예측값, 성능표, 그림, 모델 파일)")


if __name__ == "__main__":
    main()
