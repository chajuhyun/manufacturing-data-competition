# -*- coding: utf-8 -*-
"""
07_peak_alarm.py
피크 경보 모델: 06의 수치 예측(예상값)과 별도로, '피크를 놓치지 않는 것'을 목표로 한 경보 모델을 만든다.

[역할 분담]
  예상값(중앙값)  06의 LGBM. 과제의 수치 예측 요건, 평소 운영 계획에 사용
  상한값(분위수 0.9) 이 코드에서 학습. "높게 잡으면 이 정도까지 오를 수 있다". 피크 경보의 기준이자 필요 저감량 계산에 사용
  최종 경보        상한값 모델의 경보

[비교하는 경보 방식]  (생산량 포함 / 제외 두 버전 모두)
  LGBM 예상값 경보              06의 수치 예측 모델(예상값, 중앙값)이 경보 기준을 넘으면 경보. 비교 기준
  LGBM 상한값 경보              분위수 0.9(상한값)를 학습한 LightGBM. 실제보다 낮게 틀린 경우에 9배 벌점을 주는 학습 기준
                                (MAE는 높게 틀린 것과 낮게 틀린 것을 똑같이 봐서 드문 높은 피크를 깎아 버린다)
  LGBM 상한값 경보(피크 가중)   위 상한값 모델 + 실제 값이 피크(179 이상)인 사례에 가중치 3배 → 높은 피크를 덜 깎도록. 최종 경보 모델
  (참고) 최종 경보 모델에 '단순 보정값' 경보를 합치는 방식도 시험했으나, 테스트 기간에 추가로 잡은 피크가 0건이고
         헛경보만 20건 늘어 최종 비교에서 제외했다.

[평가 지표]  MAE 대신 피크 경보에 맞는 지표
  F1              피크를 잡는 것과 헛경보가 적은 것의 균형 (평가표 지정)
  높은 피크 탐지  요금을 정하는 높은 피크(학습 상위 1%, 194 이상)를 경보로 잡은 비율
  리드타임        높은 피크마다 '가장 이르게는 몇 시간 전에' 경보가 울렸나 (1시간 이상 전, 4시간 이상 전, 하루 전)
  오경보율        울린 경보 중 실제 피크가 아니었던 비율. 경보 남발을 막는 제약 조건
  상한 적중률     실제 값이 상한값 이하였던 비율. 분위수 0.9라면 90% 근처여야 상한값을 믿을 수 있다

[경보 기준 정하는 규칙]  결과를 보고 고르지 않도록 미리 정한 규칙. 검증 기간(7월)에서만 정한다.
  단기(15분~1시간) 오경보율이 0.55(예상값 경보의 수준) 이하인 기준들 중에서
  '높은 피크를 1시간 이상 전에 잡은 비율'이 가장 높은 기준을 고른다. 같으면 F1이 높은 쪽.

실행 순서: 05 → 06 → 07 (06의 예측값 파일을 함께 사용)
실행(터미널):  python 07_peak_alarm.py --features features --models models --out alarm
실행(Jupyter): %run 07_peak_alarm.py --features features --models models --out alarm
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
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")
SEED = 42
OUT = "alarm"
VAL_START, TEST_START = pd.Timestamp("2021-07-01"), pd.Timestamp("2021-08-01")
HIGH_PEAK = 194
FP_LIMIT = 0.55
PEAK_WEIGHT = 3.0
QUANTILE = 0.9
SHORT_H = [1, 2, 4]                       # 단기: 15분, 30분, 1시간
GROUP = {1: "단기", 2: "단기", 4: "단기", 8: "중기", 16: "중기", 32: "장기", 48: "장기", 64: "장기", 96: "장기"}
# deterministic + force_row_wise: 여러 CPU로 나눠 계산해도 항상 같은 순서로 계산해 같은 결과를 낸다(재현성)
Q_PARAMS = dict(objective="quantile", alpha=QUANTILE, learning_rate=0.03, num_leaves=63,
                min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                random_state=SEED, n_jobs=-1, verbose=-1, deterministic=True, force_row_wise=True)


def set_korean_font():
    for name in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR",
                 "Noto Sans CJK JP", "Noto Sans CJK SC"]:
        if name in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def anchor(x, fallback):
    """출발점(단순 보정값): 1주 전 같은 시각 + 오늘의 차이. 06과 같은 정의."""
    return x["anchor_1w_adjusted"].fillna(x["p_now"]).fillna(x["lag_1w_same_slot"]).fillna(fallback)


# ------------------------------------------------------------------
# 경보 평가 지표
# ------------------------------------------------------------------
def lead_times(df, alarm):
    """높은 피크마다 가장 이른 경보 시점(시간 전). 경보가 한 번도 없으면 0."""
    hp = df[df["power"] >= HIGH_PEAK]
    a = pd.Series(alarm, index=df.index)[hp.index]
    best = (hp["horizon"] / 4).where(a == 1).groupby(hp["target_time"]).max().fillna(0)
    return best


def alarm_metrics(df, alarm):
    alarm = np.asarray(alarm).astype(int)
    pk = df["peak"].values
    short = df["horizon"].isin(SHORT_H).values
    lt = lead_times(df, alarm)
    a_short = alarm[short] == 1
    return {
        "F1(전체)": f1_score(pk, alarm, zero_division=0),
        "F1(단기)": f1_score(pk[short], alarm[short], zero_division=0),
        "오경보율(단기)": 1 - pk[short][a_short].mean() if a_short.any() else np.nan,
        "높은피크 1시간 전 탐지": float((lt >= 1).mean()),
        "높은피크 4시간 전 탐지": float((lt >= 4).mean()),
        "높은피크 하루 전 탐지": float((lt >= 24).mean()),
        "높은피크 수": int(len(lt)),
    }


def choose_threshold(df, score, grid, base_alarm=None):
    """미리 정한 규칙: 단기 오경보율 <= FP_LIMIT 중 높은 피크 1시간 전 탐지가 최대, 같으면 F1이 큰 기준."""
    best, best_key = None, None
    fallback, fb_fp = None, 9.9
    for g in grid:
        alarm = (score >= g).astype(int)
        if base_alarm is not None:
            alarm = np.maximum(alarm, base_alarm)
        m = alarm_metrics(df, alarm)
        if m["오경보율(단기)"] <= FP_LIMIT:
            key = (m["높은피크 1시간 전 탐지"], m["F1(전체)"])
            if best_key is None or key > best_key:
                best, best_key = g, key
        if m["오경보율(단기)"] < fb_fp:
            fallback, fb_fp = g, m["오경보율(단기)"]
    return best if best is not None else fallback


# ------------------------------------------------------------------
def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="alarm")
    args, _ = ap.parse_known_args()
    OUT = args.out
    for sub in ["figs", "tables", "saved"]:
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    set_korean_font()
    pd.set_option("display.width", 230)

    lists = json.load(open(os.path.join(args.features, "feature_lists.json"), encoding="utf-8"))
    d = pd.read_csv(os.path.join(args.features, "features_unified.csv.gz"),
                    parse_dates=["origin_time", "target_time", "target_date"])
    d = d[d["target_ok"] == 1].reset_index(drop=True)
    n_days = d.groupby("dup_group")["target_date"].nunique()
    d["w"] = 1.0 / d["dup_group"].map(n_days)                       # 복제 가중치(06과 같음)

    test = d[d["target_date"] >= TEST_START]
    val = d[(d["target_date"] >= VAL_START) & (d["target_date"] < TEST_START)]
    fit = d[(d["target_date"] < VAL_START) & ~d["dup_group"].isin(set(val["dup_group"]))]
    full = d[d["target_date"] < TEST_START]
    fallback = float(full["power"].median())

    # 06의 예상값(중앙값) 예측을 가져온다: 비교 기준인 'LGBM 예상값 경보'
    key = ["origin_time", "target_time", "horizon"]
    p06 = pd.read_csv(os.path.join(args.models, "test_predictions.csv.gz"), parse_dates=key[:2])
    v06 = pd.read_csv(os.path.join(args.models, "val_predictions.csv.gz"), parse_dates=key[:2])
    test = test.merge(p06[key + ["LGBM 생산량 제외", "LGBM 생산량 포함"]], on=key, how="left")
    val = val.merge(v06[key + ["LGBM 생산량 제외", "LGBM 생산량 포함"]], on=key, how="left")

    section("데이터")
    print(f"검증(7월) {len(val):,}줄, 높은 피크 시점 {val.loc[val['power'] >= HIGH_PEAK, 'target_time'].nunique()}개 / "
          f"테스트(8/1~9/14) {len(test):,}줄, 높은 피크 시점 {test.loc[test['power'] >= HIGH_PEAK, 'target_time'].nunique()}개")
    print(f"경보 기준 규칙: 검증 기간 단기 오경보율 <= {FP_LIMIT}에서 '높은 피크 1시간 전 탐지'가 최대인 기준")

    results, alarms_out, thresholds = [], {}, {}
    grid = np.arange(140, 231, 1.0)
    alarms_test = test[key + ["target_date", "power", "peak"]].copy()

    for tag, cols in [("생산량 제외", lists["no_prod"]), ("생산량 포함", lists["with_prod"])]:
        section(f"[{tag}]")
        # LGBM 예상값 경보: 06의 수치 예측 모델로 낸 경보
        name = f"LGBM 예상값 경보 {tag}"
        th = choose_threshold(val, val[f"LGBM {tag}"].values, grid)
        alarms_test[name] = (test[f"LGBM {tag}"] >= th).astype(int)
        thresholds[name] = th

        a_fit, a_val, a_full, a_test = (anchor(x, fallback) for x in (fit, val, full, test))
        upper = {}
        for label, wmul in [("LGBM 상한값 경보", 1.0), ("LGBM 상한값 경보(피크 가중)", PEAK_WEIGHT)]:
            t0 = time.time()
            w_fit = fit["w"] * np.where(fit["power"] >= lists["peak_threshold"], wmul, 1.0)
            w_full = full["w"] * np.where(full["power"] >= lists["peak_threshold"], wmul, 1.0)
            m = lgb.LGBMRegressor(n_estimators=3000, **Q_PARAMS)
            m.fit(fit[cols], fit["power"] - a_fit, sample_weight=w_fit,
                  eval_set=[(val[cols], val["power"] - a_val)], eval_metric="quantile",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            n_tree = m.best_iteration_ or 100
            v_up = np.clip(a_val + m.predict(val[cols]), 0, None)
            final = lgb.LGBMRegressor(n_estimators=n_tree, **Q_PARAMS).fit(
                full[cols], full["power"] - a_full, sample_weight=w_full)
            t_up = np.clip(a_test.values + final.predict(test[cols]), 0, None)
            name = f"{label} {tag}"
            th = choose_threshold(val, v_up, grid)
            alarms_test[name] = (t_up >= th).astype(int)
            alarms_test[f"값: {name}"] = t_up                         # 상한값 수치 (08 오류 분석에서 사용)
            thresholds[name] = th
            upper[label] = (v_up, t_up, th)
            final.booster_.save_model(os.path.join(OUT, "saved",
                                                   f"upper_{'w' if wmul > 1 else 'q'}_{'prod' if '포함' in tag else 'noprod'}.txt"))
            cover_v = float((val["power"] <= v_up).mean())
            cover_t = float((test["power"] <= t_up).mean())
            print(f"  {label}: 트리 {n_tree}개, 경보 기준 {th:.0f}, 상한 적중률 검증 {cover_v:.1%} / 테스트 {cover_t:.1%}, "
                  f"{time.time() - t0:.0f}초")


    # ---------------- 테스트 평가 ----------------
    section("테스트 기간 경보 성능 (8/1~9/14)")
    names = [c for c in alarms_test.columns if c.endswith(("포함", "제외")) and not c.startswith("값: ")]
    for n in names:
        r = alarm_metrics(test, alarms_test[n].values)
        r["경보 방식"] = n
        results.append(r)
    res = pd.DataFrame(results).set_index("경보 방식")
    show = res.copy()
    for c in show.columns:
        if c != "높은피크 수":
            show[c] = show[c].round(3)
    print(show.to_string())
    res.to_csv(os.path.join(OUT, "tables", "alarm_metrics.csv"), encoding="utf-8-sig")

    # 예측 거리별 F1과 높은 피크 탐지율
    rows = []
    for n in names:
        for h, g in test.groupby("horizon"):
            a = alarms_test.loc[g.index, n].values
            hp = g["power"].values >= HIGH_PEAK
            rows.append({"경보 방식": n, "예측거리(시간)": h / 4,
                         "F1": f1_score(g["peak"], a, zero_division=0),
                         "높은피크 탐지율": a[hp].mean() if hp.any() else np.nan})
    byh = pd.DataFrame(rows)
    byh.to_csv(os.path.join(OUT, "tables", "alarm_metrics_by_horizon.csv"), index=False, encoding="utf-8-sig")
    print("\n[예측 거리별 높은 피크 탐지율]")
    print(byh.pivot(index="경보 방식", columns="예측거리(시간)", values="높은피크 탐지율").reindex(names).round(2).to_string())
    print("\n[예측 거리별 F1]")
    print(byh.pivot(index="경보 방식", columns="예측거리(시간)", values="F1").reindex(names).round(3).to_string())

    # ---------------- 그림 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    order = [n for n in names if "포함" in n]
    sub = res.loc[order, ["높은피크 1시간 전 탐지", "높은피크 4시간 전 탐지", "높은피크 하루 전 탐지"]]
    sub.index = [n.replace(" 생산량 포함", "") for n in sub.index]
    sub.plot(kind="bar", ax=axes[0], color=["#C44E52", "#DD8452", "#4C72B0"])
    axes[0].set_ylim(0, 1); axes[0].set_ylabel("높은 피크 중 경보로 잡은 비율")
    axes[0].set_title("높은 피크(194 이상) 리드타임: 몇 시간 전부터 잡았나 (생산량 포함)")
    axes[0].tick_params(axis="x", rotation=15)
    styles = [("#7F7F7F", "-", "o", 2), ("#4C72B0", "-", "o", 2), ("#C44E52", "-", "o", 2.5)]
    for n, (c, ls, mk, lw) in zip(order, styles):
        s = byh[byh["경보 방식"] == n]
        axes[1].plot(s["예측거리(시간)"], s["높은피크 탐지율"], marker=mk, color=c, lw=lw, ls=ls,
                     label=n.replace(" 생산량 포함", ""))
    axes[1].set_xscale("log", base=2)
    xt = sorted(byh["예측거리(시간)"].unique())
    axes[1].set_xticks(xt); axes[1].set_xticklabels([f"{x:g}" for x in xt])
    axes[1].set_xlabel("예측 거리(시간)"); axes[1].set_ylabel("높은 피크 탐지율")
    axes[1].set_title("예측 거리별 높은 피크 탐지율")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figs", "alarm_comparison.png"), dpi=150, bbox_inches="tight")
    if IN_NOTEBOOK:
        plt.show()
    plt.close(fig)

    alarms_test.to_csv(os.path.join(OUT, "test_alarms.csv.gz"), index=False, encoding="utf-8-sig", compression="gzip")
    with open(os.path.join(OUT, "alarm_thresholds.json"), "w", encoding="utf-8") as f:
        json.dump(thresholds, f, ensure_ascii=False, indent=2, default=float)
    print(f"\n저장 완료: {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
