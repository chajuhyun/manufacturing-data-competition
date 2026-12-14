# -*- coding: utf-8 -*-
"""
05_features.py
변수 생성: '예측 거리'를 변수로 넣은 통합 예측 모델용 학습 데이터를 만든다.

[통합 예측의 아이디어]
  한 줄 = "기준 시각 o에 알고 있는 정보로, h구간 뒤(o+h)의 15분 최대수요전력을 맞혀라"
  같은 기준 시각에서 여러 예측 거리 h(15분 ~ 하루 뒤)에 대한 줄을 각각 만들고,
  h 자체를 변수로 넣는다. 그러면 모델 하나로 15분 뒤든 하루 뒤든 예측할 수 있다.
  (가까운 미래는 직전 값을, 먼 미래는 지난주 패턴과 시간대를 더 믿도록 모델이 스스로 배운다)

  기준 시각 o : 방금 측정이 끝난 15분 구간. 이 구간까지의 전력은 알고 있다.
  예측 대상 t : o + h. 이 구간의 전력이 정답.

[변수를 만드는 원칙: 기준 시각 o에 이미 알 수 있는 정보만]
  - 최근 전력        : o까지의 값만 (직전 값, 최근 1시간 평균·최대, 직전 변화)
  - 오늘의 흐름      : 오늘 지금까지가 지난주 같은 요일과 얼마나 다른가 (휴가·특근 같은 예외 감지)
  - 대상 시각의 달력  : t의 시각·요일·공휴일·운영 구간 (시계·달력이라 미리 앎)
  - 대상과 같은 시각의 과거 값 : 1일 전·1주 전·2주 전·같은 종류의 최근 날 (모두 o 이전 시점)
  - 하루 요약        : o 기준 '어제'(이미 끝난 날)와 대상 날짜의 1주 전
  - 가동 상태        : 이미 끝난 날의 값만 (그날 값은 그날 전력을 다 봐야 정해지므로 사용 금지)
  - 기온             : o 시각의 관측값만 (대상 시각의 기온은 미래 정보, 예보 데이터 없음)
  - 생산량           : 대상 시각의 계획값 (가이드북 정의). '포함/제외' 두 버전의 변수 목록을 따로 저장
  - 예측 거리 h      : 변수로 직접 입력

[미래 정보 누수 자동 검사]
  기준 시각 o 이후의 전력을 전부 999로 바꿔 다시 계산했을 때, o를 기준으로 한 줄들의 변수가
  하나라도 바뀌면 미래 정보가 섞였다는 뜻이므로 실행을 멈춘다.

실행(터미널):  python 05_features.py --prep prep --out features
실행(Jupyter): %run 05_features.py --prep prep --out features
결과: features/features_unified.csv.gz (약 22만 줄), features/feature_lists.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

# 예측 거리(15분 구간 수): 15분, 30분, 1시간, 2시간, 4시간, 8시간, 12시간, 16시간, 24시간
HORIZONS = [1, 2, 4, 8, 16, 32, 48, 64, 96]

# 운영 구간 시각 (04_peak_conditions.py와 같은 정의, 전력 패턴에서 도출한 정지·재가동 시점)
PREP_SLOTS = ["07:00", "07:15", "07:30", "07:45"]
MORNING_SLOTS = ["08:00", "08:15", "08:30", "08:45"]
BREAK_SLOTS = ["10:00", "12:00", "12:15", "12:30", "12:45", "15:00", "17:00", "17:15"]
RESTART_SLOTS = ["10:15", "10:30", "13:00", "13:15", "15:15", "15:30", "17:30", "17:45"]
DAY_TYPE_CODE = {"비가동일": 0, "야간마감일": 1, "주간가동일": 2}
TEMP_HOT = 25.0          # 피크 조건 분석에서 25℃를 넘으면 피크 위험이 확실히 커졌다
PROD_COLS = ["prod", "prod_log", "prod_zero", "prod_roll3", "prod_day_total"]


# ------------------------------------------------------------------
# 시계열 전체에서 한 번만 계산해 두는 보조 값들
#   모두 '그 시점까지의 값'만 써서 계산한다(과거 방향 창). 그래서 나중에 기준 시각 o의 값을
#   꺼내 쓰면 자연스럽게 o 이후 정보가 섞이지 않는다.
# ------------------------------------------------------------------
def series_helpers(df, power):
    hhmm = df["timestamp"].dt.strftime("%H:%M")
    hour = df["timestamp"].dt.hour
    h = pd.DataFrame(index=df.index)
    h["p"] = power
    h["p_prev"] = power.shift(1)
    h["roll_mean_1h"] = power.rolling(4, min_periods=1).mean()        # o 포함 최근 1시간
    h["roll_max_1h"] = power.rolling(4, min_periods=1).max()
    h["roll_max_2h"] = power.rolling(8, min_periods=1).max()
    h["today_max_sofar"] = power.groupby(df["date"]).cummax()           # 오늘 0시 ~ o 까지 최고값
    filled = power.fillna(0)
    cnt = power.notna().astype(int).groupby(df["date"]).cumsum()
    h["today_mean_sofar"] = filled.groupby(df["date"]).cumsum() / cnt.replace(0, np.nan)   # 오늘 0시 ~ o 평균
    # 달력·운영 구간 (대상 시각 t의 값으로 꺼내 쓴다)
    h["slot"] = df["slot"]
    h["hour"] = hour
    h["weekday"] = df["weekday"]
    h["is_weekend"] = df["is_weekend"]
    h["holiday"] = df["holiday"]
    h["month"] = df["month"]
    h["season_rate"] = df["season_rate"]
    h["is_prep"] = hhmm.isin(PREP_SLOTS).astype(int)
    h["is_morning_start"] = hhmm.isin(MORNING_SLOTS).astype(int)
    h["is_break"] = hhmm.isin(BREAK_SLOTS).astype(int)
    h["is_restart"] = hhmm.isin(RESTART_SLOTS).astype(int)
    h["is_daytime_op"] = (hour.between(8, 17) & ~hhmm.isin(BREAK_SLOTS)).astype(int)
    h["is_night"] = ((hour >= 18) | (hour < 7)).astype(int)
    # 기온·습도 (기준 시각 o의 관측값으로 꺼내 쓴다)
    h["temp"] = df["기온"]
    h["humidity"] = df["습도"]
    # 생산량 (대상 시각 t의 계획값으로 꺼내 쓴다)
    h["prod"] = df["생산량"]
    h["prod_log"] = df["prod_log"]
    h["prod_zero"] = df["prod_zero"]
    h["prod_roll3"] = df["prod_roll3"]
    h["prod_day_total"] = df["date"].map(df.groupby("date")["생산량"].sum(min_count=1) / 4)
    return h


def day_level_table(df, power):
    """하루 요약표(행 = 날짜). 이미 끝난 날의 값으로만 쓴다."""
    d = pd.DataFrame({"date": df["date"], "p": power, "temp": df["기온"], "day_type": df["day_type"]})
    g = d.groupby("date")
    day = pd.DataFrame({"max": g["p"].max(), "mean": g["p"].mean(), "temp_max": g["temp"].max(),
                        "day_type": g["day_type"].first().map(DAY_TYPE_CODE)})
    bad = g["p"].apply(lambda s: s.isna().any())          # 의심 날짜가 섞인 날은 요약도 믿지 않음
    day.loc[bad, ["max", "mean", "day_type"]] = np.nan
    return day.asfreq("D")


# ------------------------------------------------------------------
# 통합 변수 만들기
#   origins: 기준 시각의 위치(행 번호) 배열. 각 기준 시각마다 HORIZONS 개수만큼 줄이 생긴다.
# ------------------------------------------------------------------
def build_unified(df, power, origins):
    n = len(df)
    H = np.array(HORIZONS)
    o = np.repeat(origins, len(H))
    h = np.tile(H, len(origins))
    t = o + h
    keep = t < n
    o, h, t = o[keep], h[keep], t[keep]

    S = series_helpers(df, power)
    P = power.values
    dates = df["date"].values
    day = day_level_table(df, power)

    def take(col, idx):
        return S[col].values[idx]

    def past(idx):                      # 과거 위치의 전력 (데이터 시작 전이면 결측)
        return np.where(idx >= 0, P[np.clip(idx, 0, None)], np.nan)

    X = pd.DataFrame({"horizon": h, "horizon_hours": h / 4})

    # 1) 최근 전력: 기준 시각 o까지
    X["p_now"] = take("p", o)                                   # 방금 끝난 구간의 값
    X["p_1h_ago"] = past(o - 4)
    X["roll_mean_1h"] = take("roll_mean_1h", o)
    X["roll_max_1h"] = take("roll_max_1h", o)
    X["roll_max_2h"] = take("roll_max_2h", o)
    X["change_15m"] = take("p", o) - take("p_prev", o)
    X["just_dropped"] = (X["change_15m"] <= -20).astype(int)   # 방금 크게 떨어짐 = 휴식 진입 신호
    X["today_max_sofar"] = take("today_max_sofar", o)
    X["today_running"] = np.where(np.isnan(X["today_max_sofar"]), np.nan,
                                  (X["today_max_sofar"] >= 100).astype(float))
    X["same_day"] = (dates[t] == dates[o]).astype(int)          # 대상이 기준 시각과 같은 날인가
    X["today_mean_sofar"] = take("today_mean_sofar", o)
    #    '오늘이 지난주와 얼마나 다르게 흘러가고 있나': 지난주 같은 요일 같은 시각까지와 비교
    #    (예: 평일인데 여름휴가로 쉬는 날이면, 오전부터 지난주보다 크게 낮게 흘러간다)
    X["p_1w_at_origin"] = past(o - 672)
    X["dev_now_vs_1w"] = X["p_now"] - X["p_1w_at_origin"]
    X["lastweek_mean_sofar"] = np.where(o - 672 >= 0, S["today_mean_sofar"].values[np.clip(o - 672, 0, None)], np.nan)
    X["dev_today_vs_1w"] = X["today_mean_sofar"] - X["lastweek_mean_sofar"]

    # 2) 대상 시각 t의 달력·운영 구간
    for c in ["slot", "hour", "weekday", "is_weekend", "holiday", "month", "season_rate",
              "is_prep", "is_morning_start", "is_break", "is_restart", "is_daytime_op", "is_night"]:
        X[f"t_{c}"] = take(c, t)

    # 3) 대상과 같은 시각의 과거 값 (h <= 96이므로 모두 기준 시각 o 이전 시점)
    X["lag_1d_same_slot"] = past(t - 96)
    X["lag_1w_same_slot"] = past(t - 672)                       # 베이스라인으로도 쓰는 값
    X["lag_2w_same_slot"] = past(t - 1344)
    X["lag_1w2w_mean"] = X[["lag_1w_same_slot", "lag_2w_same_slot"]].mean(axis=1)   # 둘 중 있는 값의 평균
    #    같은 종류의 최근 날 같은 시각: 대상이 월요일이면 직전 금요일, 주말이면 지난주 같은 요일, 그 외는 어제
    wd = take("weekday", t)
    back = np.where(wd == 0, 3 * 96, np.where(wd >= 5, 672, 96))
    X["lag_same_kind_day"] = past(t - back)
    #    지난주 값을 '오늘의 차이'만큼 보정한 예상값: 1주 전 같은 시각 + (지금 - 지난주 같은 시각)
    X["anchor_1w_adjusted"] = np.clip(X["lag_1w_same_slot"] + X["dev_now_vs_1w"], 0, None)

    # 4) 하루 요약: 기준 시각의 '어제'(이미 끝난 날)와 대상 날짜의 1주 전
    o_dates = pd.to_datetime(dates[o])
    t_dates = pd.to_datetime(dates[t])
    y = day.shift(1).reindex(o_dates)                           # 기준 시각 o의 어제
    w = day.shift(7).reindex(t_dates)                           # 대상 날짜의 1주 전
    X["daymax_yesterday"] = y["max"].values
    X["daymean_yesterday"] = y["mean"].values
    X["daytype_yesterday"] = y["day_type"].values
    X["temp_max_yesterday"] = y["temp_max"].values
    X["daymax_target_last_week"] = w["max"].values
    X["daytype_target_last_week"] = w["day_type"].values

    # ---- 복제 누수 막기 ----
    #   1~6월에는 다른 날의 전력 곡선을 통째로 복사한 날이 많다(예: 1/5와 1/12가 완전히 같음).
    #   이런 날을 예측할 때 '1주 전 같은 시각' 값이 마침 복사 원본이면, 그 값은 정답과 똑같다.
    #   모델은 '1주 전 값 = 정답'이라는 잘못된 규칙을 배우고, 복제가 없는 테스트 기간에서 크게 틀린다.
    #   그래서 참조하는 날이 예측 대상 날과 '같은 복제 그룹의 다른 날'이면 그 값을 결측으로 둔다.
    G = df["dup_group"].values
    def is_copy(idx):
        ok = idx >= 0
        j = np.clip(idx, 0, None)
        return ok & (G[j] == G[t]) & (dates[j] != dates[t])

    for col, idx in [("lag_1d_same_slot", t - 96), ("lag_1w_same_slot", t - 672),
                     ("lag_2w_same_slot", t - 1344), ("lag_same_kind_day", t - back)]:
        X.loc[is_copy(idx), col] = np.nan
    X["lag_1w2w_mean"] = X[["lag_1w_same_slot", "lag_2w_same_slot"]].mean(axis=1)
    #   기준 시각 o의 최근 전력도, o가 대상과 다른 날이면서 같은 복제 그룹이면 결측
    origin_copy = is_copy(o)
    for col in ["p_now", "roll_mean_1h", "roll_max_1h", "roll_max_2h", "change_15m", "today_max_sofar"]:
        X.loc[origin_copy, col] = np.nan
    X.loc[is_copy(o - 4), "p_1h_ago"] = np.nan
    X.loc[origin_copy, "today_mean_sofar"] = np.nan
    lw_copy = is_copy(o - 672)
    X.loc[lw_copy, ["p_1w_at_origin", "lastweek_mean_sofar"]] = np.nan
    X["dev_now_vs_1w"] = X["p_now"] - X["p_1w_at_origin"]
    X["dev_today_vs_1w"] = X["today_mean_sofar"] - X["lastweek_mean_sofar"]
    X["anchor_1w_adjusted"] = np.clip(X["lag_1w_same_slot"] + X["dev_now_vs_1w"], 0, None)
    X.loc[origin_copy, ["just_dropped", "today_running"]] = np.nan
    #   하루 요약도 같은 기준으로 (전력 요약만. 기온은 실제 관측이라 복제와 무관)
    y_idx = np.searchsorted(dates, (o_dates - pd.Timedelta(days=1)).values)
    w_idx = np.searchsorted(dates, (t_dates - pd.Timedelta(days=7)).values)
    y_copy = is_copy(np.where(o_dates - pd.Timedelta(days=1) >= pd.Timestamp(dates[0]), y_idx, -1))
    w_copy = is_copy(np.where(t_dates - pd.Timedelta(days=7) >= pd.Timestamp(dates[0]), w_idx, -1))
    X.loc[y_copy, ["daymax_yesterday", "daymean_yesterday", "daytype_yesterday"]] = np.nan
    X.loc[w_copy, ["daymax_target_last_week", "daytype_target_last_week"]] = np.nan

    # 5) 기온: 기준 시각 o의 관측값
    X["temp_now"] = take("temp", o)
    X["temp_over25_now"] = np.clip(X["temp_now"] - TEMP_HOT, 0, None)
    X["humidity_now"] = take("humidity", o)

    # 6) 생산량: 대상 시각 t의 계획값 ('생산량 포함' 버전에서만 사용)
    for c in PROD_COLS:
        X[c] = take(c, t)

    return X, o, t


# ------------------------------------------------------------------
# 미래 정보 누수 자동 검사
# ------------------------------------------------------------------
def leakage_check(df, power, n_trials=10, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n_trials):
        oi = int(rng.integers(1500, len(df) - 100))
        base, _, _ = build_unified(df, power, np.array([oi]))
        p2 = power.copy()
        p2.iloc[oi + 1:] = 999.0                                # 기준 시각 이후 전력을 전부 바꿈
        new, _, _ = build_unified(df, p2, np.array([oi]))
        cols = [c for c in base.columns if c not in PROD_COLS]  # 생산량은 '계획값이라 미리 안다'는 가정
        same = (base[cols] == new[cols]) | (base[cols].isna() & new[cols].isna())
        if not same.all().all():
            bad = same.columns[~same.all()].tolist()
            raise AssertionError(f"미래 정보 누수 발견: {bad}")
    print(f"  누수 검사 통과: 기준 시각 이후 전력을 {n_trials}번 바꿔도 변수 값이 그대로")


# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="prep")
    ap.add_argument("--out", default="features")
    args, _ = ap.parse_known_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(os.path.join(args.prep, "data_15min.csv"), parse_dates=["timestamp", "datetime", "date"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    assert df["timestamp"].diff().dropna().eq(pd.Timedelta("15min")).all(), "15분 간격이 끊긴 곳이 있음"

    # 의심 날짜(7/13·15)의 전력은 믿을 수 없으므로 '과거 값'으로 참조될 때 결측으로 둔다
    power = df["power"].where(df["suspect_day"] == 0)
    thr = df.loc[(df["split"] == "train") & (df["use_for_model"] == 1), "power"].quantile(0.95)
    print(f"피크 기준(학습 기간 상위 5%): {thr:.0f}")
    print(f"예측 거리: {', '.join(f'{x / 4:g}시간' for x in HORIZONS)}")

    print("\n누수 검사")
    leakage_check(df, power)

    print("\n전체 변수 생성")
    X, o, t = build_unified(df, power, np.arange(len(df)))

    # 메타 정보: 정답과 분할·필터용 값 (모델 입력에는 쓰지 않음)
    meta = pd.DataFrame({
        "origin_time": df["timestamp"].values[o],
        "target_time": df["timestamp"].values[t],
        "target_date": df["date"].values[t],
        "power": df["power"].values[t],                         # 정답(회귀)
        "split": df["split"].values[t],                         # 대상 시각 기준으로 학습/테스트 구분
        "target_ok": ((df["use_for_model"].values[t] == 1) & ~np.isnan(power.values[o])).astype(int),
        "dup_group": df["dup_group"].values[t],
        "dup_first": df["dup_first"].values[t],
        "is_dup": df["is_dup"].values[t],
        "day_type_target": df["day_type"].values[t],            # 분석용(입력 금지: 그날 전력으로 정해짐)
    })
    meta["peak"] = (meta["power"] >= thr).astype(int)           # 정답(분류)
    out = pd.concat([meta, X.reset_index(drop=True)], axis=1)

    path = os.path.join(args.out, "features_unified.csv.gz")
    out.to_csv(path, index=False, encoding="utf-8-sig", compression="gzip")

    lists = {
        "with_prod": list(X.columns),
        "no_prod": [c for c in X.columns if c not in PROD_COLS],
        "baseline_column": "lag_1w_same_slot",                  # 베이스라인: 1주 전 같은 시각 값
        "persistence_column": "p_now",                          # 참고선: 직전 값 그대로
        "horizons": HORIZONS,
        "peak_threshold": float(thr),
    }
    with open(os.path.join(args.out, "feature_lists.json"), "w", encoding="utf-8") as f:
        json.dump(lists, f, ensure_ascii=False, indent=2)

    ok = out[out["target_ok"] == 1]
    print(f"  줄 수 {len(out):,} (기준 시각 {len(df):,}개 x 예측 거리 {len(HORIZONS)}개, 데이터 끝부분 제외)")
    print(f"  변수 {len(X.columns)}개 (생산량 제외 버전 {len(lists['no_prod'])}개)")
    print(f"  사용 가능한 줄: 학습 {int((ok['split'] == 'train').sum()):,} / 테스트 {int((ok['split'] == 'test').sum()):,}"
          f"  (대상이 의심 날짜이거나 기준 시각 전력이 결측인 줄 제외)")
    na = X.loc[out["target_ok"] == 1].isna().mean().sort_values(ascending=False)
    print("  결측 비율 상위:", ", ".join(f"{k} {v:.1%}" for k, v in na.head(4).items()))
    print(f"\n저장 완료: {os.path.abspath(path)}")


if __name__ == "__main__":
    main()
