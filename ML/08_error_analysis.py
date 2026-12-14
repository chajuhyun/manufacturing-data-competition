# -*- coding: utf-8 -*-
"""
08_error_analysis.py
상세 오류 분석: 전체 평균 성능이 아니라, 모델이 '잘 작동하는 조건'과 '실패하는 조건'을 구분한다.
과제 요구 "예측오차가 크게 발생하는 생산조건"과 평가표 3번 "FN/FP가 집중되는 공정조건"에 답한다.

[분석 대상]  테스트 기간(8/1~9/14). 최종 모델 두 개를 역할에 맞게 나눠 분석한다.
  수치 예측오차      : 06의 수치 예측 모델 'LGBM 생산량 포함'(예상값)
  미탐지·오경보·리드타임: 07의 최종 경보 모델 'LGBM 상한값 경보(피크 가중) 생산량 포함'
  상한 미달          : 경보 모델의 상한값보다 실제가 더 높았던 경우(상한값이 깎인 경우)
  비교용으로 'LGBM 생산량 제외'와 '시계열회귀 생산량 포함'의 수치 오차도 같은 표에 넣는다.
  (조건을 나눌 때는 그때의 실제 기온·생산량·가동 상태를 쓴다. 예측이 아니라 '사후 진단'이라 허용된다)

[분석 내용]
  1. 조건별 수치 예측오차   : 조건마다 MAE, 치우침(평균 오차: 음수면 과소예측), 피크 구간 MAE
                              예측 거리마다 오차 수준이 달라서 단기(15분~1시간)·중기(2~4시간)·장기(8~24시간)로 나눠 본다
  2. 미탐지(FN) 분석        : 실제 피크인데 경보가 안 울린 경우. 요금에 직결되는 가장 비싼 실수
  3. 오경보(FP) 분석        : 피크가 아닌데 경보가 울린 경우. 불필요한 설비 조정 비용.
                              실제값이 피크 기준에 거의 닿았던 '아슬아슬한 오경보'와 완전히 빗나간 오경보를 구분
  4. 높은 피크의 사전 경보   : 요금을 정하는 높은 피크(상위 1%, 194 이상)마다 '몇 시간 전부터 경보가 울렸나'
  5. 실패 조건 자동 탐색     : 얕은 의사결정나무로 오차가 큰 조건 조합을 찾는다
  6. 판정표                 : 조건별로 '양호 / 보통 / 취약'을 판정해 한 장으로 정리

[판정 기준]  (같은 예측 거리 묶음의 전체 값과 비교)
  취약: MAE가 전체의 1.3배 이상이거나, 미탐지율이 전체보다 15%p 이상 높음(실제 피크 10건 이상일 때만)
  양호: MAE가 전체의 0.8배 이하이면서, 미탐지율이 전체보다 높지 않음
  보통: 그 외.   조건에 해당하는 날이 3일 미만이면 '표본 부족'

실행 순서: 06 → 07 → 08
실행(터미널):  python 08_error_analysis.py --models models --alarm alarm --prep prep --out error_analysis
실행(Jupyter): %run 08_error_analysis.py --models models --alarm alarm --prep prep --out error_analysis
"""
import argparse
import json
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
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")
OUT = "error_analysis"
MAIN = "LGBM 생산량 포함"                                   # 수치 예측(예상값) 모델
ALARM = "LGBM 상한값 경보(피크 가중) 생산량 포함"              # 최종 경보 모델
UPPER = f"값: {ALARM}"                                        # 경보 모델의 상한값 수치
COMPARE = ["LGBM 생산량 제외", "시계열회귀 생산량 포함"]
HIGH_PEAK = 194                      # 학습 기간 상위 1% (요금을 정하는 높은 피크)
NEAR_MISS = 10                       # 오경보 중 실제값이 피크 기준 - 10 이상이면 '아슬아슬한 오경보'
BREAK = ["10:00", "12:00", "12:15", "12:30", "12:45", "15:00", "17:00", "17:15"]
RESTART = ["10:15", "10:30", "13:00", "13:15", "15:15", "15:30", "17:30", "17:45"]
HGROUP = {1: "단기(15분~1시간)", 2: "단기(15분~1시간)", 4: "단기(15분~1시간)",
          8: "중기(2~4시간)", 16: "중기(2~4시간)",
          32: "장기(8~24시간)", 48: "장기(8~24시간)", 64: "장기(8~24시간)", 96: "장기(8~24시간)"}
HORDER = ["단기(15분~1시간)", "중기(2~4시간)", "장기(8~24시간)"]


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
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# ------------------------------------------------------------------
# 조건 붙이기: 예측 대상 시각의 실제 상황
# ------------------------------------------------------------------
def add_conditions(p, q):
    q = q.sort_values("timestamp").reset_index(drop=True)
    actual = q["power"].where(q["suspect_day"] == 0)
    q["ramp"] = actual - actual.shift(1)                          # 직전 15분 대비 실제 변화
    ref = q[(q["split"] == "train") & (q["day_type"] == "주간가동일") & q["timestamp"].dt.hour.between(8, 17)
            & (q["생산량"] > 0)]["생산량"]
    c1, c2 = ref.quantile([1 / 3, 2 / 3])
    cols = ["timestamp", "기온", "생산량", "weekday", "holiday", "ramp"]
    p = p.merge(q[cols], left_on="target_time", right_on="timestamp", how="left")

    hh = p["target_time"].dt.strftime("%H:%M")
    hr = p["target_time"].dt.hour
    p["예측거리"] = p["horizon"].map(HGROUP)
    p["운영구간"] = np.select(
        [hh.isin(["07:00", "07:15", "07:30", "07:45"]), hh.isin(["08:00", "08:15", "08:30", "08:45"]),
         hh.isin(BREAK), hh.isin(RESTART), hr.between(9, 11), hr.between(13, 17), hr >= 18],
        ["기동준비", "아침기동직후", "휴식", "재기동직후", "오전근무", "오후근무", "저녁야간"], default="새벽")
    weekday_off = (p["day_type_target"] == "비가동일") & (p["weekday"] < 5) & (p["holiday"] == 0)
    p["가동상태"] = np.where(weekday_off, "평일 비가동(휴가 등)", p["day_type_target"])
    p["기온구간"] = pd.cut(p["기온"], [-50, 20, 25, 28, 50], right=False,
                         labels=["20℃ 미만", "20~25℃", "25~28℃", "28℃ 이상"]).astype(str)
    p["생산량구간"] = np.select([p["생산량"].isna(), p["생산량"] == 0, p["생산량"] <= c1, p["생산량"] <= c2],
                              ["기록없음", "0", "하", "중"], default="상")
    p["생산조건"] = np.select(
        [(p["생산량"] == 0) & (p["power"] >= 100), p["생산량"] == 0],
        ["생산량 0인데 가동 중(기록 불일치)", "생산량 0, 비가동"], default="생산량 기록 있음")
    p["실제변화"] = np.select([p["ramp"] >= 20, p["ramp"] <= -20], ["급상승(+20 이상)", "급하강(-20 이하)"],
                            default="완만")
    p["실제수준"] = np.select([p["power"] >= HIGH_PEAK, p["peak"] == 1, p["power"] >= 150],
                            ["높은 피크(194 이상)", "피크(179~193)", "고부하(150~178)"], default="그 외")
    return p


# ------------------------------------------------------------------
# 조건별 지표
# ------------------------------------------------------------------
def cond_metrics(g, m, alarm_col=None):
    """수치 오차는 모델 m(예상값), 미탐지·오경보는 경보 모델(alarm_col)로 계산한다."""
    err = g[m] - g["power"]                                       # 양수 = 과대예측, 음수 = 과소예측
    alarm = g[alarm_col if alarm_col else ALARM] == 1
    pk = g["peak"] == 1
    return pd.Series({
        "구간 수": len(g), "일수": g["target_date"].nunique(),
        "MAE": err.abs().mean(), "치우침(평균오차)": err.mean(),
        "피크 MAE": err[pk].abs().mean() if pk.any() else np.nan,
        "실제 피크 수": int(pk.sum()), "미탐지(FN)": int((pk & ~alarm).sum()),
        "미탐지율": (pk & ~alarm).sum() / pk.sum() if pk.any() else np.nan,
        "경보 수": int(alarm.sum()), "오경보(FP)": int((alarm & ~pk).sum()),
        "오경보율": (alarm & ~pk).sum() / alarm.sum() if alarm.any() else np.nan,
        "상한 미달률": (g["power"] > g[UPPER]).mean() if UPPER in g else np.nan,   # 실제가 상한값을 넘은 비율
    })


def judge(row, overall):
    if row["일수"] < 3:
        return "표본 부족"
    o = overall.loc[row["예측거리"]]
    ratio = row["MAE"] / o["MAE"]
    # 실제 피크가 10건 미만인 조건은 미탐지율이 우연에 크게 흔들리므로 판정에 쓰지 않는다
    fn_gap = (row["미탐지율"] - o["미탐지율"]) if (pd.notna(row["미탐지율"]) and row["실제 피크 수"] >= 10) else 0
    if ratio >= 1.3 or fn_gap >= 0.15:
        return "취약"
    if ratio <= 0.8 and fn_gap <= 0:
        return "양호"
    return "보통"


def condition_table(p, m, conds):
    overall = p.groupby("예측거리").apply(lambda g: cond_metrics(g, m))
    rows = []
    for c in conds:
        t = p.groupby(["예측거리", c]).apply(lambda g: cond_metrics(g, m)).reset_index()
        t = t.rename(columns={c: "조건값"})
        t.insert(1, "조건", c)
        rows.append(t)
    tbl = pd.concat(rows, ignore_index=True)
    tbl["MAE 배율(전체 대비)"] = tbl.apply(lambda r: r["MAE"] / overall.loc[r["예측거리"], "MAE"], axis=1)
    tbl["판정"] = tbl.apply(lambda r: judge(r, overall), axis=1)
    return overall, tbl


# ------------------------------------------------------------------
def main():
    global OUT, MAIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models")
    ap.add_argument("--alarm", default="alarm")
    ap.add_argument("--prep", default="prep")
    ap.add_argument("--out", default="error_analysis")
    ap.add_argument("--model", default=MAIN)
    args, _ = ap.parse_known_args()
    OUT, MAIN = args.out, args.model
    for sub in ["figs", "tables"]:
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    set_korean_font()
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 30)

    p = pd.read_csv(os.path.join(args.models, "test_predictions.csv.gz"),
                    parse_dates=["origin_time", "target_time", "target_date"])
    summ = json.load(open(os.path.join(args.models, "model_summary.json"), encoding="utf-8"))
    q = pd.read_csv(os.path.join(args.prep, "data_15min.csv"), parse_dates=["timestamp"])
    p = add_conditions(p, q)
    key = ["origin_time", "target_time", "horizon"]
    al = pd.read_csv(os.path.join(args.alarm, "test_alarms.csv.gz"), parse_dates=key[:2])
    p = p.merge(al[key + [ALARM, UPPER]], on=key, how="left")
    th = json.load(open(os.path.join(args.alarm, "alarm_thresholds.json"), encoding="utf-8"))
    thr = summ.get("피크 기준", 179)
    print(f"수치 예측 모델: {MAIN} / 경보 모델: {ALARM} (상한값 >= {th[ALARM]:.0f}이면 경보)")
    print(f"피크 기준 {thr:.0f}, 테스트 {p['target_date'].nunique()}일, 예측 {len(p):,}건")

    conds = ["운영구간", "가동상태", "기온구간", "생산량구간", "생산조건", "실제변화", "실제수준"]

    # ---------------- 1. 조건별 수치 예측오차 + 판정 ----------------
    section("1. 조건별 예측오차와 판정 (예측 거리 묶음별, 전체 대비)")
    overall, tbl = condition_table(p, MAIN, conds)
    print("[전체 기준값]")
    print("  (MAE·치우침·피크 MAE = 예상값 모델 / 미탐지율·오경보율·상한 미달률 = 경보 모델)")
    print(overall[["MAE", "치우침(평균오차)", "피크 MAE", "미탐지율", "오경보율", "상한 미달률"]].round(3).to_string())
    show_cols = ["예측거리", "조건", "조건값", "일수", "MAE", "MAE 배율(전체 대비)", "치우침(평균오차)",
                 "피크 MAE", "실제 피크 수", "미탐지율", "오경보율", "상한 미달률", "판정"]
    for c in conds:
        sub = tbl[tbl["조건"] == c][show_cols].copy()
        for col in ["MAE", "치우침(평균오차)", "피크 MAE"]:
            sub[col] = sub[col].round(1)
        for col in ["MAE 배율(전체 대비)", "미탐지율", "오경보율", "상한 미달률"]:
            sub[col] = sub[col].round(2)
        print(f"\n[{c}]")
        print(sub.drop(columns="조건").set_index(["예측거리", "조건값"]).to_string())
    save_table(tbl.set_index(["예측거리", "조건", "조건값"]), "1_condition_errors")

    verdict = tbl[tbl["판정"].isin(["취약", "양호"])].sort_values(["판정", "MAE 배율(전체 대비)"], ascending=[True, False])
    print("\n[판정 요약] 취약 = 오차가 크거나 피크를 자주 놓치는 조건 / 양호 = 확실히 잘 맞는 조건")
    print(verdict[["판정", "예측거리", "조건", "조건값", "일수", "MAE 배율(전체 대비)", "미탐지율"]]
          .round(2).to_string(index=False))
    save_table(verdict.set_index(["판정", "예측거리", "조건", "조건값"]), "6_verdict_summary")

    # 비교 모델: 같은 조건에서 다른 모델은 어땠나 (취약 조건 위주)
    cmp_rows = []
    for m in [MAIN] + [c for c in COMPARE if c in p.columns]:
        for c in ["가동상태", "생산조건", "실제수준"]:
            t = p.groupby(["예측거리", c]).apply(lambda g: cond_metrics(g, m)[["MAE", "미탐지율"]]).reset_index()
            t = t.rename(columns={c: "조건값"})
            t["조건"], t["모델"] = c, m
            cmp_rows.append(t)
    cmp = pd.concat(cmp_rows).pivot_table(index=["예측거리", "조건", "조건값"], columns="모델", values="MAE")
    save_table(cmp.round(2), "1b_model_comparison_by_condition")
    print("\n[모델 비교: 조건별 MAE]")
    print(cmp.round(1).to_string())

    # ---------------- 2. 미탐지(FN) 분석 ----------------
    section("2. 미탐지(FN): 실제 피크인데 최종 경보 모델이 경보를 안 울린 경우")
    pk = p[p["peak"] == 1].copy()
    pk["미탐지"] = (pk[ALARM] != 1).astype(int)
    pk["부족분"] = pk["power"] - pk[UPPER]                        # 상한값이 실제보다 얼마나 낮았나
    for c in ["운영구간", "기온구간", "생산조건", "실제변화"]:
        t = pk.groupby(["예측거리", c]).agg(피크수=("미탐지", "size"), 미탐지=("미탐지", "sum"),
                                            미탐지율=("미탐지", "mean"), 평균부족분=("부족분", "mean"))
        t = t[t["피크수"] >= 10]
        print(f"\n[{c}별 미탐지] (피크 10건 이상인 조건만)")
        print(t.round(2).to_string())
        save_table(t, f"2_fn_by_{c}")
    fn = pk[pk["미탐지"] == 1]
    print(f"\n미탐지된 피크의 상한값은 실제보다 평균 {fn['부족분'].mean():.1f} 낮았고, "
          f"그중 {(fn[UPPER] >= th[ALARM] - 10).mean():.0%}는 경보 기준과 10 이내 차이였다(아슬아슬하게 놓침).")

    # ---------------- 3. 오경보(FP) 분석 ----------------
    section("3. 오경보(FP): 피크가 아닌데 최종 경보 모델이 경보를 울린 경우")
    al = p[p[ALARM] == 1].copy()
    fp = al[al["peak"] == 0].copy()
    fp["유형"] = np.where(fp["power"] >= thr - NEAR_MISS, f"아슬아슬(실제 {thr - NEAR_MISS:.0f}~{thr - 1:.0f})",
                         np.where(fp["power"] >= 150, "고부하(150 이상)", "완전히 빗나감(150 미만)"))
    t = fp.groupby(["예측거리", "유형"]).size().unstack(fill_value=0)
    t["오경보 합계"] = t.sum(axis=1)
    print("[오경보 유형] 아슬아슬한 오경보는 실제로도 피크 직전이었으므로 대응해도 손해가 작다")
    print(t.to_string())
    save_table(t, "3_fp_types")
    for c in ["가동상태", "운영구간", "생산조건"]:
        tt = al.groupby(["예측거리", c]).agg(경보수=("peak", "size"), 오경보율=("peak", lambda s: 1 - s.mean()))
        tt = tt[tt["경보수"] >= 20]
        print(f"\n[{c}별 오경보율] (경보 20건 이상인 조건만)")
        print(tt.round(2).to_string())
        save_table(tt, f"3_fp_by_{c}")

    # ---------------- 4. 높은 피크의 사전 경보 ----------------
    section(f"4. 높은 피크({HIGH_PEAK} 이상)마다 '몇 시간 전부터' 경보가 울렸나")
    hp = p[p["power"] >= HIGH_PEAK]
    lead = hp.pivot_table(index="target_time", columns="horizon", values=ALARM, aggfunc="max")
    lead.columns = [f"{h / 4:g}시간 전" for h in lead.columns]
    info = hp.groupby("target_time").agg(실제=("power", "first"), 기온=("기온", "first"),
                                         운영구간=("운영구간", "first"))
    lead = info.join(lead)
    hours = [c for c in lead.columns if c.endswith("시간 전")]
    vals = lead[hours].fillna(0).values
    hvals = np.array([float(c.replace("시간 전", "")) for c in hours])
    earliest = [hvals[r == 1].max() if (r == 1).any() else 0 for r in vals]
    lead["가장 이른 경보(시간 전)"] = earliest
    print(lead.astype({h: "Int64" for h in hours}).to_string())
    save_table(lead, "4_high_peak_lead_time")
    e = np.array(earliest)
    print(f"\n높은 피크 {len(e)}건 중: 15분 전까지 경보 {np.mean(e >= 0.25):.0%}, 1시간 이상 전 경보 {np.mean(e >= 1):.0%}, "
          f"4시간 이상 전 {np.mean(e >= 4):.0%}, 하루 전 {np.mean(e >= 24):.0%}")

    fig, ax = plt.subplots(figsize=(10, max(3, 0.35 * len(lead) + 1)))
    for i, (_, r) in enumerate(lead.iterrows()):
        for j, h in enumerate(hours):
            v = r[h]
            ax.scatter(j, i, s=90, marker="o" if v == 1 else "x",
                       color="#C44E52" if v == 1 else "#7F7F7F")
    ax.set_xticks(range(len(hours))); ax.set_xticklabels(hours, rotation=30)
    ax.set_yticks(range(len(lead)))
    ax.set_yticklabels([f"{t:%m/%d %H:%M} ({int(r['실제'])})" for t, r in lead.iterrows()], fontsize=8)
    ax.invert_yaxis()
    ax.set_title(f"높은 피크({HIGH_PEAK} 이상)별 사전 경보: 빨간 점 = 경보 울림, 회색 x = 놓침")
    save_fig(fig, "4_high_peak_lead_time")

    # ---------------- 5. 실패 조건 자동 탐색 ----------------
    section("5. 예상값 오차가 큰 조건 조합 자동 탐색 (깊이 3 의사결정나무, 절대오차 기준)")
    feat = pd.get_dummies(p[["운영구간", "가동상태", "기온구간", "생산조건", "실제변화"]], prefix_sep=": ").astype(int)
    feat["예측거리(시간)"] = p["horizon"] / 4
    ae = (p[MAIN] - p["power"]).abs()
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=int(0.02 * len(p)), random_state=42).fit(feat, ae)
    t_ = tree.tree_
    names = list(feat.columns)

    def walk(node, path):
        if t_.children_left[node] == -1:
            return [(path, node)]
        f, th = names[t_.feature[node]], t_.threshold[node]
        if f == "예측거리(시간)":
            l, r = f"예측거리 <= {th:.2g}시간", f"예측거리 > {th:.2g}시간"
        else:
            l, r = f"{f} 아님", f"{f}"
        return walk(t_.children_left[node], path + [l]) + walk(t_.children_right[node], path + [r])

    leaves = pd.Series(tree.apply(feat), index=p.index)
    rows = []
    for path, node in walk(0, []):
        m = leaves == node
        rows.append({"조건 조합": " + ".join(path), "예측 수": int(m.sum()), "일수": p.loc[m, "target_date"].nunique(),
                     "MAE": ae[m].mean(), "전체 대비": ae[m].mean() / ae.mean()})
    rules = pd.DataFrame(rows).sort_values("MAE", ascending=False).reset_index(drop=True)
    pd.set_option("display.max_colwidth", 90)
    print(rules.round(2).to_string())
    save_table(rules, "5_error_rules")

    # ---------------- 그림: 실제 수준별 치우침, 조건별 MAE 배율 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    lv = ["그 외", "고부하(150~178)", "피크(179~193)", "높은 피크(194 이상)"]
    b = p.groupby(["실제수준", "예측거리"]).apply(lambda g: (g[MAIN] - g["power"]).mean()).unstack().reindex(lv)[HORDER]
    b.plot(kind="bar", ax=axes[0], color=["#4C72B0", "#DD8452", "#C44E52"])
    axes[0].axhline(0, color="black", lw=1)
    axes[0].set_ylabel("평균 오차 (음수 = 실제보다 낮게 예측)"); axes[0].set_xlabel("")
    axes[0].set_title("실제 전력이 높을수록 낮게 예측한다(과소예측)")
    axes[0].tick_params(axis="x", rotation=0)
    sel = tbl[(tbl["예측거리"] == "단기(15분~1시간)") & (tbl["판정"] != "표본 부족")
              & tbl["조건"].isin(["가동상태", "기온구간", "생산조건", "실제변화", "운영구간"])].copy()
    sel = sel.sort_values("MAE 배율(전체 대비)")
    colors = sel["판정"].map({"취약": "#C44E52", "양호": "#4C72B0", "보통": "#B0B0B0"})
    axes[1].barh(sel["조건"] + " | " + sel["조건값"], sel["MAE 배율(전체 대비)"], color=colors)
    axes[1].axvline(1, color="black", lw=1)
    axes[1].set_xlabel("MAE 배율 (1 = 단기 예측 전체 평균, 빨강 취약 / 파랑 양호)")
    axes[1].set_title("단기 예측(15분~1시간)에서 조건별 오차 크기")
    axes[1].tick_params(axis="y", labelsize=8)
    save_fig(fig, "1_bias_and_condition_errors")

    print(f"\n결과 저장 위치: {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
