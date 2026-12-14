"""저감 시나리오 Level 7 - 팀원 예측 모델의 경보를 '관리할 시간'(마스크)으로 넣어 저감 달성률을 계산한다

질문: 완벽하게 예측해서 상한 초과 슬롯만 관리할 때(천장)에 비해, 모델이 경보한 슬롯만 관리하면 최고점을 얼마나 낮추나?
  저감 달성률(초과분) = (아무것도 안 했을 때 초과분 합 - 모델 마스크로 관리하고 남은 초과분) / (아무것도 안 했을 때 - 완벽 예측으로 관리하고 남은 초과분)
  저감 달성률(최고점) = (기존 최고점 - 모델 마스크의 새 최고점) / (기존 최고점 - 완벽 예측의 새 최고점)
  관리 비용 쪽: 경보 슬롯 수(=관리 시간), 헛경보(경보인데 초과가 아니었던 슬롯) 수와 비율, 초과 슬롯 탐지율.
경보 리드타임: 예측 거리 h(슬롯 수)의 경보는 대상 슬롯의 h슬롯 전에 울린다. 그 전에는 모르므로 부하를 앞으로 당길 수 있는 범위를 min(이동 범위, h)로 제한한다.
              뒤로 미루는 것은 항상 가능하다.

입력: 팀원 ML 파이프라인의 경보 파일 `ML/alarm/test_alarms.csv.gz` (07_peak_alarm.py 결과).
  필요한 열: origin_time, target_time, horizon(15분 슬롯 수), 그리고 경보 열(이름이 '포함' 또는 '제외'로 끝나고 값이 0 또는 1, '값: '으로 시작하지 않는 열).
  테스트 구간(8/1~9/14, 복제가 없는 기간)에서만 계산한다.
사용: python 모델연결_저감달성률.py [--alarms 경보파일경로]       출력: 모델연결_결과/*.csv, 모델연결_결과/모델연결_리포트.md
      python 모델연결_저감달성률.py --test    (손계산 예로 자체 검증)
경보 파일이 없으면 완벽 예측(천장) 기준선 표만 만든다.

한계: 헛경보의 비용(불필요한 설비 조정)은 슬롯 수로만 센다. 테스트 구간의 초과가 적어서(상한 200 초과 16슬롯) 달성률의 불확실성이 크다.
      이동 범위와 이동 단위는 가정이다. 마스크만 바꾸는 것이라 이동 가정은 Level 2-5와 같다.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "모델연결_결과"
ALARMS = HERE.parent / "ML" / "alarm" / "test_alarms.csv.gz"
TEST_START = "2021-08-01"
CAPS = [200, 194, 190]                       # 200: 기본 상한, 194: 팀 모델의 '높은 피크' 기준(상위 1%), 190: 보조
SCEN = {"연속, +-60분": (4, None), "덩어리30, +-60분": (4, 30)}
HORIZONS = [1, 4, 16, 48, 96]                # 15분, 1시간, 4시간, 12시간, 24시간 전 경보

spec = importlib.util.spec_from_file_location("eng", HERE / "재배분_엔진.py")
eng = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eng)


def achievement(base, perfect, model):
    """저감 달성률 = (기준 - 모델) / (기준 - 완벽). 완벽이 아무것도 줄이지 못하면 NaN"""
    gain = base - perfect
    return float((base - model) / gain) if gain > 1e-9 else np.nan


def evaluate(d, dates, bounds, cap, window, unit, flagged, horizon):
    """flagged: 경보가 울린 슬롯(불리언 배열). 반환 dict"""
    ok = np.isfinite(d)
    over = ok & (d > cap)
    base_ex = float(np.clip(d[ok] - cap, 0, None).sum())
    base_max = float(np.nanmax(d))
    _, perf = eng.redistribute(d, dates, cap, window, 1.0, unit, None, bounds=bounds)
    back = min(window, horizon)
    mask = flagged & over                      # 경보가 울렸고 실제로 넘은 슬롯만 관리 대상(경보만 있고 넘지 않은 슬롯은 옮길 것이 없다)
    _, mod = eng.redistribute(d, dates, cap, window, 1.0, unit, mask, bounds=bounds, back=back)
    n_flag, n_over = int(flagged.sum()), int(over.sum())
    return dict(초과슬롯=n_over, 경보슬롯=n_flag, 탐지슬롯=int(mask.sum()), 탐지율=round(mask.sum() / n_over, 3) if n_over else np.nan,
                헛경보슬롯=int((flagged & ~over).sum()), 헛경보비율=round(float((flagged & ~over).sum() / n_flag), 3) if n_flag else np.nan,
                기존초과분=round(base_ex, 1), 완벽_남은초과분=round(perf["residual"], 1), 모델_남은초과분=round(mod["residual"], 1),
                기존최고점=base_max, 완벽_새최고점=round(perf["new_max"], 1), 모델_새최고점=round(mod["new_max"], 1),
                달성률_초과분=round(achievement(base_ex, perf["residual"], mod["residual"]), 3),
                달성률_최고점=round(achievement(base_max, perf["new_max"], mod["new_max"]), 3))


def test():
    """손계산: 슬롯 5개 중 3개가 상한 200을 넘고(210, 205, 215), 이웃 빈틈이 충분한 날"""
    d = np.array([100, 210, 100, 205, 100, 100, 215, 100.0])
    dates = np.array(["a"] * 8)
    b = eng._day_bounds(dates)
    over = d > 200
    r = evaluate(d, dates, b, 200, 4, None, over.copy(), 96)                  # 완벽한 경보: 달성률 1
    assert r["달성률_초과분"] == 1.0 and r["달성률_최고점"] == 1.0 and r["헛경보슬롯"] == 0 and r["탐지율"] == 1.0
    r = evaluate(d, dates, b, 200, 4, None, np.zeros(8, bool), 96)            # 경보 없음: 달성률 0
    assert r["달성률_초과분"] == 0.0 and r["달성률_최고점"] == 0.0
    flag = np.zeros(8, bool)
    flag[1] = True                                                             # 210만 잡았다(215를 놓침)
    r = evaluate(d, dates, b, 200, 4, None, flag, 96)
    assert r["탐지슬롯"] == 1 and abs(r["모델_남은초과분"] - 20.0) < 1e-6      # 205와 215의 초과 5+15가 그대로 남음
    assert abs(r["달성률_초과분"] - 10 / 30) < 1e-3                            # 줄인 양 10 / 가능한 양 30
    flag[[0, 2, 4]] = True                                                     # 초과가 아닌 슬롯에도 경보 -> 헛경보 3개
    r = evaluate(d, dates, b, 200, 4, None, flag, 96)
    assert r["헛경보슬롯"] == 3 and abs(r["헛경보비율"] - 0.75) < 1e-9
    print("자체 검증 4/4 PASS")


def main(alarm_path):
    OUT.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(eng.SRC, parse_dates=["datetime15"]).sort_values("datetime15").reset_index(drop=True)
    q = q[q["datetime15"] >= TEST_START].reset_index(drop=True)
    d = q["demand15"].to_numpy(float)
    dates = q["datetime15"].dt.strftime("%Y-%m-%d").to_numpy()
    bounds = eng._day_bounds(dates)
    pos = pd.Series(np.arange(len(q)), index=q["datetime15"])
    print(f"테스트 구간 {q['datetime15'].min()} ~ {q['datetime15'].max()}, 슬롯 {len(q):,}, 최고점 {np.nanmax(d):.0f}, "
          + ", ".join(f"상한 {c} 초과 {int((d > c).sum())}슬롯" for c in CAPS))

    # ---- T1. 완벽 예측(천장) 기준선: 모델이 없을 때 이 표가 비교 기준 ----
    rows = []
    for cap in CAPS:
        for sn, (w, u) in SCEN.items():
            ok = np.isfinite(d)
            _, perf = eng.redistribute(d, dates, cap, w, 1.0, u, None, bounds=bounds)
            rows.append(dict(상한=cap, 이동=sn, 초과슬롯=int((ok & (d > cap)).sum()), 기존초과분=round(float(np.clip(d[ok] - cap, 0, None).sum()), 1),
                             완벽_남은초과분=round(perf["residual"], 1), 완벽_새최고점=round(perf["new_max"], 1), 기존최고점=float(np.nanmax(d))))
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "T1_완벽예측_기준선.csv", index=False, encoding="utf-8-sig")

    t2 = None
    if Path(alarm_path).exists():
        al = pd.read_csv(alarm_path, parse_dates=["origin_time", "target_time"])
        cols = [c for c in al.columns if c.endswith(("포함", "제외")) and not c.startswith("값: ")]
        print(f"경보 파일 {alarm_path}: 경보 열 {len(cols)}개 {cols}")
        rows = []
        for col in cols:
            for h in [x for x in HORIZONS if x in set(al["horizon"])]:
                g = al[al["horizon"] == h]
                flagged = np.zeros(len(q), bool)
                idx = pos.reindex(g.loc[g[col] == 1, "target_time"]).dropna().astype(int).to_numpy()
                flagged[idx] = True
                for cap in CAPS:
                    for sn, (w, u) in SCEN.items():
                        rows.append(dict(경보=col, 리드타임_시간=h / 4, 상한=cap, 이동=sn, **evaluate(d, dates, bounds, cap, w, u, flagged, h)))
        t2 = pd.DataFrame(rows)
        t2.to_csv(OUT / "T2_모델별_저감달성률.csv", index=False, encoding="utf-8-sig")
    else:
        print(f"경보 파일이 없어(찾은 경로: {alarm_path}) 완벽 예측 기준선만 만들었다.")

    def md(df):
        c = list(df.columns)
        return "\n".join(["| " + " | ".join(c) + " |", "|" + "---|" * len(c)] + ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for _, r in df.iterrows()])

    L = ["# 모델 연결(Level 7) 결과 (자동 생성)", "",
         f"- 테스트 구간 {TEST_START} ~ 9/14(복제 없는 기간), 슬롯 {len(q):,}개. 완벽 예측(천장)은 상한 초과 슬롯을 전부 관리하는 경우다.", "",
         "## 완벽 예측(천장) 기준선", md(t1), ""]
    if t2 is not None:
        L += ["## 모델 경보별 저감 달성률", md(t2), ""]
    else:
        L += ["## 모델 경보별 저감 달성률", "- 경보 파일(`ML/alarm/test_alarms.csv.gz`)이 없어 아직 계산하지 않았다. 07_peak_alarm.py를 실행한 뒤 이 코드를 다시 실행한다.", ""]
    L += ["## 주의", "- 테스트 구간의 상한 초과 슬롯이 적어서(상한 200 초과 16슬롯) 달성률의 불확실성이 크다. 상한 194, 190 결과를 함께 본다.",
          "- 헛경보의 비용은 슬롯 수로만 센다. 이동 범위와 이동 단위는 가정이다."]
    (OUT / "모델연결_리포트.md").write_text("\n".join(L), encoding="utf-8")
    print(md(t1))
    print(f"-> {OUT}")


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
    else:
        a = sys.argv[sys.argv.index("--alarms") + 1] if "--alarms" in sys.argv else ALARMS
        main(a)
