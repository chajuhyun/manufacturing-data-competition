"""저감 시나리오 - 재가동 분산 시나리오 (재배분_엔진.py 사용)

아이디어: 휴식 뒤 설비가 한꺼번에 켜질 때(점프) 생기는 초과를, 켜는 시각을 늦춰(뒤쪽 슬롯으로만) 나눠 담는다.
  대상: 상한 초과 슬롯 중 '+20 이상 점프가 직전 K슬롯(기본 2 = 30분) 안에 있었던' 슬롯
  방향: 뒤쪽으로만(지연), 지연 범위 15/30/60분
  크기: 연속 또는 덩어리(재가동 점프 중앙 36)
도착지 두 가지: B1 늦춘 부하가 바로 뒤 지연 범위 안 빈틈에 얹힘(보수적 하한) / B2 늦춘 부하가 가동이 끝난 뒤의 낮은 부하(137 미만) 슬롯에 얹힘(현실적)
비교: A 일반 이동(양방향 +-60분, 덩어리 30) / B1, B2 재가동 분산만 / C B 후 남은 것을 A로 처리

사용: python 재가동분산.py           (먼저 전처리 코드를 실행해 quarter_clean.csv가 있어야 함)
출력: 재가동분산_결과/*.csv, 재가동분산_결과/재가동분산_리포트.md

한계: 에너지 보존(옮긴 만큼 얹힘)으로 모의한다. B2의 '가동이 끝난 뒤'는 이후 지연 범위(1-4시간) 안의 전력 137 미만 슬롯으로 근사한 것이고, 실제 가동 종료 시각은 모른다. 점프 직후 슬롯의 초과가 점프 때문이라고 단정할 수 없다. 점프 36이 설비 하나인지 합산인지 모른다.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "재가동분산_결과"
THR, K = 20, 2                                # 점프 기준(+20), 점프 직후로 보는 슬롯 수(2 = 30분)
DELAYS = {"15분": 1, "30분": 2, "60분": 4}
UNITS = {"연속": None, "덩어리36": 36}
CAPS = [205, 200, 195, 190]
SCAN = range(170, 223)
LOW = 137                                     # 낮은 부하 슬롯의 기준(역추정 상태 경계: 이 값 미만이면 풀가동이 아님)
WAITS = {"1시간": 4, "2시간": 8, "4시간": 16}   # B2에서 늦춘 부하가 기다릴 수 있는 최대 시간(15분 슬롯 수). 풀가동 연속 길이 중앙 2시간, 90분위 4시간

spec = importlib.util.spec_from_file_location("eng", HERE / "재배분_엔진.py")
eng = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eng)


def after_jump(d, dates, k=K, thr=THR):
    """슬롯 i의 직전 k슬롯(자기 포함) 안에 같은 날 +thr 이상 점프가 있었는가"""
    same = np.r_[False, dates[1:] == dates[:-1]]
    jump = np.isfinite(d) & same & (d - np.r_[np.nan, d[:-1]] >= thr)
    out = np.zeros(len(d), bool)
    for j in range(k + 1):
        sh = np.r_[np.zeros(j, bool), jump[: len(d) - j]]
        same_day = np.r_[np.zeros(j, bool), dates[j:] == dates[: len(d) - j]] if j else np.ones(len(d), bool)
        out |= sh & same_day
    return out


def run(d, dates, bounds, cap, scen, mask_b):
    """시나리오별 이동 후 배열과 요약. scen: ('A',) / ('B1', 지연슬롯, u) / ('B2', 대기슬롯, u) / ('C1'|'C2', 슬롯, u)"""
    if scen[0] == "A":
        return eng.redistribute(d, dates, cap, 4, 1.0, 30, None, bounds=bounds)
    kind, w, u = scen
    low = (np.isfinite(d) & (d < LOW)) if kind.endswith("2") else None          # 도착지: 가동이 끝난 뒤 낮은 부하 슬롯
    out, info = eng.redistribute(d, dates, cap, w, 1.0, u, mask_b, allowed=low, bounds=bounds, forward_only=True)
    if kind[0] == "B":
        return out, info
    return eng.redistribute(out, dates, cap, 4, 1.0, 30, None, bounds=bounds)


def test():
    d = np.array([100, 100, 130, 100, 100, 100.0])      # 점프(+30)는 slot 2
    dates = np.array(["a"] * 6)
    assert after_jump(d, dates, 2).tolist() == [False, False, True, True, True, False]
    dates = np.array(["a", "a", "a", "b", "b", "b"])      # 날짜가 바뀌면 이어지지 않는다
    assert after_jump(d, dates, 2).tolist() == [False, False, True, False, False, False]
    print("자체 검증 2/2 PASS")


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.1f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(eng.SRC, parse_dates=["datetime15"]).sort_values("datetime15").reset_index(drop=True)
    d = q["demand15"].to_numpy(float)
    dates = q["datetime15"].dt.strftime("%Y-%m-%d").to_numpy()
    bounds = eng._day_bounds(dates)
    base_max = float(np.nanmax(d))
    mask_b = after_jump(d, dates)
    print(f"입력 {eng.SRC.name}: 최고점 {base_max:.0f}, 점프 직후({K * 15}분) 슬롯 {int(mask_b.sum()):,}개")

    # ---- T1. 대상 비율: 상한 초과 슬롯 중 점프 직후인 비율 (k = 0..3) ----
    rows = []
    for cap in (200, 190):
        over = np.isfinite(d) & (d > cap)
        r = dict(상한=cap, 초과슬롯=int(over.sum()))
        for k in (0, 1, 2, 3):
            r[f"점프 직후 {k * 15}분 안"] = f"{int((over & after_jump(d, dates, k)).sum())} ({(over & after_jump(d, dates, k)).sum() / over.sum():.0%})"
        rows.append(r)
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "T1_초과슬롯의_점프직후_비율.csv", index=False, encoding="utf-8-sig")

    # ---- T2. 상한별 시나리오 비교 ----
    scens = [("A 일반 이동(+-60분 양방향, 덩어리30)", ("A",))]
    for dn, w in DELAYS.items():
        for un, u in UNITS.items():
            scens.append((f"B1 바로 뒤 빈틈(지연 {dn}, {un})", ("B1", w, u)))
    for wn, w in WAITS.items():
        for un, u in UNITS.items():
            scens.append((f"B2 가동 끝난 뒤 낮은 부하(최대 {wn}, {un})", ("B2", w, u)))
    scens.append(("C1 B1(30분, 덩어리36) 후 A", ("C1", 2, 36)))
    scens.append(("C2 B2(2시간, 덩어리36) 후 A", ("C2", 8, 36)))
    rows = []
    for cap in CAPS:
        over_all = np.isfinite(d) & (d > cap)
        tot_ex = float(np.clip(d[over_all] - cap, 0, None).sum())
        n_target = int((over_all & mask_b).sum())
        for name, sc in scens:
            out, info = run(d, dates, bounds, cap, sc, mask_b)
            resid = info["residual"]
            rows.append(dict(상한=cap, 시나리오=name, 초과슬롯=int(over_all.sum()), 대상슬롯=int(over_all.sum()) if sc[0] == "A" else n_target,
                             해소슬롯=int((out[over_all] <= cap + 1e-6).sum()), 초과분_해소율=f"{1 - resid / tot_ex:.0%}" if tot_ex else "",
                             남은초과분=round(resid, 1), 새최고점=round(info["new_max"], 1)))
    t2 = pd.DataFrame(rows)
    t2.to_csv(OUT / "T2_상한별_시나리오비교.csv", index=False, encoding="utf-8-sig")

    # ---- T3. 시나리오별 달성 가능한 최저 최고점 (상한을 바꿔 가며 이동 후 최고점의 최솟값) ----
    rows = []
    for name, sc in scens:
        best = (base_max, None)
        for cap in SCAN:
            _, info = run(d, dates, bounds, cap, sc, mask_b)
            if info["new_max"] < best[0] - 1e-9:
                best = (info["new_max"], cap)
        rows.append(dict(시나리오=name, 최저_최고점=round(best[0], 1), 감소율=f"{1 - best[0] / base_max:.1%}", 그때의_상한=best[1]))
    t3 = pd.DataFrame(rows)
    t3.to_csv(OUT / "T3_시나리오별_최저최고점.csv", index=False, encoding="utf-8-sig")

    L = ["# 재가동 분산 시나리오 결과 (자동 생성)", "",
         f"- 대상: 상한 초과 슬롯 중 +{THR} 이상 점프가 직전 {K * 15}분 안에 있었던 슬롯(전체 슬롯 중 {int(mask_b.sum()):,}개가 점프 직후). 뒤쪽으로만 이동.",
         "- A는 일반 이동(양방향 +-60분, 덩어리 30). B1은 늦춘 부하가 바로 뒤 빈틈에 얹힘(보수적), B2는 가동이 끝난 뒤 낮은 부하(137 미만) 슬롯에 얹힘(현실적). C는 B 후 남은 것을 A로 처리. 현재 최고점 222.", "",
         "## 상한 초과 슬롯 중 점프 직후 비율", md_table(t1), "",
         "## 상한별 시나리오 비교", md_table(t2), "",
         "## 시나리오별 달성 가능한 최저 최고점", md_table(t3), "",
         "## 주의", "- 에너지 보존 모의다. B2의 가동 종료 시각은 이후 지연 범위 안의 낮은 부하 슬롯으로 근사한 것이다. 점프 직후 슬롯의 초과를 점프 때문이라고 단정할 수 없다.",
         "- 순차 기동의 가능 여부와 허용 지연은 현장 확인 전까지 가정이다. 최고점 222는 독립된 두 날에서만 나온 값이다."]
    (OUT / "재가동분산_리포트.md").write_text("\n".join(L), encoding="utf-8")
    print(md_table(t1))
    print(md_table(t2[t2.상한.isin([200, 190])]))
    print(md_table(t3))
    print(f"-> {OUT}")


if __name__ == "__main__":
    test() if "--test" in sys.argv else main()
