"""저감 시나리오 Level 4 - 현실 제약을 엔진에 넣었을 때 결과가 얼마나 달라지나 (재배분_엔진.py 사용)

제약 4가지:
  (1) 이동 후보 슬롯 제한: 받는 슬롯을 '가동 중(전력 80 이상)' / '풀가동(130 이상)' / '휴식 슬롯만'으로 제한
  (2) 하루 관리 시간 상한: 하루에 가장 큰 초과 슬롯 N개(2, 4, 8개 = 30분, 1시간, 2시간)까지만 관리
  (3) 이동 방향: 양방향 / 뒤로만(미루기)
  (4) 이동 범위(최대 지연): +-30, 60, 120분
비교 기준은 '달성 가능한 최저 상한'(Level 3)과 상한 200, 190에서의 남은 초과분이다. 이동 단위는 연속과 30을 나란히 본다.

사용: python 현실제약.py        출력: 현실제약_결과/*.csv, 현실제약_결과/현실제약_리포트.md
      python 현실제약.py --test 자체 검증

한계: 제약의 값(80, 130, N)은 가정이다. 현장 제약(공정 순서, 품질)은 데이터로 알 수 없어 반영하지 못한다.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "현실제약_결과"
spec = importlib.util.spec_from_file_location("eng", HERE / "재배분_엔진.py")
eng = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eng)

WINDOWS = {"+-30분": 2, "+-60분": 4, "+-120분": 8}
UNITS = {"연속": None, "덩어리30": 30}
REST_TIMES = ("10:00", "12:00", "12:15", "12:30", "12:45", "15:00", "17:00", "17:15")
TOPN = {"하루 2슬롯(30분)": 2, "하루 4슬롯(1시간)": 4, "하루 8슬롯(2시간)": 8, "제한 없음": None}


def topn_mask(d, dates, cap, n):
    """하루에 cap을 가장 크게 넘는 슬롯 n개만 True. n=None이면 전부"""
    m = np.zeros(len(d), bool)
    over = np.flatnonzero(np.isfinite(d) & (d > cap))
    if n is None:
        m[over] = True
        return m
    for day in np.unique(dates[over]):
        idx = over[dates[over] == day]
        m[idx[np.argsort(-d[idx])[:n]]] = True
    return m


def lowest_cap_topn(d, dates, window, unit, n, bounds, lo=150):
    """하루 n슬롯만 관리할 때 달성 가능한 최저 상한. 관리 안 한 초과가 남으면 그 상한은 못 지킨 것으로 본다"""
    hi = int(np.ceil(np.nanmax(d)))
    while lo < hi:
        mid = (lo + hi) // 2
        out, info = eng.redistribute(d, dates, mid, window, 1.0, unit, topn_mask(d, dates, mid, n), bounds=bounds)
        if info["residual"] < 1e-6:
            hi = mid
        else:
            lo = mid + 1
    return hi


def test():
    d = np.array([210, 205, 100, 100, 215, 100.0])
    dates = np.array(["a"] * 6)
    assert topn_mask(d, dates, 200, 1).tolist() == [False, False, False, False, True, False]   # 가장 큰 초과 1개
    assert topn_mask(d, dates, 200, 2).tolist() == [True, False, False, False, True, False]
    assert topn_mask(d, dates, 200, None).tolist() == [True, True, False, False, True, False]
    dates2 = np.array(["a", "a", "a", "b", "b", "b"])
    d2 = np.array([210, 205, 100, 215, 205, 100.0])
    assert topn_mask(d2, dates2, 200, 1).tolist() == [True, False, False, True, False, False]   # 날짜별로 따로 가장 큰 1개
    print("자체 검증 4/4 PASS")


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
    t = q["datetime15"].dt.strftime("%H:%M").to_numpy()
    bounds = eng._day_bounds(dates)
    base_max = float(np.nanmax(d))
    ok = np.isfinite(d)
    cands = {"제한 없음": None, "가동 중만(전력 80 이상)": ok & (d >= 80), "풀가동만(130 이상)": ok & (d >= 130), "휴식 슬롯만": np.isin(t, REST_TIMES) & ok}
    pct = lambda c: f"{c} ({1 - c / base_max:.1%})"

    # ---- T1. 이동 후보 슬롯 제한 x 이동 범위 x 이동 단위: 달성 가능한 최저 상한 ----
    rows = []
    for cn, al in cands.items():
        for wn, w in WINDOWS.items():
            r = dict(후보=cn, 이동범위=wn)
            for un, u in UNITS.items():
                r[un] = pct(eng.lowest_cap(d, dates, w, 1.0, u, None, bounds=bounds, allowed=al))
            rows.append(r)
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "T1_이동후보제한_최저상한.csv", index=False, encoding="utf-8-sig")

    # ---- T2. 하루 관리 시간 상한 (양방향 +-60분) ----
    rows = []
    for nn, n in TOPN.items():
        r = dict(관리상한=nn)
        for un, u in UNITS.items():
            r[f"최저상한({un})"] = pct(lowest_cap_topn(d, dates, 4, u, n, bounds))
        for cap in (200, 190):
            _, info = eng.redistribute(d, dates, cap, 4, 1.0, None, topn_mask(d, dates, cap, n), bounds=bounds)
            full = float(np.nansum(np.clip(d - cap, 0, None)))
            r[f"상한{cap}_남은초과(연속)"] = round(info["residual"], 1)
            r[f"상한{cap}_해소율(연속)"] = f"{1 - info['residual'] / full:.0%}"
        rows.append(r)
    t2 = pd.DataFrame(rows)
    t2.to_csv(OUT / "T2_하루관리시간상한.csv", index=False, encoding="utf-8-sig")

    # ---- T3. 이동 방향: 양방향 vs 뒤로만 ----
    rows = []
    for dn, fw in (("양방향", False), ("뒤로만(미루기)", True)):
        for wn, w in WINDOWS.items():
            r = dict(방향=dn, 이동범위=wn)
            for un, u in UNITS.items():
                r[un] = pct(eng.lowest_cap(d, dates, w, 1.0, u, None, bounds=bounds, forward_only=fw))
            rows.append(r)
    t3 = pd.DataFrame(rows)
    t3.to_csv(OUT / "T3_이동방향.csv", index=False, encoding="utf-8-sig")

    L = ["# 현실 제약(Level 4) 결과 (자동 생성)", "",
         f"- 입력: `{eng.SRC.name}`, 현재 최고점 {base_max:.0f}. 괄호는 최고점 대비 감소율. 달성 가능한 최저 상한(정확해), 이동 비율 100%.", "",
         "## 이동 후보 슬롯 제한", md_table(t1), "", "## 하루 관리 시간 상한(양방향 +-60분)", md_table(t2), "", "## 이동 방향", md_table(t3), "",
         "## 주의", "- 제약 값(80, 130, N)은 가정이다. 현장 제약(공정 순서, 품질, 안전)은 반영하지 못했다.",
         "- 휴식 슬롯만 받는다고 제한하면 이동 범위 안에 휴식 슬롯이 있는 초과만 해소된다."]
    (OUT / "현실제약_리포트.md").write_text("\n".join(L), encoding="utf-8")
    print(md_table(t1))
    print(md_table(t2))
    print(md_table(t3))
    print(f"-> {OUT}")


if __name__ == "__main__":
    test() if "--test" in sys.argv else main()
