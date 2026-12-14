"""저감 시나리오 Level 2, 3 - 재배분 시뮬레이션 엔진 (최대유량, 정확해)

Level 2  redistribute(): 상한(cap)을 넘은 초과분을 같은 날 이동 범위 안 이웃 슬롯의 빈틈으로 '정확히' 최대한 옮긴다.
         하루씩 그래프를 만든다: 출발 -> 초과 슬롯(용량=초과분) -> 이동 범위 안 이웃(제한 없음) -> 도착(용량=이웃 빈틈).
         이웃 빈틈을 여러 초과 슬롯이 나눠 쓰는 효과까지 반영하므로 개별 판정(낙관) >= 이 값 >= 그리디(보수) 순서가 된다.
         옵션: 이동 비율 alpha, 이동 단위 unit(덩어리 크기. 초과분은 unit의 배수로 올림해 옮기고 이웃은 unit의 배수만 받는다),
               관리할 슬롯 mask, 받을 수 있는 슬롯 allowed.
Level 3  lowest_cap(): redistribute가 잔여 0으로 성공하는 가장 낮은 정수 상한을 이분 탐색으로 찾는다.

사용: python 재배분_엔진.py            (먼저 전처리 코드를 실행해 quarter_clean.csv가 있어야 함)
      python 재배분_엔진.py --test     (손계산 예로 자체 검증)
출력: 재배분_엔진_결과/*.csv, 재배분_엔진_결과/재배분_엔진_리포트.md

한계: 산술 시나리오다(총 전력량 보존). 빈틈은 '그 슬롯의 전력이 cap보다 낮다'는 뜻일 뿐 실제로 일을 더 할 수 있다는 뜻이 아니다.
      이동 단위 u는 역추정(공장 합산 점프 크기)에서 온 가정이다. 전력 단위는 미확인(상대값).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "데이터전처리" / "원본 데이터 오류고치기 결과" / "quarter_clean.csv"
OUT = HERE / "재배분_엔진_결과"

SC = 100                      # 연속 이동은 0.01 단위 정수로 바꿔 푼다(최대유량이 정수 용량만 받기 때문)
INF = 10 ** 9
WINDOWS = {"+-15분": 1, "+-30분": 2, "+-45분": 3, "+-60분": 4, "+-90분": 6, "+-120분": 8, "+-180분": 12}   # 15분 슬롯 수
BASE_WIN = "+-60분"
UNITS = [None, 20, 30, 40, 56]        # 이동 단위. None=연속. 30이 기본, 20/40은 민감도, 56은 풀가동 증분 전체
ALPHAS = [1.0, 0.5, 0.25]
CAPS = [210, 205, 200, 195, 190, 180]
WORK_SEGS = ["아침기동직후", "오전근무", "재기동직후", "오후근무"]


def segment(t):
    """운영 구간 시간표(판정형_초안.py 와 동일)"""
    if t <= "06:45":
        return "새벽"
    if t <= "07:45":
        return "기동준비"
    if t <= "08:45":
        return "아침기동직후"
    if t in ("10:00", "12:00", "12:15", "12:30", "12:45", "15:00", "17:00", "17:15"):
        return "휴식"
    if t in ("10:15", "10:30", "13:00", "13:15", "15:15", "15:30", "17:30", "17:45"):
        return "재기동직후"
    if "09:00" <= t <= "11:45":
        return "오전근무"
    if "13:30" <= t <= "17:59":
        return "오후근무"
    return "저녁야간"


def _day_bounds(dates):
    cut = np.flatnonzero(dates[1:] != dates[:-1]) + 1
    return list(zip(np.r_[0, cut], np.r_[cut, len(dates)]))


def redistribute(d, dates, cap, window, alpha=1.0, unit=None, mask=None, allowed=None, bounds=None, forward_only=False, back=None):
    """초과분을 최대유량으로 옮긴다. d: 15분 값(NaN=사용 불가, 같은 날은 연속된 슬롯), dates: 날짜 배열.
    forward_only=True면 뒤쪽(시간이 늦은) 슬롯으로만 옮긴다(켜는 시각을 늦추는 재가동 분산).
    back: 앞쪽(시간이 이른) 슬롯으로 옮길 수 있는 최대 슬롯 수. None이면 window와 같다. 경보 리드타임이 짧으면 앞으로 당길 수 없어서 back=리드타임 슬롯 수로 둔다(Level 7).
    반환: (이동 후 배열, dict(n_over, n_cleared, moved, unmoved, residual, new_max))"""
    n = len(d)
    out = d.copy()
    ok = np.isfinite(d)
    over_all = ok & (d > cap) & (mask if mask is not None else True)
    moved = short = 0.0                      # short: 옮기려 했지만 빈틈이 모자라 못 옮긴 양(alpha 때문에 남기는 몫은 제외)
    for s, e in (bounds or _day_bounds(dates)):
        ov = np.flatnonzero(over_all[s:e]) + s
        if len(ov) == 0:
            continue
        seg = np.arange(s, e)
        gap = np.where(ok[s:e], np.clip(cap - np.nan_to_num(d[s:e]), 0, None), 0.0)
        rc = seg[(gap > 0) & (allowed[s:e] if allowed is not None else True)]        # 받을 수 있는 슬롯
        ex = (d[ov] - cap) * alpha
        step = (1.0 / SC) if unit is None else float(unit)
        if unit is None:
            need = np.ceil(ex * SC - 1e-6).astype(np.int64)
        else:
            need = np.ceil(ex / unit - 1e-9).astype(np.int64)
        if len(rc) == 0:
            short += need.sum() * step
            continue
        if unit is None:
            room = np.floor((cap - d[rc]) * SC + 1e-6).astype(np.int64)
        else:
            room = np.floor((cap - d[rc]) / unit + 1e-9).astype(np.int64)
        a, b = len(ov), len(rc)
        S, T = 0, a + b + 1
        rows, cols, caps = [], [], []
        for k in range(a):
            rows.append(S); cols.append(1 + k); caps.append(int(need[k]))
        for k in range(b):
            rows.append(1 + a + k); cols.append(T); caps.append(int(room[k]))
        for k in range(a):
            dist = rc - ov[k]
            bk = 0 if forward_only else (window if back is None else back)
            near = np.flatnonzero(((dist > 0) & (dist <= window)) | ((dist < 0) & (-dist <= bk)))
            rows += [1 + k] * len(near); cols += (1 + a + near).tolist(); caps += [INF] * len(near)
        g = csr_matrix((np.array(caps, dtype=np.int32), (rows, cols)), shape=(T + 1, T + 1))
        res = maximum_flow(g, S, T)
        f = res.flow.tocsr()
        short += (need.sum() - res.flow_value) * step
        for k in range(a):
            row = f[1 + k]
            for j, v in zip(row.indices, row.data):
                if v > 0 and a < j <= a + b:
                    amt = v * step
                    out[ov[k]] -= amt
                    out[rc[j - 1 - a]] += amt
                    moved += amt
    resid = float(np.nansum(np.clip(out - cap, 0, None)))
    over_idx = np.flatnonzero(over_all)
    return out, dict(n_over=len(over_idx), n_cleared=int((out[over_idx] <= cap + 1e-6).sum()), moved=moved, unmoved=float(short),
                     residual=resid, new_max=float(np.nanmax(out)))


def lowest_cap(d, dates, window, alpha=1.0, unit=None, mask=None, lo=100, bounds=None, forward_only=False, allowed=None):
    """옮기려는 양(초과분 x alpha)을 빈틈에 전부 옮길 수 있는 가장 낮은 정수 상한(이분 탐색). 상한이 높을수록 쉬워진다는 단조성을 쓴다.
    alpha가 1 미만이면 옮기지 않기로 한 몫이 상한 위에 남으므로 새 최고점은 이 상한보다 높을 수 있다(redistribute의 new_max를 함께 본다)."""
    bounds = bounds or _day_bounds(dates)
    hi = int(np.ceil(np.nanmax(d)))
    while lo < hi:
        mid = (lo + hi) // 2
        _, info = redistribute(d, dates, mid, window, alpha, unit, mask, allowed=allowed, bounds=bounds, forward_only=forward_only)
        if info["unmoved"] < 1e-6:
            hi = mid
        else:
            lo = mid + 1
    return hi


def individual_pass(d, dates, cap, window, alpha=1.0, unit=None, mask=None):
    """개별 판정(낙관): 슬롯을 하나씩 따로 보고 (초과분 x alpha)가 이웃 빈틈 합 이하인지(unit이 있으면 덩어리 수로). 반환 (초과 슬롯 수, 통과 수)"""
    n = len(d)
    idx = np.flatnonzero(np.isfinite(d) & (d > cap) & (mask if mask is not None else True))
    ok = 0
    for i in idx:
        nb = [j for j in range(max(0, i - window), min(n, i + window + 1)) if j != i and dates[j] == dates[i] and np.isfinite(d[j])]
        gap = np.clip(cap - d[nb], 0, None) if nb else np.zeros(0)
        ex = (d[i] - cap) * alpha
        if unit is None:
            ok += gap.sum() >= ex - 1e-9
        else:
            ok += np.floor(gap / unit + 1e-9).sum() >= np.ceil(ex / unit - 1e-9)
    return len(idx), int(ok)


def test():
    """손으로 계산한 예. 공유 효과(개별 통과인데 정확해는 실패)와 이동 단위를 포함한다."""
    A = np.array
    dt = lambda n: np.array(["a"] * n)
    out, i = redistribute(A([195, 210, 195.0]), dt(3), 200, 1)                       # 빈틈 5+5 = 초과 10 -> 전부 이동
    assert i["residual"] < 1e-9 and out.tolist() == [200, 200, 200] and i["moved"] == 10
    out, i = redistribute(A([196, 210, 196.0]), dt(3), 200, 1)                       # 빈틈 4+4 = 8 < 10 -> 잔여 2
    assert abs(i["residual"] - 2) < 1e-9 and abs(out[1] - 202) < 1e-9
    d = A([204, 196, 204.0])                                                         # 이웃(196)을 두 초과 슬롯이 공유
    assert individual_pass(d, dt(3), 200, 1) == (2, 2)                               # 개별 판정은 둘 다 통과(낙관)
    out, i = redistribute(d, dt(3), 200, 1)
    assert abs(i["residual"] - 4) < 1e-9 and abs(out.sum() - d.sum()) < 1e-9         # 정확해는 잔여 4, 총량 보존
    d = A([195, 210, 195.0])                                                         # 이동 단위
    assert redistribute(d, dt(3), 200, 1, unit=5)[1]["residual"] < 1e-9              # 덩어리 2개, 이웃이 각 1덩어리 받음
    assert abs(redistribute(d, dt(3), 200, 1, unit=10)[1]["residual"] - 10) < 1e-9   # 덩어리 10은 이웃(빈틈 5)이 못 받음
    out, i = redistribute(A([195, 210, 195.0]), np.array(["a", "a", "b"]), 200, 1)   # 오른쪽이 다른 날 -> 왼쪽 5만 가능
    assert abs(i["residual"] - 5) < 1e-9
    assert redistribute(A([195, 195, 210.0]), dt(3), 200, 2, forward_only=True)[1]["residual"] == 10   # 뒤쪽 슬롯이 없으면 못 옮김
    assert redistribute(A([210, 195, 195.0]), dt(3), 200, 2, forward_only=True)[1]["residual"] == 0    # 뒤쪽 빈틈 5+5로 해결
    assert redistribute(A([195, 195, 210.0]), dt(3), 200, 2, back=1)[1]["residual"] == 5               # 앞으로는 1슬롯만 닿아 빈틈 5만 쓴다
    assert redistribute(A([195, 195, 210.0]), dt(3), 200, 2, back=2)[1]["residual"] == 0               # 2슬롯까지 닿으면 5+5
    out, i = redistribute(A([195, 210, 195.0]), dt(3), 200, 1, alpha=0.5)            # 초과 10의 절반(5)만 옮김 -> 나머지 5는 남음
    assert abs(i["residual"] - 5) < 1e-9
    d = A([199, 199, 215, 199, 100.0])                                               # 이동 범위: 1이면 빈틈 1+1 = 2, 3이면 100짜리 슬롯까지 닿음
    assert abs(redistribute(d, dt(5), 200, 1)[1]["residual"] - 13) < 1e-9
    assert redistribute(d, dt(5), 200, 3)[1]["residual"] < 1e-9
    assert lowest_cap(A([195, 210, 195.0]), dt(3), 1) == 200                         # 평평하게 펴면 200(총량 600/3)
    assert lowest_cap(A([195, 210, 195.0]), dt(3), 1, alpha=0.5) == 198              # 초과의 절반이 이웃 빈틈에 들어가는 가장 낮은 상한
    assert abs(redistribute(A([195, 210, 195.0]), dt(3), 198, 1, alpha=0.5)[1]["new_max"] - 204) < 1e-9   # 안 옮기기로 한 절반(6)은 남음
    print("자체 검증 16/16 PASS")


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.1f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(SRC, parse_dates=["datetime15"]).sort_values("datetime15").reset_index(drop=True)
    d = q["demand15"].to_numpy(float)
    dates = q["datetime15"].dt.strftime("%Y-%m-%d").to_numpy()
    q["seg"] = q["datetime15"].dt.strftime("%H:%M").map(segment)
    q["win"] = np.select([q.datetime15.dt.month <= 3, q.datetime15.dt.month <= 6], ["1분기(1~3월)", "2분기(4~6월)"], "3분기(7~9/14)")
    bounds = _day_bounds(dates)
    base_max = float(np.nanmax(d))
    w0 = WINDOWS[BASE_WIN]
    un = lambda u: "연속" if u is None else u
    print(f"입력 {SRC.name}: {len(d):,}슬롯, 최고점 {base_max:.0f}, 관리 시간=상한 초과 전부(오염일은 NaN이라 제외)")

    # ---- T1. 상한 x 이동 범위 (연속, 이동 비율 100%): 잔여와 새 최고점 ----
    rows = []
    for cap in CAPS:
        for wn, w in WINDOWS.items():
            _, info = redistribute(d, dates, cap, w, bounds=bounds)
            rows.append(dict(상한=cap, 이동범위=wn, 초과슬롯=info["n_over"], 해소슬롯=info["n_cleared"], 잔여=round(info["residual"], 1),
                             새최고점=round(info["new_max"], 1), 최고점감소율=round(1 - info["new_max"] / base_max, 4)))
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "T1_상한x이동범위.csv", index=False, encoding="utf-8-sig")

    # ---- T2. Level 3: 달성 가능한 최저 상한 (이동 범위 x 이동 단위, 이동 비율 100%) ----
    rows = []
    for wn, w in WINDOWS.items():
        r = dict(이동범위=wn)
        for u in UNITS:
            c = lowest_cap(d, dates, w, 1.0, u, bounds=bounds)
            r[f"u={un(u)}"] = c
        rows.append(r)
    t2 = pd.DataFrame(rows)
    t2.to_csv(OUT / "T2_최저상한_이동범위x이동단위.csv", index=False, encoding="utf-8-sig")
    t2r = t2.copy()
    for c in t2.columns[1:]:
        t2r[c] = [f"{v} ({1 - v / base_max:.1%})" for v in t2[c]]

    # ---- T3. 이동 비율 민감도 (연속과 u=30, 최저 상한) ----
    rows = []
    for wn, w in WINDOWS.items():
        r = dict(이동범위=wn)
        for u in (None, 30):
            for a in ALPHAS:
                c = lowest_cap(d, dates, w, a, u, bounds=bounds)
                r[f"u={un(u)}, {a:.0%}"] = f"{c} (새 최고점 {redistribute(d, dates, c, w, a, u, bounds=bounds)[1]['new_max']:.0f})"
        rows.append(r)
    t3 = pd.DataFrame(rows)
    t3.to_csv(OUT / "T3_최저상한_이동비율.csv", index=False, encoding="utf-8-sig")

    # ---- T4. 개별 판정(낙관) vs 정확해: 공유 효과. 상한 x 범위 x 단위 ----
    rows = []
    for cap in (200, 190):
        for wn in ("+-30분", "+-60분", "+-120분"):
            w = WINDOWS[wn]
            for u in UNITS:
                n_over, ok = individual_pass(d, dates, cap, w, 1.0, u)
                _, info = redistribute(d, dates, cap, w, 1.0, u, bounds=bounds)
                rows.append(dict(상한=cap, 이동범위=wn, 이동단위=un(u), 초과슬롯=n_over, 개별판정_통과=ok, 정확해_해소슬롯=info["n_cleared"],
                                 정확해_잔여=round(info["residual"], 1), 정확해_새최고점=round(info["new_max"], 1), 달성="예" if info["residual"] < 1e-6 else "아니오"))
    t4 = pd.DataFrame(rows)
    t4.to_csv(OUT / "T4_개별판정_vs_정확해.csv", index=False, encoding="utf-8-sig")

    # ---- T5. 구간별, 분기별 (상한 200, 기본 이동 범위, 연속과 u=30): 어디서 못 옮기나 ----
    rows = []
    for u in (None, 30):
        out, info = redistribute(d, dates, CAPS[2], w0, 1.0, u, bounds=bounds)
        res = np.clip(out - CAPS[2], 0, None)
        over = np.isfinite(d) & (d > CAPS[2])
        for key, col in (("구간", "seg"), ("분기", "win")):
            for lab, idx in q.groupby(col).groups.items():
                idx = np.asarray(idx)
                if over[idx].sum():
                    rows.append(dict(이동단위=un(u), 구분=key, 값=lab, 초과슬롯=int(over[idx].sum()), 잔여=round(float(np.nansum(res[idx])), 1)))
    t5 = pd.DataFrame(rows)
    t5.to_csv(OUT / "T5_구간별_분기별_잔여.csv", index=False, encoding="utf-8-sig")

    # ---- 리포트 ----
    k = t4[(t4.이동범위 == BASE_WIN) & (t4.상한.isin([200, 190]))].drop(columns=["이동범위"])
    L = ["# 재배분 엔진(Level 2, 3, 최대유량 정확해) 결과 (자동 생성)", "",
         f"- 입력: `{SRC.name}`, 현재 최고점 {base_max:.0f}. 관리 시간은 상한 초과 전부, 같은 날 안에서만 이동, 이동 비율 기본 100%, 이동 범위 기본 {BASE_WIN}.",
         "- 이동 단위 u: `연속`은 조금씩 쪼개 옮김, 숫자는 그 크기의 덩어리로만 옮김(역추정 점프 크기: 기본 30, 민감도 20과 40, 56은 풀가동 증분 전체).", "",
         "## Level 3. 달성 가능한 최저 상한 (괄호는 현재 최고점 대비 감소율)", md_table(t2r), "",
         f"## 상한 200, 190에서 개별 판정과 정확해 ({BASE_WIN})", md_table(k), "",
         "## 이동 비율 민감도(최저 상한)", md_table(t3), "",
         "## 구간별, 분기별 잔여(상한 200)", md_table(t5), "",
         "## 주의", "- 개별 판정(낙관) >= 정확해 >= 그리디(보수) 순서다. 이 표의 정확해가 같은 입력에서 달성 여부의 기준이다.",
         "- 이동 단위 u와 이동 범위는 현장 확인 전까지 가정이다. 결과 옆에 항상 가정을 적는다.",
         "- 복제일(1, 2분기의 같은 날 복사본)은 독립 표본이 아니다. 최고점 222는 독립된 두 날(1월 29일, 7월 19일)에서만 나온 값이다."]
    (OUT / "재배분_엔진_리포트.md").write_text("\n".join(L), encoding="utf-8")
    print(md_table(t2))
    print(md_table(k))
    print(f"-> {OUT}")


if __name__ == "__main__":
    test() if "--test" in sys.argv else main()
