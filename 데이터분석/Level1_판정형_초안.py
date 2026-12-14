"""저감 시나리오 Level 1 - 판정형 초안 (개별 판정)

질문: 상한(cap)을 넘은 슬롯마다 '초과분 x 이동 비율'이 같은 날 이동 범위 안 이웃 슬롯의 빈틈 합 이하인가?
방식: 슬롯을 하나씩 따로 본다(이웃 빈틈을 다른 초과 슬롯과 나눠 쓰는 효과는 반영하지 않는다).
      그래서 이 결과는 '달성의 필요조건'(낙관적 판정)이다. 정확한 달성 여부는 최대유량 엔진(Level 2)에서 정한다.
입력 조건: 팀 노션 '판정형 초안 : 엔진에 넣을 데이터 근거 결론' 의 조건표(상한 200/190, 범위 +-60분, 이동 비율 100/50/25%).

사용: python Level1_판정형_초안.py       (먼저 전처리 코드를 실행해 quarter_clean.csv가 있어야 함)
출력: Level1_판정형_초안_결과/*.csv, Level1_판정형_초안_결과/판정형_초안_리포트.md
      (자체 검증: python Level1_판정형_초안.py --test)

한계: 빈틈은 '그 슬롯의 전력이 cap보다 낮다'는 뜻일 뿐 실제로 일을 더 할 수 있다는 뜻이 아니다. 전력 단위는 미확인(상대값).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "데이터전처리" / "원본 데이터 오류고치기 결과" / "quarter_clean.csv"
OUT = HERE / "Level1_판정형_초안_결과"

# ---------------- 설정 (노션 결론 페이지의 조건표) ----------------
CAP, CAP2 = 200, 190                          # 기본/보조 상한
CAPS = [210, 205, 200, 195, 190, 180]         # 요약표에 보여줄 상한
WINDOWS = {"+-30분": 2, "+-60분": 4, "+-120분": 8}   # 15분 슬롯 수. 기본 +-60분
BASE_WIN = "+-60분"
ALPHAS = [1.0, 0.5, 0.25]                     # 초과분 중 옮길 수 있는 비율. 기본 100%
SCAN = range(170, 223)                        # 개별 판정이 전부 통과하는 최저 상한 탐색 범위
WORK_SEGS = ["아침기동직후", "오전근무", "재기동직후", "오후근무"]


def segment(t):
    """운영 구간 시간표(저감_시나리오.py 와 동일). 위 파일이 없어도 동작하도록 같은 규칙을 둔다."""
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


def judge(d, dates, cap, window, alpha=1.0, mask=None):
    """cap 초과 슬롯별 개별 판정. d: 15분 값(NaN=사용 불가), dates: 날짜 배열(같은 날 안에서만 이동).
    반환 DataFrame(index=슬롯 위치): over, gap(이웃 빈틈 합), gap_hour(같은 한 시간 안 빈틈 합), ratio=gap/(over*alpha), ok"""
    n = len(d)
    idx = np.where((d > cap) & (mask if mask is not None else True))[0]
    rows = []
    for i in idx:
        lo, hi = max(0, i - window), min(n, i + window + 1)
        nb = np.array([j for j in range(lo, hi) if j != i and dates[j] == dates[i] and np.isfinite(d[j])], dtype=int)
        gap = np.clip(cap - d[nb], 0, None) if len(nb) else np.zeros(0)
        same_h = (nb // 4 == i // 4) if len(nb) else np.zeros(0, bool)
        need = (d[i] - cap) * alpha
        rows.append(dict(pos=i, over=d[i] - cap, gap=float(gap.sum()), gap_hour=float(gap[same_h].sum()),
                         ratio=float(gap.sum() / need), ok=bool(gap.sum() >= need - 1e-9), ok_hour=bool(gap[same_h].sum() >= need - 1e-9)))
    return pd.DataFrame(rows).set_index("pos") if rows else pd.DataFrame(columns=["over", "gap", "gap_hour", "ratio", "ok", "ok_hour"])


def lowest_all_pass(d, dates, window, alpha, mask):
    """개별 판정이 모든 초과 슬롯에서 통과하는 가장 낮은 상한(낙관적 하한). 못 찾으면 NaN"""
    for cap in SCAN:
        j = judge(d, dates, cap, window, alpha, mask)
        if len(j) == 0 or j["ok"].all():
            return cap
    return np.nan


def test():
    """손으로 계산한 예 5개: 통과하는 경계, 못 넘는 경계, 날짜 경계, 이웃이 이미 초과, 이동 비율"""
    d = np.array([100, 100, 210, 100, 100.0])
    dt = np.array(["a"] * 5)
    assert judge(d, dt, 200, 1)["ok"].tolist() == [True]                         # 빈틈 100+100 >= 초과 10
    d = np.array([196, 196, 210.0])                                              # 이웃 빈틈 4(i-1)+0(i-2는 범위 밖) = 4 < 10
    assert judge(d, np.array(["a"] * 3), 200, 1)["ok"].tolist() == [False]
    d = np.array([195, 210, 195.0])                                              # 빈틈 5+5 = 10 >= 10 (경계값 통과)
    assert judge(d, np.array(["a"] * 3), 200, 1)["ok"].tolist() == [True]
    assert judge(d, np.array(["a", "a", "b"]), 200, 1)["ok"].tolist() == [False]  # 오른쪽이 다른 날이면 빈틈 5만 남음
    assert judge(d, np.array(["a"] * 3), 200, 1, alpha=0.5)["ratio"].round(2).tolist() == [2.0]   # 10 / (10*0.5)
    d = np.array([210, 205, 100.0])                                              # 이웃(205)도 초과 -> 빈틈 0, 범위 1이면 실패
    assert judge(d, np.array(["a"] * 3), 200, 1, mask=np.array([True, False, False]))["ok"].tolist() == [False]
    print("자체 검증 6/6 PASS")


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.2f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(SRC, parse_dates=["datetime15"]).sort_values("datetime15").reset_index(drop=True)
    d = q["demand15"].to_numpy(float)
    dates = q["datetime15"].dt.strftime("%Y-%m-%d").to_numpy()
    q["t"] = q["datetime15"].dt.strftime("%H:%M")
    q["seg"] = q["t"].map(segment)
    q["win"] = np.select([q.datetime15.dt.month <= 3, q.datetime15.dt.month <= 6], ["1분기(1~3월)", "2분기(4~6월)"], "3분기(7~9/14)")
    q["dup"] = q["dup_size"] > 1
    # 관리할 시간(마스크): 정상 가동일. (오염일은 값이 NaN이라 비교에서 자동으로 빠진다)
    mask = ((q["unreliable_day"] == 0) & (q["day_state"] == "정상가동")).to_numpy(bool)
    base_max = float(np.nanmax(d))
    print(f"입력 {SRC.name}: {len(d):,}슬롯, 정상 가동일 슬롯 {int(mask.sum()):,}, 최고점 {base_max:.0f}")

    # ---- T1. 상한 x 이동 범위 x 이동 비율 요약 ----
    rows = []
    for cap in CAPS:
        for wn, w in WINDOWS.items():
            for a in ALPHAS:
                j = judge(d, dates, cap, w, a, mask)
                rows.append(dict(상한=cap, 이동범위=wn, 이동비율=f"{a:.0%}", 초과슬롯=len(j), 판정통과=int(j.ok.sum()) if len(j) else 0,
                                 통과비율=round(float(j.ok.mean()), 3) if len(j) else np.nan,
                                 배율_최소=round(float(j.ratio.min()), 2) if len(j) else np.nan,
                                 배율_중앙=round(float(j.ratio.median()), 2) if len(j) else np.nan,
                                 같은시간만_통과=int(j.ok_hour.sum()) if len(j) else 0,
                                 빈틈없음=int((j.gap <= 0).sum()) if len(j) else 0))
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "T1_상한x이동범위x이동비율.csv", index=False, encoding="utf-8-sig")

    # ---- T2. 슬롯별 판정(기본 이동 범위, 상한 200/190) ----
    w0 = WINDOWS[BASE_WIN]
    for cap in (CAP, CAP2):
        j = judge(d, dates, cap, w0, 1.0, mask)
        s = q.loc[j.index, ["datetime15", "seg", "win", "dup"]].copy()
        s["값"] = d[j.index]
        s = s.join(j).sort_values("ratio")
        s.rename(columns={"datetime15": "시각", "seg": "구간", "win": "분기", "dup": "복제일", "over": "초과분", "gap": "빈틈합", "gap_hour": "같은시간빈틈", "ratio": "배율", "ok": "통과", "ok_hour": "같은시간통과"}).round({"값": 1, "초과분": 1, "빈틈합": 1, "같은시간빈틈": 1, "배율": 2}).to_csv(
            OUT / f"T2_슬롯별_판정_상한{cap}.csv", index=False, encoding="utf-8-sig")

    # ---- T3. 구간별·분기별 요약(상한 200, 기본 이동 범위) ----
    j200 = judge(d, dates, CAP, w0, 1.0, mask)
    s = q.loc[j200.index, ["seg", "win", "dup"]].join(j200)
    t3a = s.groupby("seg").agg(초과슬롯=("ok", "size"), 통과=("ok", "sum"), 배율_최소=("ratio", "min"), 배율_중앙=("ratio", "median")).reindex(WORK_SEGS).round(2).reset_index().rename(columns={"seg": "구간"})
    t3b = s.groupby("win").agg(초과슬롯=("ok", "size"), 통과=("ok", "sum"), 복제일_슬롯=("dup", "sum")).reset_index().rename(columns={"win": "분기"})
    t3a.to_csv(OUT / "T3_구간별_상한200.csv", index=False, encoding="utf-8-sig")
    t3b.to_csv(OUT / "T3_분기별_상한200.csv", index=False, encoding="utf-8-sig")

    # ---- T4. 개별 판정을 전부 통과하는 가장 낮은 상한(낙관적 하한) ----
    t4 = pd.DataFrame([dict(이동범위=wn, **{f"이동비율 {a:.0%}": lowest_all_pass(d, dates, w, a, mask) for a in ALPHAS}) for wn, w in WINDOWS.items()])
    t4.to_csv(OUT / "T4_개별판정_최저상한.csv", index=False, encoding="utf-8-sig")

    # ---- 리포트 ----
    k = t1[(t1.이동범위 == BASE_WIN) & (t1.이동비율 == "100%") & t1.상한.isin([CAP, CAP2])]
    L = ["# 판정형 초안(Level 1, 개별 판정) 결과 (자동 생성)", "",
         f"- 입력: `{SRC.name}`, 정상 가동일 슬롯 {int(mask.sum()):,}개. 기본 조건: 상한 {CAP}(보조 {CAP2}), 이동 범위 {BASE_WIN}, 이동 비율 100%, 같은 날 안에서만 이동.",
         "- **이 판정은 슬롯을 하나씩 따로 본 낙관적 값이다(이웃 빈틈의 공유 미반영). 통과는 '달성의 필요조건'이지 달성이 아니다.**", "",
         "## 기본 조건 요약", md_table(k.drop(columns=["이동범위", "이동비율"])), "",
         "## 구간별(상한 200, ±60분)", md_table(t3a), "", "## 분기별(상한 200, ±60분)", md_table(t3b), "",
         "## 개별 판정이 전부 통과하는 가장 낮은 상한(낙관적 하한)", md_table(t4), "",
         "## 주의", "- 복제일(분기 1, 2의 같은 날 복사본)은 독립 표본이 아니다. 슬롯별 표(T2)의 '복제일' 열로 구분한다.",
         "- 이동 범위 ±60분은 현장 확인 전까지 가정이다. 이동 비율 100%는 이론적 최대다.",
         "- 최대유량 엔진(Level 2)이 만들어지면 정확해를 같은 입력으로 계산해 이 판정과 나란히 비교한다."]
    (OUT / "판정형_초안_리포트.md").write_text("\n".join(L), encoding="utf-8")
    print(md_table(k.drop(columns=["이동범위", "이동비율"])))
    print(md_table(t4))
    print(f"-> {OUT}")


if __name__ == "__main__":
    test() if "--test" in sys.argv else main()
