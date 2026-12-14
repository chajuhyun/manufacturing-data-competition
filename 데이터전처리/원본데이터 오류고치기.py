"""전처리 v2: 원본 CSV -> 정제 데이터(시간/15분/일 단위) + 검증 리포트 자동 생성

사용:  python preprocess_v2.py [원본csv경로]
        (경로를 생략하면 이 파일과 같은 폴더 또는 현재 폴더의 okm_augumented_2021.csv 사용)
출력:  원본 데이터 오류고치기 결과/hourly_clean.csv      시간 단위(6,168행)
       원본 데이터 오류고치기 결과/quarter_clean.csv     15분 단위(24,672행)
       원본 데이터 오류고치기 결과/daily_summary.csv     일 단위(257행): 일 총전력, 가동 상태, 복제 그룹 등
       원본 데이터 오류고치기 결과/column_roles.csv      열 역할표(타깃 재료 / 입력 후보 / 누수 금지 / 비용 전용 / 메타)
       전처리_검증리포트.md             처리 내역 + 검증 결과(PASS/FAIL) + 핵심 수치

원칙: 확실한 오류만 고친다 / 삭제하지 않고 플래그를 남긴다 / 오류인지 모르는 값(스파이크, 19시 몰림,
      전력 0, 생산량 0 & 전력 높음)은 건드리지 않는다 / 피크 라벨·시차·분할은 하지 않는다(회의 안건 확정 후).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "원본 데이터 오류고치기 결과"
REPORT = HERE / "전처리_검증리포트.md"
CSV_NAME = "okm_augumented_2021.csv"

Q = ["15분", "30분", "45분", "60분"]                      # 각 15분 구간의 최대수요전력(가이드북 정의)
MASK_COLS = Q + ["평균", "생산량", "공장인원", "인건비"]  # 시간 열 오염일에 함께 깨진 열
# 가이드북(KAMP, 코드 31)의 주말 제외 공휴일 목록
HOLIDAYS = ["2021-01-01", "2021-02-11", "2021-02-12", "2021-03-01", "2021-05-05", "2021-05-19", "2021-08-16"]
# 일 총전력 기반 가동 상태 기준(분석용). 팀 토론으로 바꿀 수 있도록 상수로 분리
T_OFF, T_NORMAL, T_BOUND_HI = 900, 1500, 2400   # <900 휴무 / 900~1500 부분 / >=1500 정상, 1500~2400는 경계일
IDLE_ON_MIN = 100                               # 생산량 0인데 전력이 이 값 이상이면 idle_on
RENAME = {"15분": "p15", "30분": "p30", "45분": "p45", "60분": "p60", "평균": "power", "생산량": "prod",
          "공장인원": "workers", "기온": "temp", "풍속": "wind", "습도": "humid", "강수량": "rain",
          "전기요금(계절)": "season_rate", "인건비": "labor_rate"}

checks = []   # (이름, 통과 여부, 상세)


def check(name, ok, detail=""):
    checks.append((name, bool(ok), str(detail)))


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


def find_src():
    cands = ([Path(sys.argv[1])] if len(sys.argv) > 1 else []) + [HERE / CSV_NAME, Path.cwd() / CSV_NAME]
    for c in cands:
        if c.exists():
            return c
    sys.exit(f"원본 CSV를 찾을 수 없습니다. 사용법: python preprocess_v2.py <{CSV_NAME} 경로>")


def main():
    src = find_src()
    raw = pd.read_csv(src, encoding="utf-8-sig")
    OUT.mkdir(exist_ok=True)

    # ---------- 0. 입력 진단 ----------
    n_rows, n_cols = raw.shape
    nan_raw = raw.isna().sum()[lambda s: s > 0].to_dict()
    bad_days = sorted(raw.loc[~raw["시간"].between(0, 23), "날짜"].unique().tolist())   # 시간 열이 0~23을 벗어난 날
    n_bad_rows = int((~raw["시간"].between(0, 23)).sum())
    key_collide = n_rows - (raw["날짜"] * 100 + raw["시간"]).nunique()                     # 가이드북 유일성 점검 방식

    # ---------- 1. 시각 부여 ----------
    base = raw.copy()
    base["date"] = pd.to_datetime(base["날짜"].astype(str), format="%Y%m%d")
    base["hour"] = base.groupby("날짜").cumcount()
    per_day = base.groupby("날짜").size()
    check("하루 24행 구조", per_day.eq(24).all(), f"{len(per_day)}일, 하루 행 수 최소 {per_day.min()} 최대 {per_day.max()}")
    base["datetime"] = base["date"] + pd.to_timedelta(base["hour"], unit="h")
    steps = base["datetime"].diff().dropna().unique()
    check("시각이 1시간 간격으로 연속", len(steps) == 1 and steps[0] == pd.Timedelta(hours=1),
          f"{base['datetime'].min()} ~ {base['datetime'].max()}")

    # 일 단위 통계는 행 순서와 무관하므로 오염일도 원본 값으로 계산
    g = base.groupby("date")
    day = pd.DataFrame({"day_power": g["평균"].sum(), "day_max15": g[Q].max().max(axis=1)})
    day["unreliable_day"] = g["날짜"].first().isin(bad_days).astype(int)
    day["weekday"] = day.index.dayofweek
    day["month"] = day.index.month
    day["is_weekend"] = (day.weekday >= 5).astype(int)
    day["is_holiday"] = day.index.isin(pd.to_datetime(HOLIDAYS)).astype(int)
    t = day["day_power"]
    day["day_state"] = np.select([t < T_OFF, t < T_NORMAL], ["휴무", "부분가동"], "정상가동")
    day["day_state_boundary"] = ((t >= T_NORMAL) & (t < T_BOUND_HI)).astype(int)

    # 복제 그룹: 24시간 x 4구간 = 96개 전력값이 완전히 같은 날끼리 묶음(삭제하지 않음)
    sig = base[Q].astype(str).agg("-".join, axis=1).groupby(base["date"]).agg("|".join)
    day["dup_group"] = pd.factorize(sig.values)[0]
    day["dup_size"] = day.groupby("dup_group")["dup_group"].transform("size")
    day["is_first_of_group"] = (~day.duplicated("dup_group")).astype(int)

    # 진단: 오염일의 전력 행 순서가 시간순이 아닌 근거(정상 가동일 평균 프로파일과의 모양 상관)
    ok_dates = day.index[(day.day_power >= 2800) & (day.unreliable_day == 0)]
    prof = base[base.date.isin(ok_dates)].groupby("hour")["평균"].mean()
    corr_ok = np.array([np.corrcoef(base.loc[base.date == d, "평균"].values, prof.values)[0, 1] for d in ok_dates])
    # 기온은 오염일에도 시간순인지 확인: 정상 7월 평균 기온 모양과의 상관을 정상 7월 날짜들의 분포와 비교
    jul_ok = [d for d in ok_dates if d.month == 7]
    tprof = np.mean([base.loc[base.date == d, "기온"].values for d in jul_ok], axis=0)
    corr_t = np.array([np.corrcoef(base.loc[base.date == d, "기온"].values, tprof)[0, 1] for d in jul_ok])
    diag_bad = []
    for b in bad_days:
        x = base[base["날짜"] == b]
        diag_bad.append((b, round(float(np.corrcoef(x["평균"], prof.values)[0, 1]), 2),
                         round(float(np.corrcoef(x["평균"], np.arange(24))[0, 1]), 2),
                         round(float(np.corrcoef(x["기온"], tprof)[0, 1]), 2)))

    # ---------- 2. 오염일 마스킹 ----------
    df = base.copy()
    unrel = df["날짜"].isin(bad_days)
    df["unreliable_day"] = unrel.astype(int)
    n_masked = int(df.loc[unrel, MASK_COLS].notna().sum().sum())
    df.loc[unrel, MASK_COLS] = np.nan          # 값 자체는 복구할 수 없으므로 NaN, 행(시간축)은 유지

    # ---------- 3. 결측 처리 ----------
    fill_log = []
    m = df["공장인원"].isna() & ~unrel
    to0 = m & (df["생산량"] == 0)
    fill_log.append(("공장인원", int(m.sum()), "생산량=0인 셧다운 구간 -> 0", int(to0.sum())))
    df.loc[to0, "공장인원"] = 0
    for c in ["풍속", "강수량"]:
        idx = df.index[df[c].isna()]
        filled = df[c].interpolate(limit_direction="both")
        for i in idx:
            prev_v, next_v = df[c].iloc[:i].dropna().iloc[-1], df[c].iloc[i + 1:].dropna().iloc[0]   # 가장 가까운 유효값
            fill_log.append((c, 1, f"{df.loc[i, 'datetime']} 선형 보간 (앞 유효값 {prev_v}, 뒤 유효값 {next_v}) -> {filled.iloc[i]:.2f}", 1))
        df[c] = filled

    # ---------- 4. 파생 열 ----------
    df["peak15"] = df[Q].max(axis=1)                                            # 그 시간의 15분 최대수요전력
    df["zero_power"] = (df[Q].notna().all(axis=1) & (df[Q].sum(axis=1) == 0)).astype(int)
    df["idle_on"] = ((df["생산량"] == 0) & (df["평균"] >= IDLE_ON_MIN)).astype(int)   # 생산량 0 & 전력 높음(삭제 금지, 플래그)
    df["prod_log1p"] = np.log1p(df["생산량"])
    df["weekday"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["is_holiday"] = df["date"].isin(pd.to_datetime(HOLIDAYS)).astype(int)
    for c in ["day_state", "day_state_boundary", "dup_group", "dup_size", "is_first_of_group"]:
        df[c] = df["date"].map(day[c])

    hourly = df.rename(columns=RENAME)[[
        "datetime", "date", "hour", "p15", "p30", "p45", "p60", "peak15", "power", "prod", "prod_log1p", "workers",
        "temp", "wind", "humid", "rain", "season_rate", "labor_rate", "weekday", "is_weekend", "is_holiday", "month",
        "unreliable_day", "zero_power", "idle_on", "day_state", "day_state_boundary", "dup_group", "dup_size",
        "is_first_of_group"]]

    # 15분 단위 long 표: p15 = 0~15분 구간이므로 구간 시작 시각(HH:00, :15, :30, :45)을 붙임
    parts = []
    for q, col in enumerate(["p15", "p30", "p45", "p60"], 1):
        p = hourly.drop(columns=["p15", "p30", "p45", "p60", "peak15", "power"]).copy()
        p["quarter"] = q
        p["datetime15"] = p["datetime"] + pd.to_timedelta((q - 1) * 15, unit="m")
        p["demand15"] = hourly[col].values
        parts.append(p)
    quarter = pd.concat(parts).sort_values("datetime15").reset_index(drop=True)
    quarter = quarter[["datetime15", "quarter", "demand15"] + [c for c in quarter.columns if c not in ("datetime15", "quarter", "demand15")]]

    # ---------- 5. 검증 ----------
    valid = hourly[hourly.unreliable_day == 0]
    check("원본 크기 6,168행 x 18열", (n_rows, n_cols) == (6168, 18), f"{n_rows}x{n_cols}")
    check("시간 열 오염일 탐지", bad_days == [20210713, 20210715] and n_bad_rows == 48, f"{bad_days}, {n_bad_rows}행")
    check("가이드북 유일성 99.69%의 정체(합성키 충돌 19건)", key_collide == 19,
          f"충돌 {key_collide}건, 유일성 {(1 - key_collide / n_rows) * 100:.2f}%")
    check("평균 = 4개 구간 평균(최대 오차 0.5 이하)", (valid["power"] - valid[["p15", "p30", "p45", "p60"]].mean(axis=1)).abs().max() <= 0.5,
          f"최대 오차 {(valid['power'] - valid[['p15', 'p30', 'p45', 'p60']].mean(axis=1)).abs().max():.2f}")
    need = ["p15", "p30", "p45", "p60", "power", "prod", "workers", "temp", "wind", "humid", "rain", "season_rate"]
    check("오염일 외 결측 0", int(valid[need].isna().sum().sum()) == 0, f"남은 NaN {int(valid[need].isna().sum().sum())}")
    check("오염일 마스킹 후 NaN 표시", hourly.loc[hourly.unreliable_day == 1, ["p15", "power", "prod"]].isna().all().all(), f"{n_masked}개 셀")
    check("오염일 기상 열 유지", hourly.loc[hourly.unreliable_day == 1, ["temp", "humid"]].notna().all().all())
    check("결측 보정 건수(공장인원 17, 풍속 3, 강수량 1)",
          [x[3] for x in fill_log if x[0] == "공장인원"] == [17] and sum(1 for x in fill_log if x[0] == "풍속") == 3
          and sum(1 for x in fill_log if x[0] == "강수량") == 1, str([(x[0], x[3]) for x in fill_log]))
    check("15분 표 행 수 = 시간 표 x 4 (24,672)", len(quarter) == 4 * len(hourly) == 24672, f"{len(quarter)}행")
    chk = quarter.groupby(quarter["datetime"])["demand15"].max().reindex(hourly["datetime"]).values
    check("시간별 15분 최댓값 = peak15", np.allclose(np.nan_to_num(chk, nan=-1), np.nan_to_num(hourly["peak15"].values, nan=-1)))
    ng = day["dup_group"].nunique()
    n_dup_days = int((day.dup_size > 1).sum())
    check("복제 그룹(고유 142, 중복 그룹 45, 중복에 속한 날 160)", (ng, int((day[day.dup_size > 1].groupby("dup_group").ngroups)), n_dup_days) == (142, 45, 160),
          f"고유 {ng}, 중복 그룹 {int(day[day.dup_size > 1].groupby('dup_group').ngroups)}, 중복일 {n_dup_days}")
    check("공휴일 7일 = 168행", int(hourly.is_holiday.sum()) == 168, f"{int(hourly.is_holiday.sum())}행")
    check("오염일은 전력 모양이 정상일과 다름(상관 < 0.5)", all(b[1] < 0.5 for b in diag_bad), f"오염일 {[b[1] for b in diag_bad]} vs 정상일 중앙값 {np.median(corr_ok):.2f}")

    # ---------- 6. 저장 ----------
    hourly.to_csv(OUT / "hourly_clean.csv", index=False, encoding="utf-8-sig")
    quarter.to_csv(OUT / "quarter_clean.csv", index=False, encoding="utf-8-sig")
    day.reset_index().rename(columns={"index": "date"}).to_csv(OUT / "daily_summary.csv", index=False, encoding="utf-8-sig")
    roles = [
        ("타깃 재료", "p15,p30,p45,p60 (시간 표) / demand15 (15분 표)", "각 15분 구간의 최대수요전력. 한전 요금 단위"),
        ("타깃 후보(같은 시점 값 입력 금지)", "peak15", "그 시간의 15분 최댓값. 피크 정의는 회의 안건 3·4 확정 후"),
        ("입력 금지(누수)", "power", "4개 구간의 평균=타깃의 재료"),
        ("입력 금지(누수)", "zero_power, idle_on", "같은 시점 전력으로 만든 플래그"),
        ("입력 금지(누수, 분석 전용)", "day_state, day_state_boundary", "당일 총전력으로 만든 값. 입력엔 전날·지난주 값만"),
        ("입력 후보", "prod, prod_log1p", "가이드북 정의상 계획값(미래값 사용 가능). 실적일 가능성은 한계로 명시"),
        ("입력 후보(주의)", "workers", "사람 수가 아니라 '생산력'(가이드북). 생산량과 상관 약 0.78, 넣고/빼서 비교"),
        ("입력 후보", "temp, wind, humid, rain, season_rate", "기상(현재 값), 계절 요금(월 단위 상수)"),
        ("입력 후보", "hour, quarter, weekday, is_weekend, is_holiday, month", "달력(목표 시각 기준으로 사용)"),
        ("비용 시뮬레이션 전용", "labor_rate", "주야간 인건비 비율. 시간의 함수라 예측 입력엔 정보 없음"),
        ("메타", "datetime, date, datetime15, unreliable_day, dup_group, dup_size, is_first_of_group", "분할·묶음 검증·제외에 사용"),
    ]
    pd.DataFrame(roles, columns=["역할", "열", "설명"]).to_csv(OUT / "column_roles.csv", index=False, encoding="utf-8-sig")

    # ---------- 7. 리포트 ----------
    vp = int((valid.peak15 >= 200).sum())
    va = int((valid.power >= 200).sum())
    low = int(((valid.peak15 >= 200) & (valid.power < 190)).sum())
    st = day["day_state"].value_counts().reindex(["휴무", "부분가동", "정상가동"]).fillna(0).astype(int).to_dict()
    bd = day[day.day_state_boundary == 1]
    n_pass = sum(c[1] for c in checks)
    L = ["# 전처리 검증 리포트 (자동 생성)", "",
         f"- 입력: `{src.name}` ({n_rows:,}행 x {n_cols}열) / 코드: `preprocess_v2.py`",
         f"- 검증 결과: **{n_pass}/{len(checks)} PASS**" + ("" if n_pass == len(checks) else "  -> FAIL 항목 확인 필요"), "",
         "## 0. 데이터 구성: 열별 출처 (가이드북 2.1, '2차 가공 데이터'에 해당)", "",
         md_table(["열", "출처", "비고"], [
             ("날짜, 시간, 15분, 30분, 45분, 60분, 평균", "공장 변압기 센서 (15분 단위)", "가이드북: 비식별화 및 품질 전처리를 거친 데이터"),
             ("생산량", "ERP 프로그램의 **일자별** 생산량", "시간 단위로 어떻게 나눴는지는 가이드북에 설명 없음(19시 몰림·스파이크의 후보 원인, 미확인)"),
             ("기온, 풍속, 습도, 강수량", "기상청", "일자·시간대별로 결합"),
             ("전기요금(계절)", "한국전력", "데이터상 월 단위 상수"),
             ("day, d, m", "파이썬 라이브러리로 생성한 파생 열", "날짜에서 재생성 가능"),
             ("공장인원, 인건비", "가이드북은 '최적화를 위해 설정한 변수'라고만 설명", "출처 불명. 공장인원=생산력(소수), 인건비=주야간 비율"),
         ]), "",
         "- 출처가 서로 다른 데이터를 시간 키로 결합한 표라서 **출처별로 시간 정합성이 다를 수 있다.** "
         "오염일(7/13, 7/15)에서 센서 열(전력)과 ERP 계열 열(생산량·공장인원·인건비)은 깨졌고 기상청 열(기온)은 정상인 것은 결합 단계의 시간 키 문제와 맞는 패턴이다(추정). "
         "복제된 날도 전력 값만 같고 기상·생산량은 다른 것도 같은 맥락이다(추정).", "",
         "## 1. 검증 체크리스트", "",
         md_table(["검사", "결과", "상세"], [(n, "PASS" if ok else "**FAIL**", d) for n, ok, d in checks]), "",
         "## 2. 처리 내역", "",
         md_table(["#", "처리", "영향", "이유"], [
             (1, "정상일은 행 순서로 0~23시 부여", f"{n_rows - n_bad_rows:,}행", "하루 24행이 항상 유지됨"),
             (2, f"시간 열 오염일 {bad_days} 전력·생산·인원·인건비를 NaN, `unreliable_day`=1", f"{n_bad_rows}행, {n_masked}개 셀",
              "행 순서가 시간순이 아니라 시각 복원 불가(아래 진단). 시간축 자리는 유지해 시차 변수가 끊기지 않게 함"),
             (3, "공장인원 결측 -> 0", f"{fill_log[0][3]}행", "결측 구간은 모두 생산량 0인 셧다운"),
             (4, "풍속·강수량 결측 선형 보간", f"{sum(1 for x in fill_log if x[0] in ('풍속', '강수량'))}건", "주변 값이 0이 아니어서 0 대체(가이드북 방식)는 부적절"),
             (5, "15분 단위 long 표 생성", f"{len(quarter):,}행", "한전 요금이 15분 최대수요전력 기준(가이드북)"),
             (6, "복제 그룹 번호 부여(삭제 안 함)", f"{n_dup_days}일이 중복 그룹", "묶음 검증으로 누수 방지"),
             (7, "공휴일(가이드북 7일), 요일, 주말, 월", "전 행", "가이드북 출처"),
             (8, "`day_state`(휴무/부분/정상) + 경계일, `zero_power`, `idle_on`", "플래그", "생산량이 아니라 전력으로 상태 판단. 분석 전용"),
             (9, "`prod_log1p` 추가(원본 생산량 유지)", "전 행", "스파이크는 삭제하지 않고 영향만 완화"),
         ]), "",
         "### 결측 보정 상세", "",
         md_table(["열", "결측 수", "처리", "보정 건수"], fill_log), "",
         "## 3. 오염일 진단 근거 (시각 복원이 불가능한 이유)", "",
         f"정상 가동일 {len(ok_dates)}일의 하루 전력 모양과 평균 프로파일의 상관: 5~95백분위 {np.percentile(corr_ok, 5):.2f}~{np.percentile(corr_ok, 95):.2f}, 중앙값 {np.median(corr_ok):.2f}", "",
         md_table(["날짜", "전력 모양 상관(정상일 평균 대비)", "행 순서와 오름차순 상관", "기온 모양 상관(정상 7월 평균 대비)"], diag_bad), "",
         f"- 전력은 행 순서가 거의 오름차순이라 시간순이 아니다.",
         f"- 기온 모양 상관: 정상 7월 {len(jul_ok)}일은 5~95백분위 {np.percentile(corr_t, 5):.2f}~{np.percentile(corr_t, 95):.2f}(중앙값 {np.median(corr_t):.2f}, 비 오는 날은 낮음). 오염일 {[b[3] for b in diag_bad]} -> "
         + ("**정상 범위 안(중앙값 이상)이라 기온 열은 시간순으로 보인다.**" if all(b[3] >= np.median(corr_t) for b in diag_bad)
            else "**정상 범위 안이지만 상단은 아니라 시간순이라고 단정하기는 어렵다.**" if all(b[3] >= np.percentile(corr_t, 5) for b in diag_bad)
            else "**정상 범위보다 낮아 기온 열의 시간순도 확신할 수 없다(기상 열 사용 시 주의).**"),
         "- 다른 날의 순서만 바뀐 복사본도 아니다(전력값 묶음이 일치하는 날 없음). 일 총전력(3,266 / 3,256)과 일 최대는 순서와 무관해 `daily_summary.csv`에 보존했다.", "",
         "## 4. 전처리 후 핵심 수치 (오염일 제외, 참고)", "",
         md_table(["항목", "값"], [
             ("유효 시간 수", f"{len(valid):,}"),
             ("15분 값 >= 200인 시간 / 시간 평균 >= 200인 시간", f"{vp} / {va} (약 {vp / max(va, 1):.1f}배)"),
             ("피크(>=200)인 시간 중 시간평균 190 미만 비율", f"{low / max(vp, 1) * 100:.0f}%"),
             ("15분 값 > 200인 시간", f"{int((valid.peak15 > 200).sum())} ({(valid.peak15 > 200).mean() * 100:.2f}%)"),
             ("생산량 > 4,000 (스파이크, 삭제 안 함)", f"{int((valid['prod'] > 4000).sum())}행, 최대 {int(valid['prod'].max()):,}"),
             ("생산량 0인 시간 / 그중 전력 >= 100 (`idle_on`)", f"{int((valid['prod'] == 0).sum()):,} / {int(valid.idle_on.sum())}"),
             ("전력 4개 값이 모두 0 (`zero_power`)", f"{int(valid.zero_power.sum())}행"),
             ("가동 상태 일수(휴무 / 부분 / 정상)", f"{st['휴무']} / {st['부분가동']} / {st['정상가동']}"),
             (f"경계일({T_NORMAL}~{T_BOUND_HI}) 수", f"{len(bd)}일: " + ", ".join(bd.index.strftime('%m-%d') + "(" + bd.day_power.round().astype(int).astype(str) + ")")),
         ]), "",
         "## 5. 열 역할표", "", md_table(["역할", "열", "설명"], roles), "",
         "## 6. 파라미터와 한계", "",
         f"- 가동 상태 기준: 휴무 < {T_OFF} / 부분 {T_OFF}~{T_NORMAL} / 정상 >= {T_NORMAL}, 경계일 {T_NORMAL}~{T_BOUND_HI} (코드 상단 상수, 팀 토론으로 변경 가능)",
         f"- 공휴일(가이드북 코드 31): {', '.join(HOLIDAYS)}",
         "- 15분 단위 표에서 생산량·기상은 같은 시간의 4개 구간에 복사된 값이라 **독립 표본이 아니다.**",
         "- 생산량은 가이드북 정의상 **계획값**이지만 19시 몰림·전력과 맞지 않는 스파이크 등 실적처럼 보이는 패턴이 있다. 입력 사용 시 한계로 명시하고, 넣은/뺀 모델을 비교한다.",
         "- 단위(kW 등), 복제의 원인(증강/비식별화), 전기요금(계절)의 요금 항목은 확정할 수 없다.",
         "- 피크 라벨, 시차 변수, 학습/검증/테스트 분할은 회의 안건(예측 시점·피크 기준·테스트 구간) 확정 후 특성 단계에서 만든다.", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print(f"검증 {n_pass}/{len(checks)} PASS | 시간 {len(hourly):,}행, 15분 {len(quarter):,}행, 일 {len(day)}행")
    for n, ok, d in checks:
        if not ok:
            print("FAIL:", n, d)
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
