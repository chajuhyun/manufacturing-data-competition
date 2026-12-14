"""04단계 로지스틱 회귀의 민감도 점검: 월을 통제해도 기온 효과가 남는가?
배경: 팀원 04 코드는 이미 날짜 단위 군집 표준오차를 쓴다(cov_type=cluster, groups=날짜). 그래서 군집 표준오차는 새로 할 것이 없다.
남은 의문: 기온 25℃ 이상이 여름(7~8월)과 겹쳐서, 기온 효과가 '더워서'가 아니라 '여름이라서'(생산 패턴·계절)일 수 있다.
방법: 팀원 모형(주효과)과 같은 대상·같은 식에 (A) 월 더미 추가, (B) 기온을 연속값(25℃ 초과분 선형)으로 바꾼 모형, (C) 월 더미+연속 기온을 비교한다.
      표준오차는 모두 날짜 군집. 월 더미가 있어도 같은 월 안에서 기온이 다른 날들이 비교된다.
입력: ML/ 의 04 코드(build_conditions 재사용)와 'ML 전처리 데이터/data_15min.csv'.   출력: 로지스틱_민감도_결과/
"""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
H = Path(__file__).resolve().parent; ML = H.parent / "ML"; OUT = H / "로지스틱_민감도_결과"; OUT.mkdir(exist_ok=True)

def load04():
    sp = importlib.util.spec_from_file_location("p04", ML / "04_peak_conditions (3).py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m

def main():
    p04 = load04()
    q = pd.read_csv(ML / "ML 전처리 데이터" / "data_15min.csv", parse_dates=["timestamp", "datetime", "date"]); q = q[q["use_for_model"] == 1]
    thr = q.loc[q["split"] == "train", "power"].quantile(0.95)
    cal = q.groupby("date")["day_type"].first().asfreq("D"); prev_off = (cal.shift(1) == "비가동일").astype(int)
    q = q[q["dup_first"] == 1].copy(); q["peak"] = (q["power"] >= thr).astype(int)
    q = p04.build_conditions(q, prev_off)
    d = q[(q["day_type"] == "주간가동일") & (q["split"] == "train") & (q["주간가동시간대"] == 1)].copy()
    d["date_id"] = d["date"].factorize()[0]; d["월"] = d["date"].dt.month.astype(str); d["고온초과"] = np.clip(d["기온"] - 25, 0, None)
    print(f"대상: {d['date'].nunique()}일, {len(d):,}구간, 피크 {int(d['peak'].sum())}개; 월별 일수 {d.groupby('월')['date'].nunique().to_dict()}; 월별 피크 {d.groupby('월')['peak'].sum().to_dict()}")
    base = "peak ~ C(운영구간, Treatment('오후근무')) + C(요일, Treatment('수')) + 휴무다음날 + C(생산량구간, Treatment('하'))"
    forms = {"0 팀원 모형(기온 4구간)": base + " + C(기온구간, Treatment('20℃ 미만'))",
             "A 팀원 모형 + 월 더미": base + " + C(기온구간, Treatment('20℃ 미만')) + C(월)",
             "B 기온 연속(25℃ 초과분)": base + " + 기온 + 고온초과",
             "C 기온 연속 + 월 더미": base + " + 기온 + 고온초과 + C(월)"}
    rows, ms = [], {}
    for k, f in forms.items():
        try:
            m = smf.logit(f, data=d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d["date_id"]}); ms[k] = m
        except Exception as e:
            print(k, "실패:", e); continue
        ci = m.conf_int()
        for v in m.params.index:
            if "기온" in v or "고온" in v:
                rows.append(dict(모형=k, 항=v, 계수=m.params[v], 오즈비=np.exp(m.params[v]), 하한=np.exp(ci.loc[v, 0]), 상한=np.exp(ci.loc[v, 1]), p값=m.pvalues[v]))
    t = pd.DataFrame(rows); t.to_csv(OUT / "T1_기온_효과_비교.csv", index=False, encoding="utf-8-sig"); print(t.round(3).to_string(index=False))
    # 월 효과 자체 + 의사 R2
    r = pd.DataFrame([dict(모형=k, 의사R2=m.prsquared, AIC=m.aic) for k, m in ms.items()]); r.to_csv(OUT / "T2_모형_적합도.csv", index=False, encoding="utf-8-sig"); print(r.round(3).to_string(index=False))
    mon = [(v, np.exp(ms["A 팀원 모형 + 월 더미"].params[v]), ms["A 팀원 모형 + 월 더미"].pvalues[v]) for v in ms["A 팀원 모형 + 월 더미"].params.index if "월" in v and "C(월)" in v] if "A 팀원 모형 + 월 더미" in ms else []
    pd.DataFrame(mon, columns=["항", "오즈비", "p값"]).to_csv(OUT / "T3_월_효과.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(mon, columns=["항", "오즈비", "p값"]).round(3).to_string(index=False))
    # 같은 월 안에서 기온 효과: 월별 25℃ 이상 슬롯의 피크 비율
    g = d.assign(고온=(d["기온"] >= 25)).groupby(["월", "고온"]).agg(슬롯=("peak", "size"), 피크=("peak", "sum"), 날=("date", "nunique")).reset_index(); g["피크비율"] = g["피크"] / g["슬롯"]
    g.to_csv(OUT / "T4_월별_고온_피크비율.csv", index=False, encoding="utf-8-sig"); print(g.round(3).to_string(index=False))

def test():
    x = np.clip(np.array([20, 25, 30.]) - 25, 0, None); assert list(x) == [0, 0, 5]
    print("자체 검증 PASS(계산은 statsmodels, 입력은 04 코드와 동일)")

if __name__ == "__main__":
    test() if "--test" in sys.argv else main()
