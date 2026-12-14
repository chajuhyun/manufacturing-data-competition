"""저감 시뮬레이션 + ML 연동 발표 슬라이드 9장 생성 (python-pptx)
팀 덱(1~11p)의 스타일(연회색 배경 + 흰 카드 + 파란 헤더바 + 노란 강조)을 따르되, 슬라이드마다 구성은 다르게 한다.
출력: 보고서/저감_발표자료.pptx
숫자 출처: 저감시나리오_EDA, 분포이동, 신뢰구간, 데이터분석/금액환산.py (모두 이 프로젝트 결과값)
"""
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

OUT = Path(__file__).resolve().parent / "저감_발표자료.pptx"
FONT = "맑은 고딕"

def rgb(h): return RGBColor.from_string(h)
BLUE, DARK, GRAY, LIGHT = "4F6FF0", "1F2A44", "6B7280", "F3F5FA"
YELLOW, ORANGE, PURPLE, RED, WHITE, PAGE = "FFE58F", "F4B860", "A78BFA", "F07178", "FFFFFF", "E9ECF5"
SOFTBLUE = "E6ECFF"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def shape(sl, kind, x, y, w, h, fill=None, line=None, radius=None, lw=1.0):
    s = sl.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill: s.fill.solid(); s.fill.fore_color.rgb = rgb(fill)
    else: s.fill.background()
    if line: s.line.color.rgb = rgb(line); s.line.width = Pt(lw)
    else: s.line.fill.background()
    if radius is not None and kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.shadow.inherit = False
    return s


def text(sl, x, y, w, h, runs, size=14, color=DARK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.15):
    """runs: str | list of paragraphs; paragraph = str | list of (text, {size,bold,color})"""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.line_spacing = spacing
        parts = p if isinstance(p, list) else [(p, {})]
        for t, o in parts:
            r = para.add_run()
            r.text = t
            r.font.name = FONT
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = rgb(o.get("color", color))
    return tb


def frame(sl, tag, title, sub=None, src=None):
    """공통 틀: 연회색 배경 + 흰 카드 + 파란 헤더바 + 체크 아이콘 + 결론형 제목"""
    bg = sl.background.fill; bg.solid(); bg.fore_color.rgb = rgb(PAGE)
    shape(sl, MSO_SHAPE.ROUNDED_RECTANGLE, 0.55, 0.35, 12.23, 6.8, WHITE, radius=0.03)
    shape(sl, MSO_SHAPE.ROUNDED_RECTANGLE, 0.55, 0.35, 12.23, 0.5, BLUE, radius=0.5)
    shape(sl, MSO_SHAPE.RECTANGLE, 0.55, 0.62, 12.23, 0.23, BLUE)
    text(sl, 0.85, 0.4, 4, 0.4, "PRESENTATION", 10, WHITE, True, anchor=MSO_ANCHOR.MIDDLE)
    text(sl, 11.6, 0.38, 1.0, 0.4, "•••", 14, WHITE, True, PP_ALIGN.RIGHT, MSO_ANCHOR.MIDDLE)
    chip = shape(sl, MSO_SHAPE.ROUNDED_RECTANGLE, 0.9, 1.05, 1.9, 0.34, SOFTBLUE, radius=0.5)
    text(sl, 0.9, 1.05, 1.9, 0.34, tag, 11, BLUE, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    ic = shape(sl, MSO_SHAPE.ROUNDED_RECTANGLE, 0.92, 1.55, 0.36, 0.36, None, BLUE, radius=0.2, lw=2)
    text(sl, 0.92, 1.53, 0.36, 0.36, "✓", 14, BLUE, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    text(sl, 1.4, 1.42, 11.1, 0.7, title, 28, DARK, True, anchor=MSO_ANCHOR.MIDDLE)
    if sub:
        text(sl, 1.4, 2.08, 11.1, 0.35, sub, 12, GRAY)
    if src:
        text(sl, 0.9, 6.72, 11.5, 0.3, src, 9, GRAY)


def card(sl, x, y, w, h, fill=LIGHT, line=None, radius=0.06):
    return shape(sl, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill, line, radius)


def pill(sl, x, y, w, h, label, fill=BLUE, color=WHITE, size=11):
    shape(sl, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill, radius=0.5)
    text(sl, x, y, w, h, label, size, color, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)


# ───────── 1. 한눈에 보기: KPI 3개 + 조건부 금액 띠 ─────────
def s1():
    sl = prs.slides.add_slide(BLANK)
    frame(sl, "한눈에 보기", "최고점 222kW를 최대 183kW까지 낮출 수 있다",
          "저감 시뮬레이션과 ML 연동의 핵심 결과 3가지",
          "※ 상한 200 초과 97슬롯 기준 · 재배분 엔진 결과 · 금액은 고압A 선택Ⅰ 가정(조건부 환산)")
    items = [
        ("222 → 183", "최고점(kW)", "이동 범위를 ±120분 연속으로 넓히면\n최고점이 17.6% 내려간다", BLUE),
        ("3.6~10.4%", "가정 600번 흔든 감소율", "가정을 바꿔도 감소가 유지되고\n중앙값은 7.7%", ORANGE),
        ("56%", "1시간 전 경보의 최고점 달성률", "팀원 ML 경보를 엔진에 넣었을 때\n초과분은 92% 줄어든다", PURPLE),
    ]
    for i, (big, lab, desc, col) in enumerate(items):
        x = 0.9 + i * 3.95
        card(sl, x, 2.65, 3.7, 3.1, LIGHT)
        shape(sl, MSO_SHAPE.ROUNDED_RECTANGLE, x, 2.65, 3.7, 0.12, col, radius=0.5)
        pill(sl, x + 0.3, 3.0, 3.1, 0.38, lab, col, WHITE, 11)
        text(sl, x, 3.55, 3.7, 0.9, big, 40, col if col != ORANGE else "E08A00", True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        text(sl, x + 0.2, 4.6, 3.3, 0.9, desc.split("\n"), 12, GRAY, False, PP_ALIGN.CENTER)
    shape(sl, MSO_SHAPE.ROUNDED_RECTANGLE, 0.9, 5.95, 11.55, 0.62, YELLOW, radius=0.2)
    text(sl, 1.1, 5.95, 11.2, 0.62,
         [[("연 기본요금 약 1,923만원 중  ", {}), ("연 69~338만원", {"bold": True, "size": 15}), ("  절감 가능(시나리오별, 조건부 환산)", {})]],
         13, DARK, False, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)


# ───────── 2. 문제 정의: 계산식 ─────────
def s2():
    sl = prs.slides.add_slide(BLANK)
    frame(sl, "문제 정의", "최고점 하나가 연 1,923만원을 정한다",
          "전기요금의 기본요금은 평균이 아니라 '가장 높았던 15분'으로 결정된다",
          "※ 단가: 한국전력 산업용(을) 고압A 선택Ⅰ 7,220원/kW·월(데이터의 계절 요금 열과 일치해 가정, 확정 아님) · 15분 값은 kW로 해석")
    blocks = [("최고점", "222 kW", BLUE), ("기본요금 단가", "7,220 원/kW·월", PURPLE), ("개월 수", "12 개월", ORANGE)]
    x = 0.9
    for i, (lab, val, col) in enumerate(blocks):
        w = 2.85
        card(sl, x, 2.75, w, 1.55, LIGHT)
        text(sl, x, 2.9, w, 0.35, lab, 12, GRAY, True, PP_ALIGN.CENTER)
        text(sl, x, 3.3, w, 0.8, val, 24, col if col != ORANGE else "E08A00", True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        x += w
        if i < 2:
            text(sl, x, 3.1, 0.5, 0.8, "×", 28, GRAY, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
            x += 0.5
    text(sl, x, 3.1, 0.5, 0.8, "=", 28, GRAY, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    shape(sl, MSO_SHAPE.ROUNDED_RECTANGLE, x + 0.5, 2.75, 1.5, 1.55, YELLOW, radius=0.08)
    text(sl, x + 0.5, 2.95, 1.5, 0.5, "연 기본요금", 11, DARK, True, PP_ALIGN.CENTER)
    text(sl, x + 0.5, 3.4, 1.5, 0.7, "약 1,923\n만원".split("\n"), 17, DARK, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    # 아래 2칸
    card(sl, 0.9, 4.75, 5.65, 1.55, WHITE, "D7DCEA")
    text(sl, 1.15, 4.8, 5.2, 0.4, "초과는 드물다", 13, BLUE, True)
    text(sl, 1.15, 5.2, 5.2, 1.2, [[("전체 24,480슬롯 중 상한 200을 넘은 슬롯은 ", {}), ("97개(0.4%)", {"bold": True})], "하루 거의 모든 시간은 여유가 있다"], 15, DARK, spacing=1.4)
    card(sl, 6.8, 4.75, 5.65, 1.55, WHITE, "D7DCEA")
    text(sl, 7.05, 4.8, 5.2, 0.4, "그래서 겨냥할 것은 '최고점'", 13, BLUE, True)
    text(sl, 7.05, 5.2, 5.2, 1.2, ["평균 사용량을 줄이는 것이 아니라", [("드문 초과를 다른 시간으로 옮겨", {"bold": True}), (" 최고점을 낮추는 문제", {})]], 15, DARK, spacing=1.4)


# ───────── 3. 초과의 정체: 도넛 + 해설 패널 ─────────
def s3():
    sl = prs.slides.add_slide(BLANK)
    frame(sl, "저감 시뮬레이션 · 원인", "초과의 62%는 재가동 직후에 몰린다",
          "상한 200 초과 97슬롯이 몇 시에 발생했는지 분해",
          "※ 점프 = 직전 15분보다 20 이상 상승한 슬롯 · 최고점 222는 독립된 두 날(1/29, 7/19)에서만 나온 값")
    cd = CategoryChartData()
    cd.categories = ["08:15 재가동", "10:15 재가동", "08:30 재가동", "그 외 재가동 직후", "점프 직후 아님"]
    cd.add_series("비중(%)", (24, 12, 6, 20, 38))
    gf = sl.shapes.add_chart(XL_CHART_TYPE.DOUGHNUT, Inches(0.9), Inches(2.45), Inches(5.6), Inches(4.2), cd)
    ch = gf.chart
    ch.has_title = False
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(10); ch.legend.font.name = FONT
    plot = ch.plots[0]
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.show_value = True; dl.show_category_name = False; dl.show_percentage = False
    dl.number_format = '0"%"'; dl.number_format_is_linked = False
    dl.font.size = Pt(11); dl.font.bold = True; dl.font.name = FONT; dl.font.color.rgb = rgb(WHITE)
    for i, c in enumerate([BLUE, PURPLE, ORANGE, "F2C94C", RED]):
        pt = plot.series[0].points[i]
        pt.format.fill.solid(); pt.format.fill.fore_color.rgb = rgb(c)
    hs = ch._chartSpace.xpath('.//c:holeSize')
    if hs: hs[0].set('val', '62')
    text(sl, 2.55, 3.75, 2.3, 0.6, "62%", 32, BLUE, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    text(sl, 2.55, 4.3, 2.3, 0.6, ["재가동 직후", "30분 안"], 10, GRAY, True, PP_ALIGN.CENTER)
    # 패널
    card(sl, 6.9, 2.6, 5.55, 3.95, LIGHT)
    shape(sl, MSO_SHAPE.OVAL, 7.15, 2.85, 0.4, 0.4, BLUE)
    text(sl, 7.15, 2.85, 0.4, 0.4, "✓", 13, WHITE, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    text(sl, 7.7, 2.82, 4.5, 0.45, "직관과 반대의 발견", 15, BLUE, True, anchor=MSO_ANCHOR.MIDDLE)
    shape(sl, MSO_SHAPE.RECTANGLE, 7.15, 3.38, 5.05, 0.02, "C9D0E3")
    text(sl, 7.15, 3.55, 5.1, 2.9, [
        [("• 초과 97슬롯의 ", {}), ("62%(60개)", {"bold": True}), ("가 재가동 직후 30분 안에 쏠렸다", {})],
        [("• 가장 큰 점프(13:00, 증분 42)는 ", {}), ("초과 0건", {"bold": True})],
        [("• 원인은 점프의 크기가 아니라 ", {}), ("재가동하는 시각", {"bold": True}), (" → 시각을 흩어 놓으면 줄일 수 있다", {})],
        [("• 점프 직후가 아닌 초과도 38% 있어 점프 억제만으로는 부족", {})],
    ], 14, DARK, spacing=1.55)


# ───────── 4. 방법: 4단계 흐름 ─────────
def s4():
    sl = prs.slides.add_slide(BLANK)
    frame(sl, "저감 시뮬레이션 · 방법", "초과분을 빈 시간으로 옮기는 엔진",
          "상한을 정하고 넘친 만큼을 앞뒤 빈 슬롯으로 옮기는 계산(최대 유량 문제)으로 시뮬레이션",
          "※ 달성률 = (기존 − 모델) ÷ (기존 − 완벽) · ESS(저장장치)는 제외하고 부하 이동만 사용")
    steps = [
        ("1", "상한 정하기", "관리할 최고 전력 선택\n예) 200 kW", BLUE),
        ("2", "초과분 계산", "상한을 넘은 만큼을\n슬롯마다 계산", PURPLE),
        ("3", "빈 시간으로 재배분", "앞뒤 ±60분의 빈 슬롯에\n초과분을 옮김(최대 유량)", ORANGE),
        ("4", "달성률 평가", "옮긴 뒤 최고점과\n초과분이 얼마나 줄었나", "34C38F"),
    ]
    for i, (n, ttl, desc, col) in enumerate(steps):
        x = 0.9 + i * 2.95
        ch = shape(sl, MSO_SHAPE.PENTAGON if i < 3 else MSO_SHAPE.ROUNDED_RECTANGLE, x, 2.7, 2.95 if i < 3 else 2.7, 0.9, col, radius=0.3 if i == 3 else None)
        text(sl, x + 0.1, 2.7, 0.6, 0.9, n, 26, WHITE, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        text(sl, x + 0.7, 2.7, 2.0, 0.9, ttl, 14, WHITE, True, anchor=MSO_ANCHOR.MIDDLE)
        card(sl, x, 3.8, 2.7, 1.3, LIGHT)
        text(sl, x + 0.1, 3.9, 2.5, 1.1, desc.split("\n"), 12, DARK, False, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    text(sl, 0.9, 5.4, 6, 0.35, "비교한 가정", 13, BLUE, True)
    for i, (lab, col) in enumerate([("이동 범위 ±60분 / ±120분", SOFTBLUE), ("이동 단위: 개별 · 연속 · 30분 덩어리", SOFTBLUE), ("현재 최고점 222 기준 · 상한 200 목표", SOFTBLUE)]):
        pill(sl, 0.9 + i * 3.9, 5.8, 3.7, 0.5, lab, col, DARK, 11)


# ───────── 5. 결과: 막대 + 우측 카드 ─────────
def s5():
    sl = prs.slides.add_slide(BLANK)
    frame(sl, "저감 시뮬레이션 · 결과", "이동 범위가 넓을수록 최고점이 낮아진다",
          "±60분 연속이면 최고점 194(−12.6%), 범위를 ±120분으로 넓히면 183(−17.6%)  ·  현재 최고점 222",
          "※ 개별 판정은 이동을 서로 공유하지 않고 슬롯마다 따로 본 값(달성의 필요조건일 뿐)")
    cd = CategoryChartData()
    cd.categories = ["±120분 연속 (183)", "개별 판정 ±60 (189)", "±60분 연속 (194)", "±60분 덩어리30 (204)"]
    cd.add_series("감소율(%)", (17.6, 14.9, 12.6, 8.1))
    gf = sl.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.9), Inches(2.5), Inches(7.2), Inches(4.0), cd)
    ch = gf.chart
    ch.has_title = False
    ch.has_legend = False
    ch.value_axis.visible = False
    ch.value_axis.has_major_gridlines = False
    ch.category_axis.reverse_order = True
    ch.category_axis.tick_labels.font.size = Pt(12); ch.category_axis.tick_labels.font.name = FONT
    ch.category_axis.format.line.fill.background()
    plot = ch.plots[0]; plot.gap_width = 55
    plot.has_data_labels = True
    plot.data_labels.number_format = '0.0"%"'; plot.data_labels.number_format_is_linked = False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(13); plot.data_labels.font.bold = True; plot.data_labels.font.name = FONT
    for i, c in enumerate([BLUE, "B8C3F5", BLUE, "B8C3F5"]):
        pt = plot.series[0].points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = rgb(c)
    card(sl, 8.45, 2.6, 4.0, 1.8, YELLOW, radius=0.08)
    text(sl, 8.7, 2.7, 3.5, 0.4, "상한 200 달성 조건", 12, DARK, True)
    text(sl, 8.7, 3.1, 3.5, 1.2, [[("±60분 연속", {"bold": True, "size": 15}), (" → 194로 가능", {})], [("30분 덩어리", {"bold": True, "size": 15}), (" → 204, 불가", {})]], 13, DARK, spacing=1.3)
    card(sl, 8.45, 4.6, 4.0, 1.85, LIGHT)
    text(sl, 8.7, 4.7, 3.5, 0.4, "읽는 법", 12, BLUE, True)
    text(sl, 8.7, 5.1, 3.55, 1.3, ["이동 단위를 잘게 쪼갤수록, 범위를 넓힐수록 더 낮아진다", "현장에서 얼마나 유연하게 옮길 수 있는지가 핵심 변수"], 12, DARK, spacing=1.25)


# ───────── 6. 불확실성: 범위 막대 + 금액 카드 ─────────
def s6():
    sl = prs.slides.add_slide(BLANK)
    frame(sl, "저감 시뮬레이션 · 신뢰성", "가정을 흔들어도 3.6~10.4% 감소",
          "이동 범위·단위·시작 상태를 무작위로 바꾼 600회 시뮬레이션(중앙값 7.7%) + 금액 환산",
          "※ 연 절감 = 감소량(kW) × 7,220원/kW × 12 · 고압A 선택Ⅰ 가정(조건부) · 전력량요금 변화(1% 미만)와 이동 인건비는 미포함")
    # 범위 막대 (0~12%)
    x0, x1, y = 1.4, 8.4, 3.55
    text(sl, 0.9, 2.55, 7.5, 0.35, "600회 시뮬레이션 최고점 감소율 범위", 13, BLUE, True)
    shape(sl, MSO_SHAPE.ROUNDED_RECTANGLE, x0, y, x1 - x0, 0.14, "DDE2F0", radius=0.5)
    def px(v): return x0 + (x1 - x0) * v / 12.0
    shape(sl, MSO_SHAPE.ROUNDED_RECTANGLE, px(3.6), y - 0.14, px(10.4) - px(3.6), 0.42, BLUE, radius=0.5)
    shape(sl, MSO_SHAPE.OVAL, px(7.7) - 0.2, y - 0.2, 0.54, 0.54, YELLOW, "E0A800", lw=2)
    text(sl, px(3.6) - 0.5, y + 0.4, 1.0, 0.3, "3.6%", 12, DARK, True, PP_ALIGN.CENTER)
    text(sl, px(10.4) - 0.5, y + 0.4, 1.0, 0.3, "10.4%", 12, DARK, True, PP_ALIGN.CENTER)
    text(sl, px(7.7) - 0.8, y - 0.65, 1.6, 0.35, "중앙값 7.7%", 12, "B07A00", True, PP_ALIGN.CENTER)
    for v in (0, 6, 12):
        text(sl, px(v) - 0.3, y + 0.75, 0.6, 0.25, f"{v}%", 9, GRAY, False, PP_ALIGN.CENTER)
    # 우측 상한 200 달성
    card(sl, 9.0, 2.55, 3.45, 1.95, YELLOW, radius=0.08)
    text(sl, 9.0, 2.7, 3.45, 0.35, "상한 200 달성 비율", 12, DARK, True, PP_ALIGN.CENTER)
    text(sl, 9.0, 3.1, 3.45, 0.9, "33%", 40, DARK, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    text(sl, 9.0, 4.0, 3.45, 0.4, "600회 중 200 이하로 내려간 비율", 10, DARK, False, PP_ALIGN.CENTER)
    # 금액 카드 4
    text(sl, 0.9, 4.75, 8, 0.35, "시나리오별 연 절감(만원)", 13, BLUE, True)
    money = [("69", "재가동만 분산", "최고점 214", "B8C3F5"), ("156", "±60분 덩어리30", "최고점 204", "B8C3F5"),
             ("243", "±60분 연속", "최고점 194", BLUE), ("338", "±120분 연속", "최고점 183", BLUE)]
    for i, (v, lab, sub, col) in enumerate(money):
        x = 0.9 + i * 2.95
        card(sl, x, 5.15, 2.75, 1.4, LIGHT)
        shape(sl, MSO_SHAPE.ROUNDED_RECTANGLE, x, 5.15, 0.1, 1.4, col, radius=0.5)
        text(sl, x + 0.25, 5.2, 2.4, 0.3, lab, 11, GRAY, True)
        text(sl, x + 0.25, 5.5, 2.4, 0.65, [[(v, {"size": 30, "bold": True, "color": DARK}), ("  만원", {"size": 12, "color": GRAY})]], 14, anchor=MSO_ANCHOR.MIDDLE)
        text(sl, x + 0.25, 6.15, 2.4, 0.3, sub, 11, GRAY)


# ───────── 7. 연동 구조도 ─────────
def s7():
    sl = prs.slides.add_slide(BLANK)
    frame(sl, "ML 연동 · 방법", "ML 예측을 경보로 바꿔 엔진에 연결",
          "예측이 맞았을 때가 아니라, 경보를 따랐을 때 최고점이 실제로 얼마나 내려가는지를 평가",
          "※ 평가 구간: 테스트 기간(현재 최고점 218, 상한 초과 16슬롯) · 상한 200 · 이동 ±60분 연속")
    boxes = [("팀원 파트", "ML 수요 예측", "15분 단위 전력\n예측값", "EEF1FB", BLUE, True),
             ("연동", "경보 규칙", "예측이 상한을\n넘으면 경보 발령", YELLOW, "B07A00", False),
             ("내 파트", "재배분 엔진", "경보 시점을 '관리할\n시간'으로 사용", BLUE, WHITE, False),
             ("결과", "새 최고점·달성률", "경보만 따랐을 때\n얼마나 내려가나", "D7F3E8", "1E8E63", False)]
    for i, (tag, ttl, desc, fill, tcol, dashed) in enumerate(boxes):
        x = 0.9 + i * 3.0
        b = shape(sl, MSO_SHAPE.ROUNDED_RECTANGLE, x, 2.75, 2.5, 2.0, fill, BLUE if dashed else None, 0.08, 1.5)
        if dashed:
            b.line.dash_style = 4
        col = tcol if fill not in ("EEF1FB",) else BLUE
        text(sl, x, 2.85, 2.5, 0.35, tag, 11, col if fill != BLUE else "C9D6FF", True, PP_ALIGN.CENTER)
        text(sl, x, 3.25, 2.5, 0.5, ttl, 16, DARK if fill != BLUE else WHITE, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        text(sl, x + 0.1, 3.85, 2.3, 0.8, desc.split("\n"), 11, GRAY if fill != BLUE else "E6ECFF", False, PP_ALIGN.CENTER)
        if i < 3:
            shape(sl, MSO_SHAPE.RIGHT_ARROW, x + 2.57, 3.55, 0.38, 0.4, "AEB7CF")
    card(sl, 0.9, 5.05, 11.55, 1.45, LIGHT)
    text(sl, 1.2, 5.12, 3, 0.35, "평가 지표", 12, BLUE, True)
    text(sl, 1.2, 5.5, 10.9, 0.9, [
        [("달성률 ", {"bold": True}), ("= 모델(경보)이 줄인 양  ÷  완벽 예측이 줄인 양", {})],
        [("초과분 달성률과 최고점 달성률 두 가지로 보고, 경보를 ", {}), ("15분·1시간·4시간·12시간·24시간 전", {"bold": True}), ("으로 바꿔 비교", {})]],
        13, DARK, spacing=1.3)


# ───────── 8. 경보 시점별 효과: 세로 막대 + 노란 카드 ─────────
def s8():
    sl = prs.slides.add_slide(BLANK)
    frame(sl, "ML 연동 · 결과", "경보는 1시간 전까지가 실용적이다",
          "1시간 전 경보는 최고점 56%, 4시간 이상은 17%만 줄인다 (최고점 달성률, 높을수록 완벽 예측에 가깝다)",
          "※ 테스트 기간 현재 최고점 218 · 새 최고점: 15분 전 201, 1시간 전 208, 4시간 이상 215 · 12·24시간 전은 4시간과 같은 값")
    cd = CategoryChartData()
    cd.categories = ["15분 전", "1시간 전", "4시간 전", "12·24시간 전"]
    cd.add_series("최고점 달성률(%)", (94, 56, 17, 17))
    gf = sl.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.9), Inches(2.5), Inches(7.4), Inches(4.1), cd)
    ch = gf.chart
    ch.has_title = False
    ch.has_legend = False
    ch.value_axis.visible = False
    ch.value_axis.has_major_gridlines = False
    ch.value_axis.maximum_scale = 110
    ch.category_axis.tick_labels.font.size = Pt(12); ch.category_axis.tick_labels.font.name = FONT
    ch.category_axis.format.line.color.rgb = rgb("C9D0E3")
    plot = ch.plots[0]; plot.gap_width = 60
    plot.has_data_labels = True
    plot.data_labels.number_format = '0"%"'; plot.data_labels.number_format_is_linked = False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(16); plot.data_labels.font.bold = True; plot.data_labels.font.name = FONT
    for i, c in enumerate(["B8C3F5", BLUE, "D5DAEA", "D5DAEA"]):
        pt = plot.series[0].points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = rgb(c)
    card(sl, 8.65, 2.6, 3.8, 2.35, YELLOW, radius=0.08)
    text(sl, 8.9, 2.7, 3.3, 0.35, "실용적인 하한: 1시간 전", 12, DARK, True)
    text(sl, 8.9, 3.1, 3.3, 1.8, [
        [("• 초과 16슬롯 중 ", {}), ("15개 탐지", {"bold": True})],
        [("• 초과분 ", {}), ("92%", {"bold": True}), (" 감소", {})],
        [("• 최고점 218 → ", {}), ("208", {"bold": True})]], 15, DARK, spacing=1.5)
    card(sl, 8.65, 5.15, 3.8, 1.4, LIGHT)
    text(sl, 8.9, 5.22, 3.3, 0.35, "예상값 그대로 경보", 12, RED, True)
    text(sl, 8.9, 5.6, 3.3, 0.9, [[("탐지 ", {}), ("0%", {"bold": True, "size": 18}), ("", {})], "예측은 평균 쪽이라 피크 경보가 거의 울리지 않는다"], 11, DARK, spacing=1.2)


# ───────── 9. 운영 제안 (한계 제외) ─────────
def s9():
    sl = prs.slides.add_slide(BLANK)
    frame(sl, "운영 제안", "경보를 받아 사람이 조정하는 운영 흐름",
          "모델은 설비를 직접 제어하지 않는다. 사람이 판단해 가동 순서와 시각을 조정한다 (조치는 제안이며 대상 설비는 현장이 정한다)",
          "※ 근거: 저감 시뮬레이션과 ML 연동 결과(테스트 45일) · 경보 시점별 달성률은 상한 200, 이동 ±60분 연속 기준")
    steps = [
        ("전날 오후 경보", ["최근 전력(15분)·요일·기온·계획 생산량을 입력", "15분 단위 예상값 + 상한값(분위수 0.9) 경보"], BLUE),
        ("경보 시각 확인", ["08:15(아침 기동)·10:15 재가동이면 분산 후보로 표시", "이 두 시각이 초과를 가장 많이 만든다"], PURPLE),
        ("사람이 조정", ["재가동 순서·시각 분산", "풀가동 중 부하를 ±60분 안에서 이동", "필요 시 풀가동 출력을 증분의 약 21~25% 제한"], "E08A00"),
        ("당일 모니터링·보정", ["실시간으로 확인하고 결과를 기록", "경보 기준·모델을 점검해 다음 날 반영"], "34C38F"),
    ]
    for i, (ttl, lines, col) in enumerate(steps):
        x = 0.9 + i * 2.95
        card(sl, x, 2.6, 2.75, 2.2, LIGHT)
        shape(sl, MSO_SHAPE.ROUNDED_RECTANGLE, x, 2.6, 2.75, 0.1, col, radius=0.5)
        shape(sl, MSO_SHAPE.OVAL, x + 0.18, 2.88, 0.5, 0.5, col)
        text(sl, x + 0.18, 2.88, 0.5, 0.5, str(i + 1), 15, WHITE, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        text(sl, x + 0.78, 2.88, 1.9, 0.5, ttl, 14, DARK, True, anchor=MSO_ANCHOR.MIDDLE)
        text(sl, x + 0.18, 3.5, 2.45, 1.25, ["• " + t for t in lines], 11, DARK, spacing=1.2)
        if i < 3:
            shape(sl, MSO_SHAPE.RIGHT_ARROW, x + 2.76, 3.55, 0.17, 0.3, "AEB7CF")
    boxes = [
        ("경보 시점의 근거", SOFTBLUE, BLUE, [
            "최고점 달성률 15분 전 94% · 1시간 전 56% · 24시간 전 17%",
            "경보를 받은 뒤 부하를 옮길 시간 15분~1시간 확보가 필요",
            "상한값 경보를 사용(예상값 경보는 최고점 달성률 0%)"]),
        ("관리 부담", "FFF3D6", "B07A00", [
            "1시간 전 경보는 하루 약 17슬롯(약 4시간)",
            "헛경보 95~98%는 모델 오작동이 아니라 기준 차이(경보 179 이상 vs 상한 200)",
            "경보 기준을 높여 관리 시간을 줄이는 조정이 필요"]),
        ("도입 방식 (제안)", "D7F3E8", "1E8E63", [
            "여름(7~8월) 4주 이상, 경보 시간만 조정하는 파일럿",
            "이전 같은 기간과 비교",
            "성공 기준(분기 최고점 감소율·주당 헛경보 상한·생산 지연 0건)은 현장과 합의"]),
    ]
    for i, (ttl, fill, col, items) in enumerate(boxes):
        x = 0.9 + i * 3.95
        card(sl, x, 5.0, 3.7, 1.65, fill)
        text(sl, x + 0.2, 5.05, 3.3, 0.35, ttl, 12, col, True)
        text(sl, x + 0.2, 5.4, 3.35, 1.25, ["• " + t for t in items], 10, DARK, spacing=1.1)


for f in (s1, s2, s3, s4, s5, s6, s7, s8, s9):
    f()
prs.save(OUT)
print("saved", OUT)
