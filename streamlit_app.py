"""Why do admitted students choose Boston College? A scrolling data story about yield.

Run it locally with:  streamlit run streamlit_app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import features as F
import extratrees_model as T
import yield_model as Y

st.set_page_config(page_title="Who Says Yes to BC?", page_icon=":eagle:", layout="wide")

# ---------------------------------------------------------------- look and feel
MAROON, GOLD, INK, MUTED = "#8A100B", "#C59B2E", "#1A1A1A", "#B5B5B5"
MAROON_FILL = "#A3423A"          # softer maroon for big filled areas
PICK = "#2F6F9F"                 # the college the reader picks to follow
POS = "#3E6A8A"
OTHER, LIGHT = "#9A9A9A", "#D0D0D0"

st.markdown(
    """
    <link href="https://fonts.googleapis.com/css2?family=Libre+Franklin:wght@400;600;800&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap" rel="stylesheet">
    <style>
      html, body, .stApp { background: #FFFFFF; }
      .stMarkdown p, .stMarkdown li { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.06rem; line-height: 1.55; color: #222; }
      .block-container { max-width: 1040px; padding-top: 2.5rem; }
      [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }
      .kicker { font-family: 'Libre Franklin', sans-serif; font-weight: 600; font-size: .8rem; color: #8A100B;
                text-transform: uppercase; letter-spacing: .06em; }
      .headline { font-family: 'Libre Franklin', sans-serif; font-weight: 800; font-size: 2.9rem; line-height: 1.07;
                  letter-spacing: -0.025em; color: #111; margin: .4rem 0 .8rem; max-width: 900px; }
      .dek { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.25rem; line-height: 1.45; color: #333; max-width: 720px; }
      .byline { font-family: 'Libre Franklin', sans-serif; font-size: .85rem; color: #666; margin: 1rem 0 1.2rem;
                padding-bottom: 1rem; border-bottom: 1px solid #DDD; }
      .byline b { color: #111; font-weight: 600; }
      .yieldbox { display: flex; gap: 1.4rem; align-items: center; margin: 1rem 0 .6rem; flex-wrap: wrap; }
      .dots { display: grid; grid-template-columns: repeat(20, 11px); gap: 3px; }
      .dots span { width: 11px; height: 11px; border-radius: 50%; background: #DDD; display: block; }
      .dots span.on { background: #8A100B; }
      .yieldtxt { font-family: 'Libre Franklin', sans-serif; font-size: .95rem; color: #333; max-width: 380px; line-height: 1.45; }
      .yieldtxt b { color: #8A100B; }
      .howto { font-family: 'Libre Franklin', sans-serif; font-size: .88rem; color: #555; margin: .8rem 0 .2rem;
               line-height: 1.6; max-width: 820px; }
      .sw { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin: 0 .25rem 0 .1rem;
            vertical-align: middle; }
      .section { margin-top: 2.6rem; border-top: 3px solid #111; padding-top: .6rem; }
      .section .num { font-family: 'Libre Franklin', sans-serif; font-weight: 800; color: #8A100B; font-size: .95rem; }
      .section h2 { font-family: 'Libre Franklin', sans-serif !important; font-weight: 800; font-size: 1.7rem;
                    letter-spacing: -0.015em; line-height: 1.15; color: #111; margin: .15rem 0 .4rem; padding: 0; }
      .section .lede { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.08rem; line-height: 1.5; color: #333;
                       max-width: 700px; }
      .note { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.04rem; line-height: 1.5; color: #222;
              max-width: 700px; margin: .2rem 0 .8rem; }
      .limit { font-family: 'Libre Franklin', sans-serif; font-size: .85rem; color: #666; max-width: 700px; margin: .2rem 0; }
      .num-big { font-family: 'Libre Franklin', sans-serif; font-weight: 800; font-size: 2.2rem; color: #111;
                 line-height: 1; letter-spacing: -0.02em; }
      .num-label { font-family: 'Libre Franklin', sans-serif; font-size: .85rem; color: #666; margin-top: .35rem;
                   max-width: 250px; }
      .stat-wrap { padding: .5rem 0 .3rem; }
      .part { margin-top: 3.4rem; font-family: 'Libre Franklin', sans-serif; }
      .part .plabel { font-weight: 800; font-size: .8rem; color: #8A100B; text-transform: uppercase; letter-spacing: .08em; }
      .part .ptitle { font-weight: 800; font-size: 2.2rem; letter-spacing: -0.02em; color: #111; line-height: 1.1; }
      .part .short { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.15rem; color: #222; max-width: 720px;
                     margin-top: .5rem; padding-left: .8rem; border-left: 3px solid #8A100B; }
      .part .short b { font-family: 'Libre Franklin', sans-serif; font-size: .8rem; text-transform: uppercase;
                       letter-spacing: .05em; color: #8A100B; display: block; margin-bottom: .1rem; }
      .toc { font-family: 'Libre Franklin', sans-serif; font-size: .95rem; color: #444; margin: 1rem 0 .2rem; line-height: 1.9; }
      .toc a { color: #111; text-decoration: none; border-bottom: 1px solid #CCC; margin-right: 1.2rem; }
      .toc b { color: #8A100B; margin-right: .3rem; }
      .ctitle { font-family: 'Libre Franklin', sans-serif; font-weight: 600; font-size: .92rem; color: #444; margin: .6rem 0 0; }
      .ctitle span { font-weight: 400; color: #888; }
      .close li { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.1rem; line-height: 1.5; color: #222;
                  margin-bottom: .5rem; max-width: 720px; }
      .question { font-family: 'Libre Franklin', sans-serif; font-weight: 800; font-size: 1.45rem; line-height: 1.25;
                  color: #111; max-width: 760px; margin: 1.4rem 0 .4rem; }
      .question span { display: block; font-size: .8rem; color: #8A100B; text-transform: uppercase; letter-spacing: .06em;
                       margin-bottom: .3rem; }
      .source { font-family: 'Libre Franklin', sans-serif; font-size: .78rem; color: #888; }
      @media (max-width: 700px) {
        .headline { font-size: 2rem; }
        .dek { font-size: 1.1rem; }
        .part .ptitle { font-size: 1.7rem; }
        .section h2 { font-size: 1.35rem; }
        .num-big { font-size: 1.8rem; }
        .dots { grid-template-columns: repeat(20, 9px); }
        .dots span { width: 9px; height: 9px; }
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width: 100% !important; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

CHART_CONFIG = {"displaylogo": False, "modeBarButtons": [["toImage"]],
                "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "bc-yield-chart"}}


def style(fig, height=430, legend=False):
    fig.update_layout(
        template="simple_white", height=height, font=dict(family="Libre Franklin, Arial, sans-serif", size=13, color="#333"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=20, b=10),
        hoverlabel=dict(bgcolor="white", font_size=13), showlegend=legend,
        legend=dict(orientation="h", y=-0.18, x=0, title=None),
    )
    fig.update_xaxes(showgrid=False, linecolor="#999", ticks="outside", tickcolor="#999")
    fig.update_yaxes(gridcolor="#E6E6E6", griddash="dot", linecolor="rgba(0,0,0,0)", zeroline=False)
    return fig


def show(fig, height=430, where=st):
    where.plotly_chart(style(fig, height), width="stretch", config=CHART_CONFIG)


def chart_title(text, years, where=st):
    where.markdown(f'<div class="ctitle">{text} <span>· {years}</span></div>', unsafe_allow_html=True)


def chapter(num, anchor, title, lede):
    st.markdown(f'<div class="section" id="{anchor}"><div class="num">{num}</div><h2>{title}</h2>'
                f'<div class="lede">{lede}</div></div>', unsafe_allow_html=True)


def part_header(label, anchor, title, short):
    st.markdown(f'<div class="part" id="{anchor}"><div class="plabel">{label}</div><div class="ptitle">{title}</div>'
                f'<div class="short"><b>The short answer</b>{short}</div></div>', unsafe_allow_html=True)


def takeaway(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def stat(col, value, label):
    col.markdown(f'<div class="stat-wrap"><div class="num-big">{value}</div><div class="num-label">{label}</div></div>',
                 unsafe_allow_html=True)


FRACTIONS = [(1, 10), (1, 8), (1, 6), (1, 5), (1, 4), (3, 10), (1, 3), (2, 5), (1, 2), (3, 5), (2, 3),
             (7, 10), (3, 4), (4, 5), (9, 10)]


def people(pct):
    """41 -> 'about 2 in 5' (the closest simple fraction)."""
    a, b = min(FRACTIONS, key=lambda f: abs(f[0] / f[1] - pct / 100))
    return f"{'' if abs(a / b - pct / 100) < 0.005 else 'about '}{a} in {b}"


# ---------------------------------------------------------------- data
@st.cache_data(max_entries=1)
def get_data(data_version):  # data_version changes when any data file changes, so the cache refreshes
    data, within, across = Y.load()
    return data, within, across


@st.cache_resource(max_entries=1)
def get_model(data_version):
    """The ExtraTrees model (everytrees.py). The slow accuracy checks are read from data/model/
    (made by scripts/build_model_results.py); only the forecast model is fit here."""
    tdata, traw, tfeats, _ = T.load()
    res = T.load_results() if T.results_ready() else T.evaluate(tdata, tfeats, n_jobs=1)
    res["model"] = T.ExtraTrees(tdata, tfeats)
    return tdata, traw, tfeats, res


@st.cache_data(max_entries=1)
def discount_table(data_version):
    sc = pd.read_csv(F.SCORECARD_FILE, low_memory=False)
    sc["fall"] = sc["year"].str[:4].astype(int)
    num = lambda c: pd.to_numeric(sc[c], errors="coerce")
    sc["price"], sc["net"] = num("COSTT4_A"), num("NPT4_PRIV")
    sc["aid"] = (1 - sc["net"] / sc["price"]) * 100
    sc["admit"] = num("ADM_RATE") * 100
    return sc[["UNITID", "fall", "price", "net", "aid", "admit"]]


data, within, across = get_data(Y.version())
tdata, traw, tfeats, TT = get_model(T.version())
next_year = int(tdata["fall"].max()) + 1
mae = float(TT["scores"].loc["ExtraTrees", "MAE"])


def latest_raw(uid):
    """A school's real values for the latest fall (what next fall's prediction uses)."""
    r = traw[(traw["UNITID"] == uid) & (traw["fall"] == next_year - 1)]
    return r.iloc[0][tfeats].to_dict() if len(r) else {f: np.nan for f in tfeats}


def predict_raw(uid, raw_values):
    row = {f: (T.transform(f, v) if pd.notna(v) else np.nan) for f, v in raw_values.items()}
    row.update(fall=next_year - 1, UNITID=uid)   # next fall uses the latest year's effect
    return float(TT["model"].predict(pd.DataFrame([row]))[0])


bc_forecast = predict_raw(Y.BC_ID, latest_raw(Y.BC_ID))
n_schools = data["UNITID"].nunique()
first_year, last_year = int(data["fall"].min()), int(data["fall"].max())
bc = data[data["UNITID"] == Y.BC_ID].sort_values("fall")
bc_last = float(bc.loc[bc["fall"] == last_year, "target"].iloc[0])
bc_first = float(bc.loc[bc["fall"] == first_year, "target"].iloc[0])
latest = data[data["fall"] == last_year].sort_values("target", ascending=False).reset_index(drop=True)
bc_rank = int(latest.index[latest["UNITID"] == Y.BC_ID][0]) + 1
all_med = data[data["UNITID"] != Y.BC_ID].groupby("fall")["target"].median()
school_name = data.drop_duplicates("UNITID").set_index("UNITID")["school"]
names = sorted(school_name.drop(Y.BC_ID).tolist())
YIELD_AXIS = "Yield (% of admitted students who enroll)"

# ---------------------------------------------------------------- opening
st.markdown(
    f"""
    <div class="kicker">Boston College admissions · fall {first_year}–{last_year}</div>
    <div class="headline">Boston College now wins over {people(bc_last).replace('about ', '')} admitted students,
    up from {people(bc_first).replace('about ', '')}</div>
    <div class="dek">Here is why, and what it means for next year's class. We compared BC with
    {n_schools - 1} other selective private colleges to find what sets the colleges admitted students choose apart.</div>
    <div class="byline">By <b>Ellie El-Fishawy, Francesco Noble, Yennie Park, Madeleine Shimkus and Nolan Senecal</b>
    &nbsp;·&nbsp; Mentors: <b>Prof. Nam Wook Kim and Yuhan Jiang</b>
    &nbsp;·&nbsp; Data science capstone &nbsp;·&nbsp; Data: College Scorecard, IPEDS</div>
    <div class="yieldbox">
      <div class="dots">{''.join('<span class="on"></span>' if i < round(bc_last) else '<span></span>' for i in range(100))}</div>
      <div class="yieldtxt"><b>Yield</b> is the word we use for this all the way through: out of every 100 students a
      college admits, how many enroll. In fall {last_year}, <b>{bc_last:.0f} of every 100</b> students BC admitted
      enrolled.</div>
    </div>
    """,
    unsafe_allow_html=True,
)
c1, c2, c3 = st.columns(3)
stat(c1, f"{bc_last:.0f}%", f"BC's yield in fall {last_year} ({people(bc_last)} admitted students enrolled)")
stat(c2, f"{bc_first:.0f}% → {bc_last:.0f}%", f"BC's yield, fall {first_year} to fall {last_year}")
stat(c3, f"{bc_forecast:.0f}%", f"our estimate for fall {next_year}")
st.markdown(
    f"""<div class="howto"><b>How to read this page.</b> Each part starts with the short answer, then the charts.
    <span class="sw" style="background:{MAROON}"></span>Maroon is always BC,
    <span class="sw" style="background:{OTHER}"></span>gray is the other colleges,
    <span class="sw" style="background:{PICK}"></span>blue is a college you pick below, and
    <span class="sw" style="background:{GOLD}"></span>gold is your own what-if. Hover over any point for details, and use
    the camera icon on a chart to save it as an image.</div>""",
    unsafe_allow_html=True,
)
pick_name = st.selectbox("Follow another college through the story (optional)", ["None"] + names, index=0)
PICK_ID = None if pick_name == "None" else int(school_name[school_name == pick_name].index[0])
st.markdown('<div class="toc"><b>1</b><a href="#part-what">What changed</a><b>2</b><a href="#part-why">Why it changed</a>'
            '<b>3</b><a href="#part-next">What comes next</a><b>→</b><a href="#close">What this means for BC</a></div>',
            unsafe_allow_html=True)

# ================================================================ PART 1
adm_all = F.admissions().rename(columns={"unitid": "UNITID", "year": "fall"})
adm_all = adm_all.merge(school_name.rename("school").reset_index(), on="UNITID", how="inner")
bc_f = adm_all[adm_all["UNITID"] == Y.BC_ID].sort_values("fall")
a0, a1 = bc_f.iloc[0], bc_f.iloc[-1]
y0, y1 = int(a0["fall"]), int(a1["fall"])
ar0, ar1 = a0["number_admitted"] / a0["number_applied"] * 100, a1["number_admitted"] / a1["number_applied"] * 100
part_header("Part 1", "part-what", "What changed",
            f"BC got much harder to get into (it admitted {people(ar0)} applicants in {y0}, {people(ar1)} in {y1}), "
            f"and much more of the students it admits now choose it.")

# ---- 1. applications
chapter(1, "apps", "More students apply, BC admits fewer, and the class stays the same size",
        f"Applications grew from {a0['number_applied']:,.0f} to {a1['number_applied']:,.0f}. Acceptance letters fell "
        f"from {a0['number_admitted']:,.0f} to {a1['number_admitted']:,.0f}, yet the entering class stayed near "
        f"{a1['number_enrolled']:,.0f}. That only works because more admitted students now choose BC.")
chart_title("BC applicants, admitted students and new students", f"fall {y0}–{y1}")
fig = go.Figure()
fig.add_scatter(x=bc_f["fall"], y=bc_f["number_admitted"], mode="lines", line=dict(color=GOLD, width=3),
                hovertemplate="Admitted in fall %{x}: %{y:,.0f}<extra></extra>")
fig.add_scatter(x=bc_f["fall"], y=bc_f["number_applied"], mode="lines", line=dict(color=INK, width=3),
                fill="tonexty", fillcolor="rgba(0,0,0,0.06)",
                hovertemplate="Applied in fall %{x}: %{y:,.0f}<extra></extra>")
fig.add_scatter(x=bc_f["fall"], y=bc_f["number_enrolled"], mode="lines", line=dict(color=MAROON, width=4),
                hovertemplate="Enrolled in fall %{x}: %{y:,.0f}<extra></extra>")
for col, name, color, ys in [("number_applied", "Applied", INK, 0), ("number_admitted", "Admitted", GOLD, 20),
                             ("number_enrolled", "Enrolled", MAROON, -4)]:
    fig.add_annotation(x=y1, y=float(a1[col]), text=f"<b>{name}</b><br>{a1[col]:,.0f}", showarrow=False,
                       xanchor="left", xshift=10, yshift=ys, align="left", font=dict(color=color, size=13))
mid = bc_f.iloc[3]
fig.add_annotation(x=mid["fall"], y=(mid["number_applied"] + mid["number_admitted"]) / 2, showarrow=False,
                   text="Applicants not admitted", font=dict(size=13, color="#777"))
fig.add_annotation(x=y0, y=float(a0["number_admitted"]), text=f"Admitted {ar0:.0f}% of applicants", showarrow=False,
                   yshift=24, xanchor="left", font=dict(size=12, color="#9A7414"))
fig.add_annotation(x=y1, y=float(a1["number_admitted"]), text=f"Admitted {ar1:.0f}%", showarrow=False,
                   yshift=24, xanchor="right", xshift=-6, font=dict(size=12, color="#9A7414"))
notes = {2013: "New essay<br>requirement", 2020: "COVID", 2021: "Test-optional"}
for yr_, txt in notes.items():
    if yr_ in set(bc_f["fall"]):
        v = float(bc_f.loc[bc_f["fall"] == yr_, "number_applied"].iloc[0])
        fig.add_annotation(x=yr_, y=v, text=txt, showarrow=True, arrowhead=0, ax=0, ay=-50 if yr_ == 2021 else 45,
                           font=dict(size=12, color="#666"), arrowcolor="#999")
fig.update_xaxes(range=[y0 - 0.5, y1 + 2.6], tickvals=list(range(y0 + 1, y1 + 1, 2)))
fig.update_yaxes(title="Students", tickformat=",", range=[-1500, bc_f["number_applied"].max() * 1.15])
show(fig, 420)
takeaway(f"Of the students BC admitted, {people(a0['number_enrolled'] / a0['number_admitted'] * 100)} enrolled in "
         f"{y0}. By {y1} it was {people(a1['number_enrolled'] / a1['number_admitted'] * 100)}.")
with st.expander("How does BC's growth in applications compare with other colleges?"):
    base = adm_all[adm_all["fall"] == y0].set_index("UNITID")["number_applied"]
    g = adm_all.assign(growth=adm_all["number_applied"] / adm_all["UNITID"].map(base) * 100 - 100).dropna(subset=["growth"])
    med = g[g["UNITID"] != Y.BC_ID].groupby("fall")["growth"].median()
    bcg = g[g["UNITID"] == Y.BC_ID].sort_values("fall")
    chart_title(f"Change in applications since fall {y0}", f"fall {y0}–{y1}")
    fig = go.Figure()
    fig.add_scatter(x=med.index, y=med.values, mode="lines", line=dict(color=INK, width=2, dash="dash"),
                    hovertemplate=f"Median of the {n_schools} schools, fall %{{x}}: %{{y:+.0f}}%<extra></extra>")
    fig.add_annotation(x=y1, y=float(med.iloc[-1]), text=f"Median of the {n_schools} schools", showarrow=False, xanchor="left",
                       xshift=8, font=dict(size=13, color=INK))
    if PICK_ID is not None and (g["UNITID"] == PICK_ID).any():
        pg = g[g["UNITID"] == PICK_ID].sort_values("fall")
        fig.add_scatter(x=pg["fall"], y=pg["growth"], mode="lines", line=dict(color=PICK, width=2.5),
                        hovertemplate=pick_name + ", fall %{x}: %{y:+.0f}%<extra></extra>")
        fig.add_annotation(x=pg["fall"].iloc[-1], y=pg["growth"].iloc[-1], text=pick_name, showarrow=False,
                           xanchor="left", xshift=8, font=dict(size=13, color=PICK))
    fig.add_scatter(x=bcg["fall"], y=bcg["growth"], mode="lines", line=dict(color=MAROON, width=4),
                    hovertemplate="Boston College, fall %{x}: %{y:+.0f}%<extra></extra>")
    fig.add_annotation(x=y1, y=float(bcg["growth"].iloc[-1]), text="<b>Boston College</b>", showarrow=False,
                       xanchor="left", xshift=8, font=dict(size=13, color=MAROON))
    fig.add_hline(y=0, line=dict(color="#999", width=1))
    fig.update_xaxes(range=[y0 - 0.5, y1 + 4.5], tickvals=list(range(y0 + 1, y1 + 1, 2)))
    fig.update_yaxes(ticksuffix="%")
    show(fig, 400)
    takeaway(f"Applications to BC grew {bcg['growth'].iloc[-1]:.0f}%, while the median school of the {n_schools} grew "
             f"{med.iloc[-1]:.0f}%. BC's yield still rose, so a bigger pool is not the whole story.")

# ---- 2. yield over time
gap_now = bc_last - all_med.loc[last_year]
jump = bc[bc["fall"].between(2019, 2021)]
chapter(2, "time", f"BC went from below the median of the {n_schools} schools to well above it",
        f"For most of the 2010s BC's yield trailed the median of the {n_schools} selective schools we studied. Around 2020 it jumped, and by fall "
        f"{last_year} it was {abs(gap_now):.0f} percentage points {'above' if gap_now >= 0 else 'below'}, "
        f"ranking #{bc_rank} of {len(latest)}.")
chart_title(f"Yield at BC and the median of the {n_schools} schools", f"fall {first_year}–{last_year}")
fig = go.Figure()
fig.add_scatter(x=all_med.index, y=all_med.values, mode="lines", line=dict(color=INK, width=2, dash="dash"),
                hovertemplate=f"Median of the {n_schools} schools, fall %{{x}}: %{{y:.0f}}%<extra></extra>")
fig.add_annotation(x=last_year, y=float(all_med.iloc[-1]), text=f"Median of the {n_schools} schools", showarrow=False, xanchor="left",
                   xshift=8, font=dict(size=13, color=INK))
if PICK_ID is not None:
    pp = data[data["UNITID"] == PICK_ID].sort_values("fall")
    fig.add_scatter(x=pp["fall"], y=pp["target"], mode="lines", line=dict(color=PICK, width=2.5),
                    hovertemplate=pick_name + ", fall %{x}: %{y:.0f}%<extra></extra>")
    fig.add_annotation(x=pp["fall"].iloc[-1], y=pp["target"].iloc[-1], text=pick_name, showarrow=False,
                       xanchor="left", xshift=8, font=dict(size=13, color=PICK))
fig.add_scatter(x=bc["fall"], y=bc["target"], mode="lines+markers", line=dict(color=MAROON, width=4), marker=dict(size=7),
                hovertemplate="Boston College, fall %{x}: %{y:.0f}%<extra></extra>")
fig.add_annotation(x=last_year, y=bc_last, text=f"<b>Boston College</b><br>{bc_last:.0f}%", showarrow=False,
                   xanchor="left", xshift=8, align="left", font=dict(size=13, color=MAROON))
if 2020 in set(bc["fall"]):
    fig.add_vrect(x0=2019.5, x1=2021.5, fillcolor="rgba(138,16,11,0.06)", line_width=0)
    fig.add_annotation(x=2020.5, y=float(bc["target"].max()), text="COVID and<br>test-optional:<br>BC's yield jumps",
                       showarrow=False, yshift=-10, xanchor="right", xshift=-8, align="right",
                       font=dict(size=12, color="#666"))
fig.update_xaxes(range=[first_year - 0.5, last_year + 3.2], tickvals=list(range(first_year, last_year + 1, 2)))
fig.update_yaxes(title=YIELD_AXIS, ticksuffix="%")
show(fig, 420)
takeaway("So what makes admitted students choose a college? That is Part 2.")
with st.expander(f"See where BC ranked among all {len(latest)} colleges in any year"):
    yr = st.select_slider("Entering class (fall)", options=sorted(data["fall"].unique()), value=last_year, key="rank_year")
    one = data[data["fall"] == yr].sort_values("target", ascending=False).reset_index(drop=True)
    one["rank"] = one.index + 1
    colors = [MAROON if u == Y.BC_ID else (PICK if u == PICK_ID else LIGHT) for u in one["UNITID"]]
    chart_title("Yield at every college, highest to lowest", f"fall {yr}")
    fig = go.Figure(go.Bar(x=one["rank"], y=one["target"], marker_color=colors, marker_line_width=0,
                           customdata=one[["school"]], hovertemplate="#%{x} %{customdata[0]}: %{y:.0f}%<extra></extra>"))
    r = one.loc[one["UNITID"] == Y.BC_ID].iloc[0]
    fig.add_annotation(x=r["rank"], y=r["target"], text=f"<b>Boston College</b><br>#{int(r['rank'])}, {r['target']:.0f}%",
                       showarrow=True, arrowhead=0, ax=0, ay=-40, font=dict(color=MAROON, size=13))
    if PICK_ID is not None and (one["UNITID"] == PICK_ID).any():
        rp = one.loc[one["UNITID"] == PICK_ID].iloc[0]
        fig.add_annotation(x=rp["rank"], y=rp["target"], text=f"{pick_name}<br>#{int(rp['rank'])}, {rp['target']:.0f}%",
                           showarrow=True, arrowhead=0, ax=0, ay=-70, font=dict(color=PICK, size=12))
    fig.update_xaxes(title="Rank", showticklabels=False)
    fig.update_yaxes(title=YIELD_AXIS, ticksuffix="%")
    show(fig, 360)

# ================================================================ PART 2
imp = TT["importance"]
SHORT = {"6-yr grad rate": "graduation rate", "Avg faculty salary": "faculty salary", "Net price (all)": "cost after aid",
         "Net price $0-30k": "cost for low-income families", "Federal loan share": "share of students with loans",
         "Median debt": "student debt", "Instruction $/student": "instruction spending",
         "Student-faculty ratio": "students per faculty member"}
top2 = [SHORT[v] for v in imp.index[:2]]
part_header("Part 2", "part-why", "Why it changed",
            f"Colleges with a higher {top2[0]} and {top2[1]} win over more of the students they admit. Aid helps too: "
            "among colleges of similar selectivity to BC, the ones that give more aid keep more of their admits.")

# ---- 3. factors
yrs = traw[traw["fall"] >= T.MIN_YEAR - 1]
avg_f = yrs.groupby("UNITID")[tfeats].mean()
avg_y = tdata.groupby(["UNITID", "school"])["y"].mean().reset_index().set_index("UNITID")
cmp = avg_y.join(avg_f).reset_index()


def fmt(var, x):
    if pd.isna(x):
        return "n/a"
    if var in T.SHARES:
        return f"{x * 100:.0f}%"
    if var == "Student-faculty ratio":
        return f"{x:.0f} to 1"
    if var == "Avg faculty salary":   # Scorecard reports it per month
        return f"${x * 12:,.0f} a year"
    return f"${x:,.0f}"


bc_avg = cmp[cmp["UNITID"] == Y.BC_ID].iloc[0]
chapter(3, "factors", f"The clearest sign of a high-yield college: its {top2[0]}",
        f"We looked at eight things about each of the {n_schools} colleges. A longer bar means that factor does more to "
        f"tell colleges that admitted students choose apart from ones they pass on. Next to each bar is where BC stands.")
chart_title("What best separates high-yield colleges from the rest", f"averages over fall {T.MIN_YEAR}–{last_year}")
strength = imp.clip(lower=0)
i = strength.iloc[::-1]
bc_lab = []
for v in i.index:
    col = cmp[v].dropna()
    pct = (col < bc_avg[v]).mean() * 100 if pd.notna(bc_avg[v]) else np.nan
    bc_lab.append(f"BC {fmt(v, bc_avg[v])} · higher than {pct:.0f}% of colleges" if pd.notna(pct) else "")
fig = go.Figure(go.Bar(x=i.values, y=[SHORT[v].capitalize() for v in i.index], orientation="h", marker_line_width=0,
                       marker_color=[MAROON_FILL if s >= strength.max() * 0.5 else OTHER if s >= strength.max() * 0.05
                                     else LIGHT for s in i.values],
                       text=bc_lab, textposition="outside", cliponaxis=False, hoverinfo="skip",
                       textfont=dict(size=12, color="#555")))
fig.update_xaxes(visible=False, range=[0, i.max() * 2.1])
fig.update_yaxes(tickfont=dict(size=13))
show(fig, 360)
d_top = cmp.dropna(subset=[imp.index[0], "y"])
r_top = d_top[imp.index[0]].corr(d_top["y"])
takeaway(f"Colleges with a {'higher' if r_top > 0 else 'lower'} {top2[0]} tend to have higher yield. "
         f"{top2[0].capitalize()} and {top2[1]} stand far ahead of the rest. Overall cost after aid does little on its own "
         "across all colleges, but aid matters when you compare colleges of similar selectivity (next chapter).")
with st.expander("See every college for one factor"):
    pick = st.selectbox("Factor", list(imp.index), format_func=lambda v: SHORT[v].capitalize(), key="f_pick")
    d = cmp.dropna(subset=[pick, "y"]).copy()
    share = pick in T.SHARES
    d["x"] = d[pick] * 100 if share else (d[pick] * 12 if pick == "Avg faculty salary" else d[pick])
    bx, by = float(d.loc[d["UNITID"] == Y.BC_ID, "x"].iloc[0]), float(d.loc[d["UNITID"] == Y.BC_ID, "y"].iloc[0])
    d["rel"] = [f"{'higher' if x > bx else 'lower'} {SHORT[pick]} and {'higher' if y > by else 'lower'} yield than BC"
                for x, y in zip(d["x"], d["y"])]
    chart_title(f"{T.FRIENDLY[pick]} and yield, one dot per college", f"averages over fall {T.MIN_YEAR}–{last_year}")
    fig = go.Figure()
    o = d[~d["UNITID"].isin([Y.BC_ID, PICK_ID])]
    fig.add_scatter(x=o["x"], y=o["y"], mode="markers", marker=dict(color=OTHER, size=9, line=dict(width=0)),
                    customdata=o[["school", "rel"]], hovertemplate="<b>%{customdata[0]}</b>: %{customdata[1]}<extra></extra>")
    bfit = np.polyfit(d["x"], d["y"], 1)
    xs = np.linspace(d["x"].min(), d["x"].max(), 50)
    fig.add_scatter(x=xs, y=np.polyval(bfit, xs), mode="lines", line=dict(color=INK, width=1.5, dash="dot"), hoverinfo="skip")
    for uid, color, nm in [(PICK_ID, PICK, pick_name), (Y.BC_ID, MAROON, "Boston College")]:
        p_ = d[d["UNITID"] == uid]
        if len(p_):
            fig.add_scatter(x=p_["x"], y=p_["y"], mode="markers+text", text=[f"<b>{nm}</b>"], textposition="top center",
                            textfont=dict(color=color, size=13), marker=dict(color=color, size=14), hoverinfo="skip")
    dollars = pick not in T.SHARES and pick != "Student-faculty ratio"
    fig.update_xaxes(title=T.FRIENDLY[pick], tickprefix="$" if dollars else "", ticksuffix="%" if share else "")
    fig.update_yaxes(title=YIELD_AXIS, ticksuffix="%")
    show(fig, 400)

# ---- 4. aid
SIMILAR = 10   # "similar selectivity" = admit rate within 10 percentage points of BC's that fall
disc = tdata[["UNITID", "school", "fall", "y"]].merge(discount_table(T.version()), on=["UNITID", "fall"]).dropna(
    subset=["aid", "admit", "y"])
d_years = sorted(y_ for y_, g_ in disc.groupby("fall") if (g_["UNITID"] == Y.BC_ID).any() and len(g_) >= 30)
recent = 2022 if 2022 in d_years else d_years[-1]
earlier = 2015 if 2015 in d_years else d_years[0]


def aid_group(year):
    dd = disc[disc["fall"] == year]
    b = dd[dd["UNITID"] == Y.BC_ID].iloc[0]
    sim = dd[(dd["admit"] - b["admit"]).abs() <= SIMILAR]
    return b, sim, sim[sim["UNITID"] != Y.BC_ID]


b_recent, _, o_recent = aid_group(recent)
bc_less = b_recent["aid"] < o_recent["aid"].median()
chapter(4, "aid", "Colleges that give more aid keep more of their admits, and BC gives "
        + ("less than most" if bc_less else "more than most"),
        f"Few families pay full price. In fall {recent}, BC's full price (tuition, housing and fees) was "
        f"${b_recent['price']:,.0f}, and the average student who got aid paid ${b_recent['net']:,.0f}. So aid covered "
        f"{b_recent['aid']:.0f}% of the full price. Here BC is compared only with colleges of similar selectivity "
        f"(admit rates within {SIMILAR} percentage points of BC's).")
dyr = st.radio("Entering class", [recent, earlier], horizontal=True, format_func=lambda y_: f"Fall {y_}", key="aid_year")
bcd, sim, oth = aid_group(dyr)
cut = oth["aid"].median()
big, small = oth[oth["aid"] >= cut], oth[oth["aid"] < cut]
chart_title(f"Yield at the {len(oth)} colleges of similar selectivity to BC", f"fall {dyr}")
labels = ["Colleges giving<br>less aid", "Colleges giving<br>more aid", "<b>Boston College</b>"]
vals = [small["y"].mean(), big["y"].mean(), bcd["y"]]
colors = [LIGHT, INK, MAROON_FILL]
if PICK_ID is not None and (oth["UNITID"] == PICK_ID).any():
    labels.append(f"<b>{pick_name}</b>")
    vals.append(float(oth.loc[oth["UNITID"] == PICK_ID, "y"].iloc[0]))
    colors.append(PICK)
fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=colors, marker_line_width=0, width=0.55,
                       text=[f"<b>{v:.0f}%</b><br>{people(v)}" for v in vals], textposition="outside", cliponaxis=False,
                       textfont=dict(size=15), hoverinfo="skip"))
fig.update_yaxes(visible=False, range=[0, max(vals) * 1.35])
fig.update_xaxes(showline=False, ticks="", tickfont=dict(size=13))
show(fig, 340)
c1, c2, c3 = st.columns(3)
stat(c1, f"{bcd['aid']:.0f}%", f"of full price covered by aid at BC, fall {dyr}")
stat(c2, f"{oth['aid'].median():.0f}%", "at the median college of similar selectivity")
stat(c3, f"{bcd['y']:.0f}%", f"BC's yield, vs. {oth['y'].median():.0f}% at the median college of similar selectivity")
side = "less" if bcd["aid"] < cut else "more"
takeaway(f"Colleges giving more aid enrolled {people(big['y'].mean())} of the students they admitted; colleges giving "
         f"less enrolled {people(small['y'].mean())}. In fall {dyr} BC was among those giving {side} aid. Aid is not the "
         "only reason students choose a college, so read this as a pattern, not a promise.")
with st.expander("See every college of similar selectivity to BC"):
    o = oth[oth["UNITID"] != PICK_ID].copy()
    o["rel"] = [f"{'more' if a > bcd['aid'] else 'less'} aid and {'higher' if y > bcd['y'] else 'lower'} yield than BC"
                for a, y in zip(o["aid"], o["y"])]
    chart_title("Aid and yield, one dot per college", f"fall {dyr}")
    fig = go.Figure()
    fig.add_scatter(x=o["aid"], y=o["y"], mode="markers", marker=dict(color=OTHER, size=10, line=dict(width=0)),
                    customdata=np.c_[o["school"], o["rel"], o["net"]],
                    hovertemplate="<b>%{customdata[0]}</b>: %{customdata[1]}<br>Aided students paid "
                                  "$%{customdata[2]:,.0f} on average<extra></extra>")
    fit = np.polyfit(sim["aid"], sim["y"], 1)
    xs = np.linspace(sim["aid"].min(), sim["aid"].max(), 20)
    fig.add_scatter(x=xs, y=np.polyval(fit, xs), mode="lines", line=dict(color=INK, width=1.5, dash="dot"), hoverinfo="skip")
    for uid, color, nm in [(PICK_ID, PICK, pick_name), (Y.BC_ID, MAROON, "Boston College")]:
        p_ = sim[sim["UNITID"] == uid]
        if len(p_):
            fig.add_scatter(x=p_["aid"], y=p_["y"], mode="markers+text", text=[f"<b>{nm}</b>"],
                            textposition="bottom center", textfont=dict(color=color, size=13),
                            marker=dict(color=color, size=15), hoverinfo="skip")
    fig.update_xaxes(title="Average aid, as a share of full price", ticksuffix="%")
    fig.update_yaxes(title=YIELD_AXIS, ticksuffix="%")
    show(fig, 400)

# ================================================================ PART 3
adm = F.admissions()
bc_adm = adm[(adm["unitid"] == Y.BC_ID)].sort_values("year")
bc_adm = bc_adm[bc_adm["year"] == bc_adm["year"].max()].iloc[0] if len(bc_adm) else None
default_class = int(round(bc_adm["number_enrolled"], -1)) if bc_adm is not None else 2400
default_apps = int(round(bc_adm["number_applied"], -2)) if bc_adm is not None else 36000
letters_per_pt = default_class / ((bc_forecast - 1) / 100) - default_class / (bc_forecast / 100)
part_header("Part 3", "part-next", "What comes next",
            f"We expect about {bc_forecast:.0f}% yield for fall {next_year} ({people(bc_forecast)} admitted students). "
            f"Every percentage point we are off by means about {letters_per_pt:,.0f} more or fewer acceptance letters "
            "for the same class.")


# ---- 5. forecast
def slider_spec(var, start_val):
    """(label, min, max, start, step, format, to_raw, from_raw) for a slider in real units."""
    lab = T.FRIENDLY.get(var, var)
    if var in T.SHARES:
        x = start_val * 100
        return (f"{lab} (%)", max(0.0, round(x) - 15.0), min(100.0, round(x) + 15.0), float(round(x * 2) / 2), 0.5,
                "%.1f%%", lambda o: o / 100, lambda r: r * 100)
    if var == "Student-faculty ratio":
        s = int(round(start_val))
        return (lab, max(3, s - 6), s + 6, s, 1, None, float, float)
    if var == "Avg faculty salary":   # Scorecard stores it per month; people think per year
        k = start_val * 12 / 1000
        step = 1.0
        lo, hi = float(round(k * 0.6)), float(round(k * 1.4))
        return (lab, lo, hi, min(max(float(round(k)), lo), hi), step, "$%.0fk", lambda o: o * 1000 / 12, lambda r: r * 12 / 1000)
    k = start_val / 1000
    step = 0.1 if k < 20 else 0.5
    lo, hi = round(k * 0.6 / step) * step, round(k * 1.4 / step) * step
    return (lab, lo, hi, min(max(round(k / step) * step, lo), hi), step, "$%.1fk", lambda o: o * 1000, lambda r: r / 1000)


def raw_slider(var, v, fallback, key):
    """Slider starting at the real value. Untouched -> returns the real value exactly (even if missing)."""
    start_val = v if pd.notna(v) else fallback
    if pd.isna(start_val):
        return v
    lab, lo, hi, start, step, fmt_, to_raw, _ = slider_spec(var, start_val)
    kw = {"format": fmt_} if fmt_ else {}
    if key in st.session_state:          # a preset button already set it; don't pass a second default
        out = st.slider(lab, lo, hi, step=step, key=key, **kw)
    else:
        out = st.slider(lab, lo, hi, start, step, key=key, **kw)
    return v if out == start else to_raw(out)


def set_slider(var, raw_value):
    """Move a slider (by its session key) to a raw value, clipped and snapped to its range."""
    start_val = bc_real[var] if pd.notna(bc_real[var]) else bc_fallback[var]
    _, lo, hi, _, step, _, _, from_raw = slider_spec(var, start_val)
    x = min(max(from_raw(raw_value), lo), hi)
    x = round(round(x / step) * step, 4)
    st.session_state[f"tt_{var}"] = int(x) if isinstance(step, int) else float(x)


LEVERS = ["Net price $0-30k", "Net price (all)", "Federal loan share", "6-yr grad rate"]
bc_real = latest_raw(Y.BC_ID)
bc_hist_raw = traw[traw["UNITID"] == Y.BC_ID].sort_values("fall")
bc_fallback = {v: (bc_hist_raw[v].dropna().iloc[-1] if bc_hist_raw[v].notna().any() else np.nan) for v in tfeats}
chapter(5, "forecast", f"What would change BC's yield in fall {next_year}?",
        f"Our estimate uses BC's real fall {next_year - 1} numbers and the patterns across all {n_schools} colleges. "
        "Try a ready-made scenario, or move a slider yourself.")
st.markdown(f'<div class="limit">How sure are we? On colleges it had never seen, this estimate was off by about '
            f'{mae:.0f} percentage points on average, so read it as a likely range, not an exact number.</div>',
            unsafe_allow_html=True)
# preset scenarios
peer_net = None
if "Net price (all)" in tfeats:
    _, _, o_last = aid_group(d_years[-1])
    bprice = float(disc.loc[(disc["fall"] == d_years[-1]) & (disc["UNITID"] == Y.BC_ID), "price"].iloc[0])
    peer_net = bprice * (1 - o_last["aid"].median() / 100)
b1, b2, b3, b4 = st.columns(4)
if peer_net is not None and b1.button("Match similar colleges' aid", width="stretch"):
    set_slider("Net price (all)", peer_net)
if "6-yr grad rate" in tfeats and pd.notna(bc_real.get("6-yr grad rate")) and \
        b2.button("Graduation rate +2 points", width="stretch"):
    set_slider("6-yr grad rate", bc_real["6-yr grad rate"] + 0.02)
if "Net price $0-30k" in tfeats and pd.notna(bc_real.get("Net price $0-30k")) and \
        b3.button("Low-income cost −$2,000", width="stretch"):
    set_slider("Net price $0-30k", bc_real["Net price $0-30k"] - 2000)
if b4.button("Reset to real numbers", width="stretch"):
    for k in [k for k in st.session_state if str(k).startswith("tt_")]:
        del st.session_state[k]
    st.rerun()
left, right = st.columns([2, 3])
with left:
    scen = {}
    for v in [f for f in LEVERS if f in tfeats]:
        scen[v] = raw_slider(v, bc_real[v], bc_fallback[v], f"tt_{v}")
    with st.expander("More factors the model uses"):
        for v in [f for f in tfeats if f not in LEVERS]:
            scen[v] = raw_slider(v, bc_real[v], bc_fallback[v], f"tt_{v}")
scen_fc = predict_raw(Y.BC_ID, scen)
changed = abs(scen_fc - bc_forecast) >= 0.05
hist = bc
last_val = bc_last
with right:
    chart_title("BC's yield and our estimate", f"fall {first_year}–{next_year}")
    fig = go.Figure()
    fig.add_shape(type="rect", x0=next_year - 0.45, x1=next_year + 0.45, y0=bc_forecast - mae, y1=bc_forecast + mae,
                  fillcolor="rgba(138,16,11,0.16)", line_width=0)
    fig.add_annotation(x=next_year, y=bc_forecast - mae, text="likely range", showarrow=False, yshift=-10,
                       font=dict(size=11, color="#888"))
    fig.add_scatter(x=hist["fall"], y=hist["target"], mode="lines+markers", line=dict(color=MAROON, width=3.5),
                    marker=dict(size=7), hovertemplate="Fall %{x}: %{y:.1f}%<extra></extra>")
    fig.add_scatter(x=[last_year, next_year], y=[last_val, bc_forecast], mode="lines+markers",
                    line=dict(color=MAROON if not changed else MUTED, width=3, dash="dot"),
                    marker=dict(size=[0, 13], color="white", line=dict(color=MAROON if not changed else MUTED, width=3)),
                    hovertemplate="Estimate: %{y:.1f}%<extra></extra>")
    fig.add_annotation(x=last_year, y=last_val, text=f"Fall {last_year}<br><b>{last_val:.0f}%</b>", showarrow=False,
                       xanchor="right", xshift=-10, font=dict(size=13, color=MAROON))
    up = scen_fc >= bc_forecast
    if changed:
        fig.add_scatter(x=[last_year, next_year], y=[last_val, scen_fc], mode="lines+markers",
                        line=dict(color=GOLD, width=3, dash="dot"), marker=dict(size=[0, 14], color=GOLD),
                        hovertemplate="Your what-if: %{y:.1f}%<extra></extra>")
        fig.add_annotation(x=next_year, y=scen_fc, xanchor="left", xshift=14, yshift=16 if up else -16, showarrow=False,
                           align="left", text=f"Your what-if<br><b>{scen_fc:.0f}%</b>", font=dict(size=13, color="#9A7414"))
    fig.add_annotation(x=next_year, y=bc_forecast, xanchor="left", xshift=14, showarrow=False, align="left",
                       yshift=(-16 if up else 16) if changed else 0,
                       text=(f"Estimate {next_year}<br><b>{bc_forecast:.0f}%</b>" if not changed
                             else f"Without changes<br>{bc_forecast:.0f}%"),
                       font=dict(size=13, color=INK if not changed else "#888"))
    fig.update_xaxes(range=[first_year - 0.5, next_year + 5.5], tickvals=list(range(first_year, next_year + 1, 2)),
                     showline=False)
    fig.update_yaxes(title=YIELD_AXIS, ticksuffix="%",
                     range=[min(hist["target"].min(), scen_fc, bc_forecast - mae) - 3,
                            max(hist["target"].max(), scen_fc, bc_forecast + mae) + 4])
    show(fig, 420, right)
c1, c2, c3 = st.columns(3)
stat(c1, f"{bc_forecast:.0f}%", f"estimated yield, fall {next_year} ({people(bc_forecast)} admitted students)")
stat(c2, f"{max(bc_forecast - mae, 0):.0f}–{bc_forecast + mae:.0f}%", "likely range")
if PICK_ID is not None:
    stat(c3, f"{predict_raw(PICK_ID, latest_raw(PICK_ID)):.0f}%", f"estimate for {pick_name}, fall {next_year}")
else:
    stat(c3, f"{scen_fc:.0f}%" if changed else "–",
         (f"with your what-if ({'up' if scen_fc > bc_forecast else 'down'} {abs(scen_fc - bc_forecast):.1f} percentage "
          "points)") if changed else "with your what-if: try a scenario or a slider")

# ---- 6. planner
chapter(6, "planner", "How many acceptance letters does BC need to send?",
        "Yield decides how many students BC has to admit to fill a class. The yield slider starts at our estimate.")
left, right = st.columns([2, 3])
with left:
    target_class = st.slider("Target first-year class", 1500, 3500, default_class, 10)
    apps_n = st.slider("Applications", 20000, 60000, default_apps, 500, format="%d")
    y_exp = st.slider("Expected yield (%)", 20.0, 60.0, float(round(bc_forecast * 2) / 2), 0.5, format="%.1f%%")
admits = target_class / (y_exp / 100)
admits_low = target_class / ((y_exp - 3) / 100)
with right:
    chart_title("Acceptance letters needed for your class", "by yield")
    ys = np.linspace(20, 60, 81)
    fig = go.Figure()
    fig.add_scatter(x=ys, y=target_class / (ys / 100), mode="lines", line=dict(color=INK, width=2.5),
                    hovertemplate="Yield %{x:.1f}%: %{y:,.0f} letters<extra></extra>")
    fig.add_scatter(x=[y_exp - 3, y_exp], y=[admits_low, admits_low], mode="lines",
                    line=dict(color="#9A7414", width=1.5, dash="dot"), hoverinfo="skip")
    fig.add_scatter(x=[y_exp - 3], y=[admits_low], mode="markers",
                    marker=dict(size=10, color="white", line=dict(color=GOLD, width=2)), hoverinfo="skip")
    fig.add_annotation(x=y_exp - 3, y=admits_low, ax=-70, ay=60, arrowhead=0, arrowcolor="#C9B27A",
                       text=f"If yield is {y_exp - 3:.0f}% instead:<br><b>{admits_low:,.0f} letters</b>",
                       font=dict(color="#9A7414", size=12), align="right", xanchor="right")
    fig.add_scatter(x=[y_exp], y=[admits], mode="markers+text", text=[f"<b>Your plan</b><br>{admits:,.0f} letters"],
                    textposition="top right", textfont=dict(color="#9A7414", size=13),
                    marker=dict(size=15, color=GOLD), hoverinfo="skip")
    if bc_adm is not None:
        fig.add_scatter(x=[bc_last], y=[bc_adm["number_admitted"]], mode="markers+text",
                        text=[f"BC, fall {last_year}<br>{bc_adm['number_admitted']:,.0f} letters"],
                        textposition="bottom left", textfont=dict(color=MAROON, size=13),
                        marker=dict(size=12, color=MAROON), hoverinfo="skip")
    fig.update_xaxes(title=YIELD_AXIS, ticksuffix="%")
    fig.update_yaxes(title="Acceptance letters", tickformat=",")
    show(fig, 380, right)
extra1 = target_class / ((y_exp - 1) / 100) - admits
c1, c2, c3 = st.columns(3)
stat(c1, f"{admits:,.0f}", "acceptance letters to send")
stat(c2, f"{admits / apps_n:.0%}", f"of applicants admitted ({people(admits / apps_n * 100)})")
stat(c3, f"+{extra1:,.0f}", f"more letters if yield is {y_exp - 1:.0f}% instead of {y_exp:.0f}%")

# ================================================================ closing
b0, _, s0 = aid_group(recent)
price_head = ("BC uses aid less than similar colleges." if b0["aid"] < s0["aid"].median()
              else "BC already gives more aid than similar colleges.")
st.markdown(
    f"""<div class="section" id="close"><div class="num">→</div><h2>What this means for BC</h2></div>
    <ul class="close">
    <li><b>More admitted students choose BC.</b> Yield rose from {bc_first:.0f}% in fall {first_year} to {bc_last:.0f}% in
    fall {last_year}, so BC fills a class of about {default_class:,} with far fewer acceptance letters.</li>
    <li><b>{top2[0].capitalize()} and {top2[1]} matter most.</b> Across {n_schools} colleges, these two best separate
    the colleges admitted students choose from the ones they pass on.</li>
    <li><b>{price_head}</b> In fall {recent}, aid covered {b0['aid']:.0f}% of BC's full price, compared with
    {s0['aid'].median():.0f}% at the median college of similar selectivity, and colleges giving more aid kept more of their
    admits.</li>
    <li><b>Planning depends on getting yield right.</b> We estimate about {bc_forecast:.0f}% for fall {next_year}. Each
    percentage point off means roughly {letters_per_pt:,.0f} more or fewer letters for the same class.</li>
    </ul>
    <div class="question"><span>A question for BC</span>Should BC use more aid to win over the admitted students it
    loses to similar colleges, or keep investing in the outcomes, like graduation and faculty, that already set high-yield
    colleges apart?</div>""",
    unsafe_allow_html=True,
)
key_numbers = pd.DataFrame([
    ("BC yield", f"fall {first_year}", round(bc_first, 1)),
    ("BC yield", f"fall {last_year}", round(bc_last, 1)),
    ("BC yield rank", f"fall {last_year}", f"{bc_rank} of {len(latest)}"),
    (f"Median yield of the {n_schools} schools", f"fall {last_year}", round(float(all_med.loc[last_year]), 1)),
    ("Estimated BC yield", f"fall {next_year}", round(bc_forecast, 1)),
    ("Likely range (+/- average miss)", f"fall {next_year}", f"{bc_forecast - mae:.1f} to {bc_forecast + mae:.1f}"),
    ("Aid as % of full price, BC", f"fall {recent}", round(float(b0["aid"]), 1)),
    ("Aid as % of full price, median college of similar selectivity", f"fall {recent}", round(float(s0["aid"].median()), 1)),
    ("Strongest factors", f"fall {T.MIN_YEAR}-{last_year}", f"{top2[0]}, {top2[1]}"),
    ("Extra letters per 1 point lower yield", f"class of {default_class:,}", round(letters_per_pt)),
], columns=["measure", "period", "value"])
st.download_button("Download the key numbers (CSV)", key_numbers.to_csv(index=False), "bc_yield_key_numbers.csv",
                   "text/csv")

# ---------------------------------------------------------------- details
bs = TT["by_school"].copy()
st.markdown("<br>", unsafe_allow_html=True)
with st.expander("About the estimate: how we checked it"):
    st.markdown(f'<div class="note">The estimate in chapter 5 comes from a model that looks at last year\'s numbers for '
                f'each college. To check it, we split the {len(bs)} colleges into 5 groups, hid one group at a time '
                f'while the model learned from the other four, and asked it to estimate the hidden ones. Every college, '
                f'BC included, was estimated by a model that never saw it. It was off by about {mae:.0f} percentage '
                f'points on average, compared with {TT["scores"].loc["Average yield (baseline)", "MAE"]:.0f} for just '
                f'guessing the average college. Each dot is one college, estimated while it was hidden.</div>',
                unsafe_allow_html=True)
    fig = go.Figure()
    lo = min(bs["actual"].min(), bs["predicted"].min()) - 4
    hi = max(bs["actual"].max(), bs["predicted"].max()) + 4
    fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#BBBBBB", width=1.5, dash="dash"),
                    hoverinfo="skip")
    fig.add_annotation(x=hi, y=hi, text="Exactly right", showarrow=False, xanchor="right", yshift=10,
                       font=dict(size=12, color="#888"))
    other = bs[bs["UNITID"] != Y.BC_ID]
    fig.add_scatter(x=other["actual"], y=other["predicted"], mode="markers",
                    marker=dict(size=10, color=OTHER, opacity=0.8, line=dict(width=0)), customdata=other[["school"]],
                    hovertemplate="%{customdata[0]}<br>Real: %{x:.0f}%<br>Estimated: %{y:.0f}%<extra></extra>")
    b = bs[bs["UNITID"] == Y.BC_ID]
    fig.add_scatter(x=b["actual"], y=b["predicted"], mode="markers+text", text=["Boston College"],
                    textposition="middle left", textfont=dict(color=MAROON, size=13), marker=dict(size=15, color=MAROON),
                    hovertemplate="Boston College<br>Real: %{x:.0f}%<br>Estimated: %{y:.0f}%<extra></extra>")
    fig.update_xaxes(title="Real average yield", ticksuffix="%", range=[lo, hi])
    fig.update_yaxes(title="Estimated yield", ticksuffix="%", range=[lo, hi])
    show(fig, 400)

with st.expander("More detail: what moved yield from one year to the next at the same college"):
    st.markdown('<div class="note">This compares each college only with itself. When one of these was higher than usual, '
                'yield the following fall tended to rise (maroon) or fall (blue). Gray means no clear pattern.</div>',
                unsafe_allow_html=True)
    e = within.iloc[::-1]
    sd_text = [Y.describe_sd(data, v) if v in data.columns and v not in Y.TRAITS else "yes vs. no" for v in e["variable"]]
    names_ = [Y.plain(v).capitalize() for v in e["variable"]]
    fig = go.Figure(go.Bar(
        x=e["effect"], y=names_, orientation="h", marker_line_width=0,
        marker_color=[(MAROON if v > 0 else POS) if p < 0.05 else LIGHT for v, p in zip(e["effect"], e["p_value"])],
        text=[f"{v:+.1f}" for v in e["effect"]], textposition="outside", cliponaxis=False, customdata=np.c_[sd_text],
        hovertemplate="<b>%{y}</b><br>Yield moved %{x:+.1f} percentage points when this was<br>%{customdata[0]} than usual"
                      "<extra></extra>"))
    lim = max(e["effect"].abs().max() * 1.4, 1)
    fig.add_vline(x=0, line=dict(color=INK, width=1))
    fig.update_xaxes(range=[-lim, lim], title="Change in next fall's yield (percentage points)")
    fig.update_yaxes(categoryorder="array", categoryarray=names_)
    show(fig, 120 + 42 * len(within))

st.markdown("<br>", unsafe_allow_html=True)
st.caption(f"Methods: yield = first-year enrollees / admitted students (IPEDS), fall {first_year}-{last_year}, "
           f"{n_schools} private nonprofit 4-year colleges (admit rate under 50% and 2,000+ undergrads in fall 2019, "
           "plus BC and 14 peers). Factors from College Scorecard, using last year's values; admit rate left out. "
           "Chapters 3 and 5: ExtraTrees (scikit-learn, 400 trees), checked with school-grouped 5-fold cross-validation "
           "(5 repeats); factor strength is permutation importance on the held-out colleges, averaged over folds. "
           "The estimate and sliders use the same model fit on all colleges. Chapter 4: aid share = 1 - average net price "
           "/ full cost of attendance (Scorecard NPT4_PRIV, COSTT4_A), compared among colleges whose admit rate is within "
           "10 percentage points of BC's that fall; more vs. less aid = above vs. below that group's median. Year-to-year "
           "detail: school + year fixed effects (statsmodels), effects per 1 standard deviation.")
