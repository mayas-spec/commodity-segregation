"""
app.py  —  Ghana Commodity Market Segmentation Dashboard
Run: streamlit run app.py
"""
import os
import warnings
import pymysql
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from dotenv import load_dotenv

warnings.filterwarnings("ignore")
load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Ghana Commodity Market Intelligence",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────
DB_CONFIG = {
    "host":     os.getenv("MYSQL_HOST", "localhost"),
    "port":     int(os.getenv("MYSQL_PORT", 3306)),
    "user":     os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", ""),
    "database": os.getenv("MYSQL_DATABASE", "commodity_segmentation"),
    "charset":  "utf8mb4",
}

SEGMENT_COLORS = ["#1d4ed8", "#0369a1", "#0f766e", "#7c3aed", "#b45309", "#be123c"]
FEATURE_COLS   = ["avg_price", "price_std", "num_commodities",
                  "retail_wholesale_ratio", "price_range"]
FEATURE_LABELS = {
    "avg_price":              "Avg Price",
    "price_std":              "Price Volatility",
    "num_commodities":        "Commodities Tracked",
    "retail_wholesale_ratio": "Retail / Wholesale Ratio",
    "price_range":            "Price Range",
}

CHART_FONT = dict(family="Inter, Helvetica Neue, Arial, sans-serif", size=12, color="#374151")
CHART_LAYOUT = dict(
    font=CHART_FONT,
    paper_bgcolor="white",
    plot_bgcolor="white",
    margin=dict(l=10, r=10, t=36, b=10),
    hoverlabel=dict(bgcolor="white", font_size=12, font_family="Inter, sans-serif"),
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', 'Helvetica Neue', Arial, sans-serif;
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }

/* Main background */
[data-testid="stAppViewContainer"] > .main {
    background-color: #f1f5f9;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #0f172a;
    border-right: none;
}
[data-testid="stSidebar"] * {
    color: #cbd5e1 !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label {
    color: #f1f5f9 !important;
    font-weight: 600;
    letter-spacing: 0.02em;
}
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] .stMultiSelect label {
    color: #94a3b8 !important;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
[data-testid="stSidebar"] hr {
    border-color: #1e293b !important;
}

/* Metric cards */
[data-testid="metric-container"] {
    background: white;
    border-radius: 8px;
    padding: 1rem 1.25rem;
    border: 1px solid #e2e8f0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
[data-testid="stMetricValue"] {
    font-size: 1.75rem !important;
    font-weight: 700 !important;
    color: #0f172a !important;
    letter-spacing: -0.02em;
}
[data-testid="stMetricLabel"] {
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #64748b !important;
}

/* Tab bar */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: transparent;
    border-bottom: 2px solid #e2e8f0;
    gap: 0;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    font-size: 0.82rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748b;
    padding: 0.6rem 1.4rem;
    border-radius: 0;
    background: transparent;
    border-bottom: 2px solid transparent;
    margin-bottom: -2px;
}
[data-testid="stTabs"] [aria-selected="true"] {
    color: #1d4ed8 !important;
    border-bottom: 2px solid #1d4ed8 !important;
}

/* Section headers */
h2 { font-size: 1rem !important; font-weight: 700; color: #0f172a; letter-spacing: -0.01em; }
h3 { font-size: 0.88rem !important; font-weight: 600; color: #334155; }

/* Segment card */
.seg-card {
    background: white;
    border-radius: 8px;
    padding: 1rem 1.25rem;
    border: 1px solid #e2e8f0;
    border-top: 3px solid var(--accent);
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.seg-card .label {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64748b;
    margin-bottom: 0.2rem;
}
.seg-card .value {
    font-size: 1.55rem;
    font-weight: 700;
    color: #0f172a;
    letter-spacing: -0.02em;
    line-height: 1.1;
}
.seg-card .sub {
    font-size: 0.78rem;
    color: #64748b;
    margin-top: 0.2rem;
}

/* Info card (market explorer) */
.info-card {
    background: white;
    border-radius: 8px;
    padding: 1.1rem 1.25rem;
    border: 1px solid #e2e8f0;
    margin-bottom: 0.75rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.info-card .card-label {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8;
}
.info-card .card-value {
    font-size: 1.1rem;
    font-weight: 600;
    color: #0f172a;
    margin-top: 0.1rem;
}

/* Page title block */
.page-header {
    background: white;
    border-radius: 10px;
    padding: 1.5rem 2rem;
    border: 1px solid #e2e8f0;
    margin-bottom: 1.5rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
.page-header h1 {
    font-size: 1.4rem !important;
    font-weight: 700;
    color: #0f172a;
    margin: 0;
    letter-spacing: -0.02em;
}
.page-header p {
    font-size: 0.82rem;
    color: #64748b;
    margin: 0.3rem 0 0;
}

/* Divider */
hr { border-color: #e2e8f0 !important; margin: 1.25rem 0 !important; }

/* Dataframe */
[data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }

/* Download button */
[data-testid="baseButton-secondary"] {
    background: white !important;
    border: 1.5px solid #1d4ed8 !important;
    color: #1d4ed8 !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em;
    border-radius: 6px !important;
    padding: 0.35rem 1rem !important;
}
[data-testid="baseButton-primary"] {
    background: #1d4ed8 !important;
    border: none !important;
    color: white !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em;
    border-radius: 6px !important;
}
</style>
""", unsafe_allow_html=True)


# ── DB helpers ────────────────────────────────────────────────────────────────

def get_conn():
    return pymysql.connect(**DB_CONFIG)


@st.cache_data(ttl=300)
def run_query(sql: str) -> pd.DataFrame:
    conn = get_conn()
    df   = pd.read_sql(sql, conn)
    conn.close()
    return df


@st.cache_data(ttl=300)
def load_market_features() -> pd.DataFrame:
    df = run_query("SELECT * FROM market_features")
    df["avg_retail_price"]    = df["avg_retail_price"].fillna(df["avg_price"])
    df["avg_wholesale_price"] = df["avg_wholesale_price"].fillna(df["avg_price"])
    df["retail_wholesale_ratio"] = (
        df["avg_retail_price"] / df["avg_wholesale_price"].replace(0, np.nan)
    ).fillna(1.0)
    return df


@st.cache_data(ttl=300)
def load_region_summary() -> pd.DataFrame:
    return run_query("SELECT * FROM region_summary")


@st.cache_data(ttl=300)
def load_commodity_summary() -> pd.DataFrame:
    return run_query("SELECT * FROM commodity_summary")


@st.cache_data(ttl=300)
def load_raw(market: str) -> pd.DataFrame:
    m   = market.replace("'", "''")
    return run_query(f"SELECT * FROM commodity_prices WHERE market = '{m}'")


# ── Segmentation ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def run_segmentation(n_clusters: int):
    df  = load_market_features().copy()
    X   = df[FEATURE_COLS].fillna(0)
    scl = StandardScaler()
    Xs  = scl.fit_transform(X)

    km            = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = km.fit_predict(Xs)

    order = (
        df.groupby("cluster")["avg_price"]
        .mean().sort_values().index.tolist()
    )
    labels    = ["Tier 1 — Budget", "Tier 2 — Emerging", "Tier 3 — Mid-Range",
                 "Tier 4 — Premium", "Tier 5 — High-Value", "Tier 6 — Elite"]
    label_map = {c: labels[i] for i, c in enumerate(order)}
    df["segment"] = df["cluster"].map(label_map)

    ks, inertias, silhouettes = [], [], []
    for k in range(2, 9):
        km_k = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl  = km_k.fit_predict(Xs)
        ks.append(k)
        inertias.append(km_k.inertia_)
        silhouettes.append(silhouette_score(Xs, lbl))

    return df, ks, inertias, silhouettes, label_map


def make_chart(fig, height=420, legend_bottom=False):
    layout = {**CHART_LAYOUT, "height": height}
    if legend_bottom:
        layout["legend"] = dict(
            orientation="h", yanchor="bottom", y=-0.25,
            xanchor="left", x=0,
            font=dict(size=11),
        )
    else:
        layout["legend"] = dict(font=dict(size=11))
    fig.update_layout(**layout)
    fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9", zeroline=False,
                     tickfont=dict(size=11, color="#64748b"))
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9", zeroline=False,
                     tickfont=dict(size=11, color="#64748b"))
    return fig


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<p style='font-size:0.65rem;font-weight:700;text-transform:uppercase;"
        "letter-spacing:0.12em;color:#475569;margin-bottom:1.2rem'>"
        "Ghana Market Intelligence</p>",
        unsafe_allow_html=True,
    )

    n_clusters = st.slider("Number of Segments", 2, 6, 4)

    region_df  = load_region_summary()
    sel_regions = st.multiselect(
        "Region Filter",
        options=sorted(region_df["region"].tolist()),
        default=[],
        placeholder="All regions",
    )
    price_type = st.radio("Price Type", ["All", "Retail", "Wholesale"])

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size:0.72rem;color:#475569;line-height:1.7'>"
        "Dataset: Ghana Commodity Prices 2025<br>"
        "76 markets &nbsp;|&nbsp; 76 commodities<br>"
        "14 regions &nbsp;|&nbsp; 10,779 records<br><br>"
        "Method: K-Means Clustering<br>"
        "Features: Price level, volatility,<br>"
        "commodity mix, retail spread"
        "</p>",
        unsafe_allow_html=True,
    )


# ── Load & segment ────────────────────────────────────────────────────────────
try:
    seg_df, ks, inertias, silhouettes, label_map = run_segmentation(n_clusters)
except Exception as e:
    st.error(f"Database connection failed: {e}")
    st.info("Verify credentials in .env and run `python3.11 db_setup.py` to initialise the database.")
    st.stop()

if sel_regions:
    seg_df = seg_df[seg_df["region"].isin(sel_regions)]


# ── Page header ───────────────────────────────────────────────────────────────
st.markdown(
    "<div class='page-header'>"
    "<h1>Ghana Commodity Market Segmentation</h1>"
    "<p>K-Means clustering of food markets across 14 regions based on "
    "price level, price volatility, commodity mix, and retail-to-wholesale spread &mdash; "
    "identifying distinct market tiers to support procurement and policy decisions.</p>"
    "</div>",
    unsafe_allow_html=True,
)


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Segmentation", "Market Explorer", "SQL Workbench"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    comm_df = load_commodity_summary()
    total   = run_query("SELECT COUNT(*) AS n FROM commodity_prices").iloc[0]["n"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Records",    f"{int(total):,}")
    c2.metric("Markets",          seg_df["market"].nunique())
    c3.metric("Regions",          region_df["region"].nunique())
    c4.metric("Commodities",      comm_df["commodity"].nunique())
    c5.metric("Avg Price (GHS)",  f"{seg_df['avg_price'].mean():.2f}")

    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### Average Price by Region")
        r_sorted = region_df.sort_values("avg_price", ascending=True)
        fig = px.bar(
            r_sorted, x="avg_price", y="region", orientation="h",
            text="avg_price",
            labels={"avg_price": "Average Price (GHS)", "region": ""},
            color_discrete_sequence=["#1d4ed8"],
        )
        fig.update_traces(
            texttemplate="%{text:.2f}",
            textposition="outside",
            marker_color="#1d4ed8",
            marker_opacity=0.85,
        )
        make_chart(fig, height=460)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown("#### Top 20 Commodities by Average Price")
        top20 = comm_df.head(20).sort_values("avg_price")
        fig2  = px.bar(
            top20, x="avg_price", y="commodity", orientation="h",
            text="avg_price",
            labels={"avg_price": "Average Price (GHS)", "commodity": ""},
            color_discrete_sequence=["#0369a1"],
        )
        fig2.update_traces(
            texttemplate="%{text:.2f}",
            textposition="outside",
            marker_color="#0369a1",
            marker_opacity=0.85,
        )
        make_chart(fig2, height=460)
        fig2.update_layout(showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Region Summary")
    display_region = region_df.rename(columns={
        "region": "Region", "num_markets": "Markets", "num_districts": "Districts",
        "num_commodities": "Commodities", "avg_price": "Avg Price (GHS)",
        "price_std": "Std Dev", "min_price": "Min Price", "max_price": "Max Price",
        "total_records": "Records",
    })
    st.dataframe(
        display_region.style.format({
            "Avg Price (GHS)": "{:.2f}", "Std Dev": "{:.2f}",
            "Min Price": "{:.2f}", "Max Price": "{:.2f}",
        }).background_gradient(subset=["Avg Price (GHS)"], cmap="Blues"),
        use_container_width=True, hide_index=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SEGMENTATION
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    seg_summary = (
        seg_df.groupby("segment")
        .agg(
            markets=("market", "count"),
            avg_price=("avg_price", "mean"),
            avg_volatility=("price_std", "mean"),
            avg_commodities=("num_commodities", "mean"),
        )
        .round(2).reset_index().sort_values("avg_price")
    )

    kpi_cols = st.columns(len(seg_summary))
    for i, (_, row) in enumerate(seg_summary.iterrows()):
        color = SEGMENT_COLORS[i % len(SEGMENT_COLORS)]
        kpi_cols[i].markdown(
            f"<div class='seg-card' style='--accent:{color};border-top-color:{color}'>"
            f"<div class='label'>{row['segment']}</div>"
            f"<div class='value'>{row['markets']}</div>"
            f"<div class='sub'>markets</div>"
            f"<div class='sub' style='margin-top:0.5rem'>"
            f"GHS {row['avg_price']:.2f} avg &nbsp;|&nbsp; "
            f"{row['avg_volatility']:.2f} std dev</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown("#### Price Level vs. Price Volatility")
        fig_s = px.scatter(
            seg_df,
            x="avg_price", y="price_std",
            color="segment",
            hover_name="market",
            hover_data={
                "region": True,
                "num_commodities": True,
                "avg_price": ":.2f",
                "price_std": ":.2f",
                "cluster": False,
            },
            size="num_commodities", size_max=26,
            color_discrete_sequence=SEGMENT_COLORS[:n_clusters],
            labels={
                "avg_price":  "Average Price (GHS)",
                "price_std":  "Price Volatility (Std Dev)",
                "segment":    "Segment",
            },
        )
        make_chart(fig_s, height=430, legend_bottom=True)
        st.plotly_chart(fig_s, use_container_width=True)

    with col2:
        st.markdown("#### Optimal Cluster Selection")

        fig_e = go.Figure()
        fig_e.add_trace(go.Scatter(
            x=ks, y=inertias, mode="lines+markers",
            line=dict(color="#1d4ed8", width=2),
            marker=dict(size=6, color="#1d4ed8"),
            name="Inertia (WCSS)",
        ))
        fig_e.add_vrect(
            x0=n_clusters - 0.2, x1=n_clusters + 0.2,
            fillcolor="#dbeafe", opacity=0.6, line_width=0,
        )
        make_chart(fig_e, height=190)
        fig_e.update_layout(
            title=dict(text="Elbow Curve", font=dict(size=12, color="#374151"), x=0),
            xaxis_title="k", yaxis_title="Inertia",
            showlegend=False, margin=dict(t=40, b=30),
        )
        st.plotly_chart(fig_e, use_container_width=True)

        fig_sil = go.Figure()
        fig_sil.add_trace(go.Scatter(
            x=ks, y=silhouettes, mode="lines+markers",
            line=dict(color="#0f766e", width=2),
            marker=dict(size=6, color="#0f766e"),
            name="Silhouette Score",
        ))
        fig_sil.add_vrect(
            x0=n_clusters - 0.2, x1=n_clusters + 0.2,
            fillcolor="#ccfbf1", opacity=0.6, line_width=0,
        )
        make_chart(fig_sil, height=190)
        fig_sil.update_layout(
            title=dict(text="Silhouette Score", font=dict(size=12, color="#374151"), x=0),
            xaxis_title="k", yaxis_title="Score",
            showlegend=False, margin=dict(t=40, b=30),
        )
        st.plotly_chart(fig_sil, use_container_width=True)

    st.markdown("#### Segment Feature Profiles")
    radar_df = seg_df.groupby("segment")[FEATURE_COLS].mean()
    norm     = (radar_df - radar_df.min()) / (radar_df.max() - radar_df.min() + 1e-9)
    cats     = [FEATURE_LABELS[f] for f in FEATURE_COLS]
    fig_r    = go.Figure()
    for i, seg in enumerate(norm.index):
        vals = norm.loc[seg].tolist()
        fig_r.add_trace(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=cats + [cats[0]],
            fill="toself",
            name=seg,
            line=dict(color=SEGMENT_COLORS[i % len(SEGMENT_COLORS)], width=2),
            fillcolor=SEGMENT_COLORS[i % len(SEGMENT_COLORS)],
            opacity=0.15,
        ))
    fig_r.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], tickfont=dict(size=9)),
            angularaxis=dict(tickfont=dict(size=11)),
        ),
        height=400,
        legend=dict(orientation="h", y=-0.15, font=dict(size=11)),
        **{k: v for k, v in CHART_LAYOUT.items() if k != "margin"},
        margin=dict(l=20, r=20, t=20, b=60),
    )
    st.plotly_chart(fig_r, use_container_width=True)

    st.markdown("#### Market Segment Assignments")
    display = seg_df[[
        "market", "region", "district", "segment",
        "avg_price", "price_std", "num_commodities",
        "avg_retail_price", "avg_wholesale_price", "retail_wholesale_ratio",
    ]].sort_values(["segment", "avg_price"]).rename(columns={
        "market": "Market", "region": "Region", "district": "District",
        "segment": "Segment", "avg_price": "Avg Price",
        "price_std": "Std Dev", "num_commodities": "Commodities",
        "avg_retail_price": "Retail Avg", "avg_wholesale_price": "Wholesale Avg",
        "retail_wholesale_ratio": "Retail / Wholesale",
    })
    st.dataframe(
        display.style.format({
            "Avg Price": "{:.2f}", "Std Dev": "{:.2f}",
            "Retail Avg": "{:.2f}", "Wholesale Avg": "{:.2f}",
            "Retail / Wholesale": "{:.3f}",
        }),
        use_container_width=True, hide_index=True,
    )
    st.download_button(
        "Download Results as CSV",
        display.to_csv(index=False),
        file_name="market_segmentation_results.csv",
        mime="text/csv",
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MARKET EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    left, right = st.columns([1, 2], gap="large")

    with left:
        st.markdown("#### Select Market")
        region_pick = st.selectbox(
            "Region",
            ["All"] + sorted(seg_df["region"].dropna().unique().tolist()),
            key="explorer_region",
        )
        if region_pick == "All":
            market_list = sorted([m for m in seg_df["market"].tolist() if pd.notna(m)])
        else:
            market_list = sorted([
                m for m in seg_df[seg_df["region"] == region_pick]["market"].tolist()
                if pd.notna(m)
            ])

        sel_market = st.selectbox("Market", market_list, key="explorer_market")
        minfo      = seg_df[seg_df["market"] == sel_market].iloc[0]

        seg_idx   = list(label_map.values()).index(minfo["segment"])
        seg_color = SEGMENT_COLORS[seg_idx % len(SEGMENT_COLORS)]

        st.markdown("<br>", unsafe_allow_html=True)

        for label, value in [
            ("Segment",          minfo["segment"]),
            ("Region",           minfo["region"]),
            ("District",         minfo["district"]),
            ("Average Price",    f"GHS {minfo['avg_price']:.2f}"),
            ("Price Volatility", f"{minfo['price_std']:.2f} (Std Dev)"),
            ("Retail Average",   f"GHS {minfo['avg_retail_price']:.2f}"),
            ("Wholesale Average",f"GHS {minfo['avg_wholesale_price']:.2f}"),
            ("Commodities",      int(minfo["num_commodities"])),
            ("Market Days",      int(minfo["num_dates"])),
        ]:
            st.markdown(
                f"<div class='info-card'>"
                f"<div class='card-label'>{label}</div>"
                f"<div class='card-value'>{value}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    with right:
        raw = load_raw(sel_market)
        raw["market_day"] = pd.to_datetime(raw["market_day"], errors="coerce")
        raw = raw.dropna(subset=["market_day"])

        if price_type != "All":
            raw = raw[raw["price_type"] == price_type.lower()]

        st.markdown(f"#### Price Trends &mdash; {sel_market}", unsafe_allow_html=True)
        top8  = raw.groupby("commodity")["price"].mean().nlargest(8).index.tolist()
        trend = raw[raw["commodity"].isin(top8)].sort_values("market_day")
        fig_t = px.line(
            trend, x="market_day", y="price",
            color="commodity", line_dash="price_type",
            labels={"market_day": "Date", "price": "Price (GHS)",
                    "commodity": "Commodity", "price_type": "Type"},
            color_discrete_sequence=SEGMENT_COLORS,
        )
        make_chart(fig_t, height=330, legend_bottom=True)
        st.plotly_chart(fig_t, use_container_width=True)

        st.markdown("#### Commodity Price Breakdown")
        cb = (
            raw.groupby(["commodity", "price_type"])["price"]
            .mean().round(2).reset_index()
            .sort_values("price", ascending=False)
            .head(20)
        )
        fig_cb = px.bar(
            cb, x="commodity", y="price", color="price_type", barmode="group",
            labels={"price": "Average Price (GHS)", "commodity": "", "price_type": "Type"},
            color_discrete_sequence=["#1d4ed8", "#0f766e"],
        )
        make_chart(fig_cb, height=300)
        fig_cb.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig_cb, use_container_width=True)

        st.markdown(f"#### Peer Markets &mdash; {minfo['segment']}", unsafe_allow_html=True)
        peers = seg_df[
            (seg_df["segment"] == minfo["segment"]) &
            (seg_df["market"] != sel_market)
        ][["market", "region", "avg_price", "price_std", "num_commodities"]].rename(columns={
            "market": "Market", "region": "Region",
            "avg_price": "Avg Price", "price_std": "Std Dev",
            "num_commodities": "Commodities",
        }).sort_values("Avg Price")
        st.dataframe(
            peers.style.format({"Avg Price": "{:.2f}", "Std Dev": "{:.2f}"}),
            use_container_width=True, hide_index=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — SQL WORKBENCH
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("#### Feature Engineering — MySQL Views")
    st.markdown(
        "<p style='font-size:0.82rem;color:#64748b'>"
        "The following views are materialised in MySQL and used as inputs to the K-Means model. "
        "Each view aggregates the raw commodity_prices table at the appropriate grain.</p>",
        unsafe_allow_html=True,
    )

    st.markdown("**market_features** — market-level aggregates used for clustering")
    st.code("""
CREATE VIEW market_features AS
SELECT
    market,
    region,
    district,
    COUNT(*)                                               AS num_records,
    COUNT(DISTINCT commodity)                              AS num_commodities,
    ROUND(AVG(price),          2)                          AS avg_price,
    ROUND(STDDEV_POP(price),   2)                          AS price_std,
    ROUND(MIN(price),          2)                          AS min_price,
    ROUND(MAX(price),          2)                          AS max_price,
    ROUND(MAX(price) - MIN(price), 2)                      AS price_range,
    ROUND(AVG(CASE WHEN price_type = 'retail'
                   THEN price END), 2)                     AS avg_retail_price,
    ROUND(AVG(CASE WHEN price_type = 'wholesale'
                   THEN price END), 2)                     AS avg_wholesale_price,
    COUNT(DISTINCT market_day)                             AS num_dates,
    COUNT(DISTINCT price_type)                             AS num_price_types
FROM commodity_prices
GROUP BY market, region, district;
    """, language="sql")

    st.markdown("**region_summary** — regional price statistics")
    st.code("""
CREATE VIEW region_summary AS
SELECT
    region,
    COUNT(DISTINCT market)      AS num_markets,
    COUNT(DISTINCT district)    AS num_districts,
    COUNT(DISTINCT commodity)   AS num_commodities,
    ROUND(AVG(price),        2) AS avg_price,
    ROUND(STDDEV_POP(price), 2) AS price_std,
    ROUND(MIN(price),        2) AS min_price,
    ROUND(MAX(price),        2) AS max_price,
    COUNT(*)                    AS total_records
FROM commodity_prices
GROUP BY region
ORDER BY avg_price DESC;
    """, language="sql")

    st.markdown("**commodity_summary** — commodity-level price statistics")
    st.code("""
CREATE VIEW commodity_summary AS
SELECT
    commodity,
    COUNT(DISTINCT market)   AS num_markets,
    COUNT(DISTINCT region)   AS num_regions,
    ROUND(AVG(price),     2) AS avg_price,
    ROUND(MIN(price),     2) AS min_price,
    ROUND(MAX(price),     2) AS max_price,
    ROUND(AVG(CASE WHEN price_type = 'retail'
                   THEN price END), 2)  AS avg_retail,
    ROUND(AVG(CASE WHEN price_type = 'wholesale'
                   THEN price END), 2)  AS avg_wholesale
FROM commodity_prices
GROUP BY commodity
ORDER BY avg_price DESC;
    """, language="sql")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("#### Live Query Runner")
    default_sql = (
        "SELECT region,\n"
        "       COUNT(DISTINCT market)       AS markets,\n"
        "       ROUND(AVG(price), 2)         AS avg_price,\n"
        "       ROUND(STDDEV_POP(price), 2)  AS price_std\n"
        "FROM   commodity_prices\n"
        "GROUP  BY region\n"
        "ORDER  BY avg_price DESC;"
    )
    query = st.text_area("MySQL Query", value=default_sql, height=130, label_visibility="collapsed")
    if st.button("Execute Query", type="primary"):
        try:
            result = run_query(query)
            st.success(f"{len(result):,} rows returned")
            st.dataframe(result, use_container_width=True)
        except Exception as e:
            st.error(f"Query error: {e}")
