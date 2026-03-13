import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Wheel Strategy Optimizer",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}
.stApp {
    background: #0a0c10;
    color: #c9d1d9;
}
.block-container { padding-top: 1.5rem; }

/* Metric cards */
.metric-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 16px 20px;
    text-align: center;
}
.metric-label { font-size: 11px; color: #8b949e; text-transform: uppercase; letter-spacing: 1px; }
.metric-value { font-family: 'IBM Plex Mono', monospace; font-size: 22px; font-weight: 600; color: #58a6ff; margin-top: 4px; }
.metric-sub   { font-size: 11px; color: #6e7681; margin-top: 2px; }

/* Section headers */
.section-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 13px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #8b949e;
    border-bottom: 1px solid #21262d;
    padding-bottom: 8px;
    margin-bottom: 16px;
}

/* Badge */
.badge-csp { background: #1a3a4a; color: #39d0d8; border:1px solid #39d0d8; padding:2px 8px; border-radius:4px; font-size:11px; font-family:'IBM Plex Mono',monospace; }
.badge-cc  { background: #3a2a1a; color: #f0a832; border:1px solid #f0a832; padding:2px 8px; border-radius:4px; font-size:11px; font-family:'IBM Plex Mono',monospace; }

/* Optimal row highlight */
.optimal-row { background: #1c2a1c !important; }

/* Styledataframe */
[data-testid="stDataFrame"] { border: 1px solid #21262d; border-radius: 8px; overflow: hidden; }

h1 { font-family: 'IBM Plex Mono', monospace; font-size: 24px !important; color: #e6edf3 !important; }
h2 { font-family: 'IBM Plex Mono', monospace; font-size: 16px !important; color: #8b949e !important; }
h3 { font-family: 'IBM Plex Mono', monospace; font-size: 14px !important; color: #8b949e !important; }

.stSidebar { background: #0d1117 !important; border-right: 1px solid #21262d; }
div[data-testid="stSidebarContent"] { padding: 1rem; }

.stButton > button {
    background: #1f6feb;
    color: white;
    border: none;
    border-radius: 6px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 13px;
    letter-spacing: 1px;
    padding: 10px 24px;
    width: 100%;
}
.stButton > button:hover { background: #388bfd; }

.stSelectbox > div, .stSlider { color: #c9d1d9; }
label { color: #8b949e !important; font-size: 12px !important; }

.yield-high { color: #3fb950; font-weight: 600; }
.yield-med  { color: #f0a832; font-weight: 600; }
.yield-low  { color: #8b949e; }

.info-box {
    background: #161b22;
    border-left: 3px solid #1f6feb;
    padding: 12px 16px;
    border-radius: 0 6px 6px 0;
    font-size: 13px;
    color: #8b949e;
    margin: 8px 0;
}
.warning-box {
    background: #1c1a0a;
    border-left: 3px solid #f0a832;
    padding: 12px 16px;
    border-radius: 0 6px 6px 0;
    font-size: 13px;
    color: #f0a832;
}
</style>
""", unsafe_allow_html=True)



# ── Black-Scholes Greeks Engine ──────────────────────────────────────────────

def bs_price_and_greeks(S, K, T, r, sigma, is_put=True):
    if T <= 0 or sigma <= 0 or S <= 0:
        return None
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if is_put:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1
    else:
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        delta = norm.cdf(d1)
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega  = S * norm.pdf(d1) * np.sqrt(T) / 100
    theta = (-(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
              - r * K * np.exp(-r * T) * (norm.cdf(-d2) if is_put else norm.cdf(d2))) / 365
    return dict(price=price, delta=delta, gamma=gamma, vega=vega, theta=theta)


def build_greeks_df(contract_row, spot, is_put, r=0.045):
    K     = float(contract_row['strike'])
    sigma = float(contract_row['impliedVolatility'])
    dte   = int(contract_row['DTE'])
    T0    = dte / 365.0
    lo, hi  = spot * 0.82, spot * 1.18
    S_range = np.linspace(lo, hi, 200)
    dte_scenarios = {
        "Today (full DTE)":              T0,
        str(max(1, dte//2)) + "d left":  max(1, dte // 2) / 365.0,
        str(max(1, dte//4)) + "d left":  max(1, dte // 4) / 365.0,
        "Expiry":                         0.5 / 365.0,
    }
    rows = []
    for label, T in dte_scenarios.items():
        for S in S_range:
            g = bs_price_and_greeks(S, K, T, r, sigma, is_put)
            if g:
                rows.append({'S': round(S, 2), 'scenario': label,
                             'price': round(g['price'], 4),
                             'delta': round(g['delta'], 4),
                             'gamma': round(g['gamma'], 6),
                             'theta': round(g['theta'], 4),
                             'vega':  round(g['vega'],  4)})
    return pd.DataFrame(rows)


def render_greeks_chart(contract_row, spot, is_put, label_prefix):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    K      = float(contract_row['strike'])
    dte    = int(contract_row['DTE'])
    mid    = float(contract_row['mid'])
    iv     = float(contract_row['impliedVolatility'])
    r      = 0.045
    T0     = dte / 365.0
    accent = "#39d0d8" if is_put else "#f0a832"
    colors = [accent, "#8b949e", "#6e7681", "#3d4451"]

    df = build_greeks_df(contract_row, spot, is_put)
    if df.empty:
        st.warning("Could not compute Greeks.")
        return
    g0        = bs_price_and_greeks(spot, K, T0, r, iv, is_put)
    scenarios = df['scenario'].unique()

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Option Price vs Underlying", "Delta vs Underlying",
                        "Gamma vs Underlying",        "Theta / Vega / Price Decay at Spot"),
        vertical_spacing=0.18, horizontal_spacing=0.10
    )

    def add_lines(panel_row, panel_col, y_col, hover_fmt, show_legend):
        for i, sc in enumerate(scenarios):
            sdf = df[df['scenario'] == sc]
            fig.add_trace(go.Scatter(
                x=sdf['S'], y=sdf[y_col], name=sc,
                showlegend=show_legend,
                line=dict(color=colors[i], width=2.5 if i == 0 else 1.4,
                          dash="solid" if i == 0 else "dot"),
                hovertemplate="$%{x:.2f} -> " + hover_fmt + "<extra>" + sc + "</extra>"
            ), row=panel_row, col=panel_col)
        fig.add_vline(x=spot, line=dict(color="#f85149", dash="dash", width=1.5),
                      row=panel_row, col=panel_col)
        fig.add_vline(x=K,    line=dict(color="#3fb950", dash="dash", width=1),
                      row=panel_row, col=panel_col)

    add_lines(1, 1, 'price', "$%{y:.3f}", True)
    add_lines(1, 2, 'delta', "delta %{y:.3f}", False)
    add_lines(2, 1, 'gamma', "gamma %{y:.5f}", False)

    if g0:
        fig.add_annotation(x=spot, y=g0['price'] * 1.25, text="Spot",
                           font=dict(color="#f85149", size=10), showarrow=False, row=1, col=1)
        fig.add_annotation(x=spot, y=g0['delta'] - 0.07,
                           text="d=" + str(round(g0['delta'], 3)),
                           font=dict(color=accent, size=10), showarrow=False, row=1, col=2)
    fig.add_annotation(x=K, yref="paper", y=0.96, text="Strike",
                       font=dict(color="#3fb950", size=10), showarrow=False, row=1, col=1)

    dte_range = list(range(max(dte, 2), 0, -max(1, dte // 40)))
    t4, v4, p4 = [], [], []
    for d in dte_range:
        g = bs_price_and_greeks(spot, K, d / 365.0, r, iv, is_put)
        if g:
            t4.append(round(g['theta'], 4))
            v4.append(round(g['vega'],  4))
            p4.append(round(g['price'], 4))

    fig.add_trace(go.Scatter(x=dte_range, y=t4, name="Theta/day",
        line=dict(color="#f85149", width=2),
        hovertemplate="DTE %{x} -> theta %{y:.4f}<extra>Theta</extra>"
    ), row=2, col=2)
    fig.add_trace(go.Scatter(x=dte_range, y=v4, name="Vega/1%IV",
        line=dict(color="#a371f7", width=2),
        hovertemplate="DTE %{x} -> vega %{y:.4f}<extra>Vega</extra>"
    ), row=2, col=2)
    fig.add_trace(go.Scatter(x=dte_range, y=p4, name="Price @ spot",
        line=dict(color=accent, width=1.5, dash="dot"),
        hovertemplate="DTE %{x} -> $%{y:.3f}<extra>Price</extra>"
    ), row=2, col=2)

    fig.update_layout(
        height=620, paper_bgcolor="#0a0c10", plot_bgcolor="#161b22",
        font=dict(family="IBM Plex Mono, monospace", color="#8b949e", size=11),
        legend=dict(orientation="h", x=0, y=-0.08, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=10, color="#8b949e")),
        margin=dict(l=10, r=10, t=40, b=40),
        title=dict(
            text=(label_prefix + "  K=$" + str(K) + "  |  Exp " +
                  str(contract_row['Expiry']) + "  |  DTE " + str(dte) +
                  "  |  IV " + str(round(iv * 100, 1)) + "%  |  Mid $" + str(mid)),
            font=dict(size=13, color="#e6edf3"), x=0
        ),
        hovermode="x unified"
    )
    for ri in [1, 2]:
        for ci in [1, 2]:
            fig.update_xaxes(gridcolor="#21262d", zerolinecolor="#21262d",
                             showgrid=True, row=ri, col=ci)
            fig.update_yaxes(gridcolor="#21262d", zerolinecolor="#21262d",
                             showgrid=True, row=ri, col=ci)
    fig.update_xaxes(title_text="DTE", row=2, col=2)

    if g0:
        gcols = st.columns(5)
        labels = ["Mid Price", "Delta", "Gamma", "Theta/day", "Vega/1%IV"]
        vals   = ["$" + str(round(mid, 3)),
                  str(round(g0['delta'], 4)),
                  str(round(g0['gamma'], 5)),
                  "$" + str(round(g0['theta'], 4)),
                  str(round(g0['vega'], 4))]
        subs   = ["market price", "chg per $1 move", "delta chg per $1",
                  "daily decay", "chg per 1% IV"]
        for col_obj, lbl, val, sub in zip(gcols, labels, vals, subs):
            with col_obj:
                st.markdown(
                    '<div class="metric-card">'
                    + '<div class="metric-label">' + lbl + '</div>'
                    + '<div class="metric-value" style="font-size:17px;color:' + accent + '">' + val + '</div>'
                    + '<div class="metric-sub">' + sub + '</div>'
                    + '</div>',
                    unsafe_allow_html=True
                )
        st.markdown("<br>", unsafe_allow_html=True)

    st.plotly_chart(fig, use_container_width=True)

# ── Helpers ──────────────────────────────────────────────────────────────────

def annualized_yield(premium, strike, dte):
    """Premium / collateral * (365 / DTE)"""
    if dte <= 0 or strike <= 0:
        return 0.0
    return (premium / strike) * (365 / dte) * 100

def annualized_yield_cc(premium, stock_price, dte):
    """Premium / cost basis * (365 / DTE)"""
    if dte <= 0 or stock_price <= 0:
        return 0.0
    return (premium / stock_price) * (365 / dte) * 100

def otm_pct(strike, spot, is_put=True):
    if is_put:
        return (spot - strike) / spot * 100
    else:
        return (strike - spot) / spot * 100

def score_csp(row):
    """Higher premium yield + mild OTM penalty → score"""
    return row['Ann. Yield %'] - row['OTM %'] * 0.3

def score_cc(row):
    """Higher premium yield + OTM bonus (more upside captured)"""
    return row['Ann. Yield %'] + row['OTM %'] * 0.1

@st.cache_resource(ttl=120)
def get_ticker(ticker_str):
    return yf.Ticker(ticker_str)

@st.cache_data(ttl=120)
def fetch_spot_and_expiries(ticker_str):
    t = yf.Ticker(ticker_str)
    info = t.fast_info
    hist = t.history(period="5d")
    spot = float(info.last_price)
    prev_close = float(info.previous_close)
    try:
        mktcap = float(info.market_cap)
    except:
        mktcap = None
    expiries = list(t.options)
    return spot, prev_close, mktcap, expiries, hist

def get_options_df(ticker, expiry, spot, is_put=True):
    try:
        chain = ticker.option_chain(expiry)
        df = chain.puts if is_put else chain.calls
        df = df[['strike', 'lastPrice', 'bid', 'ask', 'volume', 'openInterest', 'impliedVolatility']].copy()
        df['mid'] = (df['bid'] + df['ask']) / 2
        df['mid'] = df['mid'].where(df['bid'] > 0, df['lastPrice'])
        df = df[df['mid'] > 0]

        dte = max((datetime.strptime(expiry, "%Y-%m-%d") - datetime.now()).days, 1)

        if is_put:
            df = df[df['strike'] < spot]  # OTM puts only
            df['OTM %'] = df['strike'].apply(lambda s: otm_pct(s, spot, True)).round(2)
            df['Ann. Yield %'] = df.apply(
                lambda r: annualized_yield(r['mid'], r['strike'], dte), axis=1
            ).round(2)
        else:
            df = df[df['strike'] > spot]  # OTM calls only
            df['OTM %'] = df['strike'].apply(lambda s: otm_pct(s, spot, False)).round(2)
            df['Ann. Yield %'] = df.apply(
                lambda r: annualized_yield_cc(r['mid'], spot, dte), axis=1
            ).round(2)

        df['DTE'] = dte
        df['Expiry'] = expiry
        df['IV %'] = (df['impliedVolatility'] * 100).round(1)

        if is_put:
            df['Breakeven'] = (df['strike'] - df['mid']).round(2)
            df['Breakeven %↓'] = ((spot - df['Breakeven']) / spot * 100).round(2)
            df['Collateral'] = (df['strike'] * 100).round(0)
            df['Score'] = df.apply(score_csp, axis=1)
        else:
            df['Max Gain/sh'] = (df['strike'] - spot + df['mid']).round(2)
            df['Score'] = df.apply(score_cc, axis=1)

        df = df.sort_values('Score', ascending=False).reset_index(drop=True)
        return df, dte
    except Exception as e:
        return None, 0


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("# ⚙️ Wheel Config")
    st.markdown("---")

    ticker_input = st.text_input("Ticker Symbol", value="SPY", max_chars=10).upper().strip()

    st.markdown("### Strategy Mode")
    mode = st.radio("", ["🔵 Sell CSP", "🟡 Sell CC", "🔄 Both"], index=0, label_visibility="collapsed")

    st.markdown("### Filters")
    min_otm = st.slider("Min OTM %", 0.5, 15.0, 2.0, 0.5,
                        help="Minimum distance out-of-the-money")
    max_otm = st.slider("Max OTM %", 1.0, 25.0, 10.0, 0.5,
                        help="Maximum distance out-of-the-money")
    min_yield = st.slider("Min Ann. Yield %", 0.0, 50.0, 10.0, 1.0)
    min_oi = st.number_input("Min Open Interest", 0, 10000, 100, step=50)

    st.markdown("### Portfolio")
    capital = st.number_input("Available Capital ($)", 1000, 10_000_000, 50_000, step=1000)

    if "cc" in mode.lower() or "both" in mode.lower():
        cost_basis = st.number_input("Cost Basis / Share ($)", 1.0, 10000.0, 0.0, step=0.5,
                                     help="Leave 0 to use current price")

    run_btn = st.button("▶  ANALYZE")


# ── Main ──────────────────────────────────────────────────────────────────────

st.markdown("# Wheel Strategy Optimizer")
st.markdown("## Maximize premium yield · CSP → CC cycle")

if not run_btn:
    st.markdown("""
    <div class="info-box">
    Configure your ticker and parameters in the sidebar, then click <b>ANALYZE</b> to fetch live options chains and surface the highest-yield opportunities.
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Fetch ─────────────────────────────────────────────────────────────────────
with st.spinner(f"Fetching {ticker_input} data…"):
    try:
        spot, prev_close, mktcap, expiries, hist = fetch_spot_and_expiries(ticker_input)
        ticker_obj = get_ticker(ticker_input)
        day_chg = (spot - prev_close) / prev_close * 100
    except Exception as e:
        st.error(f"Could not fetch data for **{ticker_input}**. Check the ticker symbol. ({e})")
        st.stop()

if not expiries:
    st.error("No options chain found for this ticker.")
    st.stop()

# ── Header metrics ────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
chg_color = "#3fb950" if day_chg >= 0 else "#f85149"
arrow = "▲" if day_chg >= 0 else "▼"

with col1:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-label">Last Price</div>
        <div class="metric-value">${spot:,.2f}</div>
        <div class="metric-sub" style="color:{chg_color}">{arrow} {abs(day_chg):.2f}% today</div>
    </div>""", unsafe_allow_html=True)

with col2:
    mc_str = f"${mktcap/1e9:.1f}B" if mktcap else "N/A"
    st.markdown(f"""<div class="metric-card">
        <div class="metric-label">Market Cap</div>
        <div class="metric-value">{mc_str}</div>
        <div class="metric-sub">equity</div>
    </div>""", unsafe_allow_html=True)

with col3:
    contracts_possible = int(capital / (spot * 100))
    st.markdown(f"""<div class="metric-card">
        <div class="metric-label">Contracts @ Capital</div>
        <div class="metric-value">{contracts_possible}</div>
        <div class="metric-sub">${capital:,.0f} available</div>
    </div>""", unsafe_allow_html=True)

with col4:
    next_exp = expiries[0]
    dte_next = max((datetime.strptime(next_exp, "%Y-%m-%d") - datetime.now()).days, 1)
    st.markdown(f"""<div class="metric-card">
        <div class="metric-label">Next Expiry</div>
        <div class="metric-value">{dte_next}d</div>
        <div class="metric-sub">{next_exp}</div>
    </div>""", unsafe_allow_html=True)

with col5:
    exp_count = len(expiries)
    st.markdown(f"""<div class="metric-card">
        <div class="metric-label">Expiry Dates</div>
        <div class="metric-value">{exp_count}</div>
        <div class="metric-sub">available chains</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Expiry selector ───────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Select Expiration Windows</div>', unsafe_allow_html=True)

exp_labels = []
for e in expiries[:12]:
    d = max((datetime.strptime(e, "%Y-%m-%d") - datetime.now()).days, 1)
    exp_labels.append(f"{e}  ({d}d)")

selected_labels = st.multiselect(
    "Expiry dates to scan",
    options=exp_labels,
    default=exp_labels[:3],
    label_visibility="collapsed"
)
selected_expiries = [lbl.split("  ")[0] for lbl in selected_labels]

if not selected_expiries:
    st.warning("Select at least one expiry date.")
    st.stop()

# ── Build combined options tables ─────────────────────────────────────────────

def filter_df(df, min_otm, max_otm, min_yield, min_oi):
    if df is None or df.empty:
        return df
    mask = (
        (df['OTM %'] >= min_otm) &
        (df['OTM %'] <= max_otm) &
        (df['Ann. Yield %'] >= min_yield) &
        (df['openInterest'] >= min_oi)
    )
    return df[mask].copy()

show_csp = "csp" in mode.lower() or "both" in mode.lower()
show_cc  = "cc"  in mode.lower() or "both" in mode.lower()

# ── CSP Section ───────────────────────────────────────────────────────────────
if show_csp:
    st.markdown('<div class="section-header">🔵 Cash-Secured Puts — Best Opportunities</div>', unsafe_allow_html=True)

    all_csp = []
    for exp in selected_expiries:
        df_raw, dte = get_options_df(ticker_obj, exp, spot, is_put=True)
        if df_raw is not None and not df_raw.empty:
            df_f = filter_df(df_raw, min_otm, max_otm, min_yield, min_oi)
            if df_f is not None and not df_f.empty:
                all_csp.append(df_f)

    if all_csp:
        combined_csp = pd.concat(all_csp, ignore_index=True)
        combined_csp = combined_csp.sort_values('Score', ascending=False).reset_index(drop=True)

        # Contracts & income calc
        combined_csp['Max Contracts'] = (capital / (combined_csp['strike'] * 100)).astype(int)
        combined_csp['Max Premium $'] = (combined_csp['mid'] * 100 * combined_csp['Max Contracts']).round(2)

        display_csp = combined_csp[[
            'Expiry', 'DTE', 'strike', 'mid', 'OTM %', 'Ann. Yield %',
            'Breakeven', 'Breakeven %↓', 'IV %', 'openInterest', 'Max Contracts', 'Max Premium $'
        ]].rename(columns={
            'strike': 'Strike', 'mid': 'Mid $', 'openInterest': 'Open Int'
        }).head(30)

        # Highlight top row
        def style_csp(row):
            if row.name == 0:
                return ['background-color: #1a3040'] * len(row)
            return [''] * len(row)

        st.markdown(f"**{len(display_csp)} opportunities found** — sorted by yield score")

        # Optimal pick callout
        best = combined_csp.iloc[0]
        best_income = best['mid'] * 100 * int(capital / (best['strike'] * 100))
        st.markdown(f"""
        <div class="info-box">
        <b>⭐ Optimal CSP:</b> &nbsp;
        Strike <b>${best['strike']:.2f}</b> · Expiry <b>{best['Expiry']}</b> ({int(best['DTE'])}d) ·
        Mid <b>${best['mid']:.2f}</b> · Ann. Yield <b style="color:#3fb950">{best['Ann. Yield %']:.1f}%</b> ·
        OTM <b>{best['OTM %']:.1f}%</b> ·
        Max income <b style="color:#58a6ff">${best_income:,.0f}</b> on {int(capital/(best['strike']*100))} contracts
        </div>
        """, unsafe_allow_html=True)

        st.dataframe(
            display_csp.style.apply(style_csp, axis=1).format({
                'Mid $': '${:.2f}', 'Strike': '${:.2f}',
                'Ann. Yield %': '{:.2f}%', 'OTM %': '{:.2f}%',
                'Breakeven': '${:.2f}', 'Breakeven %↓': '{:.2f}%',
                'IV %': '{:.1f}%', 'Max Premium $': '${:,.0f}'
            }),
            use_container_width=True, hide_index=True, height=420
        )

        # Contract selector -> Greeks chart
        st.markdown('<div class="section-header">Contract Analyzer — Greeks & Price Projection</div>',
                    unsafe_allow_html=True)
        csp_options = [
            f"K=${row['strike']:.2f}  {row['Expiry']}  ({int(row['DTE'])}d)  Mid=${row['mid']:.2f}  Yield={row['Ann. Yield %']:.1f}%"
            for _, row in combined_csp.head(20).iterrows()
        ]
        sel_csp = st.selectbox("Select a CSP contract to analyze", csp_options,
                               key="csp_contract_sel", label_visibility="collapsed")
        if sel_csp:
            sel_idx = csp_options.index(sel_csp)
            sel_row = combined_csp.iloc[sel_idx]
            render_greeks_chart(sel_row, spot, is_put=True, label_prefix="PUT")

    else:
        st.markdown("""<div class="warning-box">No CSP opportunities matched your filters. Try loosening OTM range or lowering the minimum yield.</div>""", unsafe_allow_html=True)

# ── CC Section ────────────────────────────────────────────────────────────────
if show_cc:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">🟡 Covered Calls — Best Opportunities</div>', unsafe_allow_html=True)

    try:
        cb = float(cost_basis) if cost_basis and cost_basis > 0 else spot
    except:
        cb = spot

    all_cc = []
    for exp in selected_expiries:
        df_raw, dte = get_options_df(ticker_obj, exp, spot, is_put=False)
        if df_raw is not None and not df_raw.empty:
            df_f = filter_df(df_raw, min_otm, max_otm, min_yield, min_oi)
            if df_f is not None and not df_f.empty:
                all_cc.append(df_f)

    if all_cc:
        combined_cc = pd.concat(all_cc, ignore_index=True)
        combined_cc = combined_cc.sort_values('Score', ascending=False).reset_index(drop=True)

        shares_owned = int(capital / cb) if cb > 0 else 0
        contracts_cc = shares_owned // 100
        combined_cc['Contracts (est)'] = contracts_cc
        combined_cc['Max Premium $'] = (combined_cc['mid'] * 100 * contracts_cc).round(2)
        combined_cc['Called Away P&L'] = ((combined_cc['strike'] - cb + combined_cc['mid']) * 100 * contracts_cc).round(2)

        display_cc = combined_cc[[
            'Expiry', 'DTE', 'strike', 'mid', 'OTM %', 'Ann. Yield %',
            'Max Gain/sh', 'IV %', 'openInterest', 'Contracts (est)', 'Max Premium $', 'Called Away P&L'
        ]].rename(columns={
            'strike': 'Strike', 'mid': 'Mid $', 'openInterest': 'Open Int'
        }).head(30)

        def style_cc(row):
            if row.name == 0:
                return ['background-color: #302010'] * len(row)
            return [''] * len(row)

        best_cc = combined_cc.iloc[0]
        best_cc_income = best_cc['mid'] * 100 * contracts_cc
        called_away = (best_cc['strike'] - cb + best_cc['mid']) * 100 * contracts_cc

        st.markdown(f"**{len(display_cc)} opportunities found** — sorted by yield score · Cost basis: **${cb:.2f}**")
        st.markdown(f"""
        <div class="info-box">
        <b>⭐ Optimal CC:</b> &nbsp;
        Strike <b>${best_cc['strike']:.2f}</b> · Expiry <b>{best_cc['Expiry']}</b> ({int(best_cc['DTE'])}d) ·
        Mid <b>${best_cc['mid']:.2f}</b> · Ann. Yield <b style="color:#f0a832">{best_cc['Ann. Yield %']:.1f}%</b> ·
        OTM <b>{best_cc['OTM %']:.1f}%</b> ·
        Premium <b style="color:#58a6ff">${best_cc_income:,.0f}</b> |
        If called away: <b style="color:#3fb950">${called_away:,.0f}</b> total P&L
        </div>
        """, unsafe_allow_html=True)

        st.dataframe(
            display_cc.style.apply(style_cc, axis=1).format({
                'Mid $': '${:.2f}', 'Strike': '${:.2f}',
                'Ann. Yield %': '{:.2f}%', 'OTM %': '{:.2f}%',
                'Max Gain/sh': '${:.2f}', 'IV %': '{:.1f}%',
                'Max Premium $': '${:,.0f}', 'Called Away P&L': '${:,.0f}'
            }),
            use_container_width=True, hide_index=True, height=420
        )

        # Contract selector -> Greeks chart
        st.markdown('<div class="section-header">Contract Analyzer — Greeks & Price Projection</div>',
                    unsafe_allow_html=True)
        cc_options = [
            f"K=${row['strike']:.2f}  {row['Expiry']}  ({int(row['DTE'])}d)  Mid=${row['mid']:.2f}  Yield={row['Ann. Yield %']:.1f}%"
            for _, row in combined_cc.head(20).iterrows()
        ]
        sel_cc = st.selectbox("Select a CC contract to analyze", cc_options,
                              key="cc_contract_sel", label_visibility="collapsed")
        if sel_cc:
            sel_idx = cc_options.index(sel_cc)
            sel_row = combined_cc.iloc[sel_idx]
            render_greeks_chart(sel_row, spot, is_put=False, label_prefix="CALL")

    else:
        st.markdown("""<div class="warning-box">No CC opportunities matched your filters. Try loosening OTM range or lowering the minimum yield.</div>""", unsafe_allow_html=True)


# ── Wheel Cycle Summary ───────────────────────────────────────────────────────
if show_csp and show_cc and all_csp and all_cc:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">🔄 Wheel Cycle Projection</div>', unsafe_allow_html=True)

    best_csp_yield = combined_csp.iloc[0]['Ann. Yield %']
    best_cc_yield  = combined_cc.iloc[0]['Ann. Yield %']
    blended = (best_csp_yield + best_cc_yield) / 2

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">Best CSP Yield</div>
            <div class="metric-value" style="color:#39d0d8">{best_csp_yield:.1f}%</div>
            <div class="metric-sub">annualized</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">Best CC Yield</div>
            <div class="metric-value" style="color:#f0a832">{best_cc_yield:.1f}%</div>
            <div class="metric-sub">annualized</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">Blended Yield</div>
            <div class="metric-value" style="color:#3fb950">{blended:.1f}%</div>
            <div class="metric-sub">full wheel cycle</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        annual_income = capital * blended / 100
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">Est. Annual Income</div>
            <div class="metric-value" style="color:#58a6ff">${annual_income:,.0f}</div>
            <div class="metric-sub">on ${capital:,.0f}</div>
        </div>""", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; color:#3d4451; font-size:11px; font-family:'IBM Plex Mono',monospace; padding:16px 0; border-top:1px solid #21262d">
⚠️ For educational purposes only. Options trading involves substantial risk of loss. Not financial advice.
</div>
""", unsafe_allow_html=True)
