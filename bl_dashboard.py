"""
Bayesian Black-Litterman Portfolio Optimization Dashboard
=========================================================
Run:  pip install dash plotly yfinance numpy scipy pandas
      python bl_dashboard.py
Open: http://127.0.0.1:8050
"""

import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objs as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy.optimize import minimize
import dash
from dash import dcc, html, Input, Output, State, ctx
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  BLACK-LITTERMAN MATH
# ─────────────────────────────────────────────

def get_market_caps(tickers):
    caps = {}
    for t in tickers:
        try:
            info = yf.Ticker(t).fast_info
            caps[t] = getattr(info, 'market_cap', 1e10) or 1e10
        except Exception:
            caps[t] = 1e10
    total = sum(caps.values())
    return {k: v / total for k, v in caps.items()}

def implied_returns(w_mkt, sigma, delta=2.5):
    """Reverse-optimize: Pi = delta * Sigma * w_mkt"""
    return delta * sigma @ np.array(list(w_mkt.values()))

def black_litterman(pi, sigma, P, Q, omega, tau=0.05):
    """
    Posterior expected returns via BL formula:
    mu_BL = [(tau*Sigma)^-1 + P'*Omega^-1*P]^-1 * [(tau*Sigma)^-1*Pi + P'*Omega^-1*Q]
    """
    tau_sigma = tau * sigma
    tau_sigma_inv = np.linalg.inv(tau_sigma)
    omega_inv    = np.linalg.inv(omega)

    A = tau_sigma_inv + P.T @ omega_inv @ P
    b = tau_sigma_inv @ pi + P.T @ omega_inv @ Q
    mu_bl = np.linalg.solve(A, b)

    # Posterior covariance
    sigma_post = np.linalg.inv(A) + sigma
    return mu_bl, sigma_post

def mean_variance_optimize(mu, sigma, n_points=60):
    """Trace the efficient frontier."""
    n = len(mu)
    results = []
    target_rets = np.linspace(mu.min() * 0.8, mu.max() * 1.1, n_points)

    for target in target_rets:
        def objective(w):
            return w @ sigma @ w

        constraints = [
            {"type": "eq", "fun": lambda w: w.sum() - 1},
            {"type": "eq", "fun": lambda w, r=target: w @ mu - r},
        ]
        bounds = [(0, 1)] * n
        w0 = np.ones(n) / n

        res = minimize(objective, w0, method="SLSQP",
                       bounds=bounds, constraints=constraints,
                       options={"ftol": 1e-9, "maxiter": 1000})
        if res.success:
            vol  = np.sqrt(res.fun)
            ret  = res.x @ mu
            sharpe = ret / vol if vol > 0 else 0
            results.append({"return": ret, "vol": vol, "sharpe": sharpe, "weights": res.x})

    return results

def max_sharpe_weights(mu, sigma):
    n = len(mu)
    def neg_sharpe(w):
        r = w @ mu
        v = np.sqrt(w @ sigma @ w)
        return -r / v if v > 0 else 0

    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    bounds = [(0, 1)] * n
    w0 = np.ones(n) / n
    res = minimize(neg_sharpe, w0, method="SLSQP",
                   bounds=bounds, constraints=constraints,
                   options={"ftol": 1e-9, "maxiter": 1000})
    return res.x if res.success else w0

def risk_contributions(w, sigma):
    portfolio_vol = np.sqrt(w @ sigma @ w)
    marginal = sigma @ w
    rc = w * marginal / portfolio_vol
    return rc / rc.sum()

# ─────────────────────────────────────────────
#  COLORS & STYLE
# ─────────────────────────────────────────────
BL_COLOR  = "#4f8ef7"
MKT_COLOR = "#f7954f"
EQ_COLOR  = "#6bcb77"
ACCENT    = "#a855f7"
LIGHT_BG  = "#f8f9fc"
CARD_BG   = "#ffffff"
BORDER    = "#e2e8f0"
TEXT_MAIN = "#1e293b"
TEXT_MUTED= "#64748b"

PLOTLY_THEME = dict(
    paper_bgcolor=CARD_BG,
    plot_bgcolor=LIGHT_BG,
    font=dict(family="Inter, system-ui, sans-serif", color=TEXT_MAIN, size=12),
    margin=dict(l=50, r=20, t=40, b=50),
)

def card(children, style=None):
    base = {
        "background": CARD_BG,
        "border": f"1px solid {BORDER}",
        "borderRadius": "12px",
        "padding": "20px",
        "boxShadow": "0 1px 4px rgba(0,0,0,0.06)",
    }
    if style:
        base.update(style)
    return html.Div(children, style=base)

def metric_card(label, value_id, color=BL_COLOR):
    return html.Div([
        html.Div(label, style={"fontSize": "11px", "color": TEXT_MUTED,
                               "textTransform": "uppercase", "letterSpacing": "0.05em", "marginBottom": "6px"}),
        html.Div(id=value_id, style={"fontSize": "22px", "fontWeight": "600", "color": color}),
    ], style={"background": LIGHT_BG, "borderRadius": "10px", "padding": "14px 18px",
              "border": f"1px solid {BORDER}", "flex": "1"})

# ─────────────────────────────────────────────
#  DEFAULT STATE
# ─────────────────────────────────────────────
DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM"]
DEFAULT_VIEWS   = [("AAPL", 0.08), ("MSFT", 0.10)]  # (ticker, expected_annual_return)

# ─────────────────────────────────────────────
#  LAYOUT
# ─────────────────────────────────────────────
app = dash.Dash(__name__, suppress_callback_exceptions=True)
app.title = "BL Portfolio Optimizer"

sidebar = html.Div([
    html.H2("⚖️ BL Optimizer", style={"fontSize": "18px", "fontWeight": "700",
                                       "color": TEXT_MAIN, "marginBottom": "4px"}),
    html.P("Bayesian Black-Litterman", style={"fontSize": "12px", "color": TEXT_MUTED, "marginBottom": "24px"}),

    html.Label("Tickers (comma-separated)", style={"fontSize": "12px", "fontWeight": "600",
                                                    "color": TEXT_MUTED, "display": "block", "marginBottom": "6px"}),
    dcc.Input(id="tickers-input", value=", ".join(DEFAULT_TICKERS),
              debounce=True, style={"width": "100%", "fontSize": "13px",
                                    "padding": "8px", "borderRadius": "8px",
                                    "border": f"1px solid {BORDER}", "boxSizing": "border-box"}),

    html.Button("Fetch Data", id="fetch-btn", n_clicks=0,
                style={"marginTop": "10px", "width": "100%", "padding": "9px",
                       "background": BL_COLOR, "color": "#fff", "border": "none",
                       "borderRadius": "8px", "fontSize": "13px", "fontWeight": "600",
                       "cursor": "pointer"}),

    html.Div(id="fetch-status", style={"fontSize": "11px", "color": TEXT_MUTED, "marginTop": "6px"}),
    html.Hr(style={"border": "none", "borderTop": f"1px solid {BORDER}", "margin": "18px 0"}),

    html.Label("δ  Risk Aversion", style={"fontSize": "12px", "fontWeight": "600", "color": TEXT_MUTED}),
    dcc.Slider(id="delta", min=0.5, max=6.0, step=0.1, value=2.5, updatemode="drag",
               marks={1: "1", 3: "3", 6: "6"},
               tooltip={"placement": "bottom", "always_visible": True}),

    html.Label("τ  Prior Uncertainty", style={"fontSize": "12px", "fontWeight": "600",
                                              "color": TEXT_MUTED, "marginTop": "12px", "display": "block"}),
    dcc.Slider(id="tau", min=0.01, max=0.5, step=0.01, value=0.05, updatemode="drag",
               marks={0.01: "0.01", 0.25: "0.25", 0.5: "0.5"},
               tooltip={"placement": "bottom", "always_visible": True}),

    html.Hr(style={"border": "none", "borderTop": f"1px solid {BORDER}", "margin": "18px 0"}),

    html.Div("📌 Investor Views", style={"fontSize": "13px", "fontWeight": "700",
                                          "color": TEXT_MAIN, "marginBottom": "10px"}),
    html.P("Set absolute return views & confidence per asset.",
           style={"fontSize": "11px", "color": TEXT_MUTED, "marginBottom": "10px"}),

    html.Div(id="views-container"),

    html.Hr(style={"border": "none", "borderTop": f"1px solid {BORDER}", "margin": "18px 0"}),

    html.Label("Lookback Period", style={"fontSize": "12px", "fontWeight": "600", "color": TEXT_MUTED}),
    dcc.Dropdown(id="lookback", value="2y",
                 options=[{"label": l, "value": v} for l, v in
                          [("6 months","6mo"),("1 year","1y"),("2 years","2y"),("5 years","5y")]],
                 clearable=False,
                 style={"fontSize": "13px"}),

], style={
    "width": "260px",
    "minWidth": "260px",
    "background": CARD_BG,
    "borderRight": f"1px solid {BORDER}",
    "padding": "24px 20px",
    "overflowY": "auto",
    "height": "100vh",
    "position": "sticky",
    "top": "0",
    "boxSizing": "border-box",
})

main_content = html.Div([
    # Metric cards row
    html.Div([
        metric_card("BL Sharpe Ratio",   "bl-sharpe",   BL_COLOR),
        metric_card("BL Volatility",     "bl-vol",      "#ef4444"),
        metric_card("BL Exp. Return",    "bl-ret",      EQ_COLOR),
        metric_card("MKT Sharpe Ratio",  "mkt-sharpe",  MKT_COLOR),
        metric_card("Max Drawdown (BL)", "bl-drawdown", ACCENT),
    ], style={"display": "flex", "gap": "12px", "marginBottom": "20px", "flexWrap": "wrap"}),

    # Tabs
    dcc.Tabs(id="tabs", value="overview", children=[
        dcc.Tab(label="Overview",  value="overview"),
        dcc.Tab(label="Views",     value="views"),
        dcc.Tab(label="Risk",      value="risk"),
        dcc.Tab(label="Advanced",  value="advanced"),
    ], style={"marginBottom": "16px"}),

    html.Div(id="tab-content"),

], style={"flex": "1", "padding": "24px", "overflowY": "auto", "minWidth": "0"})

app.layout = html.Div([
    dcc.Store(id="data-store"),
    dcc.Store(id="tickers-store", data=DEFAULT_TICKERS),
    html.Div([sidebar, main_content],
             style={"display": "flex", "height": "100vh",
                    "fontFamily": "Inter, system-ui, sans-serif",
                    "background": LIGHT_BG}),
], style={"margin": "0", "padding": "0"})

# ─────────────────────────────────────────────
#  CALLBACKS
# ─────────────────────────────────────────────

@app.callback(
    Output("data-store", "data"),
    Output("fetch-status", "children"),
    Output("tickers-store", "data"),
    Input("fetch-btn", "n_clicks"),
    State("tickers-input", "value"),
    State("lookback", "value"),
)
def fetch_data(n_clicks, tickers_raw, lookback):
    tickers = [t.strip().upper() for t in tickers_raw.split(",") if t.strip()]
    if not tickers:
        return dash.no_update, "⚠️ Enter at least one ticker", dash.no_update

    try:
        raw = yf.download(tickers, period=lookback, auto_adjust=True, progress=False)["Close"]
        if isinstance(raw, pd.Series):
            raw = raw.to_frame(tickers[0])
        raw = raw.dropna(axis=1, how="all").dropna()
        tickers = list(raw.columns)
        returns = raw.pct_change().dropna()

        mu_hist   = returns.mean().values * 252
        sigma_ann = returns.cov().values * 252

        # Market cap weights
        w_mkt_dict = get_market_caps(tickers)
        w_mkt = np.array([w_mkt_dict[t] for t in tickers])

        store = {
            "tickers":   tickers,
            "mu_hist":   mu_hist.tolist(),
            "sigma":     sigma_ann.tolist(),
            "w_mkt":     w_mkt.tolist(),
            "returns":   returns.values.tolist(),
            "dates":     [str(d)[:10] for d in returns.index.tolist()],
            "prices":    raw.values.tolist(),
            "price_dates": [str(d)[:10] for d in raw.index.tolist()],
        }
        return store, f"✅ Loaded {len(tickers)} assets · {len(returns)} days", tickers

    except Exception as e:
        return dash.no_update, f"❌ Error: {str(e)[:60]}", dash.no_update


@app.callback(
    Output("views-container", "children"),
    Input("tickers-store", "data"),
)
def build_views_ui(tickers):
    if not tickers:
        return []
    rows = []
    for i, t in enumerate(tickers):
        rows.append(html.Div([
            html.Div(t, style={"fontSize": "12px", "fontWeight": "600", "width": "55px",
                               "color": TEXT_MAIN, "paddingTop": "4px"}),
            html.Div([
                html.Div("View Return", style={"fontSize": "10px", "color": TEXT_MUTED}),
                dcc.Slider(id={"type": "view-ret",  "index": i},
                           min=-0.30, max=0.50, step=0.01, value=0.0, updatemode="drag",
                           marks={-0.3: "-30%", 0: "0", 0.5: "+50%"},
                           tooltip={"placement": "bottom", "always_visible": True}),
            ], style={"flex": "1"}),
            html.Div([
                html.Div("Confidence", style={"fontSize": "10px", "color": TEXT_MUTED}),
                dcc.Slider(id={"type": "view-conf", "index": i},
                           min=0.0, max=1.0, step=0.05, value=0.0, updatemode="drag",
                           marks={0: "0", 0.5: "0.5", 1: "1"},
                           tooltip={"placement": "bottom", "always_visible": True}),
            ], style={"flex": "1"}),
        ], style={"display": "flex", "gap": "8px", "marginBottom": "10px",
                  "background": LIGHT_BG, "borderRadius": "8px", "padding": "8px"}))
    return rows


def run_bl(data, delta, tau, view_rets, view_confs):
    tickers  = data["tickers"]
    sigma    = np.array(data["sigma"])
    w_mkt    = np.array(data["w_mkt"])
    n        = len(tickers)

    pi = implied_returns({t: w_mkt[i] for i, t in enumerate(tickers)}, sigma, delta)

    # Build views
    active = [(i, view_rets[i], view_confs[i]) for i in range(n) if view_confs[i] > 0]
    if active:
        k   = len(active)
        P   = np.zeros((k, n))
        Q   = np.zeros(k)
        Omega = np.zeros((k, k))
        for row, (i, ret, conf) in enumerate(active):
            P[row, i] = 1.0
            Q[row]    = ret
            # Ω diagonal: lower confidence → higher uncertainty
            Omega[row, row] = (1 - conf + 1e-6) * sigma[i, i]
    else:
        P     = np.eye(n) * 0.0001
        Q     = pi.copy()
        Omega = np.eye(n) * sigma.diagonal().mean() * 2

    mu_bl, sigma_post = black_litterman(pi, sigma, P, Q, Omega, tau)
    return pi, mu_bl, sigma, sigma_post


@app.callback(
    Output("bl-sharpe",  "children"),
    Output("bl-vol",     "children"),
    Output("bl-ret",     "children"),
    Output("mkt-sharpe", "children"),
    Output("bl-drawdown","children"),
    Output("tab-content","children"),
    Input("data-store",  "data"),
    Input("delta",       "value"),
    Input("tau",         "value"),
    Input({"type": "view-ret",  "index": dash.ALL}, "value"),
    Input({"type": "view-conf", "index": dash.ALL}, "value"),
    Input("tabs",        "value"),
)
def update_all(data, delta, tau, view_rets, view_confs, tab):
    if not data:
        empty = "—"
        placeholder = html.Div("Fetch data to begin →",
                               style={"textAlign": "center", "color": TEXT_MUTED,
                                      "padding": "80px 0", "fontSize": "16px"})
        return empty, empty, empty, empty, empty, placeholder

    tickers = data["tickers"]
    n       = len(tickers)
    sigma   = np.array(data["sigma"])
    w_mkt   = np.array(data["w_mkt"])
    returns = np.array(data["returns"])
    dates   = data["dates"]

    if not view_rets or len(view_rets) != n:
        view_rets  = [0.0] * n
        view_confs = [0.0] * n

    pi, mu_bl, sigma, sigma_post = run_bl(data, delta, tau, view_rets, view_confs)
    mu_hist = np.array(data["mu_hist"])

    # Optimal weights
    w_bl  = max_sharpe_weights(mu_bl,   sigma)
    w_mkt_opt = max_sharpe_weights(mu_hist, sigma)

    # Metrics
    bl_ret  = w_bl @ mu_bl
    bl_vol  = np.sqrt(w_bl @ sigma @ w_bl)
    bl_sh   = bl_ret / bl_vol if bl_vol > 0 else 0
    mkt_ret = w_mkt_opt @ mu_hist
    mkt_vol = np.sqrt(w_mkt_opt @ sigma @ w_mkt_opt)
    mkt_sh  = mkt_ret / mkt_vol if mkt_vol > 0 else 0

    # Simulated backtest for drawdown
    port_daily = returns @ w_bl
    cum = np.cumprod(1 + port_daily)
    running_max = np.maximum.accumulate(cum)
    drawdowns = (cum - running_max) / running_max
    max_dd = drawdowns.min()

    # ── TAB: OVERVIEW ──
    if tab == "overview":
        # Efficient frontier
        frontier_bl  = mean_variance_optimize(mu_bl,   sigma)
        frontier_mkt = mean_variance_optimize(mu_hist, sigma)

        fig_ef = go.Figure()
        if frontier_bl:
            vols_bl = [p["vol"] for p in frontier_bl]
            rets_bl = [p["return"] for p in frontier_bl]
            fig_ef.add_trace(go.Scatter(x=vols_bl, y=rets_bl, mode="lines",
                name="BL Frontier", line=dict(color=BL_COLOR, width=2.5)))
            fig_ef.add_trace(go.Scatter(
                x=[bl_vol], y=[bl_ret], mode="markers",
                name="BL Max Sharpe",
                marker=dict(color=BL_COLOR, size=12, symbol="star",
                            line=dict(color="white", width=1.5))))
        if frontier_mkt:
            vols_mkt = [p["vol"] for p in frontier_mkt]
            rets_mkt = [p["return"] for p in frontier_mkt]
            fig_ef.add_trace(go.Scatter(x=vols_mkt, y=rets_mkt, mode="lines",
                name="Markowitz", line=dict(color=MKT_COLOR, width=2, dash="dot")))
            fig_ef.add_trace(go.Scatter(
                x=[mkt_vol], y=[mkt_ret], mode="markers",
                name="MKT Max Sharpe",
                marker=dict(color=MKT_COLOR, size=12, symbol="star",
                            line=dict(color="white", width=1.5))))

        # Individual assets
        for i, t in enumerate(tickers):
            fig_ef.add_trace(go.Scatter(
                x=[np.sqrt(sigma[i, i])], y=[mu_hist[i]],
                mode="markers+text", name=t,
                text=[t], textposition="top center",
                marker=dict(size=8, opacity=0.7),
                showlegend=False))

        fig_ef.update_layout(**PLOTLY_THEME,
            title="Efficient Frontier: BL vs Markowitz",
            xaxis_title="Annualised Volatility (σ)",
            yaxis_title="Annualised Expected Return (μ)",
            legend=dict(orientation="h", y=-0.2))

        # Weights bar
        fig_w = go.Figure([
            go.Bar(name="BL Weights",      x=tickers, y=w_bl,     marker_color=BL_COLOR),
            go.Bar(name="Market Weights",  x=tickers, y=w_mkt,    marker_color=MKT_COLOR, opacity=0.7),
            go.Bar(name="Mkt Optimal",     x=tickers, y=w_mkt_opt,marker_color=EQ_COLOR,  opacity=0.7),
        ])
        fig_w.update_layout(**PLOTLY_THEME, barmode="group",
            title="Portfolio Weights: BL vs Market vs Markowitz",
            yaxis_title="Weight", yaxis_tickformat=".0%",
            legend=dict(orientation="h", y=-0.25))

        content = html.Div([
            card([dcc.Graph(figure=fig_ef, config={"displayModeBar": False})],
                 {"marginBottom": "16px"}),
            card([dcc.Graph(figure=fig_w,  config={"displayModeBar": False})]),
        ])

    # ── TAB: VIEWS ──
    elif tab == "views":
        # Prior vs posterior returns
        fig_ret = go.Figure()
        fig_ret.add_trace(go.Bar(
            name="Prior (Equilibrium)", x=tickers, y=pi,
            marker_color=MKT_COLOR, opacity=0.8))
        fig_ret.add_trace(go.Bar(
            name="BL Posterior",       x=tickers, y=mu_bl,
            marker_color=BL_COLOR))
        fig_ret.add_trace(go.Bar(
            name="Historical Mean",    x=tickers, y=mu_hist,
            marker_color=EQ_COLOR, opacity=0.6))
        fig_ret.update_layout(**PLOTLY_THEME, barmode="group",
            title="Prior vs Posterior Expected Returns",
            yaxis_title="Annual Return", yaxis_tickformat=".1%",
            legend=dict(orientation="h", y=-0.25))

        # View confidence chart (error-bar style)
        active_views_ret  = [view_rets[i]  for i in range(n)]
        active_views_conf = [view_confs[i] for i in range(n)]
        uncertainty = [(1 - c) * 0.15 for c in active_views_conf]

        fig_views = go.Figure()
        fig_views.add_trace(go.Scatter(
            x=tickers, y=active_views_ret,
            mode="markers",
            name="View Return",
            error_y=dict(type="data", array=uncertainty, visible=True, color=ACCENT),
            marker=dict(color=ACCENT, size=10)))
        fig_views.add_trace(go.Scatter(
            x=tickers, y=pi, mode="markers+lines",
            name="Equilibrium (Pi)", line=dict(dash="dot", color=MKT_COLOR),
            marker=dict(color=MKT_COLOR, size=6)))
        fig_views.update_layout(**PLOTLY_THEME,
            title="Investor Views with Confidence Uncertainty (Ω)",
            yaxis_title="Expected Return", yaxis_tickformat=".1%")

        content = html.Div([
            card([dcc.Graph(figure=fig_ret,   config={"displayModeBar": False})],
                 {"marginBottom": "16px"}),
            card([dcc.Graph(figure=fig_views, config={"displayModeBar": False})]),
        ])

    # ── TAB: RISK ──
    elif tab == "risk":
        # Correlation heatmap
        corr = np.corrcoef(returns.T)
        fig_corr = go.Figure(go.Heatmap(
            z=corr, x=tickers, y=tickers,
            colorscale="RdBu_r", zmin=-1, zmax=1,
            text=np.round(corr, 2), texttemplate="%{text}",
            showscale=True))
        fig_corr.update_layout(**PLOTLY_THEME,
            title="Asset Return Correlation Matrix")

        # Risk contribution donut
        rc_bl  = risk_contributions(w_bl,      sigma)
        rc_mkt = risk_contributions(w_mkt_opt, sigma)

        fig_rc = make_subplots(rows=1, cols=2,
            specs=[[{"type": "pie"}, {"type": "pie"}]],
            subplot_titles=["BL Risk Contribution", "Markowitz Risk Contribution"])
        fig_rc.add_trace(go.Pie(labels=tickers, values=rc_bl,
            marker_colors=px.colors.qualitative.Plotly,
            textinfo="label+percent", hole=0.4), row=1, col=1)
        fig_rc.add_trace(go.Pie(labels=tickers, values=rc_mkt,
            marker_colors=px.colors.qualitative.Plotly,
            textinfo="label+percent", hole=0.4), row=1, col=2)
        fig_rc.update_layout(**PLOTLY_THEME, title="Risk Contribution per Asset",
            showlegend=False)

        content = html.Div([
            card([dcc.Graph(figure=fig_corr, config={"displayModeBar": False})],
                 {"marginBottom": "16px"}),
            card([dcc.Graph(figure=fig_rc,   config={"displayModeBar": False})]),
        ])

    # ── TAB: ADVANCED ──
    else:
        # Cumulative return backtest
        bl_cum  = np.cumprod(1 + returns @ w_bl)
        mkt_cum = np.cumprod(1 + returns @ w_mkt_opt)
        eq_cum  = np.cumprod(1 + returns @ (np.ones(n) / n))

        fig_bt = go.Figure([
            go.Scatter(x=dates, y=bl_cum,  mode="lines", name="BL Portfolio",
                       line=dict(color=BL_COLOR, width=2.5)),
            go.Scatter(x=dates, y=mkt_cum, mode="lines", name="Markowitz",
                       line=dict(color=MKT_COLOR, width=2, dash="dot")),
            go.Scatter(x=dates, y=eq_cum,  mode="lines", name="Equal Weight",
                       line=dict(color=EQ_COLOR,  width=1.5, dash="dash")),
        ])
        fig_bt.update_layout(**PLOTLY_THEME,
            title="Cumulative Return Backtest (historical weights)",
            yaxis_title="Growth of $1", xaxis_title="Date")

        # Tau sensitivity: how portfolio weights shift with tau
        tau_range  = np.linspace(0.005, 0.5, 30)
        tau_weights = {t: [] for t in tickers}
        for t_val in tau_range:
            _, mu_t, _, _ = run_bl(data, delta, t_val, view_rets, view_confs)
            w_t = max_sharpe_weights(mu_t, sigma)
            for j, ticker in enumerate(tickers):
                tau_weights[ticker].append(w_t[j])

        fig_tau = go.Figure()
        colors_tau = px.colors.qualitative.Plotly
        for j, ticker in enumerate(tickers):
            fig_tau.add_trace(go.Scatter(
                x=tau_range, y=tau_weights[ticker],
                mode="lines", name=ticker,
                line=dict(color=colors_tau[j % len(colors_tau)], width=2)))
        fig_tau.add_vline(x=tau, line_dash="dash", line_color="gray",
                          annotation_text=f"τ = {tau}", annotation_position="top left")
        fig_tau.update_layout(**PLOTLY_THEME,
            title="Tau (τ) Sensitivity: Weight vs Prior Confidence",
            xaxis_title="τ (prior uncertainty)", yaxis_title="Portfolio Weight",
            yaxis_tickformat=".0%",
            legend=dict(orientation="h", y=-0.25))

        content = html.Div([
            card([dcc.Graph(figure=fig_bt,  config={"displayModeBar": False})],
                 {"marginBottom": "16px"}),
            card([dcc.Graph(figure=fig_tau, config={"displayModeBar": False})]),
        ])

    return (
        f"{bl_sh:.2f}",
        f"{bl_vol:.1%}",
        f"{bl_ret:.1%}",
        f"{mkt_sh:.2f}",
        f"{max_dd:.1%}",
        content,
    )


server = app.server  # expose for gunicorn

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=8050)
