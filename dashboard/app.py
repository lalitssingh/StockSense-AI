"""
StockSense AI — interactive dashboard.

Launch from the project folder with:

    streamlit run dashboard/app.py

The dashboard reads the files produced by `python main.py` (data/processed,
outputs/reports). You can also analyse a new ticker from the sidebar, which runs
the same pipeline for that one stock.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import plotly.graph_objects as go
    import streamlit as st
    from plotly.subplots import make_subplots
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        f"Missing dashboard dependency ({exc.name}). Run: pip install -r requirements.txt"
    ) from exc

from src.config import Settings  # noqa: E402
from src.model_training import NAIVE  # noqa: E402

SETTINGS = Settings()
PROCESSED = SETTINGS.processed_dir
REPORTS = SETTINGS.reports_dir

# ------------------------------------------------------------------ palette
BG, PANEL, CARD, GRID = "#0B0F17", "#0F1623", "#121A29", "#1E2A3B"
TEXT, MUTED = "#E6EDF3", "#8B98A9"
CYAN, GREEN, RED, AMBER, VIOLET, BLUE = ("#22D3EE", "#22C55E", "#EF4444",
                                         "#F59E0B", "#A78BFA", "#3B82F6")
MODEL_COLORS = {NAIVE: "#94A3B8", "Linear Regression": BLUE, "Random Forest": GREEN,
                "Gradient Boosting": AMBER, "XGBoost": VIOLET}

st.set_page_config(page_title="StockSense AI", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

CSS = f"""
<style>
  .stApp {{ background: {BG}; }}
  section[data-testid="stSidebar"] {{ background: {PANEL}; border-right: 1px solid {GRID}; }}
  .block-container {{ padding-top: 3.8rem; padding-bottom: 2rem; max-width: 1400px; }}
  h1, h2, h3, h4 {{ color: {TEXT}; letter-spacing: -0.01em; }}
  .brand {{ font-size: 1.35rem; font-weight: 800; color: {TEXT}; }}
  .brand span {{ color: {CYAN}; }}
  .eyebrow {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.12em;
             color: {MUTED}; margin-bottom: 0.1rem; }}
  .title {{ font-size: 2.1rem; font-weight: 800; color: {TEXT}; line-height: 1.1; }}
  .subtitle {{ color: {MUTED}; font-size: 0.92rem; margin-top: 0.35rem; }}
  .pill {{ display: inline-block; padding: 0.18rem 0.6rem; border-radius: 999px;
           font-size: 0.72rem; font-weight: 600; border: 1px solid {GRID};
           color: {AMBER}; background: rgba(245,158,11,0.08); margin-left: 0.4rem; }}
  .kpi {{ background: {CARD}; border: 1px solid {GRID}; border-radius: 14px;
          padding: 0.95rem 1.05rem; min-height: 128px; }}
  .kpi .label {{ font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em;
                 color: {MUTED}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .kpi .value {{ font-size: 1.45rem; font-weight: 700; color: {TEXT}; margin-top: 0.3rem;
                 font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .kpi .delta {{ font-size: 0.82rem; margin-top: 0.15rem; font-variant-numeric: tabular-nums; }}
  .up {{ color: {GREEN}; }} .down {{ color: {RED}; }} .flat {{ color: {MUTED}; }}
  .note {{ background: {CARD}; border: 1px solid {GRID}; border-left: 3px solid {CYAN};
           border-radius: 10px; padding: 0.85rem 1rem; color: {MUTED}; font-size: 0.9rem; }}
  .note b {{ color: {TEXT}; }}
  .stTabs [data-baseweb="tab-list"] {{ gap: 0.25rem; border-bottom: 1px solid {GRID}; }}
  .stTabs [data-baseweb="tab"] {{ color: {MUTED}; }}
  .stTabs [aria-selected="true"] {{ color: {TEXT}; }}
  footer {{ visibility: hidden; }}
</style>
"""


# ------------------------------------------------------------------ data access
def available_tickers() -> list[str]:
    """Tickers that have both processed data and model metrics on disk."""
    tickers = []
    for path in sorted(PROCESSED.glob("*_features.csv")):
        ticker = path.name.replace("_features.csv", "")
        if (REPORTS / f"{ticker}_metrics.csv").exists():
            tickers.append(ticker)
    return tickers


@st.cache_data(show_spinner=False)
def load_ticker(ticker: str, version: float) -> dict:
    """Load everything the dashboard shows for one ticker (cached until files change)."""
    def read(path, **kw):
        return pd.read_csv(path, **kw) if path.exists() else None

    data = {
        "prices": read(PROCESSED / f"{ticker}_clean.csv", index_col="Date", parse_dates=["Date"]),
        "features": read(PROCESSED / f"{ticker}_features.csv", index_col="Date",
                         parse_dates=["Date"]),
        "metrics": read(REPORTS / f"{ticker}_metrics.csv"),
        "predictions": read(REPORTS / f"{ticker}_test_predictions.csv", index_col="date",
                            parse_dates=["date"]),
        "latest": read(REPORTS / f"{ticker}_latest_predictions.csv"),
    }
    meta_path = REPORTS / "run_metadata.json"
    data["meta"] = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return data


def files_version(ticker: str) -> float:
    """Latest modification time of a ticker's files, so the cache refreshes after a rerun."""
    paths = [PROCESSED / f"{ticker}_features.csv", REPORTS / f"{ticker}_metrics.csv"]
    return max((p.stat().st_mtime for p in paths if p.exists()), default=0.0)


def run_for_new_ticker(ticker: str) -> str | None:
    """Run the pipeline for one extra ticker. Returns an error message or None."""
    from src.data_collection import DataDownloadError, normalise_ticker
    from src.pipeline import run_pipeline
    try:
        ticker = normalise_ticker(ticker)
        settings = Settings(tickers=[ticker], tune=False)
        result = run_pipeline(settings, update_readme=False, write_summary=False)
        if ticker in result.failed:
            return result.failed[ticker]
    except (DataDownloadError, ValueError) as exc:
        return str(exc)
    return None


# ------------------------------------------------------------------ formatting
def money(v: float) -> str:
    return f"${v:,.2f}"


def signed_pct(v: float) -> str:
    return f"{v:+.2f}%"


def direction_class(v: float) -> str:
    return "up" if v > 0 else ("down" if v < 0 else "flat")


def kpi(label: str, value: str, delta: str = "", delta_cls: str = "flat") -> str:
    return (f'<div class="kpi"><div class="label">{label}</div>'
            f'<div class="value">{value}</div>'
            f'<div class="delta {delta_cls}">{delta or "&nbsp;"}</div></div>')


def style(fig: go.Figure, height: int = 460, title: str | None = None) -> go.Figure:
    """Apply the StockSense look to a Plotly figure."""
    layout = dict(
        height=height, paper_bgcolor=BG, plot_bgcolor=PANEL,
        font={"color": TEXT, "family": "Inter, -apple-system, Helvetica Neue, Arial, sans-serif",
              "size": 12},
        margin={"l": 70, "r": 20, "t": 60 if title else 30, "b": 40},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0,
                "bgcolor": "rgba(0,0,0,0)", "font": {"color": MUTED}},
        hovermode="x unified",
        hoverlabel={"bgcolor": CARD, "bordercolor": GRID, "font": {"color": TEXT}},
    )
    if title:
        layout["title"] = {"text": title, "x": 0, "font": {"size": 15, "color": TEXT}}
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont={"color": MUTED})
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont={"color": MUTED},
                     automargin=True)
    fig.update_xaxes(automargin=True)
    return fig


PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def show(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, key=key)


# ------------------------------------------------------------------ charts
RANGES = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252, "3Y": 756, "All": None}


def market_chart(prices: pd.DataFrame, mas: list[int], period: str) -> go.Figure:
    full = prices.copy()
    for w in (20, 50, 200):
        full[f"MA{w}"] = full["Close"].rolling(w).mean()   # computed on full history first
    n = RANGES[period]
    df = full.tail(n) if n else full

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.76, 0.24])
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="Price", increasing_line_color=GREEN, decreasing_line_color=RED,
        increasing_fillcolor=GREEN, decreasing_fillcolor=RED), row=1, col=1)
    for w, color in [(20, CYAN), (50, AMBER), (200, VIOLET)]:
        if w in mas:
            fig.add_trace(go.Scatter(x=df.index, y=df[f"MA{w}"], name=f"{w}-day MA",
                                     line={"color": color, "width": 1.6}), row=1, col=1)
    vol_colors = np.where(df["Close"] >= df["Open"], GREEN, RED)
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=vol_colors,
                         opacity=0.55, showlegend=False), row=2, col=1)
    style(fig, height=560)
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_xaxes(rangebreaks=[{"bounds": ["sat", "mon"]}])
    fig.update_yaxes(tickprefix="$", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return fig


def returns_hist(returns: pd.Series) -> go.Figure:
    fig = go.Figure(go.Histogram(x=returns * 100, nbinsx=80, marker_color=CYAN, opacity=0.75,
                                 name="Daily returns"))
    fig.add_vline(x=0, line_color=MUTED, line_dash="dash")
    style(fig, height=360, title="Distribution of daily returns")
    fig.update_xaxes(ticksuffix="%", title_text="Daily return")
    fig.update_yaxes(title_text="Number of days")
    fig.update_layout(hovermode="closest", bargap=0.03)
    return fig


def volatility_chart(prices: pd.DataFrame) -> go.Figure:
    ret = prices["Close"].pct_change()
    fig = go.Figure()
    for w, color in [(20, CYAN), (60, AMBER)]:
        vol = ret.rolling(w).std() * np.sqrt(252) * 100
        fig.add_trace(go.Scatter(x=vol.index, y=vol, name=f"{w}-day", line={"color": color}))
    style(fig, height=360, title="Rolling annualised volatility")
    fig.update_yaxes(ticksuffix="%")
    return fig


def drawdown_chart(prices: pd.DataFrame) -> go.Figure:
    dd = (prices["Close"] / prices["Close"].cummax() - 1) * 100
    fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", name="Drawdown",
                               line={"color": RED, "width": 1.2},
                               fillcolor="rgba(239,68,68,0.25)"))
    style(fig, height=360, title="Drawdown from previous peak")
    fig.update_yaxes(ticksuffix="%")
    return fig


def mae_chart(test: pd.DataFrame) -> go.Figure:
    test = test.sort_values("MAE")
    naive = float(test.loc[test["model"] == NAIVE, "MAE"].iloc[0])
    fig = go.Figure(go.Bar(
        x=test["MAE"], y=test["model"], orientation="h",
        marker_color=[MODEL_COLORS.get(m, CYAN) for m in test["model"]],
        text=[money(v) for v in test["MAE"]], textposition="outside",
        textfont={"color": TEXT}))
    fig.add_vline(x=naive, line_color=TEXT, line_dash="dash",
                  annotation_text="naive", annotation_font_color=MUTED)
    style(fig, height=330, title="Test MAE (lower is better)")
    fig.update_xaxes(tickprefix="$", range=[0, test["MAE"].max() * 1.25])
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig


def skill_chart(test: pd.DataFrame) -> go.Figure:
    test = test[test["model"] != NAIVE].sort_values("Skill_vs_naive_pct", ascending=False)
    vals = test["Skill_vs_naive_pct"]
    fig = go.Figure(go.Bar(
        x=vals, y=test["model"], orientation="h",
        marker_color=[GREEN if v > 0 else RED for v in vals],
        text=[signed_pct(v) for v in vals], textposition="outside", textfont={"color": TEXT}))
    fig.add_vline(x=0, line_color=TEXT)
    lim = max(float(vals.abs().max()) * 1.5, 0.5) if len(vals) else 1
    style(fig, height=330, title="Skill vs naive baseline (higher is better)")
    fig.update_xaxes(ticksuffix="%", range=[-lim, lim])
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig


def prediction_chart(preds: pd.DataFrame, models: list[str]) -> go.Figure:
    target_dates = preds.index + pd.tseries.offsets.BDay(1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=target_dates, y=preds["actual_next_close"], name="Actual close",
                             line={"color": TEXT, "width": 2.4}))
    for m in models:
        col = "pred_" + m.lower().replace(" ", "_")
        if col in preds:
            dash = "dash" if m == NAIVE else None
            fig.add_trace(go.Scatter(x=target_dates, y=preds[col], name=m,
                                     line={"color": MODEL_COLORS.get(m, CYAN), "width": 1.5,
                                           "dash": dash}))
    style(fig, height=480, title="Actual vs predicted next-day close (out-of-sample test set)")
    fig.update_yaxes(tickprefix="$")
    fig.update_xaxes(rangebreaks=[{"bounds": ["sat", "mon"]}])
    return fig


def residual_chart(preds: pd.DataFrame, model: str) -> go.Figure:
    col = "pred_" + model.lower().replace(" ", "_")
    resid = preds["actual_next_close"] - preds[col]
    fig = go.Figure(go.Bar(x=preds.index, y=resid, name="Residual",
                           marker_color=np.where(resid >= 0, GREEN, RED)))
    fig.add_hline(y=0, line_color=MUTED)
    style(fig, height=320, title=f"Residuals: actual − predicted ({model})")
    fig.update_yaxes(tickprefix="$")
    fig.update_layout(showlegend=False)
    return fig


# ------------------------------------------------------------------ page
def empty_state() -> None:
    st.markdown('<div class="title">StockSense AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="note"><b>No results found yet.</b><br>Run the pipeline first from the '
        'project folder:<br><code>python main.py</code><br>then refresh this page. '
        'You can also analyse a single ticker from the sidebar.</div>',
        unsafe_allow_html=True)


def sidebar(tickers: list[str]) -> str | None:
    with st.sidebar:
        st.markdown('<div class="brand">Stock<span>Sense</span> AI</div>', unsafe_allow_html=True)
        st.caption("Stock price prediction & market trend analysis")
        st.divider()
        selected = st.selectbox("Stock", tickers, index=0) if tickers else None

        with st.expander("➕ Analyse another ticker"):
            new = st.text_input("Ticker symbol", placeholder="e.g. TSLA, GOOGL, AMZN")
            if st.button("Download & analyse", type="primary"):
                if not new.strip():
                    st.warning("Type a ticker symbol first.")
                else:
                    with st.spinner(f"Running the pipeline for {new.strip().upper()}… "
                                    "(about a minute)"):
                        error = run_for_new_ticker(new)
                    if error:
                        st.error(error)
                    else:
                        st.success("Done! Select it in the list above.")
                        st.cache_data.clear()
                        st.rerun()
        st.divider()
        st.caption("Data: Yahoo Finance via yfinance. Educational project — "
                   "not investment advice.")
    return selected


def header(ticker: str, prices: pd.DataFrame, meta: dict) -> None:
    last = prices.index[-1]
    mode = meta.get("target_mode", "return")
    st.markdown(
        f'<div class="eyebrow">Market analytics · forecasting</div>'
        f'<div class="title">{ticker}<span class="pill">Educational · not investment advice'
        f'</span></div><div class="subtitle">Daily data {prices.index[0]:%d %b %Y} – '
        f'{last:%d %b %Y} · {len(prices):,} trading days · models trained in '
        f'<b>{mode}</b> mode</div>', unsafe_allow_html=True)
    st.write("")


def kpi_row(prices: pd.DataFrame, features: pd.DataFrame, latest: pd.DataFrame | None,
            metrics: pd.DataFrame) -> None:
    close = prices["Close"]
    change = (close.iloc[-1] / close.iloc[-2] - 1) * 100
    vol20 = close.pct_change().tail(20).std() * np.sqrt(252) * 100
    rsi = features["rsi_14"].dropna().iloc[-1]
    rsi_label = "overbought zone" if rsi >= 70 else ("oversold zone" if rsi <= 30 else "neutral zone")
    year = close.tail(252)

    test = metrics[metrics["split"] == "test"]
    best_row = test[test["is_best"]].iloc[0]

    cards = [
        kpi("Last close", money(close.iloc[-1]), f"{signed_pct(change)} on the day",
            direction_class(change)),
        kpi("52-week range", f"{money(year.min())[:-3]}–{money(year.max())[:-3]}",
            f"{(close.iloc[-1] / year.max() - 1) * 100:+.1f}% from high", "flat"),
        kpi("20-day volatility", f"{vol20:.1f}%", "annualised price swings", "flat"),
        kpi("RSI (14)", f"{rsi:.0f}", rsi_label, "flat"),
    ]
    if latest is not None and not latest.empty and latest["is_best"].any():
        b = latest[latest["is_best"]].iloc[0]
        cards.append(kpi("Next-day forecast", money(b["predicted_next_close"]),
                         f"{signed_pct(b['implied_change_pct'])} · {b['model']}",
                         direction_class(b["implied_change_pct"])))
    cards.append(kpi("Skill vs naive", signed_pct(best_row["Skill_vs_naive_pct"]),
                     f"test MAE {money(best_row['MAE'])}",
                     direction_class(best_row["Skill_vs_naive_pct"])))

    cols = st.columns(len(cards))
    for col, html in zip(cols, cards):
        col.markdown(html, unsafe_allow_html=True)
    st.write("")


def tab_market(ticker: str, prices: pd.DataFrame) -> None:
    c1, c2 = st.columns([3, 2])
    with c1:
        period = st.radio("Period", list(RANGES), index=3, horizontal=True, key="period")
    with c2:
        mas = st.multiselect("Moving averages", [20, 50, 200], default=[20, 50],
                             format_func=lambda w: f"{w}-day")
    show(market_chart(prices, mas, period), key=f"market-{ticker}")


def tab_risk(ticker: str, prices: pd.DataFrame) -> None:
    returns = prices["Close"].pct_change().dropna()
    c1, c2 = st.columns(2)
    with c1:
        show(returns_hist(returns), key=f"hist-{ticker}")
    with c2:
        show(volatility_chart(prices), key=f"vol-{ticker}")
    show(drawdown_chart(prices), key=f"dd-{ticker}")

    years = (prices.index[-1] - prices.index[0]).days / 365.25
    total = prices["Close"].iloc[-1] / prices["Close"].iloc[0] - 1
    stats = pd.DataFrame({
        "Statistic": ["Total return", "Compound annual growth", "Annualised volatility",
                      "Max drawdown", "Best day", "Worst day", "Up days", "Excess kurtosis"],
        "Value": [f"{total:+.1%}", f"{(1 + total) ** (1 / years) - 1:+.1%}",
                  f"{returns.std() * np.sqrt(252):.1%}",
                  f"{(prices['Close'] / prices['Close'].cummax() - 1).min():.1%}",
                  f"{returns.max():+.2%}", f"{returns.min():+.2%}",
                  f"{(returns > 0).mean():.1%}", f"{returns.kurt():.2f}"],
    })
    st.dataframe(stats, hide_index=True)


def tab_models(ticker: str, metrics: pd.DataFrame) -> None:
    split = st.radio("Evaluation set", ["test", "validation"], horizontal=True,
                     format_func=lambda s: "Test (final, unseen)" if s == "test"
                     else "Validation (used to pick the best model)")
    data = metrics[metrics["split"] == split]
    c1, c2 = st.columns(2)
    with c1:
        show(mae_chart(data), key=f"mae-{ticker}-{split}")
    with c2:
        show(skill_chart(data), key=f"skill-{ticker}-{split}")

    table = pd.DataFrame({
        "Model": data["model"] + np.where(data["is_best"], "  ★", ""),
        "MAE": data["MAE"].map(money),
        "RMSE": data["RMSE"].map(money),
        "R²": data["R2"].map("{:.4f}".format),
        "MAPE": data["MAPE_pct"].map("{:.2f}%".format),
        "Return R²": data["Return_R2"].map("{:.4f}".format),
        "Direction": data["Direction_accuracy_pct"].map(
            lambda v: "—" if pd.isna(v) else f"{v:.1f}%"),
        "Skill vs naive": data["Skill_vs_naive_pct"].map(signed_pct),
    })
    st.dataframe(table, hide_index=True)
    st.markdown(
        '<div class="note"><b>How to read this.</b> ★ marks the model with the lowest '
        '<i>validation</i> error; the test set is only used once, at the end. Price R² is '
        'near 1 for every model, even the naive "tomorrow = today" guess, so it says little. '
        '<b>Skill vs naive</b> and <b>Return R²</b> show whether a model genuinely adds '
        'information beyond today\'s price.</div>', unsafe_allow_html=True)


def tab_predictions(ticker: str, preds: pd.DataFrame, metrics: pd.DataFrame,
                    latest: pd.DataFrame | None) -> None:
    models = list(metrics[metrics["split"] == "test"]["model"])
    best = metrics[metrics["is_best"]]["model"].iloc[0]
    chosen = st.multiselect("Models to compare", models,
                            default=[best, NAIVE] if best != NAIVE else [NAIVE])
    show(prediction_chart(preds, chosen), key=f"pred-{ticker}")
    resid_model = st.selectbox("Residuals for", models, index=models.index(best))
    show(residual_chart(preds, resid_model), key=f"resid-{ticker}-{resid_model}")

    if latest is not None and not latest.empty:
        st.markdown("#### Latest next-day forecasts (all models)")
        view = pd.DataFrame({
            "Model": latest["model"] + np.where(latest["is_best"], "  ★", ""),
            "Data as of": latest["as_of_date"],
            "Last close": latest["last_close"].map(money),
            "Forecast": latest["predicted_next_close"].map(money),
            "Implied move": latest["implied_change_pct"].map(signed_pct),
        })
        st.dataframe(view, hide_index=True)
        st.caption("Forecasts come from models refitted on all available history. Typical "
                   "day-to-day errors are shown by the test MAE above — treat any single "
                   "forecast with that uncertainty in mind.")
    st.download_button("Download test-set predictions (CSV)", preds.to_csv().encode(),
                       file_name=f"{ticker}_test_predictions.csv", mime="text/csv")


def tab_about(meta: dict) -> None:
    st.markdown(f"""
### How StockSense AI works
1. **Data** — daily prices from Yahoo Finance (`yfinance`), cached in `data/raw/`.
2. **Cleaning** — sorting, de-duplication, forward-fill of short gaps (never back-fill).
3. **Features** — lagged prices, moving averages, returns, volatility, volume change,
   RSI and MACD, all computed only from information available at each day's close.
4. **Models** — naive baseline, Linear Regression, Random Forest, Gradient Boosting and
   XGBoost (if installed), trained on a strictly chronological split
   ({meta.get('train_frac', 0.7):.0%} train / {meta.get('val_frac', 0.15):.0%} validation /
   rest test) with time-series cross-validation for tuning.
5. **Evaluation** — MAE, RMSE, R², MAPE, return R², direction accuracy and skill vs naive,
   on data the models never saw.

### Limitations
- Daily prices are close to a random walk; beating "tomorrow = today" is genuinely hard.
- No news, earnings, macro data or transaction costs are included.
- Results depend on the period tested and can change when the pipeline is re-run.

_Last pipeline run: {meta.get('generated_at', 'unknown')}._
""")
    st.markdown('<div class="note"><b>Disclaimer.</b> This is an educational machine-learning '
                'project. Nothing here is financial advice or a recommendation to trade.</div>',
                unsafe_allow_html=True)


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    tickers = available_tickers()
    ticker = sidebar(tickers)
    if ticker is None:
        empty_state()
        return

    data = load_ticker(ticker, files_version(ticker))
    if any(data[k] is None for k in ("prices", "features", "metrics", "predictions")):
        st.error(f"Some result files for {ticker} are missing. Re-run `python main.py`.")
        return

    header(ticker, data["prices"], data["meta"])
    kpi_row(data["prices"], data["features"], data["latest"], data["metrics"])

    t1, t2, t3, t4, t5 = st.tabs(["📈 Market", "📊 Returns & Risk", "🤖 Model Performance",
                                  "🎯 Predictions", "ℹ️ About"])
    with t1:
        tab_market(ticker, data["prices"])
    with t2:
        tab_risk(ticker, data["prices"])
    with t3:
        tab_models(ticker, data["metrics"])
    with t4:
        tab_predictions(ticker, data["predictions"], data["metrics"], data["latest"])
    with t5:
        tab_about(data["meta"])


main()
