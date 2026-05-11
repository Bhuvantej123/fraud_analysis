import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import os
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Banking Fraud Detection Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp { background: #0d0d1a; }

    section[data-testid="stSidebar"] {
        background: #16213e !important;
        border-right: 1px solid #2a2a5a;
    }
    section[data-testid="stSidebar"] * { color: #ccccee !important; }

    .kpi-card {
        background: linear-gradient(135deg, #16213e, #1a1a3e);
        border-radius: 14px;
        padding: 20px 16px;
        text-align: center;
        border: 1px solid;
        margin-bottom: 6px;
        transition: transform 0.2s;
    }
    .kpi-card:hover { transform: translateY(-3px); }
    .kpi-value { font-size: 1.9rem; font-weight: 700; margin: 0; }
    .kpi-label { font-size: 0.78rem; color: #9999bb; margin: 4px 0 0; letter-spacing: 0.5px; }

    .section-header {
        color: #aaaadd;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin: 18px 0 8px;
        padding-bottom: 4px;
        border-bottom: 1px solid #2a2a5a;
    }

    div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

    .stDataFrame thead tr th {
        background: #1a1a3e !important;
        color: #ccccee !important;
    }
</style>
""", unsafe_allow_html=True)

# ── Colors ─────────────────────────────────────────────────────────────────────
FRAUD_COLOR  = '#ff4757'
LEGIT_COLOR  = '#2ed573'
ACCENT_COLOR = '#5352ed'
WARN_COLOR   = '#ffa502'
BG_DARK      = '#0d0d1a'
BG_CARD      = '#1a1a2e'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.facecolor': BG_CARD,
    'figure.facecolor': BG_DARK,
    'text.color': 'white',
    'axes.labelcolor': '#ccccee',
    'xtick.color': '#aaaacc',
    'ytick.color': '#aaaacc',
    'axes.edgecolor': '#333355',
    'grid.color': '#2a2a4a',
    'grid.alpha': 0.5,
})

# ── Data Loading ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    path = 'data/banking_transactions.csv'
    if not os.path.exists(path):
        st.error("Dataset not found. Please run generate_dataset.py first.")
        st.stop()
    df = pd.read_csv(path)
    df['transaction_date'] = pd.to_datetime(df['transaction_date'])
    day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    df['day_of_week'] = pd.Categorical(df['day_of_week'], categories=day_order, ordered=True)
    return df

def detect_anomalies(df):
    mu, sigma = df['amount'].mean(), df['amount'].std()
    threshold = mu + 3 * sigma
    df = df.copy()
    df['is_anomaly'] = (df['amount'] > threshold).astype(int)
    return df, threshold

# ── Sidebar ────────────────────────────────────────────────────────────────────
def render_sidebar(df):
    st.sidebar.markdown("## 🏦 Fraud Dashboard")
    st.sidebar.markdown("---")

    st.sidebar.markdown("### Filters")

    # Date range
    min_date = df['transaction_date'].min().date()
    max_date = df['transaction_date'].max().date()
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    # Transaction type
    all_types = ['All'] + sorted(df['transaction_type'].unique().tolist())
    sel_type = st.sidebar.multiselect(
        "Transaction Type",
        options=df['transaction_type'].unique().tolist(),
        default=df['transaction_type'].unique().tolist()
    )

    # Amount range
    amt_min, amt_max = float(df['amount'].min()), float(df['amount'].max())
    amt_range = st.sidebar.slider(
        "Amount Range (Rs.)",
        min_value=amt_min, max_value=amt_max,
        value=(amt_min, min(amt_max, 100000.0)),
        step=500.0
    )

    # Show only fraud
    only_fraud = st.sidebar.checkbox("Show Only Fraud Transactions", value=False)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.info(
        "This dashboard analyzes banking transactions to detect fraudulent activity "
        "using statistical methods (Z-Score anomaly detection) and visual pattern analysis."
    )

    return date_range, sel_type, amt_range, only_fraud

# ── Apply Filters ──────────────────────────────────────────────────────────────
def apply_filters(df, date_range, sel_type, amt_range, only_fraud):
    filtered = df.copy()
    if len(date_range) == 2:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        filtered = filtered[(filtered['transaction_date'] >= start) &
                            (filtered['transaction_date'] <= end)]
    if sel_type:
        filtered = filtered[filtered['transaction_type'].isin(sel_type)]
    filtered = filtered[(filtered['amount'] >= amt_range[0]) &
                        (filtered['amount'] <= amt_range[1])]
    if only_fraud:
        filtered = filtered[filtered['is_fraud'] == 1]
    return filtered

# ── KPI Cards ──────────────────────────────────────────────────────────────────
def render_kpis(df, threshold):
    fraud_df   = df[df['is_fraud'] == 1]
    total      = len(df)
    fraud_cnt  = len(fraud_df)
    fraud_rate = fraud_cnt / total * 100 if total > 0 else 0
    fraud_amt  = fraud_df['amount'].sum()
    avg_fraud  = fraud_df['amount'].mean() if fraud_cnt > 0 else 0
    anomalies  = df['is_anomaly'].sum()

    kpis = [
        ("Total Transactions", f"{total:,}",              "#5352ed", "📋"),
        ("Fraud Cases",        f"{fraud_cnt:,}",          "#ff4757", "🚨"),
        ("Fraud Rate",         f"{fraud_rate:.2f}%",      "#ffa502", "📊"),
        ("Total Fraud Amount", f"Rs.{fraud_amt/1e6:.2f}M","#ff4757", "💸"),
        ("Avg Fraud Amount",   f"Rs.{avg_fraud:,.0f}",    "#ffa502", "📉"),
        ("Anomalies Flagged",  f"{anomalies:,}",          "#eccc68", "⚠️"),
    ]
    cols = st.columns(6)
    for col, (label, value, color, icon) in zip(cols, kpis):
        with col:
            st.markdown(f"""
            <div class="kpi-card" style="border-color: {color}33;">
                <div style="font-size:1.5rem">{icon}</div>
                <p class="kpi-value" style="color:{color}">{value}</p>
                <p class="kpi-label">{label}</p>
            </div>
            """, unsafe_allow_html=True)

# ── Chart helpers ──────────────────────────────────────────────────────────────
def styled_fig(w=8, h=4):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=BG_DARK)
    ax.set_facecolor(BG_CARD)
    return fig, ax

def show(fig):
    st.pyplot(fig, width='stretch')
    plt.close(fig)

# ── Charts ─────────────────────────────────────────────────────────────────────
def chart_pie(df):
    fraud_cnt = df['is_fraud'].sum()
    legit_cnt = len(df) - fraud_cnt
    fig, ax = styled_fig(5, 4)
    wedges, texts, autotexts = ax.pie(
        [fraud_cnt, legit_cnt], labels=['Fraud', 'Legit'],
        colors=[FRAUD_COLOR, LEGIT_COLOR], autopct='%1.1f%%', startangle=90,
        wedgeprops={'edgecolor': BG_DARK, 'linewidth': 2},
        textprops={'color': 'white', 'fontsize': 10}
    )
    for at in autotexts: at.set_fontweight('bold')
    ax.set_title('Fraud vs Legit Ratio', color='white', fontweight='bold', fontsize=11)
    return fig

def chart_txn_type_bar(df):
    fraud_df = df[df['is_fraud'] == 1]
    legit_df = df[df['is_fraud'] == 0]
    types = df['transaction_type'].unique()
    x = np.arange(len(types)); w = 0.35
    fig, ax = styled_fig(7, 4)
    ax.bar(x - w/2, [fraud_df['transaction_type'].value_counts().get(t,0) for t in types],
           w, color=FRAUD_COLOR, label='Fraud', alpha=0.9)
    ax.bar(x + w/2, [legit_df['transaction_type'].value_counts().get(t,0) for t in types],
           w, color=LEGIT_COLOR, label='Legit', alpha=0.9)
    ax.set_xticks(x); ax.set_xticklabels(types, rotation=20, ha='right')
    ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3)
    ax.set_title('Fraud vs Legit by Transaction Type', color='white', fontweight='bold', fontsize=11)
    ax.set_ylabel('Count')
    return fig

def chart_histogram(df, threshold):
    fraud_df = df[df['is_fraud'] == 1]
    legit_df = df[df['is_fraud'] == 0]
    cap  = df['amount'].quantile(0.99)
    bins = np.linspace(0, cap, 60)
    fig, ax = styled_fig(9, 4)
    ax.hist(legit_df['amount'].clip(upper=cap), bins=bins,
            color=LEGIT_COLOR, alpha=0.55, label='Legit', density=True)
    ax.hist(fraud_df['amount'].clip(upper=cap), bins=bins,
            color=FRAUD_COLOR, alpha=0.70, label='Fraud', density=True)
    ax.axvline(threshold, color=WARN_COLOR, linestyle='--', linewidth=2,
               label=f'Anomaly Threshold (Rs.{threshold:,.0f})')
    ax.set_xlabel('Transaction Amount (Rs.)'); ax.set_ylabel('Density')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_title('Transaction Amount Distribution', color='white', fontweight='bold', fontsize=11)
    return fig

def chart_weekly_trend(df):
    fraud_df = df[df['is_fraud'] == 1]
    legit_df = df[df['is_fraud'] == 0]
    wk_fraud = fraud_df.set_index('transaction_date').resample('W').size()
    wk_legit = legit_df.set_index('transaction_date').resample('W').size()
    fig, ax = styled_fig(9, 4)
    ax.plot(wk_legit.index, wk_legit.values, color=LEGIT_COLOR, linewidth=2, label='Legit')
    ax.fill_between(wk_legit.index, wk_legit.values, alpha=0.15, color=LEGIT_COLOR)
    ax.plot(wk_fraud.index, wk_fraud.values, color=FRAUD_COLOR, linewidth=2.2, label='Fraud')
    ax.fill_between(wk_fraud.index, wk_fraud.values, alpha=0.3, color=FRAUD_COLOR)
    ax.set_xlabel('Week'); ax.set_ylabel('Count')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_title('Weekly Transaction Trend', color='white', fontweight='bold', fontsize=11)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right')
    return fig

def chart_boxplot(df):
    types_list = df['transaction_type'].unique().tolist()
    box_data   = [df[df['transaction_type'] == t]['amount'].values for t in types_list]
    fig, ax    = styled_fig(7, 4)
    bp = ax.boxplot(box_data, patch_artist=True,
                    medianprops={'color': 'white', 'linewidth': 2})
    box_colors = [ACCENT_COLOR, FRAUD_COLOR, LEGIT_COLOR, WARN_COLOR, '#ff6b81']
    for patch, c in zip(bp['boxes'], box_colors):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    ax.set_xticklabels(types_list, rotation=20, ha='right')
    ax.set_ylabel('Amount (Rs.)'); ax.grid(alpha=0.3)
    ax.set_title('Amount Spread by Transaction Type', color='white', fontweight='bold', fontsize=11)
    return fig

def chart_fraud_rate_bar(df):
    fraud_rate_overall = df['is_fraud'].mean() * 100
    fr_type = (df.groupby('transaction_type')['is_fraud'].mean() * 100).sort_values()
    bar_colors = [FRAUD_COLOR if v > fraud_rate_overall else WARN_COLOR for v in fr_type.values]
    fig, ax = styled_fig(7, 4)
    bars = ax.barh(fr_type.index, fr_type.values, color=bar_colors, alpha=0.85)
    ax.axvline(fraud_rate_overall, color=LEGIT_COLOR, linestyle='--', linewidth=1.5,
               label=f'Avg {fraud_rate_overall:.1f}%')
    for bar, val in zip(bars, fr_type.values):
        ax.text(val + 0.1, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=8, color='white')
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='x')
    ax.set_xlabel('Fraud Rate (%)')
    ax.set_title('Fraud Rate by Transaction Type', color='white', fontweight='bold', fontsize=11)
    return fig

def chart_heatmap(df):
    fraud_df  = df[df['is_fraud'] == 1]
    heat_data = fraud_df.groupby(['day_of_week', 'hour']).size().unstack(fill_value=0)
    for h in range(24):
        if h not in heat_data.columns:
            heat_data[h] = 0
    heat_data = heat_data[sorted(heat_data.columns)]
    fig, ax = styled_fig(12, 4)
    im = ax.imshow(heat_data.values, aspect='auto', cmap='YlOrRd', interpolation='nearest')
    ax.set_xticks(range(24)); ax.set_xticklabels(range(24), fontsize=7)
    ax.set_yticks(range(len(heat_data.index)))
    ax.set_yticklabels(heat_data.index, fontsize=8)
    ax.set_xlabel('Hour of Day')
    ax.set_title('Fraud Frequency Heatmap (Day x Hour)', color='white', fontweight='bold', fontsize=11)
    cbar = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label('Fraud Count', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
    return fig

def chart_top_customers(df):
    fraud_df = df[df['is_fraud'] == 1]
    top_cust = fraud_df['customer_id'].value_counts().head(10)
    fig, ax  = styled_fig(8, 4)
    bars = ax.bar(top_cust.index, top_cust.values, color=FRAUD_COLOR, alpha=0.85, edgecolor='#880000')
    for bar, val in zip(bars, top_cust.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                str(val), ha='center', va='bottom', fontsize=8, color=WARN_COLOR, fontweight='bold')
    ax.set_xlabel('Customer ID'); ax.set_ylabel('Fraud Transactions')
    ax.grid(alpha=0.3, axis='y')
    ax.set_title('Top 10 High-Risk Customers', color='white', fontweight='bold', fontsize=11)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=35, ha='right')
    return fig

def chart_scatter(df, threshold):
    np.random.seed(42)
    sample    = df.sample(min(1500, len(df)), random_state=42)
    s_legit   = sample[sample['is_fraud'] == 0]
    s_fraud   = sample[sample['is_fraud'] == 1]
    s_anomaly = sample[(sample['is_anomaly'] == 1) & (sample['is_fraud'] == 1)]
    fig, ax   = styled_fig(9, 4)
    ax.scatter(s_legit['hour'] + np.random.uniform(-0.3, 0.3, len(s_legit)),
               s_legit['amount'], c=LEGIT_COLOR, alpha=0.2, s=8, label='Legit')
    ax.scatter(s_fraud['hour'] + np.random.uniform(-0.3, 0.3, len(s_fraud)),
               s_fraud['amount'], c=FRAUD_COLOR, alpha=0.65, s=18, label='Fraud', zorder=4)
    if len(s_anomaly) > 0:
        ax.scatter(s_anomaly['hour'], s_anomaly['amount'],
                   c=WARN_COLOR, s=100, marker='*', zorder=6, label='Anomaly + Fraud')
    ax.axhline(threshold, color=WARN_COLOR, linestyle='--', linewidth=1.5,
               label=f'Threshold Rs.{threshold:,.0f}')
    ax.set_xlabel('Hour of Day'); ax.set_ylabel('Transaction Amount (Rs.)')
    ax.set_xticks(range(0, 24, 2))
    ax.legend(fontsize=7, markerscale=1.3); ax.grid(alpha=0.3)
    ax.set_title('Hour vs Amount — Anomaly Detection', color='white', fontweight='bold', fontsize=11)
    return fig

def chart_fraud_by_location(df):
    fraud_df = df[df['is_fraud'] == 1]
    loc_cnt  = fraud_df['location'].value_counts()
    fig, ax  = styled_fig(7, 4)
    colors   = plt.cm.Reds(np.linspace(0.4, 0.9, len(loc_cnt)))[::-1]
    bars     = ax.barh(loc_cnt.index, loc_cnt.values, color=colors)
    for bar, val in zip(bars, loc_cnt.values):
        ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                str(val), va='center', fontsize=8, color='white')
    ax.set_xlabel('Fraud Cases'); ax.grid(alpha=0.3, axis='x')
    ax.set_title('Fraud Cases by Location', color='white', fontweight='bold', fontsize=11)
    return fig

def chart_fraud_by_hour(df):
    fraud_df = df[df['is_fraud'] == 1]
    legit_df = df[df['is_fraud'] == 0]
    fraud_hr = fraud_df.groupby('hour').size()
    legit_hr = legit_df.groupby('hour').size()
    hours    = range(24)
    fig, ax  = styled_fig(9, 4)
    ax.bar(hours, [legit_hr.get(h, 0) for h in hours],
           color=LEGIT_COLOR, alpha=0.5, label='Legit')
    ax.bar(hours, [fraud_hr.get(h, 0) for h in hours],
           color=FRAUD_COLOR, alpha=0.85, label='Fraud', bottom=0)
    ax.set_xlabel('Hour of Day'); ax.set_ylabel('Count')
    ax.set_xticks(list(hours))
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='y')
    ax.set_title('Transaction Volume by Hour of Day', color='white', fontweight='bold', fontsize=11)
    return fig

# ── Main App ───────────────────────────────────────────────────────────────────
def main():
    # Header
    st.markdown("""
    <div style="text-align:center; padding: 18px 0 8px;">
        <h1 style="color:white; font-size:2.2rem; font-weight:700; margin:0;">
            🏦 Banking Transaction Analysis
        </h1>
        <p style="color:#7777aa; font-size:1rem; margin:6px 0 0;">
            Fraud Detection Dashboard &nbsp;|&nbsp; Python · Pandas · Matplotlib · Streamlit
        </p>
    </div>
    <hr style="border-color:#2a2a5a; margin: 8px 0 20px;">
    """, unsafe_allow_html=True)

    # Sidebar: Data Source Selection
    st.sidebar.markdown("## 🏦 Data Control")
    data_source = st.sidebar.radio("Data Source", ["Default Dataset", "Upload Custom CSV"], index=0)
    
    if data_source == "Default Dataset":
        try:
            df_raw = load_data()
        except Exception as e:
            st.error("Default dataset not found. Please ensure 'data/banking_transactions.csv' exists or upload a custom CSV.")
            st.stop()
    else:
        uploaded_file = st.sidebar.file_uploader("Upload Transaction CSV", type=["csv"])
        if uploaded_file:
            try:
                df_raw = pd.read_csv(uploaded_file)
                df_raw['transaction_date'] = pd.to_datetime(df_raw['transaction_date'])
                if 'day_of_week' in df_raw.columns:
                    day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
                    df_raw['day_of_week'] = pd.Categorical(df_raw['day_of_week'], categories=day_order, ordered=True)
            except Exception as e:
                st.error(f"Error parsing CSV: {e}")
                st.stop()
        else:
            st.info("Waiting for CSV upload...")
            st.stop()

    df_raw, threshold = detect_anomalies(df_raw)

    # Sidebar filters
    date_range, sel_type, amt_range, only_fraud = render_sidebar(df_raw)
    df = apply_filters(df_raw, date_range, sel_type, amt_range, only_fraud)

    if len(df) == 0:
        st.warning("No data matches your filters. Please adjust the sidebar settings.")
        return

    # ── KPIs ──
    st.markdown('<p class="section-header">Overview</p>', unsafe_allow_html=True)
    render_kpis(df, threshold)

    # ── Row 1: Pie + Txn Type Bar ──
    st.markdown('<p class="section-header">Distribution Analysis</p>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.6])
    with c1: show(chart_pie(df))
    with c2: show(chart_txn_type_bar(df))

    # ── Row 2: Histogram + Weekly Trend ──
    st.markdown('<p class="section-header">Amount & Time Patterns</p>', unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    with c3: show(chart_histogram(df, threshold))
    with c4: show(chart_weekly_trend(df))

    # ── Row 3: Hourly volume + Location ──
    st.markdown('<p class="section-header">Time & Location Insights</p>', unsafe_allow_html=True)
    c5, c6 = st.columns(2)
    with c5: show(chart_fraud_by_hour(df))
    with c6: show(chart_fraud_by_location(df))

    # ── Row 4: Heatmap (full width) ──
    st.markdown('<p class="section-header">Fraud Heatmap</p>', unsafe_allow_html=True)
    show(chart_heatmap(df))

    # ── Row 5: Box + Fraud Rate ──
    st.markdown('<p class="section-header">Transaction Type Deep Dive</p>', unsafe_allow_html=True)
    c7, c8 = st.columns(2)
    with c7: show(chart_boxplot(df))
    with c8: show(chart_fraud_rate_bar(df))

    # ── Row 6: Top Customers + Scatter ──
    st.markdown('<p class="section-header">Customer Risk & Anomaly Detection</p>', unsafe_allow_html=True)
    c9, c10 = st.columns(2)
    with c9:  show(chart_top_customers(df))
    with c10: show(chart_scatter(df, threshold))

    # ── Fraud Transaction Table ──
    st.markdown('<p class="section-header">Fraud Transaction Records</p>', unsafe_allow_html=True)
    fraud_records = df[df['is_fraud'] == 1].sort_values('amount', ascending=False)
    st.markdown(f"**{len(fraud_records):,} fraud transactions** in current filter")
    st.dataframe(
        fraud_records[['transaction_id','customer_id','transaction_date','hour',
                        'amount','transaction_type','location','is_anomaly']].reset_index(drop=True),
        width='stretch', height=300
    )

    # ── Footer ──
    st.markdown("""
    <hr style="border-color:#2a2a5a; margin-top:30px;">
    <p style="text-align:center; color:#444466; font-size:0.75rem;">
        Banking Fraud Detection Dashboard &nbsp;|&nbsp;
        Dataset: 5,000 synthetic transactions &nbsp;|&nbsp;
        Anomaly Method: Z-Score (Mean + 3&sigma;) &nbsp;|&nbsp;
        Built with Python · Pandas · Matplotlib · Streamlit
    </p>
    """, unsafe_allow_html=True)


if __name__ == '__main__':
    main()
