import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import os
import warnings
warnings.filterwarnings('ignore')

# ── Color Palette ──────────────────────────────────────────────────────────────
FRAUD_COLOR  = '#ff4757'
LEGIT_COLOR  = '#2ed573'
ACCENT_COLOR = '#5352ed'
WARN_COLOR   = '#ffa502'
BG_DARK      = '#0d0d1a'
BG_CARD      = '#16213e'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.facecolor': '#1a1a2e',
    'figure.facecolor': BG_DARK,
    'text.color': 'white',
    'axes.labelcolor': '#ccccee',
    'xtick.color': '#aaaacc',
    'ytick.color': '#aaaacc',
    'axes.edgecolor': '#333355',
    'grid.color': '#2a2a4a',
    'grid.alpha': 0.5,
})

# ── 1. Load & Preprocess ───────────────────────────────────────────────────────
def load_data(path='data/banking_transactions.csv'):
    df = pd.read_csv(path)
    df['transaction_date'] = pd.to_datetime(df['transaction_date'])
    day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    df['day_of_week'] = pd.Categorical(df['day_of_week'], categories=day_order, ordered=True)
    return df

# ── 2. Anomaly Detection (Z-Score) ─────────────────────────────────────────────
def detect_anomalies(df):
    mu, sigma = df['amount'].mean(), df['amount'].std()
    threshold = mu + 3 * sigma
    df = df.copy()
    df['is_anomaly'] = (df['amount'] > threshold).astype(int)
    return df, threshold

# ── 3. Build Dashboard ─────────────────────────────────────────────────────────
def build_dashboard(df, threshold):
    fraud_df = df[df['is_fraud'] == 1]
    legit_df = df[df['is_fraud'] == 0]

    total        = len(df)
    fraud_count  = len(fraud_df)
    legit_count  = len(legit_df)
    fraud_rate   = fraud_count / total * 100
    fraud_amount = fraud_df['amount'].sum()

    fig = plt.figure(figsize=(22, 20), facecolor=BG_DARK)
    fig.suptitle('Banking Transaction Analysis - Fraud Detection Dashboard',
                 fontsize=19, fontweight='bold', color='white', y=0.985)

    gs = gridspec.GridSpec(4, 4, figure=fig,
                           hspace=0.48, wspace=0.38,
                           left=0.05, right=0.97, top=0.95, bottom=0.04)

    # ── Panel 1: KPI Cards (row 0, col 0-1) ─────────────────────────────────
    ax_kpi = fig.add_subplot(gs[0, 0:2])
    ax_kpi.set_facecolor(BG_CARD)
    ax_kpi.axis('off')
    ax_kpi.set_title('Key Performance Indicators', fontsize=10,
                     fontweight='bold', color='white', pad=8)

    kpis = [
        ('Total Transactions', f"{total:,}",                         ACCENT_COLOR),
        ('Fraud Cases',        f"{fraud_count:,}",                   FRAUD_COLOR),
        ('Fraud Rate',         f"{fraud_rate:.2f}%",                 WARN_COLOR),
        ('Total Fraud Amount', f"Rs.{fraud_amount/1e6:.2f}M",        FRAUD_COLOR),
        ('Avg Fraud Amount',   f"Rs.{fraud_df['amount'].mean():,.0f}", WARN_COLOR),
        ('Safe Transactions',  f"{legit_count:,}",                   LEGIT_COLOR),
    ]
    for idx, (label, value, color) in enumerate(kpis):
        col = idx % 3
        row = idx // 3
        x = col * 0.338 + 0.01
        y = 0.72 - row * 0.44
        ax_kpi.add_patch(FancyBboxPatch(
            (x, y - 0.02), 0.30, 0.36,
            boxstyle="round,pad=0.02",
            facecolor='#0f0f22', edgecolor=color, linewidth=1.8,
            transform=ax_kpi.transAxes
        ))
        ax_kpi.text(x + 0.15, y + 0.20, value, ha='center', va='center',
                    fontsize=14, fontweight='bold', color=color,
                    transform=ax_kpi.transAxes)
        ax_kpi.text(x + 0.15, y + 0.06, label, ha='center', va='center',
                    fontsize=7.5, color='#9999bb', transform=ax_kpi.transAxes)

    # ── Panel 2: Pie - Fraud vs Legit (row 0, col 2) ────────────────────────
    ax_pie = fig.add_subplot(gs[0, 2])
    wedges, texts, autotexts = ax_pie.pie(
        [fraud_count, legit_count],
        labels=['Fraud', 'Legit'],
        colors=[FRAUD_COLOR, LEGIT_COLOR],
        autopct='%1.1f%%', startangle=90,
        wedgeprops={'edgecolor': BG_DARK, 'linewidth': 2},
        textprops={'color': 'white', 'fontsize': 9}
    )
    for at in autotexts:
        at.set_fontsize(8); at.set_fontweight('bold')
    ax_pie.set_title('Fraud vs Legit Ratio', fontsize=10,
                     fontweight='bold', color='white', pad=8)

    # ── Panel 3: Bar - Fraud Count by Transaction Type (row 0, col 3) ────────
    ax_type = fig.add_subplot(gs[0, 3])
    types = df['transaction_type'].unique()
    x = np.arange(len(types))
    w = 0.35
    ax_type.bar(x - w/2, [fraud_df['transaction_type'].value_counts().get(t,0) for t in types],
                w, color=FRAUD_COLOR, label='Fraud', alpha=0.9)
    ax_type.bar(x + w/2, [legit_df['transaction_type'].value_counts().get(t,0) for t in types],
                w, color=LEGIT_COLOR, label='Legit', alpha=0.9)
    ax_type.set_xticks(x)
    ax_type.set_xticklabels(types, rotation=30, ha='right', fontsize=7)
    ax_type.legend(fontsize=7); ax_type.grid(axis='y', alpha=0.3)
    ax_type.set_title('Fraud by Transaction Type', fontsize=10,
                      fontweight='bold', color='white', pad=8)
    ax_type.set_ylabel('Count', fontsize=8)

    # ── Panel 4: Histogram - Amount Distribution (row 1, col 0-1) ───────────
    ax_hist = fig.add_subplot(gs[1, 0:2])
    cap = df['amount'].quantile(0.99)
    bins = np.linspace(0, cap, 60)
    ax_hist.hist(legit_df['amount'].clip(upper=cap), bins=bins,
                 color=LEGIT_COLOR, alpha=0.55, label='Legit', density=True)
    ax_hist.hist(fraud_df['amount'].clip(upper=cap), bins=bins,
                 color=FRAUD_COLOR, alpha=0.70, label='Fraud', density=True)
    ax_hist.axvline(threshold, color=WARN_COLOR, linestyle='--', linewidth=1.8,
                    label=f'Anomaly Threshold (Rs.{threshold:,.0f})')
    ax_hist.set_xlabel('Transaction Amount (Rs.)', fontsize=8)
    ax_hist.set_ylabel('Density', fontsize=8)
    ax_hist.legend(fontsize=7); ax_hist.grid(alpha=0.3)
    ax_hist.set_title('Transaction Amount Distribution (Fraud vs Legit)',
                      fontsize=10, fontweight='bold', color='white', pad=8)

    # ── Panel 5: Line - Weekly Trend (row 1, col 2-3) ───────────────────────
    ax_line = fig.add_subplot(gs[1, 2:4])
    wk_fraud = fraud_df.set_index('transaction_date').resample('W').size()
    wk_legit = legit_df.set_index('transaction_date').resample('W').size()
    ax_line.plot(wk_legit.index, wk_legit.values, color=LEGIT_COLOR,
                 linewidth=1.8, label='Legit', alpha=0.85)
    ax_line.fill_between(wk_legit.index, wk_legit.values, alpha=0.12, color=LEGIT_COLOR)
    ax_line.plot(wk_fraud.index, wk_fraud.values, color=FRAUD_COLOR,
                 linewidth=2.2, label='Fraud')
    ax_line.fill_between(wk_fraud.index, wk_fraud.values, alpha=0.28, color=FRAUD_COLOR)
    ax_line.set_xlabel('Week', fontsize=8); ax_line.set_ylabel('Count', fontsize=8)
    ax_line.legend(fontsize=7); ax_line.grid(alpha=0.3)
    ax_line.set_title('Weekly Transaction Trend Over Time',
                      fontsize=10, fontweight='bold', color='white', pad=8)
    plt.setp(ax_line.xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=7)

    # ── Panel 6: Box Plot by Transaction Type (row 2, col 0) ─────────────────
    ax_box = fig.add_subplot(gs[2, 0])
    types_list = df['transaction_type'].unique().tolist()
    box_data = [df[df['transaction_type'] == t]['amount'].values for t in types_list]
    bp = ax_box.boxplot(box_data, patch_artist=True,
                        medianprops={'color': 'white', 'linewidth': 2})
    box_colors = [ACCENT_COLOR, FRAUD_COLOR, LEGIT_COLOR, WARN_COLOR, '#ff6b81']
    for patch, c in zip(bp['boxes'], box_colors):
        patch.set_facecolor(c); patch.set_alpha(0.7)
    ax_box.set_xticklabels(types_list, rotation=30, ha='right', fontsize=7)
    ax_box.set_ylabel('Amount (Rs.)', fontsize=8)
    ax_box.grid(alpha=0.3)
    ax_box.set_title('Amount Spread by Transaction Type', fontsize=10,
                     fontweight='bold', color='white', pad=8)

    # ── Panel 7: Fraud Rate by Transaction Type (row 2, col 1) ───────────────
    ax_fr = fig.add_subplot(gs[2, 1])
    fr_type = (df.groupby('transaction_type')['is_fraud'].mean() * 100).sort_values()
    bar_colors = [FRAUD_COLOR if v > fraud_rate else WARN_COLOR for v in fr_type.values]
    bars = ax_fr.barh(fr_type.index, fr_type.values, color=bar_colors, alpha=0.85)
    ax_fr.axvline(fraud_rate, color=LEGIT_COLOR, linestyle='--', linewidth=1.2,
                  label=f'Avg {fraud_rate:.1f}%')
    ax_fr.legend(fontsize=7); ax_fr.grid(alpha=0.3, axis='x')
    for bar, val in zip(bars, fr_type.values):
        ax_fr.text(val + 0.2, bar.get_y() + bar.get_height() / 2,
                   f'{val:.1f}%', va='center', fontsize=7, color='white')
    ax_fr.set_xlabel('Fraud Rate (%)', fontsize=8)
    ax_fr.set_title('Fraud Rate by Transaction Type', fontsize=10,
                    fontweight='bold', color='white', pad=8)

    # ── Panel 8: Heatmap - Fraud by Day x Hour (row 2, col 2-3) ─────────────
    ax_heat = fig.add_subplot(gs[2, 2:4])
    heat_data = fraud_df.groupby(['day_of_week', 'hour']).size().unstack(fill_value=0)
    for h in range(24):
        if h not in heat_data.columns:
            heat_data[h] = 0
    heat_data = heat_data[sorted(heat_data.columns)]
    im = ax_heat.imshow(heat_data.values, aspect='auto', cmap='YlOrRd',
                        interpolation='nearest')
    ax_heat.set_xticks(range(24)); ax_heat.set_xticklabels(range(24), fontsize=6)
    ax_heat.set_yticks(range(len(heat_data.index)))
    ax_heat.set_yticklabels(heat_data.index, fontsize=7)
    ax_heat.set_xlabel('Hour of Day', fontsize=8)
    ax_heat.set_title('Fraud Frequency Heatmap (Day x Hour)',
                      fontsize=10, fontweight='bold', color='white', pad=8)
    plt.colorbar(im, ax=ax_heat, fraction=0.03, pad=0.02).set_label('Fraud Count', color='white')

    # ── Panel 9: Top 10 High-Risk Customers (row 3, col 0-1) ─────────────────
    ax_cust = fig.add_subplot(gs[3, 0:2])
    top_cust = fraud_df['customer_id'].value_counts().head(10)
    bars_c = ax_cust.bar(top_cust.index, top_cust.values,
                         color=FRAUD_COLOR, alpha=0.85, edgecolor='#880000')
    for bar, val in zip(bars_c, top_cust.values):
        ax_cust.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08,
                     str(val), ha='center', va='bottom', fontsize=7, color=WARN_COLOR)
    ax_cust.set_xlabel('Customer ID', fontsize=8)
    ax_cust.set_ylabel('Fraud Transactions', fontsize=8)
    ax_cust.grid(alpha=0.3, axis='y')
    ax_cust.set_title('Top 10 High-Risk Customers', fontsize=10,
                      fontweight='bold', color='white', pad=8)
    plt.setp(ax_cust.xaxis.get_majorticklabels(), rotation=35, ha='right', fontsize=7)

    # ── Panel 10: Scatter - Hour vs Amount + Anomaly (row 3, col 2-3) ────────
    ax_sc = fig.add_subplot(gs[3, 2:4])
    sample = df.sample(min(1500, len(df)), random_state=42)
    s_legit   = sample[sample['is_fraud'] == 0]
    s_fraud   = sample[sample['is_fraud'] == 1]
    s_anomaly = sample[(sample['is_anomaly'] == 1) & (sample['is_fraud'] == 1)]

    np.random.seed(0)
    ax_sc.scatter(s_legit['hour'] + np.random.uniform(-0.3, 0.3, len(s_legit)),
                  s_legit['amount'], c=LEGIT_COLOR, alpha=0.25, s=8, label='Legit')
    ax_sc.scatter(s_fraud['hour'] + np.random.uniform(-0.3, 0.3, len(s_fraud)),
                  s_fraud['amount'], c=FRAUD_COLOR, alpha=0.65, s=18, label='Fraud', zorder=4)
    if len(s_anomaly) > 0:
        ax_sc.scatter(s_anomaly['hour'], s_anomaly['amount'],
                      c=WARN_COLOR, s=90, marker='*', zorder=6, label='Anomaly + Fraud')
    ax_sc.axhline(threshold, color=WARN_COLOR, linestyle='--', linewidth=1.5,
                  label=f'Threshold Rs.{threshold:,.0f}')
    ax_sc.set_xlabel('Hour of Day', fontsize=8)
    ax_sc.set_ylabel('Transaction Amount (Rs.)', fontsize=8)
    ax_sc.set_xticks(range(0, 24, 2))
    ax_sc.legend(fontsize=7, markerscale=1.3); ax_sc.grid(alpha=0.3)
    ax_sc.set_title('Hour vs Amount - Anomaly Detection',
                    fontsize=10, fontweight='bold', color='white', pad=8)

    # ── Footer ────────────────────────────────────────────────────────────────
    fig.text(0.5, 0.005,
             f'Total Transactions: {total:,}  |  Fraud Cases: {fraud_count:,}  |  '
             f'Anomaly Threshold (Mean + 3*Sigma): Rs.{threshold:,.0f}  |  '
             f'Banking Fraud Detection Dashboard - 2024',
             ha='center', fontsize=7.5, color='#555577')

    os.makedirs('output', exist_ok=True)
    out_path = os.path.join('output', 'fraud_dashboard.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight',
                facecolor=BG_DARK, edgecolor='none')
    print(f"[OK] Dashboard saved -> {out_path}")
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("[*] Loading data...")
    df = load_data()
    print(f"    {len(df):,} transactions  |  {df['is_fraud'].sum()} fraud cases")

    print("[*] Running anomaly detection (Z-Score: Mean + 3*Sigma)...")
    df, threshold = detect_anomalies(df)
    print(f"    Threshold: Rs.{threshold:,.2f}  |  {df['is_anomaly'].sum()} anomalies flagged")

    print("[*] Building 10-panel dashboard...")
    build_dashboard(df, threshold)
    print("[DONE] All done! Open output/fraud_dashboard.png to view your dashboard.")
