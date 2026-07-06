import os
import io
import base64
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
from flask import Flask, render_template, request, jsonify
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from collections import Counter

app = Flask(__name__)
DATA_PATH = os.path.join(os.path.dirname(__file__), 'electronics.csv')

# ─── Load & encode dataset ───────────────────────────────────────────────────

def load_transactions():
    rows = []
    with open(DATA_PATH, 'r') as f:
        for line in f:
            items = [x.strip() for x in line.strip().split(',') if x.strip()]
            if items:
                rows.append(items)
    return rows

def encode_transactions(transactions):
    te = TransactionEncoder()
    te_array = te.fit_transform(transactions)
    return pd.DataFrame(te_array, columns=te.columns_)

# ─── Analysis ────────────────────────────────────────────────────────────────

def run_analysis(min_support=0.2, min_confidence=0.5, min_lift=1.0):
    transactions = load_transactions()
    df = encode_transactions(transactions)

    # Frequent itemsets
    frequent_itemsets = apriori(df, min_support=min_support, use_colnames=True)
    frequent_itemsets['length'] = frequent_itemsets['itemsets'].apply(len)

    if frequent_itemsets.empty:
        return None, None, None, None, "No frequent itemsets found. Try lowering min_support."

    # Association rules
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    rules = rules[rules['lift'] >= min_lift]
    rules = rules.sort_values('lift', ascending=False)

    # Accuracy metric: avg confidence of top rules (proxy metric)
    accuracy = round(rules['confidence'].mean() * 100, 2) if not rules.empty else 0.0

    return transactions, frequent_itemsets, rules, accuracy, None

# ─── Chart generators ────────────────────────────────────────────────────────

def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=130,
                facecolor=fig.get_facecolor())
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return encoded

DARK_BG   = '#0f1117'
CARD_BG   = '#1a1d2e'
ACCENT1   = '#f97316'   # orange
ACCENT2   = '#3b82f6'   # blue
ACCENT3   = '#10b981'   # green
TEXT_COL  = '#e2e8f0'
GRID_COL  = '#2a2d3e'


def chart_item_frequency(transactions):
    all_items = [item for t in transactions for item in t]
    freq = Counter(all_items).most_common(15)
    labels, counts = zip(*freq)

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=DARK_BG)
    ax.set_facecolor(CARD_BG)

    colors = [ACCENT1 if i % 2 == 0 else ACCENT2 for i in range(len(labels))]
    bars = ax.barh(labels[::-1], counts[::-1], color=colors[::-1],
                   edgecolor='none', height=0.65)

    for bar, count in zip(bars, counts[::-1]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                str(count), va='center', ha='left', color=TEXT_COL,
                fontsize=9, fontweight='bold')

    ax.set_xlabel('Frequency', color=TEXT_COL, fontsize=10)
    ax.set_title('Top 15 Most Frequent Items', color=TEXT_COL,
                 fontsize=13, fontweight='bold', pad=14)
    ax.tick_params(colors=TEXT_COL, labelsize=9)
    ax.spines[:].set_visible(False)
    ax.xaxis.grid(True, color=GRID_COL, linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig_to_b64(fig)


def chart_support_confidence(rules):
    if rules.empty:
        return None

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=DARK_BG)
    ax.set_facecolor(CARD_BG)

    sc = ax.scatter(rules['support'], rules['confidence'],
                    c=rules['lift'], cmap='plasma',
                    s=rules['lift'] * 60, alpha=0.85,
                    edgecolors='none')

    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label('Lift', color=TEXT_COL, fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COL)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_COL)

    ax.set_xlabel('Support', color=TEXT_COL, fontsize=10)
    ax.set_ylabel('Confidence', color=TEXT_COL, fontsize=10)
    ax.set_title('Support vs Confidence (size = Lift)', color=TEXT_COL,
                 fontsize=13, fontweight='bold', pad=14)
    ax.tick_params(colors=TEXT_COL, labelsize=9)
    ax.spines[:].set_color(GRID_COL)
    ax.xaxis.grid(True, color=GRID_COL, linewidth=0.5)
    ax.yaxis.grid(True, color=GRID_COL, linewidth=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig_to_b64(fig)


def chart_top_rules_lift(rules):
    if rules.empty:
        return None

    top = rules.head(10).copy()
    top['rule'] = (top['antecedents'].apply(lambda x: ', '.join(list(x))) +
                   '  →  ' +
                   top['consequents'].apply(lambda x: ', '.join(list(x))))

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=DARK_BG)
    ax.set_facecolor(CARD_BG)

    palette = [ACCENT3 if v >= top['lift'].median() else ACCENT1
               for v in top['lift']]
    bars = ax.barh(top['rule'][::-1], top['lift'][::-1],
                   color=palette[::-1], edgecolor='none', height=0.6)

    for bar, val in zip(bars, top['lift'][::-1]):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                f'{val:.2f}', va='center', ha='left', color=TEXT_COL,
                fontsize=8.5, fontweight='bold')

    ax.set_xlabel('Lift', color=TEXT_COL, fontsize=10)
    ax.set_title('Top 10 Rules by Lift', color=TEXT_COL,
                 fontsize=13, fontweight='bold', pad=14)
    ax.tick_params(colors=TEXT_COL, labelsize=8)
    ax.spines[:].set_visible(False)
    ax.xaxis.grid(True, color=GRID_COL, linewidth=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig_to_b64(fig)


def chart_heatmap(rules):
    if rules.empty:
        return None

    rules2 = rules.head(20).copy()
    rules2['ant'] = rules2['antecedents'].apply(lambda x: ', '.join(sorted(x)))
    rules2['con'] = rules2['consequents'].apply(lambda x: ', '.join(sorted(x)))

    pivot = rules2.pivot_table(index='ant', columns='con',
                               values='lift', aggfunc='mean')

    fig, ax = plt.subplots(figsize=(9, 6), facecolor=DARK_BG)
    ax.set_facecolor(CARD_BG)

    sns.heatmap(pivot, ax=ax, cmap='magma', linewidths=0.4,
                linecolor=DARK_BG, annot=True, fmt='.2f',
                annot_kws={'size': 8, 'color': TEXT_COL},
                cbar_kws={'label': 'Lift'})

    ax.set_title('Lift Heatmap (Antecedent → Consequent)',
                 color=TEXT_COL, fontsize=13, fontweight='bold', pad=14)
    ax.tick_params(colors=TEXT_COL, labelsize=8)
    ax.set_xlabel('Consequent', color=TEXT_COL)
    ax.set_ylabel('Antecedent', color=TEXT_COL)

    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.label.set_color(TEXT_COL)
    cbar.ax.tick_params(colors=TEXT_COL)
    fig.tight_layout()
    return fig_to_b64(fig)


def chart_accuracy_gauge(accuracy):
    fig, ax = plt.subplots(figsize=(5, 3), facecolor=DARK_BG,
                           subplot_kw={'aspect': 'equal'})
    ax.set_facecolor(DARK_BG)
    ax.axis('off')

    theta = np.linspace(np.pi, 0, 300)
    r_outer, r_inner = 1.0, 0.65

    # Background arc
    ax.fill_between(np.cos(theta), r_inner * np.sin(theta), r_outer * np.sin(theta),
                    color=GRID_COL, zorder=1)

    # Value arc
    frac = accuracy / 100
    theta_val = np.linspace(np.pi, np.pi - frac * np.pi, 300)
    color = ACCENT3 if accuracy >= 70 else (ACCENT1 if accuracy >= 50 else '#ef4444')
    ax.fill_between(np.cos(theta_val),
                    r_inner * np.sin(theta_val),
                    r_outer * np.sin(theta_val),
                    color=color, zorder=2)

    ax.text(0, 0.15, f'{accuracy:.1f}%', ha='center', va='center',
            color=TEXT_COL, fontsize=22, fontweight='bold')
    ax.text(0, -0.12, 'Avg Confidence', ha='center', va='center',
            color='#94a3b8', fontsize=9)

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.3, 1.1)
    fig.tight_layout()
    return fig_to_b64(fig)

# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    min_support    = float(data.get('min_support', 0.2))
    min_confidence = float(data.get('min_confidence', 0.5))
    min_lift       = float(data.get('min_lift', 1.0))

    transactions, frequent_itemsets, rules, accuracy, error = run_analysis(
        min_support, min_confidence, min_lift)

    if error:
        return jsonify({'error': error})

    # Build charts
    charts = {
        'item_frequency':    chart_item_frequency(transactions),
        'support_confidence': chart_support_confidence(rules),
        'top_rules_lift':    chart_top_rules_lift(rules),
        'heatmap':           chart_heatmap(rules),
        'gauge':             chart_accuracy_gauge(accuracy),
    }

    # Rules table (top 20)
    rules_out = []
    for _, row in rules.head(20).iterrows():
        rules_out.append({
            'antecedents': ', '.join(list(row['antecedents'])),
            'consequents': ', '.join(list(row['consequents'])),
            'support':     round(row['support'], 4),
            'confidence':  round(row['confidence'], 4),
            'lift':        round(row['lift'], 4),
        })

    # Stats
    stats = {
        'total_transactions': len(transactions),
        'unique_items':       len(set(i for t in transactions for i in t)),
        'frequent_itemsets':  len(frequent_itemsets),
        'total_rules':        len(rules),
        'accuracy':           accuracy,
    }

    return jsonify({'charts': charts, 'rules': rules_out, 'stats': stats})


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    cart = [x.strip().lower() for x in data.get('cart', [])]

    _, _, rules, _, error = run_analysis(0.1, 0.3, 1.0)
    if error or rules is None:
        return jsonify({'recommendations': []})

    cart_set = frozenset(cart)
    recs = {}
    for _, row in rules.iterrows():
        ant = set(row['antecedents'])
        if ant.issubset(cart_set):
            for item in row['consequents']:
                if item not in cart_set:
                    if item not in recs or recs[item]['confidence'] < row['confidence']:
                        recs[item] = {
                            'item':       item,
                            'confidence': round(float(row['confidence']) * 100, 1),
                            'lift':       round(float(row['lift']), 2),
                        }

    sorted_recs = sorted(recs.values(), key=lambda x: -x['confidence'])[:6]
    return jsonify({'recommendations': sorted_recs})


if __name__ == '__main__':
    app.run(debug=True, port=5000)