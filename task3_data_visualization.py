"""
CodeAlpha Internship — Task 3: Data Visualization
Input   : quotes_sentiment.csv  (produced by task4_sentiment_analysis.py)
Output  : 5 static PNG charts + dashboard.html (interactive Plotly)
Repo    : CodeAlpha_DataVisualization
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from collections import Counter

# ─── paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV   = os.path.join(SCRIPT_DIR, "..", "Task_4", "quotes_sentiment.csv")
OUT_DIR     = os.path.join(SCRIPT_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ─── load data ────────────────────────────────────────────────────────────────
df = pd.read_csv(INPUT_CSV)
print(f"Loaded {len(df)} rows for visualization.\n")

# ─── colour palette ───────────────────────────────────────────────────────────
PALETTE = {"Positive": "#4CAF50", "Neutral": "#FFC107", "Negative": "#F44336"}
SNS_THEME = {"style": "whitegrid", "palette": "muted"}
sns.set_theme(**SNS_THEME)

# ══════════════════════════════════════════════════════════════════════════════
# CHART 1 — Sentiment Pie / Donut chart
# ══════════════════════════════════════════════════════════════════════════════
counts = df["sentiment"].value_counts()
colors = [PALETTE[l] for l in counts.index]

fig, ax = plt.subplots(figsize=(6, 6))
wedges, texts, autotexts = ax.pie(
    counts.values,
    labels=counts.index,
    colors=colors,
    autopct="%1.1f%%",
    startangle=90,
    wedgeprops={"width": 0.55, "edgecolor": "white", "linewidth": 2},
    pctdistance=0.75,
)
for at in autotexts:
    at.set_fontsize(11)
    at.set_fontweight("bold")
ax.set_title(f"Sentiment breakdown of {len(df)} quotes\n(VADER NLP analysis)", fontsize=13, pad=20)
path = os.path.join(OUT_DIR, "chart1_sentiment_donut.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[OK] Chart 1 saved -> {path}")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 2 — Top 10 most quoted authors (horizontal bar)
# ══════════════════════════════════════════════════════════════════════════════
top10 = df["author"].value_counts().head(10).sort_values()

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(top10.index, top10.values,
               color=sns.color_palette("Blues_d", len(top10)),
               edgecolor="white")
for bar, val in zip(bars, top10.values):
    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
            str(val), va="center", fontsize=10)
ax.set_title("Top 10 authors by quote count", fontsize=13, pad=12)
ax.set_xlabel("Number of quotes", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
path = os.path.join(OUT_DIR, "chart2_top_authors.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[OK] Chart 2 saved -> {path}")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 3 — Top 15 tags (bar chart)
# ══════════════════════════════════════════════════════════════════════════════
all_tags = []
for tags_str in df["tags"].dropna():
    all_tags.extend([t.strip() for t in str(tags_str).split(",")])

tag_counts = Counter(all_tags)
top_tags = pd.DataFrame(tag_counts.most_common(15), columns=["tag", "count"])

fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=top_tags, x="tag", y="count",
            palette="viridis", ax=ax)
ax.set_title("Top 15 most common quote tags", fontsize=13, pad=12)
ax.set_xlabel("Tag", fontsize=11)
ax.set_ylabel("Frequency", fontsize=11)
ax.tick_params(axis="x", rotation=40)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
path = os.path.join(OUT_DIR, "chart3_top_tags.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[OK] Chart 3 saved -> {path}")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 4 — Compound score by sentiment (box plot)
# ══════════════════════════════════════════════════════════════════════════════
order = ["Positive", "Neutral", "Negative"]
fig, ax = plt.subplots(figsize=(7, 5))
sns.boxplot(
    data=df, x="sentiment", y="compound",
    order=order,
    palette=PALETTE,
    width=0.4, linewidth=1.2,
    ax=ax,
)
sns.stripplot(
    data=df, x="sentiment", y="compound",
    order=order,
    color="white", size=3, jitter=True,
    alpha=0.6, ax=ax,
)
ax.set_title("VADER compound score distribution by sentiment", fontsize=13, pad=12)
ax.set_xlabel("Sentiment class", fontsize=11)
ax.set_ylabel("Compound score", fontsize=11)
ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
path = os.path.join(OUT_DIR, "chart4_boxplot.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[OK] Chart 4 saved -> {path}")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 5 — Pos / Neg / Neu stacked bar per author (top 8)
# ══════════════════════════════════════════════════════════════════════════════
top8_authors = df["author"].value_counts().head(8).index.tolist()
df_top8 = df[df["author"].isin(top8_authors)]
pivot = (
    df_top8.groupby(["author", "sentiment"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0)
)

fig, ax = plt.subplots(figsize=(10, 5))
pivot.plot(kind="bar", stacked=True,
           color=["#4CAF50", "#FFC107", "#F44336"],
           edgecolor="white", linewidth=0.5,
           ax=ax)
ax.set_title("Sentiment mix per author (top 8)", fontsize=13, pad=12)
ax.set_xlabel("")
ax.set_ylabel("Quote count", fontsize=11)
ax.tick_params(axis="x", rotation=35)
ax.legend(title="Sentiment", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
path = os.path.join(OUT_DIR, "chart5_author_sentiment_stack.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[OK] Chart 5 saved -> {path}")


# ══════════════════════════════════════════════════════════════════════════════
# INTERACTIVE DASHBOARD — Plotly (exports as self-contained HTML)
# ══════════════════════════════════════════════════════════════════════════════
fig_dash = make_subplots(
    rows=2, cols=2,
    specs=[[{"type": "pie"}, {"type": "bar"}],
           [{"type": "histogram", "colspan": 2}, None]],
    subplot_titles=(
        "Sentiment breakdown",
        "Top 10 authors",
        "Compound score distribution",
        "",
    ),
)

# Donut
fig_dash.add_trace(
    go.Pie(
        labels=counts.index.tolist(),
        values=counts.values.tolist(),
        hole=0.45,
        marker_colors=list(PALETTE.values()),
        name="Sentiment",
    ),
    row=1, col=1,
)

# Authors bar
fig_dash.add_trace(
    go.Bar(
        y=top10.index.tolist(),
        x=top10.values.tolist(),
        orientation="h",
        marker_color="#5C6BC0",
        name="Quotes",
    ),
    row=1, col=2,
)

# Histogram
for sentiment, grp in df.groupby("sentiment"):
    fig_dash.add_trace(
        go.Histogram(
            x=grp["compound"],
            name=sentiment,
            marker_color=PALETTE[sentiment],
            opacity=0.75,
            nbinsx=15,
        ),
        row=2, col=1,
    )

fig_dash.update_layout(
    title_text="Quotes Sentiment Analysis -- Interactive Dashboard",
    title_font_size=16,
    height=700,
    template="plotly_white",
    barmode="overlay",
    showlegend=True,
)

html_path = os.path.join(OUT_DIR, "dashboard.html")
fig_dash.write_html(html_path, include_plotlyjs=True)
print(f"[OK] Interactive dashboard saved -> {html_path}")

print("\n=== All visualizations complete! ===")
print(f"Charts saved in: {OUT_DIR}")
