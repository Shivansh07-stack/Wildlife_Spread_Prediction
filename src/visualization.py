"""
Wildfire Spread Predictor — Visualization Module
=================================================
Generates publication-quality plots for:
  1. Data overview (geographic map, class balance, feature distributions)
  2. Model performance (ROC curves, PR curves, confusion matrices)
  3. Feature importance comparison across models
  4. Fire spread probability heatmap (geographic)
  5. Learning curves
  6. Full summary dashboard figure
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # non-interactive backend for script execution
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from pathlib import Path

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Style Configuration
# ---------------------------------------------------------------------------
PALETTE   = {
    "fire":      "#FF4500",    # OrangeRed — active fire
    "no_fire":   "#1E90FF",    # DodgerBlue — no spread
    "bg":        "#0D1117",    # GitHub dark
    "grid":      "#21262D",
    "text":      "#C9D1D9",
    "accent":    "#F0A500",
    "rf":        "#4CAF50",   # Green — Random Forest
    "xgb":       "#FF6B6B",   # Red-ish — XGBoost
    "lgb":       "#8B5CF6",   # Purple — LightGBM
    "ens":       "#F59E0B",   # Amber — Ensemble
}

MODEL_COLORS = {
    "Random Forest": PALETTE["rf"],
    "XGBoost":       PALETTE["xgb"],
    "LightGBM":      PALETTE["lgb"],
    "Ensemble":      PALETTE["ens"],
}

def _apply_dark_style():
    plt.rcParams.update({
        "figure.facecolor":  PALETTE["bg"],
        "axes.facecolor":    PALETTE["bg"],
        "axes.edgecolor":    PALETTE["grid"],
        "axes.labelcolor":   PALETTE["text"],
        "xtick.color":       PALETTE["text"],
        "ytick.color":       PALETTE["text"],
        "text.color":        PALETTE["text"],
        "grid.color":        PALETTE["grid"],
        "grid.linestyle":    "--",
        "grid.alpha":        0.6,
        "font.family":       "DejaVu Sans",
        "font.size":         10,
        "axes.titlesize":    12,
        "axes.titlepad":     10,
        "legend.facecolor":  "#161B22",
        "legend.edgecolor":  PALETTE["grid"],
    })


# ---------------------------------------------------------------------------
# 1. Data Overview Figure
# ---------------------------------------------------------------------------
def plot_data_overview(df: pd.DataFrame, save_path: str = None):
    """Figure 1 — Dataset overview: map, class balance, key distributions."""
    _apply_dark_style()
    fig = plt.figure(figsize=(20, 14))
    fig.suptitle("Wildfire Spread Dataset — Overview", fontsize=18,
                 fontweight="bold", color=PALETTE["accent"], y=0.98)
    gs = GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.40)

    # (a) Geographic Fire Detection Map
    ax1 = fig.add_subplot(gs[0:2, 0:2])
    spread_1 = df[df["fire_spread"] == 1]
    spread_0 = df[df["fire_spread"] == 0]
    ax1.scatter(spread_0["longitude"], spread_0["latitude"],
                c=PALETTE["no_fire"], alpha=0.25, s=8, label="No Spread")
    sc = ax1.scatter(spread_1["longitude"], spread_1["latitude"],
                     c=spread_1["frp"], cmap="YlOrRd", alpha=0.6, s=12,
                     label="Fire Spread", vmin=0, vmax=2000)
    cbar = fig.colorbar(sc, ax=ax1, pad=0.02)
    cbar.set_label("FRP (MW)", color=PALETTE["text"])
    cbar.ax.yaxis.set_tick_params(color=PALETTE["text"])
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=PALETTE["text"])
    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")
    ax1.set_title("Fire Detection Map (NASA FIRMS-like)", pad=8)
    ax1.legend(loc="upper right", framealpha=0.8, fontsize=9)
    ax1.grid(True)

    # (b) Class Distribution
    ax2 = fig.add_subplot(gs[0, 2])
    counts = df["fire_spread"].value_counts().sort_index()
    bars   = ax2.bar(["No Spread\n(0)", "Fire Spread\n(1)"],
                     counts.values,
                     color=[PALETTE["no_fire"], PALETTE["fire"]],
                     edgecolor="white", linewidth=0.8, width=0.5)
    for bar, val in zip(bars, counts.values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                 f"{val:,}\n({val/len(df):.1%})", ha="center", va="bottom",
                 fontsize=9, color=PALETTE["text"])
    ax2.set_title("Class Distribution")
    ax2.set_ylabel("Sample Count")
    ax2.grid(axis="y")

    # (c) FRP Distribution by Class
    ax3 = fig.add_subplot(gs[0, 3])
    for cls, col, lbl in [(0, PALETTE["no_fire"], "No Spread"),
                          (1, PALETTE["fire"], "Spread")]:
        vals = df.loc[df["fire_spread"] == cls, "frp"].clip(0, 2000)
        ax3.hist(vals, bins=40, alpha=0.6, color=col, label=lbl, density=True)
    ax3.set_title("FRP Distribution")
    ax3.set_xlabel("Fire Radiative Power (MW)")
    ax3.set_ylabel("Density")
    ax3.legend(fontsize=8)
    ax3.grid(True)

    # (d) Wind Speed vs Temperature (coloured by spread)
    ax4 = fig.add_subplot(gs[1, 2])
    sc2 = ax4.scatter(df["temperature"], df["wind_speed"],
                      c=df["fire_spread"], cmap="RdBu_r",
                      alpha=0.3, s=6)
    ax4.set_xlabel("Temperature (°C)")
    ax4.set_ylabel("Wind Speed (km/h)")
    ax4.set_title("Temp vs Wind (red=spread)")
    ax4.grid(True)

    # (e) Humidity vs FRP
    ax5 = fig.add_subplot(gs[1, 3])
    ax5.scatter(df["humidity"], np.log1p(df["frp"]),
                c=df["fire_spread"], cmap="RdBu_r",
                alpha=0.3, s=6)
    ax5.set_xlabel("Humidity (%)")
    ax5.set_ylabel("log(FRP + 1)")
    ax5.set_title("Humidity vs log(FRP)")
    ax5.grid(True)

    # (f) Correlation heatmap (top 12 numeric features)
    ax6 = fig.add_subplot(gs[2, :])
    num_cols = ["frp", "temperature", "humidity", "wind_speed",
                "elevation", "slope", "ndvi", "vegetation_density",
                "fuel_moisture", "drought_index", "kbdi", "prev_fire_count",
                "fire_spread"]
    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, center=0, ax=ax6,
                square=True, annot=True, fmt=".2f", annot_kws={"size": 7},
                linewidths=0.3, cbar_kws={"shrink": 0.6})
    ax6.set_title("Feature Correlation Matrix", pad=8)
    ax6.tick_params(axis="x", rotation=35, labelsize=8)
    ax6.tick_params(axis="y", rotation=0,  labelsize=8)

    _save_or_show(fig, save_path, "data_overview")


# ---------------------------------------------------------------------------
# 2. Model Performance — ROC & PR Curves
# ---------------------------------------------------------------------------
def plot_model_performance(results: dict, save_path: str = None):
    """Figure 2 — ROC curves, PR curves, and metric comparison bar chart."""
    _apply_dark_style()
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    fig.suptitle("Model Performance Comparison", fontsize=16,
                 fontweight="bold", color=PALETTE["accent"])

    # (a) ROC Curves
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "w--", lw=1, alpha=0.4, label="Random (AUC=0.50)")
    for name, res in results.items():
        test = res.get("test", {})
        if "roc_fpr" not in test:
            continue
        fpr = test["roc_fpr"]
        tpr = test["roc_tpr"]
        auc = test["auc_roc"]
        ax.plot(fpr, tpr, color=MODEL_COLORS.get(name, "white"), lw=2.2,
                label=f"{name}  (AUC={auc:.4f})")
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="white")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True)

    # (b) Precision-Recall Curves
    ax = axes[1]
    for name, res in results.items():
        test = res.get("test", {})
        if "pr_prec" not in test:
            continue
        prec = test["pr_prec"]
        rec  = test["pr_rec"]
        ap   = test.get("avg_precision", 0)
        ax.plot(rec, prec, color=MODEL_COLORS.get(name, "white"), lw=2.2,
                label=f"{name}  (AP={ap:.4f})" if ap else name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True)

    # (c) Metric Bar Chart
    ax    = axes[2]
    metrics = ["accuracy", "auc_roc", "f1", "precision", "recall"]
    labels  = ["Accuracy", "AUC-ROC", "F1", "Precision", "Recall"]
    x       = np.arange(len(metrics))
    width   = 0.18
    models_to_plot = [n for n in results if n != "Ensemble"]

    for i, name in enumerate(models_to_plot):
        test = results[name].get("test", {})
        vals = [test.get(m, 0) for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=name,
                      color=MODEL_COLORS.get(name, "grey"), alpha=0.85,
                      edgecolor="white", linewidth=0.5)

    ax.set_xticks(x + width)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Metric Comparison")
    ax.legend(fontsize=9)
    ax.grid(axis="y")
    ax.axhline(0.5, color="white", lw=0.8, linestyle="--", alpha=0.3)

    plt.tight_layout()
    _save_or_show(fig, save_path, "model_performance")


# ---------------------------------------------------------------------------
# 3. Feature Importance
# ---------------------------------------------------------------------------
def plot_feature_importance(results: dict, top_n: int = 15, save_path: str = None):
    """Figure 3 — Feature importance for each model (horizontal bar charts)."""
    _apply_dark_style()
    model_names = [n for n in results if n != "Ensemble"
                   and results[n].get("feature_importance") is not None
                   and not results[n]["feature_importance"].empty]

    n_models = len(model_names)
    fig, axes = plt.subplots(1, n_models, figsize=(8 * n_models, 10))
    if n_models == 1:
        axes = [axes]
    fig.suptitle("Feature Importance — Top Features per Model",
                 fontsize=16, fontweight="bold", color=PALETTE["accent"])

    for ax, name in zip(axes, model_names):
        fi = results[name]["feature_importance"].head(top_n)
        colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(fi)))[::-1]

        bars = ax.barh(fi["feature"][::-1], fi["importance"][::-1],
                       color=colors[::-1], edgecolor="none", height=0.7)

        for bar, pct in zip(bars, fi["importance_pct"][::-1]):
            ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                    f"{pct:.1f}%", va="center", ha="left",
                    fontsize=8, color=PALETTE["text"])

        ax.set_title(f"{name}", fontsize=13, color=MODEL_COLORS.get(name, "white"))
        ax.set_xlabel("Importance Score")
        ax.set_xlim(0, fi["importance"].max() * 1.25)
        ax.grid(axis="x")

    plt.tight_layout()
    _save_or_show(fig, save_path, "feature_importance")


# ---------------------------------------------------------------------------
# 4. Confusion Matrices
# ---------------------------------------------------------------------------
def plot_confusion_matrices(results: dict, save_path: str = None):
    """Figure 4 — Side-by-side confusion matrices for all models."""
    _apply_dark_style()
    model_names = [n for n in results
                   if "confusion_matrix" in results[n].get("test", {})]
    n = len(model_names)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6))
    if n == 1:
        axes = [axes]
    fig.suptitle("Confusion Matrices — Test Set", fontsize=16,
                 fontweight="bold", color=PALETTE["accent"])

    for ax, name in zip(axes, model_names):
        cm   = results[name]["test"]["confusion_matrix"]
        cm_pct = cm.astype(float) / cm.sum() * 100
        # Plot normalized heatmap
        sns.heatmap(cm_pct, annot=False, cmap="RdYlGn", ax=ax,
                    vmin=0, vmax=60, cbar=True,
                    linewidths=1, linecolor=PALETTE["bg"])
        # Add text annotations
        for i in range(2):
            for j in range(2):
                ax.text(j + 0.5, i + 0.5,
                        f"{cm[i,j]:,}\n({cm_pct[i,j]:.1f}%)",
                        ha="center", va="center", fontsize=12, fontweight="bold",
                        color="black")
        ax.set_xticklabels(["No Spread", "Spread"], fontsize=10)
        ax.set_yticklabels(["No Spread", "Spread"], fontsize=10, rotation=0)
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("Actual", fontsize=11)
        ax.set_title(name, color=MODEL_COLORS.get(name, "white"), fontsize=13)

    plt.tight_layout()
    _save_or_show(fig, save_path, "confusion_matrices")


# ---------------------------------------------------------------------------
# 5. Fire Spread Probability Map
# ---------------------------------------------------------------------------
def plot_spread_probability_map(df: pd.DataFrame, model,
                                X_all: pd.DataFrame, save_path: str = None):
    """
    Figure 5 — Geographic heatmap of predicted fire spread probability.
    Creates a grid interpolation from point predictions.
    """
    _apply_dark_style()
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle("Fire Spread Probability Map", fontsize=16,
                 fontweight="bold", color=PALETTE["accent"])

    y_proba = model.predict_proba(X_all)

    # (a) Scatter probability map
    ax = axes[0]
    sc = ax.scatter(df["longitude"], df["latitude"],
                    c=y_proba, cmap="RdYlGn_r",
                    s=12, alpha=0.7, vmin=0, vmax=1)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Spread Probability", color=PALETTE["text"])
    cbar.ax.yaxis.set_tick_params(color=PALETTE["text"])
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=PALETTE["text"])
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Point Predictions — Spread Probability")
    ax.grid(True)

    # (b) Risk zone map (thresholded)
    ax = axes[1]
    risk_colors = np.where(
        y_proba >= 0.75, PALETTE["fire"],
        np.where(y_proba >= 0.5, "#FF8C00",
                 np.where(y_proba >= 0.25, "#FFD700", PALETTE["no_fire"]))
    )
    sizes = np.where(y_proba >= 0.75, 20, np.where(y_proba >= 0.5, 12, 6))

    ax.scatter(df["longitude"], df["latitude"],
               c=risk_colors, s=sizes, alpha=0.7)

    # Legend
    patches = [
        mpatches.Patch(color=PALETTE["fire"],  label="High Risk  (≥0.75)"),
        mpatches.Patch(color="#FF8C00",         label="Medium Risk (0.50–0.75)"),
        mpatches.Patch(color="#FFD700",         label="Low Risk   (0.25–0.50)"),
        mpatches.Patch(color=PALETTE["no_fire"],label="Minimal    (<0.25)"),
    ]
    ax.legend(handles=patches, loc="upper right", fontsize=9)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Fire Risk Zones")
    ax.grid(True)

    plt.tight_layout()
    _save_or_show(fig, save_path, "spread_probability_map")


# ---------------------------------------------------------------------------
# 6. CV Score Comparison
# ---------------------------------------------------------------------------
def plot_cv_summary(results: dict, save_path: str = None):
    """Figure 6 — Cross-validation metric summary with error bars."""
    _apply_dark_style()
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("5-Fold Cross-Validation Results",
                 fontsize=16, fontweight="bold", color=PALETTE["accent"])

    metrics = [
        ("auc_mean",   "auc_std",   "AUC-ROC"),
        ("f1_mean",    "f1_std",    "F1 Score"),
        ("acc_mean",   "acc_std",   "Accuracy"),
    ]

    model_names = [n for n in results if "cv" in results[n]]

    for ax, (mean_key, std_key, label) in zip(axes, metrics):
        means = [results[n]["cv"][mean_key] for n in model_names]
        stds  = [results[n]["cv"][std_key]  for n in model_names]
        colors = [MODEL_COLORS.get(n, "grey") for n in model_names]

        bars = ax.bar(model_names, means, color=colors, alpha=0.85,
                      edgecolor="white", linewidth=0.8, yerr=stds,
                      capsize=6, error_kw={"elinewidth": 2, "ecolor": "white"})

        for bar, m, s in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + s + 0.005,
                    f"{m:.4f}\n±{s:.4f}",
                    ha="center", va="bottom", fontsize=9, color=PALETTE["text"])

        ax.set_title(f"CV {label}")
        ax.set_ylabel("Score")
        ax.set_ylim(max(0, min(means) - 0.15), min(1, max(means) + 0.15))
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y")

    plt.tight_layout()
    _save_or_show(fig, save_path, "cv_summary")


# ---------------------------------------------------------------------------
# 7. Feature Distribution by Spread
# ---------------------------------------------------------------------------
def plot_feature_distributions(df: pd.DataFrame, save_path: str = None):
    """Figure 7 — Key feature distributions split by fire spread class."""
    _apply_dark_style()
    features = [
        ("frp",               "Fire Radiative Power (MW)"),
        ("temperature",       "Temperature (°C)"),
        ("humidity",          "Humidity (%)"),
        ("wind_speed",        "Wind Speed (km/h)"),
        ("vegetation_density","Vegetation Density"),
        ("drought_index",     "Drought Index (PDSI)"),
        ("elevation",         "Elevation (m)"),
        ("fuel_moisture",     "Fuel Moisture (%)"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    fig.suptitle("Feature Distributions — Fire Spread vs No Spread",
                 fontsize=16, fontweight="bold", color=PALETTE["accent"])

    for ax, (feat, label) in zip(axes, features):
        for cls, col, lbl in [(0, PALETTE["no_fire"], "No Spread"),
                              (1, PALETTE["fire"], "Spread")]:
            vals = df.loc[df["fire_spread"] == cls, feat]
            if feat == "frp":
                vals = vals.clip(0, 2000)
            ax.hist(vals, bins=45, alpha=0.55, color=col, label=lbl,
                    density=True, edgecolor="none")

        ax.set_title(label, fontsize=10)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(True)

    plt.tight_layout()
    _save_or_show(fig, save_path, "feature_distributions")


# ---------------------------------------------------------------------------
# 8. Summary Dashboard (all key plots in one figure)
# ---------------------------------------------------------------------------
def plot_summary_dashboard(df: pd.DataFrame, results: dict, save_path: str = None):
    """Figure 8 — Compact dashboard combining all key insights."""
    _apply_dark_style()
    fig = plt.figure(figsize=(24, 16))
    fig.patch.set_facecolor(PALETTE["bg"])
    fig.suptitle(
        "🔥  WILDFIRE SPREAD PREDICTION — RESULTS DASHBOARD",
        fontsize=20, fontweight="bold", color=PALETTE["accent"], y=0.99
    )

    gs = GridSpec(3, 4, figure=fig, hspace=0.50, wspace=0.42)

    # --- Row 0: Map + Class balance + FRP dist ---
    ax_map = fig.add_subplot(gs[0, 0:2])
    spread_1 = df[df["fire_spread"] == 1]
    spread_0 = df[df["fire_spread"] == 0]
    ax_map.scatter(spread_0["longitude"], spread_0["latitude"],
                   c=PALETTE["no_fire"], alpha=0.2, s=5, label="No Spread")
    sc = ax_map.scatter(spread_1["longitude"], spread_1["latitude"],
                        c=spread_1["frp"], cmap="YlOrRd", alpha=0.65, s=8,
                        vmin=0, vmax=2000)
    fig.colorbar(sc, ax=ax_map, label="FRP (MW)", pad=0.02)
    ax_map.set_title("Fire Detection Map")
    ax_map.set_xlabel("Longitude")
    ax_map.set_ylabel("Latitude")
    ax_map.grid(True)

    ax_cls = fig.add_subplot(gs[0, 2])
    cnts   = df["fire_spread"].value_counts().sort_index()
    ax_cls.pie(cnts.values, labels=["No Spread", "Spread"],
               colors=[PALETTE["no_fire"], PALETTE["fire"]],
               autopct="%1.1f%%", startangle=90,
               textprops={"color": PALETTE["text"]})
    ax_cls.set_title("Class Balance")

    ax_frp = fig.add_subplot(gs[0, 3])
    for cls, col, lbl in [(0, PALETTE["no_fire"], "No Spread"),
                          (1, PALETTE["fire"], "Spread")]:
        ax_frp.hist(df.loc[df["fire_spread"]==cls, "frp"].clip(0, 2000),
                    bins=40, alpha=0.6, color=col, label=lbl, density=True)
    ax_frp.set_title("FRP by Class")
    ax_frp.set_xlabel("FRP (MW)")
    ax_frp.legend(fontsize=8)
    ax_frp.grid(True)

    # --- Row 1: ROC + PR + Metrics ---
    ax_roc = fig.add_subplot(gs[1, 0])
    ax_roc.plot([0, 1], [0, 1], "w--", lw=1, alpha=0.4)
    for name, res in results.items():
        test = res.get("test", {})
        if "roc_fpr" not in test:
            continue
        ax_roc.plot(test["roc_fpr"], test["roc_tpr"],
                    color=MODEL_COLORS.get(name, "white"), lw=2,
                    label=f"{name[:10]} ({test['auc_roc']:.3f})")
    ax_roc.set_title("ROC Curves")
    ax_roc.set_xlabel("FPR")
    ax_roc.set_ylabel("TPR")
    ax_roc.legend(fontsize=7)
    ax_roc.grid(True)

    ax_pr = fig.add_subplot(gs[1, 1])
    for name, res in results.items():
        test = res.get("test", {})
        if "pr_prec" not in test:
            continue
        ax_pr.plot(test["pr_rec"], test["pr_prec"],
                   color=MODEL_COLORS.get(name, "white"), lw=2, label=name[:10])
    ax_pr.set_title("PR Curves")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(fontsize=7)
    ax_pr.grid(True)

    ax_bar = fig.add_subplot(gs[1, 2:4])
    metric_keys = ["accuracy", "auc_roc", "f1", "precision", "recall"]
    xlabels = ["Accuracy", "AUC-ROC", "F1", "Precision", "Recall"]
    x   = np.arange(len(metric_keys))
    w   = 0.20
    mdl_list = [n for n in results if n != "Ensemble"]
    for i, name in enumerate(mdl_list):
        test = results[name].get("test", {})
        vals = [test.get(k, 0) for k in metric_keys]
        ax_bar.bar(x + i * w, vals, w, label=name,
                   color=MODEL_COLORS.get(name, "grey"), alpha=0.85)
    ax_bar.set_xticks(x + w)
    ax_bar.set_xticklabels(xlabels, fontsize=9)
    ax_bar.set_ylim(0, 1.1)
    ax_bar.set_title("Model Metrics Comparison")
    ax_bar.legend(fontsize=9)
    ax_bar.grid(axis="y")

    # --- Row 2: Feature Importances ---
    for col_idx, name in enumerate(mdl_list):
        ax_fi = fig.add_subplot(gs[2, col_idx])
        fi = results[name].get("feature_importance")
        if fi is None or fi.empty:
            continue
        top10 = fi.head(10)
        colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(top10)))[::-1]
        ax_fi.barh(top10["feature"][::-1], top10["importance"][::-1],
                   color=colors[::-1], height=0.7)
        ax_fi.set_title(f"{name}\nFeature Importance", fontsize=9,
                        color=MODEL_COLORS.get(name, "white"))
        ax_fi.set_xlabel("Importance", fontsize=8)
        ax_fi.tick_params(labelsize=7)
        ax_fi.grid(axis="x")

    _save_or_show(fig, save_path, "summary_dashboard")


# ---------------------------------------------------------------------------
# Internal Helper
# ---------------------------------------------------------------------------
def _save_or_show(fig, save_path, default_name):
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=PALETTE["bg"])
        print(f"  [Plot] Saved → {save_path}")
    else:
        plt.show()
    plt.close(fig)
