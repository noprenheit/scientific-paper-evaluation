import os
import pandas as pd
import matplotlib.pyplot as plt

N = 10000
INPUT_FILE = "evaluation_results_10000.csv"
OUT_DIR = "graphs_10000"

def ensure_dir():
    os.makedirs(OUT_DIR, exist_ok=True)

def savefig(name):
    ensure_dir()
    path = os.path.join(OUT_DIR, f"{name}.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print("saved:", path)

def save_df(df, filename):
    ensure_dir()
    path = os.path.join(OUT_DIR, filename)
    df.to_csv(path, index=False)
    print("saved:", path)

def fmt_n(n):
    return f"{int(n):,}".replace(",", " ")

def titled(base, n_value):
    return f"{base} (n={fmt_n(n_value)})"

def add_jitter_points(data, jitter=0.08):
    for i, y in enumerate(data, start=1):
        y = list(y)
        if not y:
            continue
        n = len(y)
        xs = [i + jitter * ((j - (n - 1) / 2) / max(n, 1)) for j in range(n)]
        plt.plot(xs, y, "o", alpha=0.35, markersize=3)

def _sorted_values(df, model, col):
    cols = ["generator_model", col]
    if "article_id" in df.columns:
        cols.append("article_id")

    sub = df.loc[df["generator_model"] == model, cols].copy()
    if "article_id" in sub.columns:
        sub["article_id"] = pd.to_numeric(sub["article_id"], errors="coerce")
        sub = sub.dropna(subset=["article_id"]).sort_values(["article_id", col], kind="mergesort")
    else:
        sub = sub.sort_values([col], kind="mergesort")

    return sub[col].dropna().values

def violin_grades(df, models, n_value):
    plt.figure(figsize=(8, 4))
    data = [_sorted_values(df, m, "grade") for m in models]

    parts = plt.violinplot(
        data,
        showmeans=False,
        showmedians=False,
        showextrema=False
    )
    for body in parts["bodies"]:
        body.set_alpha(0.6)

    add_jitter_points(data)

    plt.xticks(range(1, len(models) + 1), models, rotation=25, ha="right")
    plt.ylabel("Grade")
    plt.title(titled("Grades per Generator Model", n_value))
    plt.tight_layout()
    savefig("grades_per_model_violin")

def box_grades(df, models, n_value):
    plt.figure(figsize=(8, 4))
    data = [_sorted_values(df, m, "grade") for m in models]

    plt.boxplot(
        data,
        widths=0.35,
        showfliers=False,
        patch_artist=False
    )

    add_jitter_points(data)

    plt.xticks(range(1, len(models) + 1), models, rotation=25, ha="right")
    plt.ylabel("Grade")
    plt.title(titled("Grades per Generator Model (Box)", n_value))
    plt.tight_layout()
    savefig("grades_per_model_box")

def grouped_bar(summary_long, models, metric_order, ylabel, base_title, filename, n_value,
                legend_title="Metric", legend_outside=False):
    plt.figure(figsize=(8.5, 4))
    width = 0.25
    x_positions = list(range(len(models)))

    for idx, metric in enumerate(metric_order):
        sub = summary_long[summary_long["metric"] == metric]
        x = [xp + (idx - (len(metric_order) - 1) / 2) * width for xp in x_positions]
        plt.bar(x, sub["value"], width=width, label=metric)

    plt.xticks(x_positions, models, rotation=25, ha="right")
    plt.ylabel(ylabel)
    plt.title(titled(base_title, n_value))

    if legend_outside:
        plt.legend(title=legend_title, loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
        plt.subplots_adjust(right=0.78)
    else:
        plt.legend(title=legend_title)

    plt.tight_layout()
    savefig(filename)

def main():
    df = pd.read_csv(INPUT_FILE)

    metric_cols = [
        "grade",
        "rouge1", "rouge2", "rougeL",
        "bertscore_precision", "bertscore_recall", "bertscore_f1",
    ]
    for c in metric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["generator_model"])

    if "article_id" in df.columns:
        df["article_id"] = pd.to_numeric(df["article_id"], errors="coerce")
        df = df.dropna(subset=["article_id"])
        df = df.sort_values(["article_id", "generator_model"], kind="mergesort")
        keep_ids = sorted(df["article_id"].unique().tolist())[:N]
        df = df[df["article_id"].isin(keep_ids)]
        n_value = len(keep_ids)
    else:
        df = df.sort_values(["generator_model"], kind="mergesort").reset_index(drop=True).head(N)
        n_value = len(df)

    models = sorted(df["generator_model"].unique().tolist())

    # 1) GRADES PER MODEL
    violin_grades(df, models, n_value)
    box_grades(df, models, n_value)

    # 2) ROUGE PERFORMANCE
    rouge_cols = ["rouge1", "rouge2", "rougeL"]
    rouge_summary = (
        df.groupby("generator_model")[rouge_cols]
        .mean()
        .reindex(models)
        .reset_index()
        .melt(id_vars="generator_model", var_name="metric", value_name="value")
    )
    grouped_bar(
        rouge_summary,
        models,
        rouge_cols,
        ylabel="Mean ROUGE",
        base_title="ROUGE Performance per Model",
        filename="rouge_per_model",
        n_value=n_value,
        legend_title="Metric",
        legend_outside=False
    )

    # 3) BERTSCORE PERFORMANCE
    bert_cols = ["bertscore_precision", "bertscore_recall", "bertscore_f1"]
    bert_summary = (
        df.groupby("generator_model")[bert_cols]
        .mean()
        .reindex(models)
        .reset_index()
        .melt(id_vars="generator_model", var_name="metric", value_name="value")
    )
    bert_summary = bert_summary.copy()
    bert_summary["metric"] = bert_summary["metric"].map({
        "bertscore_precision": "P",
        "bertscore_recall": "R",
        "bertscore_f1": "F1",
    })

    grouped_bar(
        bert_summary,
        models,
        ["P", "R", "F1"],
        ylabel="Mean BERTScore",
        base_title="BERTScore Performance per Model",
        filename="bertscore_per_model",
        n_value=n_value,
        legend_title="Metric",
        legend_outside=True
    )

    # 4) CORRELATION HEATMAP
    corr_df = df[metric_cols].corr(numeric_only=True)

    plt.figure(figsize=(7.5, 5.5))
    im = plt.imshow(corr_df, vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(len(metric_cols)), metric_cols, rotation=45, ha="right")
    plt.yticks(range(len(metric_cols)), metric_cols)
    plt.title(titled("Correlation Matrix (Grade & Metrics)", n_value))

    for i in range(len(metric_cols)):
        for j in range(len(metric_cols)):
            val = corr_df.iloc[i, j]
            plt.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)

    plt.tight_layout()
    savefig("correlation_heatmap")

    # 5) SAVE CSV SUMMARIES
    grade_by_model = (
        df.groupby("generator_model")["grade"]
        .agg(
            n="count",
            mean="mean",
            std="std",
            min="min",
            q25=lambda s: s.quantile(0.25),
            median="median",
            q75=lambda s: s.quantile(0.75),
            max="max",
        )
        .reindex(models)
        .reset_index()
    )
    save_df(grade_by_model, "grade_by_model.csv")

    metric_means = (
        df.groupby("generator_model")[rouge_cols + bert_cols]
        .mean()
        .reindex(models)
        .reset_index()
    )
    save_df(metric_means, "metric_means_by_model.csv")

    corr_out = corr_df.reset_index().rename(columns={"index": "metric"})
    save_df(corr_out, "correlation_matrix.csv")

    summary_rows = []
    for m in models:
        row_grade = grade_by_model[grade_by_model["generator_model"] == m].iloc[0].to_dict()
        row_means = metric_means[metric_means["generator_model"] == m].iloc[0].to_dict()
        merged = {**row_grade, **{k: v for k, v in row_means.items() if k != "generator_model"}}
        summary_rows.append(merged)

    summary_df = pd.DataFrame(summary_rows)
    save_df(summary_df, "results_summary.csv")

if __name__ == "__main__":
    main()