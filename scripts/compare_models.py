#!/usr/bin/env python
"""
Model Comparison Script

Compare multiple trained models and generate comprehensive comparison reports.

Usage:
    python scripts/compare_models.py --experiments experiments/hrnet_ocr experiments/segformer
    python scripts/compare_models.py --experiments exp1 exp2 exp3 --metric dice_defect --output-dir results/comparison
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime

import pandas as pd
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from evaluation.compare import ModelComparator


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Compare multiple trained models and generate comparison reports",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Compare two experiments
    python scripts/compare_models.py --experiments experiments/hrnet_ocr experiments/segformer

    # Compare with custom metric and output directory
    python scripts/compare_models.py --experiments exp1 exp2 exp3 --metric dice_defect --output-dir results/comparison

    # Compare all experiments in a directory
    python scripts/compare_models.py --experiments experiments/* --metric iou_defect
        """
    )

    parser.add_argument(
        "--experiments",
        type=str,
        nargs="+",
        required=True,
        help="List of experiment directories to compare (e.g., experiments/hrnet_ocr experiments/segformer)"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments/comparison",
        help="Directory to save comparison results (default: experiments/comparison)"
    )

    parser.add_argument(
        "--metric",
        type=str,
        default="iou_defect",
        help="Metric to use for ranking models (default: iou_defect)"
    )

    return parser.parse_args()


def load_experiment_results(experiment_dir: Path) -> Optional[Dict[str, Any]]:
    """
    Load results from an experiment directory.

    Looks for metrics.json or CSV files containing evaluation results.

    Args:
        experiment_dir: Path to experiment directory

    Returns:
        Dictionary with experiment results or None if not found
    """
    results = {
        "name": experiment_dir.name,
        "path": str(experiment_dir),
        "metrics": {},
        "per_category": {},
        "config": {}
    }

    # Try loading metrics.json
    metrics_json = experiment_dir / "metrics.json"
    if metrics_json.exists():
        with open(metrics_json, "r") as f:
            data = json.load(f)
            results["metrics"] = data.get("metrics", data)
            results["per_category"] = data.get("per_category", {})
            print(f"  Loaded metrics.json from {experiment_dir.name}")

    # Try loading from CSV files
    metrics_csv = experiment_dir / "metrics.csv"
    if metrics_csv.exists():
        df = pd.read_csv(metrics_csv)
        if not results["metrics"]:
            # Convert CSV to metrics dict
            for _, row in df.iterrows():
                if "metric" in df.columns and "value" in df.columns:
                    results["metrics"][row["metric"]] = row["value"]
                else:
                    # Assume single row with metric columns
                    results["metrics"] = row.to_dict()
                    break
        print(f"  Loaded metrics.csv from {experiment_dir.name}")

    # Try loading evaluation results
    eval_results = experiment_dir / "evaluation" / "results.json"
    if eval_results.exists():
        with open(eval_results, "r") as f:
            data = json.load(f)
            if not results["metrics"]:
                results["metrics"] = data.get("metrics", data)
            results["per_category"] = data.get("per_category", results["per_category"])
        print(f"  Loaded evaluation results from {experiment_dir.name}")

    # Try loading per-category results
    per_category_csv = experiment_dir / "per_category_metrics.csv"
    if per_category_csv.exists():
        df = pd.read_csv(per_category_csv)
        results["per_category"] = df.to_dict(orient="records")
        print(f"  Loaded per-category metrics from {experiment_dir.name}")

    # Try loading config
    config_files = ["config.yaml", "config.json", "hparams.yaml"]
    for config_file in config_files:
        config_path = experiment_dir / config_file
        if config_path.exists():
            if config_file.endswith(".json"):
                with open(config_path, "r") as f:
                    results["config"] = json.load(f)
            else:
                try:
                    import yaml
                    with open(config_path, "r") as f:
                        results["config"] = yaml.safe_load(f)
                except ImportError:
                    pass
            break

    # Check if we found any metrics
    if not results["metrics"]:
        print(f"  Warning: No metrics found in {experiment_dir.name}")
        return None

    return results


def create_comparison_csv(
    results: List[Dict[str, Any]],
    output_path: Path,
    ranking_metric: str
) -> pd.DataFrame:
    """
    Create comparison CSV with all metrics.

    Args:
        results: List of experiment results
        output_path: Path to save CSV
        ranking_metric: Metric to use for ranking

    Returns:
        DataFrame with comparison data
    """
    rows = []
    for result in results:
        row = {"experiment": result["name"]}
        row.update(result["metrics"])
        rows.append(row)

    df = pd.DataFrame(rows)

    # Sort by ranking metric if available
    if ranking_metric in df.columns:
        df = df.sort_values(ranking_metric, ascending=False)

    # Add rank column
    df.insert(0, "rank", range(1, len(df) + 1))

    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Saved comparison CSV to {output_path}")

    return df


def create_comparison_markdown(
    df: pd.DataFrame,
    results: List[Dict[str, Any]],
    output_path: Path,
    ranking_metric: str
) -> None:
    """
    Create comparison report in Markdown format.

    Args:
        df: Comparison DataFrame
        results: List of experiment results
        output_path: Path to save Markdown file
        ranking_metric: Metric used for ranking
    """
    lines = [
        "# Model Comparison Report",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Ranking Metric:** {ranking_metric}",
        f"**Number of Models:** {len(results)}",
        "",
        "## Overall Comparison",
        "",
        df.to_markdown(index=False),
        "",
        "## Summary",
        "",
    ]

    # Add best model summary
    if ranking_metric in df.columns:
        best_idx = df[ranking_metric].idxmax()
        best_model = df.loc[best_idx, "experiment"]
        best_score = df.loc[best_idx, ranking_metric]
        lines.extend([
            f"**Best Model:** {best_model}",
            f"**Best {ranking_metric}:** {best_score:.4f}",
            "",
        ])

    # Add metric statistics
    lines.extend([
        "## Metric Statistics",
        "",
        "| Metric | Mean | Std | Min | Max |",
        "|--------|------|-----|-----|-----|",
    ])

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col != "rank":
            mean_val = df[col].mean()
            std_val = df[col].std()
            min_val = df[col].min()
            max_val = df[col].max()
            lines.append(f"| {col} | {mean_val:.4f} | {std_val:.4f} | {min_val:.4f} | {max_val:.4f} |")

    lines.append("")

    # Write to file
    with open(output_path, "w") as f:
        f.write("\n".join(lines))

    print(f"Saved comparison Markdown to {output_path}")


def create_per_category_comparison(
    results: List[Dict[str, Any]],
    output_path: Path
) -> Optional[pd.DataFrame]:
    """
    Create per-category comparison across models.

    Args:
        results: List of experiment results
        output_path: Path to save CSV

    Returns:
        DataFrame with per-category comparison or None
    """
    rows = []

    for result in results:
        per_category = result.get("per_category", {})
        if isinstance(per_category, list):
            for cat_data in per_category:
                row = {"experiment": result["name"]}
                row.update(cat_data)
                rows.append(row)
        elif isinstance(per_category, dict):
            for category, metrics in per_category.items():
                row = {
                    "experiment": result["name"],
                    "category": category
                }
                if isinstance(metrics, dict):
                    row.update(metrics)
                else:
                    row["value"] = metrics
                rows.append(row)

    if not rows:
        print("No per-category data available")
        return None

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Saved per-category comparison to {output_path}")

    return df


def create_visualization_charts(
    df: pd.DataFrame,
    results: List[Dict[str, Any]],
    output_dir: Path,
    ranking_metric: str
) -> None:
    """
    Create visualization charts for model comparison.

    Args:
        df: Comparison DataFrame
        results: List of experiment results
        output_dir: Directory to save plots
        ranking_metric: Metric used for ranking
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
    except ImportError:
        print("Warning: matplotlib not available, skipping visualizations")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    # Get numeric columns for plotting
    numeric_cols = [col for col in df.select_dtypes(include=[np.number]).columns if col != "rank"]
    experiments = df["experiment"].tolist()

    # 1. Bar chart comparing all metrics
    if numeric_cols:
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(experiments))
        width = 0.8 / len(numeric_cols)

        for i, col in enumerate(numeric_cols[:5]):  # Limit to 5 metrics
            values = df[col].values
            offset = (i - len(numeric_cols[:5]) / 2) * width
            ax.bar(x + offset, values, width, label=col)

        ax.set_xlabel("Model")
        ax.set_ylabel("Score")
        ax.set_title("Model Comparison - All Metrics")
        ax.set_xticks(x)
        ax.set_xticklabels(experiments, rotation=45, ha="right")
        ax.legend(loc="upper right")
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / "metrics_comparison.png", dpi=150)
        plt.close()
        print(f"  Saved metrics_comparison.png")

    # 2. Ranking metric bar chart
    if ranking_metric in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(experiments)))

        values = df[ranking_metric].values
        bars = ax.barh(experiments, values, color=colors)

        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                   f"{val:.4f}", va="center", fontsize=9)

        ax.set_xlabel(ranking_metric)
        ax.set_title(f"Model Ranking by {ranking_metric}")
        ax.grid(axis="x", alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / "ranking_comparison.png", dpi=150)
        plt.close()
        print(f"  Saved ranking_comparison.png")

    # 3. Radar chart for multi-metric comparison
    if len(numeric_cols) >= 3 and len(experiments) <= 6:
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

        metrics = numeric_cols[:6]  # Limit to 6 metrics for readability
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Close the polygon

        for i, exp in enumerate(experiments):
            values = df[df["experiment"] == exp][metrics].values[0].tolist()
            # Normalize values to 0-1 range
            values_norm = [(v - df[m].min()) / (df[m].max() - df[m].min() + 1e-8)
                          for v, m in zip(values, metrics)]
            values_norm += values_norm[:1]

            ax.plot(angles, values_norm, 'o-', linewidth=2, label=exp)
            ax.fill(angles, values_norm, alpha=0.1)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        ax.set_title("Multi-Metric Comparison (Normalized)")
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0))

        plt.tight_layout()
        plt.savefig(output_dir / "radar_comparison.png", dpi=150)
        plt.close()
        print(f"  Saved radar_comparison.png")

    # 4. Box plot for metric distribution
    if len(numeric_cols) >= 2:
        fig, ax = plt.subplots(figsize=(12, 6))

        data = [df[col].values for col in numeric_cols[:8]]
        bp = ax.boxplot(data, labels=numeric_cols[:8], patch_artist=True)

        colors = plt.cm.Set3(np.linspace(0, 1, len(data)))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)

        ax.set_ylabel("Score")
        ax.set_title("Metric Distribution Across Models")
        ax.grid(axis="y", alpha=0.3)
        plt.xticks(rotation=45, ha="right")

        plt.tight_layout()
        plt.savefig(output_dir / "metric_distribution.png", dpi=150)
        plt.close()
        print(f"  Saved metric_distribution.png")


def run_statistical_tests(
    df: pd.DataFrame,
    results: List[Dict[str, Any]],
    output_path: Path,
    ranking_metric: str
) -> Dict[str, Any]:
    """
    Run statistical significance tests between models.

    Args:
        df: Comparison DataFrame
        results: List of experiment results
        output_path: Path to save results
        ranking_metric: Metric for comparison

    Returns:
        Dictionary with statistical test results
    """
    stats_results = {
        "ranking_metric": ranking_metric,
        "n_models": len(results),
        "tests": []
    }

    try:
        from scipy import stats as scipy_stats
    except ImportError:
        print("Warning: scipy not available, skipping statistical tests")
        stats_results["error"] = "scipy not available"
        return stats_results

    if ranking_metric not in df.columns:
        stats_results["error"] = f"Metric {ranking_metric} not found"
        return stats_results

    values = df[ranking_metric].values
    experiments = df["experiment"].tolist()

    # Basic statistics
    stats_results["statistics"] = {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "range": float(np.max(values) - np.min(values))
    }

    # Pairwise comparisons (if we have per-sample data)
    # For now, we report the differences
    if len(experiments) >= 2:
        pairwise = []
        for i in range(len(experiments)):
            for j in range(i + 1, len(experiments)):
                diff = values[i] - values[j]
                pairwise.append({
                    "model_a": experiments[i],
                    "model_b": experiments[j],
                    "diff": float(diff),
                    "abs_diff": float(abs(diff)),
                    "better": experiments[i] if diff > 0 else experiments[j]
                })
        stats_results["pairwise_comparisons"] = pairwise

    # Normality test
    if len(values) >= 3:
        _, p_value = scipy_stats.shapiro(values)
        stats_results["normality_test"] = {
            "test": "Shapiro-Wilk",
            "p_value": float(p_value),
            "is_normal": p_value > 0.05
        }

    # Save results
    with open(output_path, "w") as f:
        json.dump(stats_results, f, indent=2)

    print(f"Saved statistical tests to {output_path}")

    return stats_results


def create_summary_html(
    df: pd.DataFrame,
    results: List[Dict[str, Any]],
    stats_results: Dict[str, Any],
    output_path: Path,
    ranking_metric: str,
    plots_dir: Path
) -> None:
    """
    Create comprehensive HTML summary report.

    Args:
        df: Comparison DataFrame
        results: List of experiment results
        stats_results: Statistical test results
        output_path: Path to save HTML file
        ranking_metric: Metric used for ranking
        plots_dir: Directory containing plot images
    """
    # Get best model
    best_model = ""
    best_score = 0
    if ranking_metric in df.columns:
        best_idx = df[ranking_metric].idxmax()
        best_model = df.loc[best_idx, "experiment"]
        best_score = df.loc[best_idx, ranking_metric]

    # Generate table rows
    table_rows = ""
    for _, row in df.iterrows():
        cells = "".join(f"<td>{row[col]:.4f if isinstance(row[col], float) else row[col]}</td>"
                       for col in df.columns)
        highlight = ' class="highlight"' if row.get("experiment") == best_model else ""
        table_rows += f"<tr{highlight}>{cells}</tr>\n"

    # Generate header
    table_header = "".join(f"<th>{col}</th>" for col in df.columns)

    # Check which plots exist
    plots_html = ""
    plot_files = ["metrics_comparison.png", "ranking_comparison.png",
                  "radar_comparison.png", "metric_distribution.png"]
    for plot_file in plot_files:
        if (plots_dir / plot_file).exists():
            plots_html += f'''
            <div class="plot">
                <img src="plots/{plot_file}" alt="{plot_file}">
            </div>
            '''

    # Generate stats summary
    stats_html = ""
    if "statistics" in stats_results:
        stats = stats_results["statistics"]
        stats_html = f"""
        <div class="stats-box">
            <h3>Statistical Summary for {ranking_metric}</h3>
            <ul>
                <li><strong>Mean:</strong> {stats['mean']:.4f}</li>
                <li><strong>Std:</strong> {stats['std']:.4f}</li>
                <li><strong>Min:</strong> {stats['min']:.4f}</li>
                <li><strong>Max:</strong> {stats['max']:.4f}</li>
                <li><strong>Range:</strong> {stats['range']:.4f}</li>
            </ul>
        </div>
        """

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Model Comparison Report</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
        }}
        .header h1 {{
            margin: 0 0 10px 0;
        }}
        .header p {{
            margin: 5px 0;
            opacity: 0.9;
        }}
        .card {{
            background: white;
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .card h2 {{
            margin-top: 0;
            color: #333;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #667eea;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        tr.highlight {{
            background-color: #e8f5e9;
            font-weight: bold;
        }}
        .best-model {{
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
        }}
        .best-model h3 {{
            margin: 0 0 10px 0;
        }}
        .plots-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
            gap: 20px;
        }}
        .plot {{
            background: white;
            border-radius: 10px;
            padding: 15px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .plot img {{
            width: 100%;
            height: auto;
            border-radius: 5px;
        }}
        .stats-box {{
            background: #f8f9fa;
            border-left: 4px solid #667eea;
            padding: 15px;
            margin: 15px 0;
        }}
        .stats-box h3 {{
            margin-top: 0;
            color: #667eea;
        }}
        .stats-box ul {{
            margin: 0;
            padding-left: 20px;
        }}
        .footer {{
            text-align: center;
            color: #666;
            margin-top: 30px;
            padding: 20px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Model Comparison Report</h1>
        <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        <p><strong>Ranking Metric:</strong> {ranking_metric}</p>
        <p><strong>Number of Models:</strong> {len(results)}</p>
    </div>

    <div class="best-model">
        <h3>Best Performing Model</h3>
        <p style="font-size: 1.5em; margin: 10px 0;">{best_model}</p>
        <p>{ranking_metric}: <strong>{best_score:.4f}</strong></p>
    </div>

    <div class="card">
        <h2>Overall Comparison</h2>
        <table>
            <thead>
                <tr>{table_header}</tr>
            </thead>
            <tbody>
                {table_rows}
            </tbody>
        </table>
    </div>

    <div class="card">
        <h2>Statistical Analysis</h2>
        {stats_html}
    </div>

    <div class="card">
        <h2>Visualizations</h2>
        <div class="plots-grid">
            {plots_html}
        </div>
    </div>

    <div class="footer">
        <p>Generated by Model Comparison Script</p>
    </div>
</body>
</html>
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"Saved summary HTML to {output_path}")


def main():
    """Main entry point for model comparison."""
    args = parse_args()

    print("=" * 60)
    print("Model Comparison Script")
    print("=" * 60)
    print(f"Experiments: {args.experiments}")
    print(f"Output directory: {args.output_dir}")
    print(f"Ranking metric: {args.metric}")
    print("=" * 60)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load results from each experiment
    print("\n[Step 1] Loading experiment results...")
    results = []
    for exp_path in args.experiments:
        exp_dir = Path(exp_path)
        if not exp_dir.exists():
            print(f"  Warning: Experiment directory not found: {exp_path}")
            continue

        result = load_experiment_results(exp_dir)
        if result:
            results.append(result)

    if not results:
        print("Error: No valid experiment results found!")
        sys.exit(1)

    print(f"  Loaded {len(results)} experiments")

    # Step 2: Use ModelComparator
    print("\n[Step 2] Initializing ModelComparator...")
    try:
        comparator = ModelComparator(results)
        print("  ModelComparator initialized successfully")
    except Exception as e:
        print(f"  Warning: Could not initialize ModelComparator: {e}")
        comparator = None

    # Step 3: Generate comparison report
    print("\n[Step 3] Generating comparison CSV...")
    comparison_csv_path = output_dir / "comparison.csv"
    df = create_comparison_csv(results, comparison_csv_path, args.metric)

    # Step 4: Generate per-category comparison
    print("\n[Step 4] Generating per-category comparison...")
    per_category_path = output_dir / "per_category_comparison.csv"
    per_category_df = create_per_category_comparison(results, per_category_path)

    # Step 5: Create visualization charts
    print("\n[Step 5] Creating visualization charts...")
    create_visualization_charts(df, results, plots_dir, args.metric)

    # Step 6: Generate statistical significance tests
    print("\n[Step 6] Running statistical significance tests...")
    stats_path = output_dir / "statistical_tests.json"
    stats_results = run_statistical_tests(df, results, stats_path, args.metric)

    # Step 7: Generate Markdown report
    print("\n[Step 7] Generating Markdown report...")
    markdown_path = output_dir / "comparison.md"
    create_comparison_markdown(df, results, markdown_path, args.metric)

    # Step 8: Create summary HTML report
    print("\n[Step 8] Creating summary HTML report...")
    html_path = output_dir / "summary.html"
    create_summary_html(df, results, stats_results, html_path, args.metric, plots_dir)

    # Summary
    print("\n" + "=" * 60)
    print("Comparison Complete!")
    print("=" * 60)
    print(f"\nOutput files:")
    print(f"  - {comparison_csv_path}")
    print(f"  - {markdown_path}")
    print(f"  - {per_category_path}")
    print(f"  - {stats_path}")
    print(f"  - {html_path}")
    print(f"  - {plots_dir}/*.png")

    # Print best model
    if args.metric in df.columns:
        best_idx = df[args.metric].idxmax()
        best_model = df.loc[best_idx, "experiment"]
        best_score = df.loc[best_idx, args.metric]
        print(f"\nBest model by {args.metric}: {best_model} ({best_score:.4f})")

    print("\nDone!")


if __name__ == "__main__":
    main()
