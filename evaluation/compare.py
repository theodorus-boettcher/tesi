"""
Model comparison utilities for segmentation experiments.

This module provides functions and classes for comparing multiple models
across various metrics, generating comparison reports, and visualizing
differences in model performance.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Tuple

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False

try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


def generate_comparison_report(
    model_results: Dict[str, Dict[str, float]],
    output_path: Optional[Union[str, Path]] = None
) -> pd.DataFrame:
    """
    Generate a comparison report table from model results.

    Creates a DataFrame comparing metrics across different models,
    and optionally saves as CSV and Markdown files.

    Args:
        model_results: Dictionary mapping model names to their metrics.
                      Format: {model_name: {metric_name: value}}
                      Example: {'UNet': {'iou_defect': 0.85, 'dice': 0.91}}
        output_path: Optional path for saving the report (without extension).
                    Will create both .csv and .md files.

    Returns:
        pd.DataFrame: Comparison table with models as rows and metrics as columns.

    Example:
        >>> results = {
        ...     'UNet': {'iou_defect': 0.85, 'dice': 0.91, 'f1': 0.90},
        ...     'DeepLabV3': {'iou_defect': 0.87, 'dice': 0.93, 'f1': 0.92}
        ... }
        >>> df = generate_comparison_report(results, 'comparison_report')
        >>> print(df)
    """
    # Create DataFrame from results
    df = pd.DataFrame.from_dict(model_results, orient='index')

    # Sort columns for consistent ordering
    metric_order = [
        'iou_defect', 'iou_background', 'mean_iou',
        'dice', 'precision', 'recall', 'f1', 'accuracy'
    ]

    # Reorder columns if they exist, keeping any extra columns at the end
    existing_ordered = [col for col in metric_order if col in df.columns]
    extra_columns = [col for col in df.columns if col not in metric_order]
    df = df[existing_ordered + extra_columns]

    # Sort models alphabetically
    df = df.sort_index()

    # Add ranking columns for key metrics
    key_metrics = ['iou_defect', 'dice', 'f1', 'mean_iou']
    for metric in key_metrics:
        if metric in df.columns:
            df[f'{metric}_rank'] = df[metric].rank(ascending=False, method='min').astype(int)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save as CSV
        csv_path = output_path.with_suffix('.csv')
        df.to_csv(csv_path, index=True, index_label='Model')

        # Save as Markdown
        md_path = output_path.with_suffix('.md')
        _save_dataframe_as_markdown(df, md_path, title="Model Comparison Report")

    return df


def generate_per_category_comparison(
    model_results: Dict[str, Dict[str, Dict[str, float]]],
    output_path: Optional[Union[str, Path]] = None
) -> pd.DataFrame:
    """
    Generate a detailed per-category comparison across models.

    Creates a multi-level DataFrame comparing metrics for each category
    across different models.

    Args:
        model_results: Nested dictionary with model -> category -> metrics.
                      Format: {model_name: {category: {metric: value}}}
                      Example: {
                          'UNet': {
                              'bottle': {'iou_defect': 0.85, 'dice': 0.91},
                              'cable': {'iou_defect': 0.78, 'dice': 0.87}
                          }
                      }
        output_path: Optional path for saving the detailed CSV report.

    Returns:
        pd.DataFrame: Multi-level DataFrame with (Model, Category) as index
                     and metrics as columns.

    Example:
        >>> results = {
        ...     'UNet': {
        ...         'bottle': {'iou_defect': 0.85},
        ...         'cable': {'iou_defect': 0.78}
        ...     },
        ...     'DeepLabV3': {
        ...         'bottle': {'iou_defect': 0.87},
        ...         'cable': {'iou_defect': 0.80}
        ...     }
        ... }
        >>> df = generate_per_category_comparison(results, 'detailed_comparison')
    """
    # Build list of records for DataFrame
    records = []

    for model_name, categories in model_results.items():
        for category, metrics in categories.items():
            record = {'Model': model_name, 'Category': category}
            record.update(metrics)
            records.append(record)

    # Create DataFrame
    df = pd.DataFrame(records)

    # Set multi-level index
    if not df.empty:
        df = df.set_index(['Model', 'Category'])
        df = df.sort_index()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save detailed CSV
        csv_path = output_path.with_suffix('.csv')
        df.to_csv(csv_path)

        # Create pivot tables for each key metric
        for metric in ['iou_defect', 'dice', 'f1']:
            if metric in df.columns:
                pivot_path = output_path.parent / f"{output_path.stem}_{metric}_pivot.csv"
                pivot_df = df[metric].unstack(level='Model')
                pivot_df.to_csv(pivot_path)

    return df


def plot_comparison_charts(
    model_results: Dict[str, Dict[str, float]],
    output_dir: Union[str, Path],
    metrics: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (10, 6),
    style: str = 'default'
) -> List[Path]:
    """
    Create bar charts comparing models on key metrics.

    Generates and saves bar chart visualizations for comparing model
    performance across specified metrics.

    Args:
        model_results: Dictionary mapping model names to their metrics.
                      Format: {model_name: {metric_name: value}}
        output_dir: Directory to save the generated PNG files.
        metrics: List of metric names to plot. If None, uses default
                key metrics: ['iou_defect', 'dice', 'f1', 'precision', 'recall'].
        figsize: Figure size as (width, height) tuple.
        style: Matplotlib style to use ('default', 'seaborn', etc.).

    Returns:
        List[Path]: Paths to the generated chart files.

    Raises:
        ImportError: If matplotlib is not available.

    Example:
        >>> results = {
        ...     'UNet': {'iou_defect': 0.85, 'dice': 0.91},
        ...     'DeepLabV3': {'iou_defect': 0.87, 'dice': 0.93}
        ... }
        >>> paths = plot_comparison_charts(results, './charts')
    """
    if not MATPLOTLIB_AVAILABLE:
        raise ImportError(
            "matplotlib is required for plotting. "
            "Install it with: pip install matplotlib"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Default metrics to plot
    if metrics is None:
        metrics = ['iou_defect', 'dice', 'f1', 'precision', 'recall', 'mean_iou']

    # Filter to metrics that exist in results
    available_metrics = set()
    for model_metrics in model_results.values():
        available_metrics.update(model_metrics.keys())
    metrics = [m for m in metrics if m in available_metrics]

    if not metrics:
        return []

    # Set style
    if style != 'default':
        try:
            plt.style.use(style)
        except OSError:
            pass

    saved_paths = []
    models = list(model_results.keys())

    # Generate color palette
    if SEABORN_AVAILABLE:
        colors = sns.color_palette("husl", len(models))
    else:
        colors = list(mcolors.TABLEAU_COLORS.values())[:len(models)]
        if len(colors) < len(models):
            colors = colors * (len(models) // len(colors) + 1)
            colors = colors[:len(models)]

    # Create individual bar charts for each metric
    for metric in metrics:
        fig, ax = plt.subplots(figsize=figsize)

        values = [model_results[model].get(metric, 0) for model in models]

        bars = ax.bar(models, values, color=colors, edgecolor='black', linewidth=0.5)

        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.annotate(
                f'{value:.4f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=9, fontweight='bold'
            )

        # Formatting
        metric_display = metric.replace('_', ' ').title()
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel(metric_display, fontsize=12)
        ax.set_title(f'{metric_display} Comparison', fontsize=14, fontweight='bold')
        ax.set_ylim(0, min(max(values) * 1.15, 1.0) if max(values) <= 1 else max(values) * 1.15)

        # Rotate x-labels if many models
        if len(models) > 4:
            plt.xticks(rotation=45, ha='right')

        plt.tight_layout()

        # Save figure
        chart_path = output_dir / f'{metric}_comparison.png'
        fig.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        saved_paths.append(chart_path)

    # Create combined comparison chart
    fig, ax = plt.subplots(figsize=(max(12, len(metrics) * 2), 8))

    x = np.arange(len(metrics))
    width = 0.8 / len(models)

    for i, (model, color) in enumerate(zip(models, colors)):
        values = [model_results[model].get(m, 0) for m in metrics]
        offset = (i - len(models) / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=model, color=color, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics], rotation=45, ha='right')
    ax.legend(loc='upper right', framealpha=0.9)
    ax.set_ylim(0, 1.1)
    ax.axhline(y=1.0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

    plt.tight_layout()

    combined_path = output_dir / 'combined_comparison.png'
    fig.savefig(combined_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    saved_paths.append(combined_path)

    return saved_paths


def _save_dataframe_as_markdown(
    df: pd.DataFrame,
    filepath: Path,
    title: str = "Comparison Report"
) -> None:
    """
    Save a DataFrame as a formatted Markdown table.

    Args:
        df: DataFrame to save.
        filepath: Path to save the Markdown file.
        title: Title for the Markdown document.
    """
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"# {title}\n\n")
        f.write(f"Generated comparison of {len(df)} models.\n\n")

        # Write the table
        f.write("## Results Table\n\n")

        # Format numeric columns
        formatted_df = df.copy()
        for col in formatted_df.columns:
            if formatted_df[col].dtype in [np.float64, np.float32, float]:
                formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")

        # Write header
        header = "| Model | " + " | ".join(formatted_df.columns) + " |\n"
        separator = "|" + "|".join(["---"] * (len(formatted_df.columns) + 1)) + "|\n"
        f.write(header)
        f.write(separator)

        # Write rows
        for model_name, row in formatted_df.iterrows():
            row_str = f"| {model_name} | " + " | ".join(str(v) for v in row.values) + " |\n"
            f.write(row_str)

        f.write("\n")

        # Add summary statistics
        f.write("## Summary\n\n")
        numeric_df = df.select_dtypes(include=[np.number])
        if not numeric_df.empty:
            f.write("### Best Performing Models\n\n")
            for col in ['iou_defect', 'dice', 'f1', 'mean_iou']:
                if col in numeric_df.columns:
                    best_model = numeric_df[col].idxmax()
                    best_value = numeric_df[col].max()
                    f.write(f"- **{col.replace('_', ' ').title()}**: {best_model} ({best_value:.4f})\n")


class ModelComparator:
    """
    Comprehensive model comparison utility.

    Loads results from multiple experiments, compares metrics,
    generates reports, and creates visualizations.

    Attributes:
        results: Dictionary storing model results.
        category_results: Dictionary storing per-category results.

    Example:
        >>> comparator = ModelComparator()
        >>> comparator.add_model('UNet', {'iou_defect': 0.85, 'dice': 0.91})
        >>> comparator.add_model('DeepLabV3', {'iou_defect': 0.87, 'dice': 0.93})
        >>> comparator.generate_report('./reports')
    """

    def __init__(self) -> None:
        """Initialize the ModelComparator."""
        self.results: Dict[str, Dict[str, float]] = {}
        self.category_results: Dict[str, Dict[str, Dict[str, float]]] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}

    def add_model(
        self,
        model_name: str,
        metrics: Dict[str, float],
        category_metrics: Optional[Dict[str, Dict[str, float]]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Add a model's results to the comparator.

        Args:
            model_name: Unique identifier for the model.
            metrics: Dictionary of overall metrics for the model.
            category_metrics: Optional per-category metrics.
            metadata: Optional metadata about the model (e.g., training config).
        """
        self.results[model_name] = metrics.copy()

        if category_metrics is not None:
            self.category_results[model_name] = {
                cat: cat_metrics.copy()
                for cat, cat_metrics in category_metrics.items()
            }

        if metadata is not None:
            self._metadata[model_name] = metadata.copy()

    def load_from_json(
        self,
        filepath: Union[str, Path],
        model_name: Optional[str] = None
    ) -> None:
        """
        Load model results from a JSON file.

        Args:
            filepath: Path to the JSON file containing results.
            model_name: Optional name for the model. If None, uses filename.

        Raises:
            FileNotFoundError: If the file doesn't exist.
            json.JSONDecodeError: If the file is not valid JSON.
        """
        filepath = Path(filepath)

        if model_name is None:
            model_name = filepath.stem

        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Handle different JSON structures
        if 'metrics' in data:
            self.results[model_name] = data['metrics']
            if 'category_metrics' in data:
                self.category_results[model_name] = data['category_metrics']
            if 'metadata' in data:
                self._metadata[model_name] = data['metadata']
        else:
            # Assume flat metrics dictionary
            self.results[model_name] = data

    def load_from_csv(
        self,
        filepath: Union[str, Path],
        model_name: Optional[str] = None
    ) -> None:
        """
        Load model results from a CSV file.

        Args:
            filepath: Path to the CSV file containing results.
            model_name: Optional name for the model. If None, uses filename.
        """
        filepath = Path(filepath)

        if model_name is None:
            model_name = filepath.stem

        df = pd.read_csv(filepath, index_col=0)

        # If single row, treat as overall metrics
        if len(df) == 1:
            self.results[model_name] = df.iloc[0].to_dict()
        else:
            # Multiple rows - treat as per-category results
            self.category_results[model_name] = df.to_dict(orient='index')
            # Compute overall by averaging
            self.results[model_name] = df.mean().to_dict()

    def load_from_directory(
        self,
        directory: Union[str, Path],
        pattern: str = "*.json"
    ) -> int:
        """
        Load results from all matching files in a directory.

        Args:
            directory: Directory containing result files.
            pattern: Glob pattern to match files (default: "*.json").

        Returns:
            int: Number of models loaded.
        """
        directory = Path(directory)
        count = 0

        for filepath in directory.glob(pattern):
            try:
                if pattern.endswith('.json'):
                    self.load_from_json(filepath)
                elif pattern.endswith('.csv'):
                    self.load_from_csv(filepath)
                count += 1
            except (json.JSONDecodeError, pd.errors.EmptyDataError) as e:
                print(f"Warning: Could not load {filepath}: {e}")

        return count

    def get_model_names(self) -> List[str]:
        """Get list of all loaded model names."""
        return list(self.results.keys())

    def get_metrics(self, model_name: str) -> Optional[Dict[str, float]]:
        """
        Get metrics for a specific model.

        Args:
            model_name: Name of the model.

        Returns:
            Dictionary of metrics or None if model not found.
        """
        return self.results.get(model_name)

    def get_category_metrics(
        self,
        model_name: str,
        category: Optional[str] = None
    ) -> Optional[Dict]:
        """
        Get per-category metrics for a model.

        Args:
            model_name: Name of the model.
            category: Optional specific category. If None, returns all categories.

        Returns:
            Category metrics dictionary or None if not found.
        """
        if model_name not in self.category_results:
            return None

        if category is None:
            return self.category_results[model_name]

        return self.category_results[model_name].get(category)

    def compare_metric(
        self,
        metric_name: str,
        ascending: bool = False
    ) -> pd.DataFrame:
        """
        Compare a specific metric across all models.

        Args:
            metric_name: Name of the metric to compare.
            ascending: Sort order (False = highest first).

        Returns:
            DataFrame with models ranked by the metric.
        """
        data = []
        for model_name, metrics in self.results.items():
            if metric_name in metrics:
                data.append({
                    'Model': model_name,
                    metric_name: metrics[metric_name]
                })

        df = pd.DataFrame(data)
        if not df.empty:
            df = df.sort_values(metric_name, ascending=ascending)
            df['Rank'] = range(1, len(df) + 1)

        return df

    def get_best_model(
        self,
        metric_name: str = 'iou_defect'
    ) -> Tuple[str, float]:
        """
        Get the best performing model for a given metric.

        Args:
            metric_name: Metric to use for comparison.

        Returns:
            Tuple of (model_name, metric_value).

        Raises:
            ValueError: If no models have the specified metric.
        """
        best_model = None
        best_value = -float('inf')

        for model_name, metrics in self.results.items():
            if metric_name in metrics:
                if metrics[metric_name] > best_value:
                    best_value = metrics[metric_name]
                    best_model = model_name

        if best_model is None:
            raise ValueError(f"No models have metric '{metric_name}'")

        return best_model, best_value

    def compute_statistical_significance(
        self,
        model_a: str,
        model_b: str,
        metric_name: str = 'iou_defect',
        test: str = 'ttest'
    ) -> Optional[Dict[str, float]]:
        """
        Compute statistical significance between two models.

        Requires per-category results to compute significance.

        Args:
            model_a: First model name.
            model_b: Second model name.
            metric_name: Metric to test.
            test: Statistical test to use ('ttest', 'wilcoxon', 'mannwhitneyu').

        Returns:
            Dictionary with test statistic and p-value, or None if unavailable.

        Raises:
            ImportError: If scipy is not available.
        """
        if not SCIPY_AVAILABLE:
            raise ImportError(
                "scipy is required for statistical testing. "
                "Install it with: pip install scipy"
            )

        # Get per-category values for both models
        if model_a not in self.category_results or model_b not in self.category_results:
            return None

        categories_a = self.category_results[model_a]
        categories_b = self.category_results[model_b]

        # Get common categories
        common_categories = set(categories_a.keys()) & set(categories_b.keys())

        if len(common_categories) < 3:
            return None

        # Extract metric values
        values_a = [categories_a[cat].get(metric_name, 0) for cat in common_categories]
        values_b = [categories_b[cat].get(metric_name, 0) for cat in common_categories]

        # Perform statistical test
        if test == 'ttest':
            statistic, p_value = stats.ttest_rel(values_a, values_b)
        elif test == 'wilcoxon':
            statistic, p_value = stats.wilcoxon(values_a, values_b)
        elif test == 'mannwhitneyu':
            statistic, p_value = stats.mannwhitneyu(values_a, values_b, alternative='two-sided')
        else:
            raise ValueError(f"Unknown test: {test}")

        return {
            'statistic': float(statistic),
            'p_value': float(p_value),
            'n_samples': len(common_categories),
            'mean_a': float(np.mean(values_a)),
            'mean_b': float(np.mean(values_b)),
            'std_a': float(np.std(values_a)),
            'std_b': float(np.std(values_b)),
            'significant_0.05': p_value < 0.05,
            'significant_0.01': p_value < 0.01
        }

    def generate_report(
        self,
        output_dir: Union[str, Path],
        include_plots: bool = True,
        include_category_breakdown: bool = True
    ) -> Dict[str, Path]:
        """
        Generate comprehensive comparison reports.

        Creates comparison tables, plots, and detailed breakdowns.

        Args:
            output_dir: Directory to save all outputs.
            include_plots: Whether to generate visualization plots.
            include_category_breakdown: Whether to include per-category analysis.

        Returns:
            Dictionary mapping output type to file paths.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        outputs = {}

        # Generate main comparison report
        report_path = output_dir / 'comparison_report'
        df = generate_comparison_report(self.results, report_path)
        outputs['comparison_csv'] = report_path.with_suffix('.csv')
        outputs['comparison_md'] = report_path.with_suffix('.md')

        # Generate per-category comparison if available
        if include_category_breakdown and self.category_results:
            category_path = output_dir / 'category_comparison'
            generate_per_category_comparison(self.category_results, category_path)
            outputs['category_csv'] = category_path.with_suffix('.csv')

        # Generate plots
        if include_plots and MATPLOTLIB_AVAILABLE:
            plots_dir = output_dir / 'plots'
            chart_paths = plot_comparison_charts(self.results, plots_dir)
            outputs['plots'] = chart_paths

        # Generate statistical significance matrix if possible
        if SCIPY_AVAILABLE and len(self.results) >= 2 and self.category_results:
            sig_matrix = self._generate_significance_matrix()
            if sig_matrix is not None:
                sig_path = output_dir / 'statistical_significance.csv'
                sig_matrix.to_csv(sig_path)
                outputs['significance'] = sig_path

        # Save summary JSON
        summary = {
            'models': list(self.results.keys()),
            'n_models': len(self.results),
            'metrics': list(next(iter(self.results.values())).keys()) if self.results else [],
            'best_models': {}
        }

        for metric in ['iou_defect', 'dice', 'f1', 'mean_iou']:
            try:
                best_model, best_value = self.get_best_model(metric)
                summary['best_models'][metric] = {
                    'model': best_model,
                    'value': best_value
                }
            except ValueError:
                pass

        summary_path = output_dir / 'summary.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        outputs['summary'] = summary_path

        return outputs

    def _generate_significance_matrix(
        self,
        metric_name: str = 'iou_defect'
    ) -> Optional[pd.DataFrame]:
        """
        Generate pairwise statistical significance matrix.

        Args:
            metric_name: Metric to test significance for.

        Returns:
            DataFrame with p-values for all model pairs.
        """
        models = list(self.results.keys())
        n_models = len(models)

        if n_models < 2:
            return None

        # Initialize matrix
        matrix = np.ones((n_models, n_models))

        for i, model_a in enumerate(models):
            for j, model_b in enumerate(models):
                if i < j:
                    result = self.compute_statistical_significance(
                        model_a, model_b, metric_name
                    )
                    if result is not None:
                        matrix[i, j] = result['p_value']
                        matrix[j, i] = result['p_value']

        return pd.DataFrame(matrix, index=models, columns=models)

    def plot_radar_chart(
        self,
        output_path: Union[str, Path],
        metrics: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (10, 10)
    ) -> Path:
        """
        Create a radar/spider chart comparing models.

        Args:
            output_path: Path to save the chart.
            metrics: List of metrics to include. If None, uses defaults.
            figsize: Figure size.

        Returns:
            Path to the saved chart.

        Raises:
            ImportError: If matplotlib is not available.
        """
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError("matplotlib is required for plotting.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if metrics is None:
            metrics = ['iou_defect', 'dice', 'precision', 'recall', 'f1', 'accuracy']

        # Filter to available metrics
        available_metrics = set()
        for model_metrics in self.results.values():
            available_metrics.update(model_metrics.keys())
        metrics = [m for m in metrics if m in available_metrics]

        if not metrics:
            raise ValueError("No valid metrics found")

        # Setup radar chart
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle

        fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))

        # Plot each model
        if SEABORN_AVAILABLE:
            colors = sns.color_palette("husl", len(self.results))
        else:
            colors = list(mcolors.TABLEAU_COLORS.values())[:len(self.results)]

        for (model_name, model_metrics), color in zip(self.results.items(), colors):
            values = [model_metrics.get(m, 0) for m in metrics]
            values += values[:1]  # Complete the circle

            ax.plot(angles, values, 'o-', linewidth=2, label=model_name, color=color)
            ax.fill(angles, values, alpha=0.25, color=color)

        # Formatting
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
        ax.set_ylim(0, 1)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.set_title('Model Performance Radar Chart', fontsize=14, fontweight='bold')

        plt.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        return output_path

    def plot_category_heatmap(
        self,
        output_path: Union[str, Path],
        metric_name: str = 'iou_defect',
        figsize: Tuple[int, int] = (12, 8)
    ) -> Path:
        """
        Create a heatmap of model performance across categories.

        Args:
            output_path: Path to save the heatmap.
            metric_name: Metric to visualize.
            figsize: Figure size.

        Returns:
            Path to the saved heatmap.

        Raises:
            ImportError: If matplotlib/seaborn is not available.
            ValueError: If no category results are available.
        """
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError("matplotlib is required for plotting.")

        if not self.category_results:
            raise ValueError("No per-category results available")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Build matrix
        models = list(self.category_results.keys())
        all_categories = set()
        for cat_dict in self.category_results.values():
            all_categories.update(cat_dict.keys())
        categories = sorted(list(all_categories))

        matrix = np.zeros((len(models), len(categories)))

        for i, model in enumerate(models):
            for j, category in enumerate(categories):
                if category in self.category_results[model]:
                    matrix[i, j] = self.category_results[model][category].get(metric_name, 0)

        # Create heatmap
        fig, ax = plt.subplots(figsize=figsize)

        if SEABORN_AVAILABLE:
            sns.heatmap(
                matrix,
                annot=True,
                fmt='.3f',
                xticklabels=categories,
                yticklabels=models,
                cmap='RdYlGn',
                vmin=0,
                vmax=1,
                ax=ax
            )
        else:
            im = ax.imshow(matrix, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
            ax.set_xticks(range(len(categories)))
            ax.set_yticks(range(len(models)))
            ax.set_xticklabels(categories, rotation=45, ha='right')
            ax.set_yticklabels(models)
            plt.colorbar(im, ax=ax)

            # Add annotations
            for i in range(len(models)):
                for j in range(len(categories)):
                    ax.text(j, i, f'{matrix[i, j]:.3f}',
                           ha='center', va='center', fontsize=8)

        metric_display = metric_name.replace('_', ' ').title()
        ax.set_title(f'{metric_display} by Model and Category', fontsize=14, fontweight='bold')
        ax.set_xlabel('Category', fontsize=12)
        ax.set_ylabel('Model', fontsize=12)

        plt.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        return output_path

    def __len__(self) -> int:
        """Return number of models loaded."""
        return len(self.results)

    def __contains__(self, model_name: str) -> bool:
        """Check if a model is in the comparator."""
        return model_name in self.results

    def __repr__(self) -> str:
        """String representation."""
        return f"ModelComparator(n_models={len(self.results)}, models={list(self.results.keys())})"
