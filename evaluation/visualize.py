"""
Visualization tools for segmentation predictions.

Provides utilities for visualizing predictions, creating comparison grids,
and generating comprehensive HTML reports.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
from datetime import datetime
import base64
from io import BytesIO

# Optional seaborn for styling
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False


def setup_plot_style():
    """Setup matplotlib style, optionally using seaborn."""
    if HAS_SEABORN:
        sns.set_style("whitegrid")
        sns.set_context("paper", font_scale=1.2)
    else:
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['savefig.facecolor'] = 'white'
    plt.rcParams['font.size'] = 10


def visualize_prediction(
    image: np.ndarray,
    mask_true: np.ndarray,
    mask_pred: np.ndarray,
    save_path: Optional[str] = None,
    alpha: float = 0.4,
    figsize: Tuple[int, int] = (12, 4),
    title: Optional[str] = None
) -> plt.Figure:
    """
    Overlay ground truth and prediction on image with color-coded regions.

    Colors:
        - Green: True Positive (correctly predicted defect)
        - Red: False Positive (incorrectly predicted defect)
        - Blue: False Negative (missed defect)

    Args:
        image: Input image, shape (H, W) or (H, W, C), values in [0, 1] or [0, 255]
        mask_true: Ground truth mask, shape (H, W), binary
        mask_pred: Predicted mask, shape (H, W), binary
        save_path: Optional path to save the figure
        alpha: Transparency for overlay (0-1)
        figsize: Figure size (width, height)
        title: Optional title for the figure

    Returns:
        matplotlib Figure object
    """
    setup_plot_style()

    # Normalize image to [0, 1]
    image = np.array(image)
    if image.max() > 1:
        image = image / 255.0

    # Ensure image is 3-channel
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.shape[-1] == 1:
        image = np.concatenate([image] * 3, axis=-1)

    # Ensure masks are binary
    mask_true = (np.array(mask_true) > 0.5).astype(np.uint8)
    mask_pred = (np.array(mask_pred) > 0.5).astype(np.uint8)

    # Compute TP, FP, FN regions
    tp = (mask_true == 1) & (mask_pred == 1)  # True Positive
    fp = (mask_true == 0) & (mask_pred == 1)  # False Positive
    fn = (mask_true == 1) & (mask_pred == 0)  # False Negative

    # Create overlay image
    overlay = image.copy()

    # Apply colors: Green for TP, Red for FP, Blue for FN
    overlay[tp] = overlay[tp] * (1 - alpha) + np.array([0, 1, 0]) * alpha  # Green
    overlay[fp] = overlay[fp] * (1 - alpha) + np.array([1, 0, 0]) * alpha  # Red
    overlay[fn] = overlay[fn] * (1 - alpha) + np.array([0, 0, 1]) * alpha  # Blue

    # Create figure
    fig, axes = plt.subplots(1, 4, figsize=figsize)

    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    # Ground truth
    axes[1].imshow(mask_true, cmap='gray')
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')

    # Prediction
    axes[2].imshow(mask_pred, cmap='gray')
    axes[2].set_title('Prediction')
    axes[2].axis('off')

    # Overlay with legend
    axes[3].imshow(np.clip(overlay, 0, 1))
    axes[3].set_title('Overlay')
    axes[3].axis('off')

    # Create legend
    legend_patches = [
        mpatches.Patch(color='green', label='True Positive'),
        mpatches.Patch(color='red', label='False Positive'),
        mpatches.Patch(color='blue', label='False Negative')
    ]
    axes[3].legend(handles=legend_patches, loc='lower right', fontsize=8)

    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold')

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")

    return fig


def visualize_batch_predictions(
    images: np.ndarray,
    masks_true: np.ndarray,
    masks_pred: np.ndarray,
    save_dir: str,
    num_samples: int = 8,
    alpha: float = 0.4
) -> List[str]:
    """
    Create grid of side-by-side comparisons for a batch of predictions.

    Shows: original image | ground truth | prediction | overlay

    Args:
        images: Batch of images, shape (N, H, W) or (N, H, W, C)
        masks_true: Batch of ground truth masks, shape (N, H, W)
        masks_pred: Batch of predicted masks, shape (N, H, W)
        save_dir: Directory to save visualizations
        num_samples: Maximum number of samples to visualize
        alpha: Transparency for overlay

    Returns:
        List of saved file paths
    """
    setup_plot_style()

    os.makedirs(save_dir, exist_ok=True)

    # Convert to numpy if needed
    images = np.array(images)
    masks_true = np.array(masks_true)
    masks_pred = np.array(masks_pred)

    # Limit samples
    num_samples = min(num_samples, len(images))

    saved_paths = []

    # Create individual visualizations
    for i in range(num_samples):
        save_path = os.path.join(save_dir, f'sample_{i:03d}.png')
        visualize_prediction(
            images[i],
            masks_true[i],
            masks_pred[i],
            save_path=save_path,
            alpha=alpha,
            title=f'Sample {i}'
        )
        saved_paths.append(save_path)
        plt.close()

    # Create summary grid
    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))

    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for i in range(num_samples):
        image = images[i]
        mask_true = masks_true[i]
        mask_pred = masks_pred[i]

        # Normalize image
        if image.max() > 1:
            image = image / 255.0
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[-1] == 1:
            image = np.concatenate([image] * 3, axis=-1)

        # Create overlay
        mask_true_bin = (mask_true > 0.5).astype(np.uint8)
        mask_pred_bin = (mask_pred > 0.5).astype(np.uint8)

        tp = (mask_true_bin == 1) & (mask_pred_bin == 1)
        fp = (mask_true_bin == 0) & (mask_pred_bin == 1)
        fn = (mask_true_bin == 1) & (mask_pred_bin == 0)

        overlay = image.copy()
        overlay[tp] = overlay[tp] * (1 - alpha) + np.array([0, 1, 0]) * alpha
        overlay[fp] = overlay[fp] * (1 - alpha) + np.array([1, 0, 0]) * alpha
        overlay[fn] = overlay[fn] * (1 - alpha) + np.array([0, 0, 1]) * alpha

        # Plot
        axes[i, 0].imshow(image)
        axes[i, 0].axis('off')
        if i == 0:
            axes[i, 0].set_title('Image', fontsize=12, fontweight='bold')

        axes[i, 1].imshow(mask_true_bin, cmap='gray')
        axes[i, 1].axis('off')
        if i == 0:
            axes[i, 1].set_title('Ground Truth', fontsize=12, fontweight='bold')

        axes[i, 2].imshow(mask_pred_bin, cmap='gray')
        axes[i, 2].axis('off')
        if i == 0:
            axes[i, 2].set_title('Prediction', fontsize=12, fontweight='bold')

        axes[i, 3].imshow(np.clip(overlay, 0, 1))
        axes[i, 3].axis('off')
        if i == 0:
            axes[i, 3].set_title('Overlay', fontsize=12, fontweight='bold')

    plt.tight_layout()

    grid_path = os.path.join(save_dir, 'batch_grid.png')
    fig.savefig(grid_path, dpi=150, bbox_inches='tight')
    saved_paths.append(grid_path)
    plt.close()

    print(f"Saved {len(saved_paths)} visualizations to {save_dir}")

    return saved_paths


def create_comparison_grid(
    model_predictions: Dict[str, np.ndarray],
    images: np.ndarray,
    masks_true: np.ndarray,
    save_path: str,
    num_samples: int = 4,
    alpha: float = 0.4
) -> plt.Figure:
    """
    Compare multiple models on the same samples.

    Shows: image | GT | model1 | model2 | ...

    Args:
        model_predictions: Dictionary mapping model names to prediction arrays
        images: Batch of images, shape (N, H, W) or (N, H, W, C)
        masks_true: Batch of ground truth masks, shape (N, H, W)
        save_path: Path to save the comparison grid
        num_samples: Number of samples to show
        alpha: Transparency for overlay

    Returns:
        matplotlib Figure object
    """
    setup_plot_style()

    model_names = list(model_predictions.keys())
    num_models = len(model_names)
    num_cols = 2 + num_models  # Image + GT + models

    # Limit samples
    num_samples = min(num_samples, len(images))

    fig, axes = plt.subplots(num_samples, num_cols, figsize=(4 * num_cols, 4 * num_samples))

    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for i in range(num_samples):
        image = np.array(images[i])
        mask_true = np.array(masks_true[i])

        # Normalize image
        if image.max() > 1:
            image = image / 255.0
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[-1] == 1:
            image = np.concatenate([image] * 3, axis=-1)

        mask_true_bin = (mask_true > 0.5).astype(np.uint8)

        # Original image
        axes[i, 0].imshow(image)
        axes[i, 0].axis('off')
        if i == 0:
            axes[i, 0].set_title('Image', fontsize=12, fontweight='bold')

        # Ground truth
        axes[i, 1].imshow(mask_true_bin, cmap='gray')
        axes[i, 1].axis('off')
        if i == 0:
            axes[i, 1].set_title('Ground Truth', fontsize=12, fontweight='bold')

        # Model predictions
        for j, model_name in enumerate(model_names):
            mask_pred = np.array(model_predictions[model_name][i])
            mask_pred_bin = (mask_pred > 0.5).astype(np.uint8)

            # Create overlay
            tp = (mask_true_bin == 1) & (mask_pred_bin == 1)
            fp = (mask_true_bin == 0) & (mask_pred_bin == 1)
            fn = (mask_true_bin == 1) & (mask_pred_bin == 0)

            overlay = image.copy()
            overlay[tp] = overlay[tp] * (1 - alpha) + np.array([0, 1, 0]) * alpha
            overlay[fp] = overlay[fp] * (1 - alpha) + np.array([1, 0, 0]) * alpha
            overlay[fn] = overlay[fn] * (1 - alpha) + np.array([0, 0, 1]) * alpha

            axes[i, 2 + j].imshow(np.clip(overlay, 0, 1))
            axes[i, 2 + j].axis('off')
            if i == 0:
                axes[i, 2 + j].set_title(model_name, fontsize=12, fontweight='bold')

    # Add legend
    legend_patches = [
        mpatches.Patch(color='green', label='TP'),
        mpatches.Patch(color='red', label='FP'),
        mpatches.Patch(color='blue', label='FN')
    ]
    fig.legend(handles=legend_patches, loc='upper right', fontsize=10)

    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved comparison grid to {save_path}")

    return fig


def plot_defect_heatmap(
    prediction_probs: np.ndarray,
    image: np.ndarray,
    save_path: Optional[str] = None,
    colormap: str = 'jet',
    alpha: float = 0.5,
    figsize: Tuple[int, int] = (12, 5),
    title: Optional[str] = None
) -> plt.Figure:
    """
    Visualize defect probability heatmap overlaid on the image.

    Args:
        prediction_probs: Prediction probabilities, shape (H, W), values in [0, 1]
        image: Input image, shape (H, W) or (H, W, C)
        save_path: Optional path to save the figure
        colormap: Colormap for heatmap (default: 'jet')
        alpha: Transparency for heatmap overlay
        figsize: Figure size
        title: Optional title for the figure

    Returns:
        matplotlib Figure object
    """
    setup_plot_style()

    # Normalize image
    image = np.array(image)
    if image.max() > 1:
        image = image / 255.0
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.shape[-1] == 1:
        image = np.concatenate([image] * 3, axis=-1)

    # Ensure probabilities are in [0, 1]
    prediction_probs = np.array(prediction_probs)
    prediction_probs = np.clip(prediction_probs, 0, 1)

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    # Probability heatmap
    im = axes[1].imshow(prediction_probs, cmap=colormap, vmin=0, vmax=1)
    axes[1].set_title('Defect Probability')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # Overlay
    cmap = plt.cm.get_cmap(colormap)
    heatmap_colored = cmap(prediction_probs)[:, :, :3]  # RGB only

    overlay = image * (1 - alpha * prediction_probs[:, :, np.newaxis]) + \
              heatmap_colored * alpha * prediction_probs[:, :, np.newaxis]

    axes[2].imshow(np.clip(overlay, 0, 1))
    axes[2].set_title('Overlay')
    axes[2].axis('off')

    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold')

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved heatmap to {save_path}")

    return fig


class VisualizationManager:
    """
    Manager for batch visualization utilities and organized output generation.

    Provides utilities for:
        - Batch processing of visualizations
        - Organized file output
        - HTML report generation with embedded images
    """

    def __init__(self, output_dir: str, experiment_name: Optional[str] = None):
        """
        Initialize VisualizationManager.

        Args:
            output_dir: Base directory for saving outputs
            experiment_name: Optional name for the experiment
        """
        self.output_dir = Path(output_dir)
        self.experiment_name = experiment_name or datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create directory structure
        self.base_dir = self.output_dir / self.experiment_name
        self.images_dir = self.base_dir / 'images'
        self.heatmaps_dir = self.base_dir / 'heatmaps'
        self.comparisons_dir = self.base_dir / 'comparisons'
        self.reports_dir = self.base_dir / 'reports'

        for directory in [self.images_dir, self.heatmaps_dir,
                         self.comparisons_dir, self.reports_dir]:
            directory.mkdir(parents=True, exist_ok=True)

        self.visualizations = []
        self.metrics_data = {}

        setup_plot_style()

    def add_prediction_visualization(
        self,
        image: np.ndarray,
        mask_true: np.ndarray,
        mask_pred: np.ndarray,
        sample_id: str,
        alpha: float = 0.4
    ) -> str:
        """
        Add a prediction visualization.

        Args:
            image: Input image
            mask_true: Ground truth mask
            mask_pred: Predicted mask
            sample_id: Unique identifier for the sample
            alpha: Overlay transparency

        Returns:
            Path to saved visualization
        """
        save_path = self.images_dir / f'{sample_id}_prediction.png'

        fig = visualize_prediction(
            image, mask_true, mask_pred,
            save_path=str(save_path),
            alpha=alpha,
            title=f'Sample: {sample_id}'
        )
        plt.close(fig)

        self.visualizations.append({
            'type': 'prediction',
            'sample_id': sample_id,
            'path': str(save_path)
        })

        return str(save_path)

    def add_heatmap_visualization(
        self,
        prediction_probs: np.ndarray,
        image: np.ndarray,
        sample_id: str,
        colormap: str = 'jet'
    ) -> str:
        """
        Add a heatmap visualization.

        Args:
            prediction_probs: Prediction probabilities
            image: Input image
            sample_id: Unique identifier for the sample
            colormap: Colormap for heatmap

        Returns:
            Path to saved visualization
        """
        save_path = self.heatmaps_dir / f'{sample_id}_heatmap.png'

        fig = plot_defect_heatmap(
            prediction_probs, image,
            save_path=str(save_path),
            colormap=colormap,
            title=f'Heatmap: {sample_id}'
        )
        plt.close(fig)

        self.visualizations.append({
            'type': 'heatmap',
            'sample_id': sample_id,
            'path': str(save_path)
        })

        return str(save_path)

    def add_batch_visualizations(
        self,
        images: np.ndarray,
        masks_true: np.ndarray,
        masks_pred: np.ndarray,
        sample_ids: Optional[List[str]] = None,
        num_samples: int = 8
    ) -> List[str]:
        """
        Add batch visualizations.

        Args:
            images: Batch of images
            masks_true: Batch of ground truth masks
            masks_pred: Batch of predicted masks
            sample_ids: Optional list of sample identifiers
            num_samples: Maximum number of samples to visualize

        Returns:
            List of saved file paths
        """
        batch_dir = self.images_dir / 'batch'
        batch_dir.mkdir(exist_ok=True)

        saved_paths = visualize_batch_predictions(
            images, masks_true, masks_pred,
            save_dir=str(batch_dir),
            num_samples=num_samples
        )

        num_samples = min(num_samples, len(images))
        if sample_ids is None:
            sample_ids = [f'sample_{i:03d}' for i in range(num_samples)]

        for i, path in enumerate(saved_paths[:-1]):  # Exclude grid
            self.visualizations.append({
                'type': 'batch_prediction',
                'sample_id': sample_ids[i] if i < len(sample_ids) else f'sample_{i}',
                'path': path
            })

        self.visualizations.append({
            'type': 'batch_grid',
            'sample_id': 'batch_overview',
            'path': saved_paths[-1]
        })

        return saved_paths

    def add_model_comparison(
        self,
        model_predictions: Dict[str, np.ndarray],
        images: np.ndarray,
        masks_true: np.ndarray,
        comparison_name: str,
        num_samples: int = 4
    ) -> str:
        """
        Add model comparison visualization.

        Args:
            model_predictions: Dictionary mapping model names to predictions
            images: Batch of images
            masks_true: Batch of ground truth masks
            comparison_name: Name for the comparison
            num_samples: Number of samples to show

        Returns:
            Path to saved comparison grid
        """
        save_path = self.comparisons_dir / f'{comparison_name}_comparison.png'

        fig = create_comparison_grid(
            model_predictions, images, masks_true,
            save_path=str(save_path),
            num_samples=num_samples
        )
        plt.close(fig)

        self.visualizations.append({
            'type': 'model_comparison',
            'sample_id': comparison_name,
            'path': str(save_path),
            'models': list(model_predictions.keys())
        })

        return str(save_path)

    def set_metrics(self, metrics: Dict[str, float]):
        """
        Set metrics data for the report.

        Args:
            metrics: Dictionary of metric names and values
        """
        self.metrics_data = metrics

    def _image_to_base64(self, image_path: str) -> str:
        """Convert image to base64 string for HTML embedding."""
        with open(image_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')

    def generate_html_report(
        self,
        report_name: Optional[str] = None,
        title: Optional[str] = None,
        description: Optional[str] = None,
        embed_images: bool = True
    ) -> str:
        """
        Generate HTML report with embedded images.

        Args:
            report_name: Name for the report file
            title: Report title
            description: Report description
            embed_images: Whether to embed images as base64 (default: True)

        Returns:
            Path to generated HTML report
        """
        report_name = report_name or f'report_{self.experiment_name}'
        title = title or f'Visualization Report: {self.experiment_name}'

        report_path = self.reports_dir / f'{report_name}.html'

        # HTML template
        html_content = f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        h1, h2, h3 {{
            color: #333;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
        }}
        .header h1 {{
            color: white;
            margin: 0;
        }}
        .header p {{
            margin: 10px 0 0 0;
            opacity: 0.9;
        }}
        .section {{
            background: white;
            padding: 25px;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 15px;
            margin-top: 15px;
        }}
        .metric-card {{
            background: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
            text-align: center;
            border-left: 4px solid #667eea;
        }}
        .metric-value {{
            font-size: 24px;
            font-weight: bold;
            color: #667eea;
        }}
        .metric-name {{
            font-size: 12px;
            color: #666;
            text-transform: uppercase;
        }}
        .visualization-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 20px;
            margin-top: 15px;
        }}
        .visualization-card {{
            background: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
        }}
        .visualization-card img {{
            width: 100%;
            height: auto;
            border-radius: 5px;
        }}
        .visualization-card h4 {{
            margin: 0 0 10px 0;
            color: #444;
        }}
        .full-width {{
            grid-column: 1 / -1;
        }}
        .legend {{
            display: flex;
            gap: 20px;
            margin-top: 10px;
            flex-wrap: wrap;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 5px;
        }}
        .legend-color {{
            width: 20px;
            height: 20px;
            border-radius: 3px;
        }}
        .timestamp {{
            color: #888;
            font-size: 14px;
            margin-top: 20px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>{title}</h1>
        {f'<p>{description}</p>' if description else ''}
        <p>Experiment: {self.experiment_name}</p>
    </div>
'''

        # Metrics section
        if self.metrics_data:
            html_content += '''
    <div class="section">
        <h2>Metrics</h2>
        <div class="metrics-grid">
'''
            for name, value in self.metrics_data.items():
                if isinstance(value, float):
                    formatted_value = f'{value:.4f}'
                else:
                    formatted_value = str(value)
                html_content += f'''
            <div class="metric-card">
                <div class="metric-value">{formatted_value}</div>
                <div class="metric-name">{name}</div>
            </div>
'''
            html_content += '''
        </div>
    </div>
'''

        # Legend
        html_content += '''
    <div class="section">
        <h2>Visualization Legend</h2>
        <div class="legend">
            <div class="legend-item">
                <div class="legend-color" style="background-color: #00ff00;"></div>
                <span>True Positive (TP) - Correctly detected defect</span>
            </div>
            <div class="legend-item">
                <div class="legend-color" style="background-color: #ff0000;"></div>
                <span>False Positive (FP) - Incorrectly detected defect</span>
            </div>
            <div class="legend-item">
                <div class="legend-color" style="background-color: #0000ff;"></div>
                <span>False Negative (FN) - Missed defect</span>
            </div>
        </div>
    </div>
'''

        # Group visualizations by type
        viz_by_type = {}
        for viz in self.visualizations:
            viz_type = viz['type']
            if viz_type not in viz_by_type:
                viz_by_type[viz_type] = []
            viz_by_type[viz_type].append(viz)

        # Visualizations sections
        type_titles = {
            'prediction': 'Prediction Visualizations',
            'batch_prediction': 'Batch Predictions',
            'batch_grid': 'Batch Overview',
            'heatmap': 'Probability Heatmaps',
            'model_comparison': 'Model Comparisons'
        }

        for viz_type, visualizations in viz_by_type.items():
            section_title = type_titles.get(viz_type, viz_type.replace('_', ' ').title())

            html_content += f'''
    <div class="section">
        <h2>{section_title}</h2>
        <div class="visualization-grid">
'''
            for viz in visualizations:
                if os.path.exists(viz['path']):
                    if embed_images:
                        img_data = self._image_to_base64(viz['path'])
                        img_src = f'data:image/png;base64,{img_data}'
                    else:
                        img_src = os.path.relpath(viz['path'], self.reports_dir)

                    card_class = 'visualization-card'
                    if viz_type in ['batch_grid', 'model_comparison']:
                        card_class += ' full-width'

                    html_content += f'''
            <div class="{card_class}">
                <h4>{viz['sample_id']}</h4>
                <img src="{img_src}" alt="{viz['sample_id']}">
            </div>
'''

            html_content += '''
        </div>
    </div>
'''

        # Footer
        html_content += f'''
    <div class="timestamp">
        Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    </div>
</body>
</html>
'''

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        print(f"Generated HTML report: {report_path}")

        return str(report_path)

    def get_summary(self) -> Dict:
        """
        Get summary of all visualizations.

        Returns:
            Dictionary with visualization counts and paths
        """
        summary = {
            'experiment_name': self.experiment_name,
            'output_directory': str(self.base_dir),
            'total_visualizations': len(self.visualizations),
            'by_type': {},
            'metrics': self.metrics_data
        }

        for viz in self.visualizations:
            viz_type = viz['type']
            if viz_type not in summary['by_type']:
                summary['by_type'][viz_type] = []
            summary['by_type'][viz_type].append(viz['path'])

        return summary


# Convenience functions for quick visualization
def quick_visualize(
    image: np.ndarray,
    mask_true: np.ndarray,
    mask_pred: np.ndarray,
    show: bool = True
) -> plt.Figure:
    """
    Quick visualization without saving.

    Args:
        image: Input image
        mask_true: Ground truth mask
        mask_pred: Predicted mask
        show: Whether to display the figure

    Returns:
        matplotlib Figure
    """
    fig = visualize_prediction(image, mask_true, mask_pred)
    if show:
        plt.show()
    return fig


def quick_heatmap(
    prediction_probs: np.ndarray,
    image: np.ndarray,
    show: bool = True
) -> plt.Figure:
    """
    Quick heatmap visualization without saving.

    Args:
        prediction_probs: Prediction probabilities
        image: Input image
        show: Whether to display the figure

    Returns:
        matplotlib Figure
    """
    fig = plot_defect_heatmap(prediction_probs, image)
    if show:
        plt.show()
    return fig


if __name__ == '__main__':
    # Demo usage
    print("Visualization module loaded successfully")

    # Create dummy data for demonstration
    np.random.seed(42)
    H, W = 256, 256

    # Create sample image
    image = np.random.rand(H, W, 3)

    # Create sample masks
    mask_true = np.zeros((H, W))
    mask_true[50:150, 50:150] = 1  # Square defect region

    mask_pred = np.zeros((H, W))
    mask_pred[60:160, 60:160] = 1  # Slightly offset prediction

    # Create probability map
    probs = np.zeros((H, W))
    y, x = np.ogrid[:H, :W]
    probs = np.exp(-((x - 110)**2 + (y - 110)**2) / (2 * 40**2))

    print("\nDemo visualization functions:")
    print("1. visualize_prediction() - Overlay GT and prediction")
    print("2. visualize_batch_predictions() - Grid of comparisons")
    print("3. create_comparison_grid() - Multi-model comparison")
    print("4. plot_defect_heatmap() - Probability heatmap")
    print("5. VisualizationManager - Full visualization pipeline")

    # Example of using VisualizationManager
    print("\nExample VisualizationManager usage:")
    print("""
    manager = VisualizationManager('./visualizations', 'my_experiment')

    # Add visualizations
    manager.add_prediction_visualization(image, mask_true, mask_pred, 'sample_001')
    manager.add_heatmap_visualization(probs, image, 'sample_001')

    # Set metrics
    manager.set_metrics({'IoU': 0.85, 'Dice': 0.91, 'Precision': 0.88})

    # Generate report
    manager.generate_html_report(title='Defect Detection Results')
    """)
