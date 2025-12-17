"""Visualization utilities for temperature analysis."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict
from scipy import stats


def get_plot_path(command_name: str, filename: str) -> str:
    """
    Get the path for a plot file, organizing by command name.
    
    Args:
        command_name: Name of the command (e.g., 'rank-winters', 'analyze-trends')
        filename: Name of the plot file
        
    Returns:
        Full path to the plot file in plots/command_name/ directory
    """
    plot_dir = Path('plots') / command_name
    plot_dir.mkdir(parents=True, exist_ok=True)
    return str(plot_dir / filename)


def plot_year_wise_scores(
    results_df: pd.DataFrame,
    method_name: str,
    output_file: Optional[str] = None
) -> None:
    """
    Create a bar chart showing year-wise scores.
    
    Args:
        results_df: DataFrame with columns 'year', 'score', and other metrics
        method_name: Name of the ranking method (for title)
        output_file: Optional output file path. If None, uses default naming
    """
    # Filter out 2024 (incomplete data)
    results_filtered = results_df[results_df['year'] != 2024].copy()
    
    # Sort by year for chronological display
    results_sorted = results_filtered.sort_values('year').copy()
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Get years and scores
    years = results_sorted['year'].values
    scores = results_sorted['score'].values
    
    # Create color gradient based on scores
    # Normalize scores to 0-1 range for colormap
    score_min = scores.min()
    score_max = scores.max()
    score_range = score_max - score_min
    
    if score_range > 0:
        normalized_scores = (scores - score_min) / score_range
    else:
        normalized_scores = np.zeros_like(scores)
    
    # Use a colormap: blue (cold/low scores) to red (warm/high scores)
    # For coldness scores, lower = colder, so we want blue for lower scores
    colors = plt.cm.RdYlBu_r(normalized_scores)  # Reversed: blue for low, red for high
    
    # Create bar chart
    bars = ax.bar(range(len(years)), scores, color=colors, edgecolor='black', linewidth=0.5)
    
    # Set x-axis labels to years
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels(years, rotation=45, ha='right')
    
    # Labels and title
    ax.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('Coldness Score', fontsize=12, fontweight='bold')
    ax.set_title(f'Winter Rankings by Year - {method_name.upper()} Method', 
                 fontsize=14, fontweight='bold', pad=20)
    
    # Add grid for better readability
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_axisbelow(True)
    
    # Add value labels on bars (optional, but helpful for small charts)
    # Only add labels if there aren't too many bars
    if len(years) <= 50:
        for i, (bar, score) in enumerate(zip(bars, scores)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{score:.2f}',
                   ha='center', va='bottom' if height >= 0 else 'top',
                   fontsize=8, rotation=90)
    
    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    
    # Save or show
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Bar chart saved to {output_file}")
    else:
        # Default filename based on method
        default_file = f'rank_winters_{method_name.lower()}_scores.png'
        plt.savefig(default_file, dpi=300, bbox_inches='tight')
        print(f"Bar chart saved to {default_file}")
    
    plt.close()


def plot_trend_analysis(
    results_df: pd.DataFrame,
    method_name: str,
    trend_method: str,
    trend_stats: Dict,
    output_file: str
) -> None:
    """
    Create a plot showing scores with trend line overlay.
    
    Args:
        results_df: DataFrame with columns 'year', 'score', and other metrics
        method_name: Name of the ranking method (for title)
        trend_method: Name of the trend analysis method
        trend_stats: Dictionary with trend statistics
        output_file: Output file path for plot
    """
    # Filter out 2024 and sort by year
    results_filtered = results_df[results_df['year'] != 2024].copy()
    results_sorted = results_filtered.sort_values('year').copy()
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Get years and scores
    years = results_sorted['year'].values
    scores = results_sorted['score'].values
    
    # Plot based on trend method
    if trend_method == 'mann-kendall':
        # For Mann-Kendall, use bar chart
        # Create color gradient based on scores
        score_min = scores.min()
        score_max = scores.max()
        score_range = score_max - score_min
        
        if score_range > 0:
            normalized_scores = (scores - score_min) / score_range
        else:
            normalized_scores = np.zeros_like(scores)
        
        # Detect outliers using IQR method
        Q1 = np.percentile(scores, 25)
        Q3 = np.percentile(scores, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Identify outliers
        is_outlier = (scores < lower_bound) | (scores > upper_bound)
        
        # Create colors: outliers in red, others in light blue
        colors = []
        for outlier in is_outlier:
            if outlier:
                colors.append('red')
            else:
                colors.append('lightblue')
        
        # If scores are negative, normalize to show all bars starting from 0
        # This makes the visualization clearer while preserving relative differences
        score_offset = 0
        if score_min < 0:
            # Shift all scores so the minimum becomes 0
            score_offset = score_min
            display_scores = scores - score_offset
            bars = ax.bar(range(len(years)), display_scores, color=colors, edgecolor='black', linewidth=0.5, zorder=3)
        else:
            # All scores are positive, use normal bars
            bars = ax.bar(range(len(years)), scores, color=colors, edgecolor='black', linewidth=0.5, zorder=3)
        
        # Add legend for outliers
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='lightblue', edgecolor='black', label='Normal Years'),
            Patch(facecolor='red', edgecolor='black', label='Outliers')
        ]
        ax.legend(handles=legend_elements, loc='best')
        
        # Set x-axis labels to years
        ax.set_xticks(range(len(years)))
        ax.set_xticklabels(years, rotation=45, ha='right')
    else:
        # For other methods, use scatter plot
        ax.scatter(years, scores, alpha=0.6, s=50, color='steelblue', label='Scores', zorder=3)
    
    # Add trend line based on method
    if trend_method == 'linear' and 'slope' in trend_stats and not np.isnan(trend_stats.get('slope', np.nan)):
        slope = trend_stats['slope']
        intercept = trend_stats['intercept']
        trend_line = slope * years + intercept
        ax.plot(years, trend_line, 'r--', linewidth=2, label=f'Trend Line (slope={slope:.6f})', zorder=2)
        
        # Add confidence interval if available
        if 'confidence_interval_95' in trend_stats:
            ci = trend_stats['confidence_interval_95']
            if ci[0] is not None and ci[1] is not None:
                # Calculate upper and lower bounds
                ci_lower_line = ci[0] * years + intercept
                ci_upper_line = ci[1] * years + intercept
                ax.fill_between(years, ci_lower_line, ci_upper_line, alpha=0.2, color='red', 
                               label='95% Confidence Interval', zorder=1)
    
    elif trend_method == 'moving-avg':
        # Plot moving averages
        for key, value in trend_stats.items():
            if isinstance(value, dict) and 'years' in value:
                window = key.replace('ma_', '')
                ma_years = np.array(value['years'])
                ma_values = np.array(value['values'])
                ax.plot(ma_years, ma_values, linewidth=2, label=f'{window}-Year Moving Average', zorder=2)
    
    # Labels and title
    ax.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('Coldness Score', fontsize=12, fontweight='bold')
    
    # Build title with trend information
    title = f'Trend Analysis - {method_name.upper()} Method ({trend_method.upper()})'
    if trend_method == 'linear':
        direction = trend_stats.get('trend_direction', 'unknown')
        if 'warming' in direction:
            trend_text = "WARMING TREND"
        elif 'cooling' in direction:
            trend_text = "COOLING TREND"
        else:
            trend_text = "NO SIGNIFICANT TREND"
        p_val = trend_stats.get('p_value', 1)
        if p_val < 0.05:
            title += f"\n{trend_text} (p={p_val:.4f})"
    
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_axisbelow(True)
    
    # Add legend (only if not already added for Mann-Kendall)
    if trend_method != 'mann-kendall':
        ax.legend(loc='best')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Trend analysis plot saved to {output_file}")
    
    plt.close()


def plot_yearly_warmness_scores(
    results_df: pd.DataFrame,
    method_name: str,
    metric: str,
    output_file: str
) -> None:
    """
    Create a bar chart showing year-wise warmness scores.
    
    Args:
        results_df: DataFrame with columns 'year', 'score', and other metrics
        method_name: Name of the ranking method (for title)
        metric: Temperature metric used (max/mean/min/all)
        output_file: Output file path for plot
    """
    # Filter out 2024 (incomplete data)
    results_filtered = results_df[results_df['year'] != 2024].copy()
    
    # Sort by year for chronological display
    results_sorted = results_filtered.sort_values('year').copy()
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Get years and scores
    years = results_sorted['year'].values
    scores = results_sorted['score'].values
    
    # Create color gradient based on scores
    # Normalize scores to 0-1 range for colormap
    score_min = scores.min()
    score_max = scores.max()
    score_range = score_max - score_min
    
    if score_range > 0:
        normalized_scores = (scores - score_min) / score_range
    else:
        normalized_scores = np.zeros_like(scores)
    
    # Use a colormap: blue (cool/low scores) to red (warm/high scores)
    colors = plt.cm.RdYlBu(normalized_scores)  # Blue for low, red for high
    
    # Create bar chart
    bars = ax.bar(range(len(years)), scores, color=colors, edgecolor='black', linewidth=0.5)
    
    # Set x-axis labels to years
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels(years, rotation=45, ha='right')
    
    # Labels and title
    ax.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('Warmness Score', fontsize=12, fontweight='bold')
    ax.set_title(f'Yearly Warmness Rankings by Year - {method_name.upper()} Method ({metric.upper()})', 
                 fontsize=14, fontweight='bold', pad=20)
    
    # Add grid for better readability
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_axisbelow(True)
    
    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    
    # Save
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Bar chart saved to {output_file}")
    
    plt.close()


def plot_yearly_trend_analysis(
    results_df: pd.DataFrame,
    method_name: str,
    metric: str,
    trend_method: str,
    trend_stats: Dict,
    output_file: str
) -> None:
    """
    Create a plot showing yearly warmness scores with trend line overlay.
    
    Args:
        results_df: DataFrame with columns 'year', 'score', and other metrics
        method_name: Name of the ranking method (for title)
        metric: Temperature metric used (max/mean/min/all)
        trend_method: Name of the trend analysis method
        trend_stats: Dictionary with trend statistics
        output_file: Output file path for plot
    """
    # Filter out 2024 and sort by year
    results_filtered = results_df[results_df['year'] != 2024].copy()
    results_sorted = results_filtered.sort_values('year').copy()
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Get years and scores
    years = results_sorted['year'].values
    scores = results_sorted['score'].values
    
    # Plot based on trend method
    if trend_method == 'mann-kendall':
        # For Mann-Kendall, use bar chart
        score_min = scores.min()
        score_max = scores.max()
        
        # Detect outliers using IQR method
        Q1 = np.percentile(scores, 25)
        Q3 = np.percentile(scores, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Identify outliers
        is_outlier = (scores < lower_bound) | (scores > upper_bound)
        
        # Create colors: outliers in red, others in light blue
        colors = []
        for outlier in is_outlier:
            if outlier:
                colors.append('red')
            else:
                colors.append('lightblue')
        
        # If scores are negative, normalize to show all bars starting from 0
        # This makes the visualization clearer while preserving relative differences
        score_offset = 0
        if score_min < 0:
            # Shift all scores so the minimum becomes 0
            score_offset = score_min
            display_scores = scores - score_offset
            bars = ax.bar(range(len(years)), display_scores, color=colors, edgecolor='black', linewidth=0.5, zorder=3)
        else:
            # All scores are positive, use normal bars
            bars = ax.bar(range(len(years)), scores, color=colors, edgecolor='black', linewidth=0.5, zorder=3)
        
        # Add legend for outliers
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='lightblue', edgecolor='black', label='Normal Years'),
            Patch(facecolor='red', edgecolor='black', label='Outliers')
        ]
        ax.legend(handles=legend_elements, loc='best')
        
        # Set x-axis labels to years
        ax.set_xticks(range(len(years)))
        ax.set_xticklabels(years, rotation=45, ha='right')
    else:
        # For other methods, use scatter plot
        ax.scatter(years, scores, alpha=0.6, s=50, color='steelblue', label='Warmness Scores', zorder=3)
    
    # Add trend line based on method
    if trend_method == 'linear' and 'slope' in trend_stats and not np.isnan(trend_stats.get('slope', np.nan)):
        slope = trend_stats['slope']
        intercept = trend_stats['intercept']
        trend_line = slope * years + intercept
        ax.plot(years, trend_line, 'r--', linewidth=2, label=f'Trend Line (slope={slope:.6f})', zorder=2)
        
        # Add confidence interval if available
        if 'confidence_interval_95' in trend_stats:
            ci = trend_stats['confidence_interval_95']
            if ci[0] is not None and ci[1] is not None:
                # Calculate upper and lower bounds
                ci_lower_line = ci[0] * years + intercept
                ci_upper_line = ci[1] * years + intercept
                ax.fill_between(years, ci_lower_line, ci_upper_line, alpha=0.2, color='red', 
                               label='95% Confidence Interval', zorder=1)
    
    elif trend_method == 'moving-avg':
        # Plot moving averages
        for key, value in trend_stats.items():
            if isinstance(value, dict) and 'years' in value:
                window = key.replace('ma_', '')
                ma_years = np.array(value['years'])
                ma_values = np.array(value['values'])
                ax.plot(ma_years, ma_values, linewidth=2, label=f'{window}-Year Moving Average', zorder=2)
    
    # Labels and title
    ax.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('Warmness Score', fontsize=12, fontweight='bold')
    
    # Build title with trend information
    title = f'Yearly Warmness Trend Analysis - {method_name.upper()} Method ({metric.upper()}, {trend_method.upper()})'
    if trend_method == 'linear':
        direction = trend_stats.get('trend_direction', 'unknown')
        if 'warming' in direction:
            trend_text = "WARMING TREND"
        elif 'cooling' in direction:
            trend_text = "COOLING TREND"
        else:
            trend_text = "NO SIGNIFICANT TREND"
        p_val = trend_stats.get('p_value', 1)
        if p_val < 0.05:
            title += f"\n{trend_text} (p={p_val:.4f})"
    
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_axisbelow(True)
    
    # Add legend
    ax.legend(loc='best')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Trend analysis plot saved to {output_file}")
    
    plt.close()

