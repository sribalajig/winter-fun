"""Visualization functions for December analysis."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, Optional
from utils.visualization import get_plot_path


def plot_ranking_position(
    analysis_results: Dict,
    method: str = 'pca',
    output_file: Optional[str] = None
) -> None:
    """
    Create bar chart showing December position in historical ranking.
    
    Args:
        analysis_results: Results from analyze_december function
        method: Ranking method to visualize (pca/clustering/weighted)
        output_file: Output file path
    """
    year = analysis_results['year']
    
    # Load historical rankings
    from utils.data_loader import load_winter_data
    from commands.rank_winters.features import extract_features_for_all_winters
    
    historical_data = load_winter_data("daily_temparatures.csv")
    historical_features = extract_features_for_all_winters(historical_data)
    
    # Get rankings
    if method == 'pca':
        from commands.rank_winters.methods.pca import rank_winters_pca
        rankings = rank_winters_pca(historical_features)
    elif method == 'clustering':
        from commands.rank_winters.methods.clustering import rank_winters_clustering
        rankings = rank_winters_clustering(historical_features, n_clusters=3)
    elif method == 'weighted':
        from commands.rank_winters.methods.weighted import rank_winters_weighted
        rankings = rank_winters_weighted(historical_features)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Sort by rank
    rankings = rankings.sort_values('rank')
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))
    
    years = rankings['year'].values
    scores = rankings['score'].values
    
    # Find target year position
    target_idx = None
    if year in years:
        target_idx = np.where(years == year)[0][0]
    
    # Create colors: highlight target year in red, others in light blue
    colors = ['lightblue'] * len(years)
    if target_idx is not None:
        colors[target_idx] = 'red'
    
    # Create bar chart
    bars = ax.bar(range(len(years)), scores, color=colors, edgecolor='black', linewidth=0.5)
    
    # Set x-axis labels
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels(years, rotation=45, ha='right')
    
    # Labels and title
    ax.set_xlabel('Year (Ranked by Coldness)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Coldness Score', fontsize=12, fontweight='bold')
    
    rank_info = ""
    if 'rankings' in analysis_results and method in analysis_results['rankings']:
        rank_data = analysis_results['rankings'][method]
        if 'rank' in rank_data:
            rank_info = f"\nDecember {year}: Rank {rank_data['rank']} of {rank_data['total_years']}"
    
    ax.set_title(f'December Rankings - {method.upper()} Method{rank_info}', 
                 fontsize=14, fontweight='bold', pad=20)
    
    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_axisbelow(True)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='lightblue', edgecolor='black', label='Historical Decembers'),
        Patch(facecolor='red', edgecolor='black', label=f'December {year}')
    ]
    ax.legend(handles=legend_elements, loc='best')
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Ranking position plot saved to {output_file}")
    else:
        filename = f'ranking_position_{year}_{method}.png'
        plot_file = get_plot_path('analyze-december', filename)
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"Ranking position plot saved to {plot_file}")
    
    plt.close()


def plot_cluster_assignment(
    analysis_results: Dict,
    output_file: Optional[str] = None
) -> None:
    """
    Create visualization showing cluster assignment.
    
    Args:
        analysis_results: Results from analyze_december function
        output_file: Output file path
    """
    year = analysis_results['year']
    
    if 'cluster_assignment' not in analysis_results or analysis_results['cluster_assignment'] is None:
        print("No cluster assignment available. Run analysis with clustering method.")
        return
    
    # Load historical data and get cluster assignments
    from utils.data_loader import load_winter_data
    from commands.rank_winters.features import extract_features_for_all_winters
    from commands.rank_winters.methods.clustering import rank_winters_clustering
    
    historical_data = load_winter_data("daily_temparatures.csv")
    historical_features = extract_features_for_all_winters(historical_data)
    
    # Add target year features
    if year not in historical_features.index:
        historical_features.loc[year] = pd.Series(analysis_results['features'])
    
    rankings = rank_winters_clustering(historical_features, n_clusters=3)
    
    # Get cluster info
    cluster_num = analysis_results['cluster_assignment']
    cluster_data = rankings[rankings['cluster'] == cluster_num]
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Cluster membership bar chart
    cluster_counts = rankings['cluster'].value_counts().sort_index()
    colors_clusters = ['#1f77b4', '#ff7f0e', '#2ca02c']  # Blue, Orange, Green
    
    bars = ax1.bar(cluster_counts.index, cluster_counts.values, 
                   color=[colors_clusters[int(i)] for i in cluster_counts.index],
                   edgecolor='black', linewidth=1.5)
    
    # Highlight target year's cluster
    if cluster_num in cluster_counts.index:
        bars[list(cluster_counts.index).index(cluster_num)].set_color('red')
        bars[list(cluster_counts.index).index(cluster_num)].set_edgecolor('darkred')
        bars[list(cluster_counts.index).index(cluster_num)].set_linewidth(3)
    
    ax1.set_xlabel('Cluster', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Number of Years', fontsize=12, fontweight='bold')
    ax1.set_title(f'Cluster Membership\nDecember {year} belongs to Cluster {cluster_num}', 
                  fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Mean temperatures by cluster
    cluster_means = rankings.groupby('cluster')['mean_temp'].mean() if 'mean_temp' in rankings.columns else None
    
    if cluster_means is not None:
        bars2 = ax2.bar(cluster_means.index, cluster_means.values,
                       color=[colors_clusters[int(i)] for i in cluster_means.index],
                       edgecolor='black', linewidth=1.5)
        
        # Highlight target cluster
        if cluster_num in cluster_means.index:
            bars2[list(cluster_means.index).index(cluster_num)].set_color('red')
            bars2[list(cluster_means.index).index(cluster_num)].set_edgecolor('darkred')
            bars2[list(cluster_means.index).index(cluster_num)].set_linewidth(3)
        
        ax2.set_xlabel('Cluster', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Mean Temperature (°C)', fontsize=12, fontweight='bold')
        ax2.set_title('Mean Temperature by Cluster', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Cluster assignment plot saved to {output_file}")
    else:
        filename = f'cluster_assignment_{year}.png'
        plot_file = get_plot_path('analyze-december', filename)
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"Cluster assignment plot saved to {plot_file}")
    
    plt.close()


def plot_distribution(
    analysis_results: Dict,
    method: str = 'pca',
    output_file: Optional[str] = None
) -> None:
    """
    Create distribution plot showing where December falls in historical distribution.
    
    Args:
        analysis_results: Results from analyze_december function
        method: Ranking method to use (pca/clustering/weighted)
        output_file: Output file path
    """
    year = analysis_results['year']
    
    # Load historical rankings
    from utils.data_loader import load_winter_data
    from commands.rank_winters.features import extract_features_for_all_winters
    
    historical_data = load_winter_data("daily_temparatures.csv")
    historical_features = extract_features_for_all_winters(historical_data)
    
    # Get rankings
    if method == 'pca':
        from commands.rank_winters.methods.pca import rank_winters_pca
        rankings = rank_winters_pca(historical_features)
    elif method == 'clustering':
        from commands.rank_winters.methods.clustering import rank_winters_clustering
        rankings = rank_winters_clustering(historical_features, n_clusters=3)
    elif method == 'weighted':
        from commands.rank_winters.methods.weighted import rank_winters_weighted
        rankings = rank_winters_weighted(historical_features)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    scores = rankings['score'].values
    
    # Get target year score
    target_score = None
    if 'rankings' in analysis_results and method in analysis_results['rankings']:
        if 'score' in analysis_results['rankings'][method]:
            target_score = analysis_results['rankings'][method]['score']
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Create histogram
    n, bins, patches = ax.hist(scores, bins=30, color='lightblue', edgecolor='black', alpha=0.7, label='Historical Decembers')
    
    # Mark target year
    if target_score is not None:
        ax.axvline(x=target_score, color='red', linewidth=3, linestyle='--', 
                  label=f'December {year} (Score: {target_score:.2f})')
    
    # Add percentile lines
    percentiles = [25, 50, 75, 90]
    percentile_values = np.percentile(scores, percentiles)
    colors_percentile = ['orange', 'green', 'blue', 'purple']
    
    for p_val, p_col in zip(percentile_values, colors_percentile):
        ax.axvline(x=p_val, color=p_col, linewidth=1.5, linestyle=':', alpha=0.7)
    
    # Add percentile labels
    for p, p_val, p_col in zip(percentiles, percentile_values, colors_percentile):
        ax.text(p_val, ax.get_ylim()[1] * 0.9, f'{p}th', 
               rotation=90, ha='right', va='top', color=p_col, fontweight='bold')
    
    # Labels and title
    ax.set_xlabel('Coldness Score', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    
    percentile_info = ""
    if 'percentile_position' in analysis_results and method in analysis_results['percentile_position']:
        pct = analysis_results['percentile_position'][method]
        percentile_info = f"\nDecember {year}: {pct:.1f}th percentile"
    
    ax.set_title(f'Historical Distribution - {method.upper()} Method{percentile_info}', 
                 fontsize=14, fontweight='bold', pad=20)
    
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_axisbelow(True)
    ax.legend(loc='best')
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Distribution plot saved to {output_file}")
    else:
        filename = f'distribution_{year}_{method}.png'
        plot_file = get_plot_path('analyze-december', filename)
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"Distribution plot saved to {plot_file}")
    
    plt.close()

