"""Command router for analyze-december command."""

import argparse
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from commands.analyze_december.analysis import analyze_december
from commands.analyze_december.visualizations import (
    plot_ranking_position,
    plot_cluster_assignment,
    plot_distribution
)


def format_analysis_report(analysis_results: dict):
    """Format and display analysis report."""
    year = analysis_results['year']
    stats = analysis_results.get('statistics', {})
    rankings = analysis_results.get('rankings', {})
    
    print(f"\n{'='*80}")
    print(f"December {year} Analysis")
    print(f"{'='*80}\n")
    
    # Statistics
    print("Statistics:")
    if stats:
        print(f"  Max Temperature: {stats.get('max_temp', 'N/A'):.2f}°C")
        print(f"  Min Temperature: {stats.get('min_temp', 'N/A'):.2f}°C")
        print(f"  Mean Temperature: {stats.get('mean_temp', 'N/A'):.2f}°C")
        print(f"  Median Temperature: {stats.get('median_temp', 'N/A'):.2f}°C")
        print(f"  Standard Deviation: {stats.get('std_temp', 'N/A'):.2f}°C")
        print(f"  Variance: {stats.get('variance_temp', 'N/A'):.2f}")
        print(f"  Range: {stats.get('range_temp', 'N/A'):.2f}°C")
        print(f"  Coldest Day: {stats.get('coldest_day', 'N/A'):.2f}°C")
        print(f"  Warmest Day: {stats.get('warmest_day', 'N/A'):.2f}°C")
    
    print()
    
    # Historical Comparison
    print("Historical Comparison:")
    
    for method_name, method_data in rankings.items():
        if 'error' in method_data:
            print(f"  {method_name.upper()}: Error - {method_data['error']}")
            continue
        
        rank = method_data.get('rank', 'N/A')
        total = method_data.get('total_years', 'N/A')
        percentile = method_data.get('percentile', 'N/A')
        score = method_data.get('score', 'N/A')
        
        # Determine description
        if isinstance(percentile, (int, float)):
            if percentile < 25:
                desc = "Very cold"
            elif percentile < 50:
                desc = "Cold"
            elif percentile < 75:
                desc = "Moderately warm"
            else:
                desc = "Warm"
        else:
            desc = "N/A"
        
        print(f"  {method_name.upper()} Method:")
        print(f"    Rank: {rank} out of {total} ({percentile:.1f}th percentile - {desc})")
        print(f"    Score: {score:.4f}")
        
        if isinstance(percentile, (int, float)):
            colder_than = percentile  # % of winters that are colder (from cold end)
            warmer_than = 100 - percentile  # % of winters that are warmer
            print(f"    Colder than: {colder_than:.1f}% of historical Decembers")
            print(f"    Warmer than: {warmer_than:.1f}% of historical Decembers")
        print()
    
    # Cluster Assignment
    if 'cluster_assignment' in analysis_results and analysis_results['cluster_assignment'] is not None:
        cluster_num = analysis_results['cluster_assignment']
        cluster_char = analysis_results.get('cluster_characteristics', {})
        
        print("Cluster Assignment:")
        print(f"  Cluster: {cluster_num}")
        
        # Determine cluster name based on mean temperature
        cluster_name = f"Cluster {cluster_num}"
        if cluster_char and cluster_char.get('mean_temp_in_cluster'):
            mean_temp = cluster_char['mean_temp_in_cluster']
            # Get all cluster means to determine relative position
            if 'all_cluster_means' in analysis_results:
                all_means = analysis_results['all_cluster_means']
                if len(all_means) >= 2:
                    sorted_clusters = sorted(all_means.items(), key=lambda x: x[1])
                    cluster_positions = {c: i for i, (c, _) in enumerate(sorted_clusters)}
                    position = cluster_positions.get(cluster_num, 1)
                    if position == 0:
                        cluster_name = "Cold winters"
                    elif position == len(sorted_clusters) - 1:
                        cluster_name = "Warm winters"
                    else:
                        cluster_name = "Moderate winters"
                else:
                    # Fallback: use temperature threshold
                    if mean_temp < 20.5:
                        cluster_name = "Cold winters"
                    elif mean_temp < 21.5:
                        cluster_name = "Moderate winters"
                    else:
                        cluster_name = "Warm winters"
            else:
                # Fallback: use temperature threshold
                if mean_temp < 20.5:
                    cluster_name = "Cold winters"
                elif mean_temp < 21.5:
                    cluster_name = "Moderate winters"
                else:
                    cluster_name = "Warm winters"
        
        print(f"  Cluster Name: {cluster_name}")
        
        if cluster_char:
            print(f"  Cluster Size: {cluster_char.get('cluster_size', 'N/A')} years")
            if cluster_char.get('mean_temp_in_cluster'):
                print(f"  Mean Temperature in Cluster: {cluster_char['mean_temp_in_cluster']:.2f}°C")
            if cluster_char.get('typical_years'):
                print(f"  Typical Years: {', '.join(map(str, cluster_char['typical_years'][:10]))}")
        
        print()
    
    print(f"{'='*80}\n")


def handle_analyze_december(args):
    """Handle analyze-december command."""
    year = args.year
    csv_path = args.csv_path
    method = args.method or 'all'
    
    # Perform analysis
    try:
        analysis_results = analyze_december(year, csv_path, method)
    except Exception as e:
        print(f"Error analyzing December {year}: {e}")
        sys.exit(1)
    
    # Display report
    format_analysis_report(analysis_results)
    
    # Generate visualizations if requested
    if args.plot:
        # Ranking position plot
        if method in ['pca', 'all']:
            plot_ranking_position(analysis_results, method='pca')
        if method in ['clustering', 'all']:
            plot_ranking_position(analysis_results, method='clustering')
        if method in ['weighted', 'all']:
            plot_ranking_position(analysis_results, method='weighted')
        
        # Cluster assignment plot (only if clustering method used)
        if method in ['clustering', 'all'] and analysis_results.get('cluster_assignment') is not None:
            plot_cluster_assignment(analysis_results)
        
        # Distribution plot
        if method in ['pca', 'all']:
            plot_distribution(analysis_results, method='pca')
        if method in ['clustering', 'all']:
            plot_distribution(analysis_results, method='clustering')
        if method in ['weighted', 'all']:
            plot_distribution(analysis_results, method='weighted')
    
    # Export if requested
    if args.output == 'json':
        import json
        output_file = args.output_file or f'december_{year}_analysis.json'
        with open(output_file, 'w') as f:
            json.dump(analysis_results, f, indent=2, default=str)
        print(f"Results exported to {output_file}")


def setup_parser(parser):
    """Set up parser for analyze-december command."""
    parser.add_argument('year', type=int, help='Year to analyze (e.g., 2025)')
    parser.add_argument('--csv-path', help='Path to December data CSV file')
    parser.add_argument('--method', choices=['pca', 'clustering', 'weighted', 'all'], 
                       default='all', help='Ranking method to use (default: all)')
    parser.add_argument('--plot', action='store_true', help='Generate visualizations')
    parser.add_argument('--output', choices=['json'], help='Export format')
    parser.add_argument('--output-file', help='Output file path (for json)')
    parser.set_defaults(func=handle_analyze_december)


def main(args):
    """Main entry point for analyze-december command."""
    if hasattr(args, 'func'):
        args.func(args)
    else:
        print("Error: Year not specified")
        sys.exit(1)

