"""Command router for analyze-yearly-trends command."""

import argparse
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.data_loader import load_full_year_data
from utils.visualization import plot_yearly_trend_analysis, get_plot_path
from commands.score_yearly_warmness.features import extract_yearly_features_for_all_years
from commands.score_yearly_warmness.methods.pca import score_yearly_warmness_pca
from commands.score_yearly_warmness.methods.clustering import score_yearly_warmness_clustering
from commands.score_yearly_warmness.methods.weighted import score_yearly_warmness_weighted
from commands.analyze_trends.methods.linear import analyze_linear_trend
from commands.analyze_trends.methods.mann_kendall import analyze_mann_kendall_trend
from commands.analyze_trends.methods.moving_avg import analyze_moving_average_trend


def format_trend_report(results_df, method_name: str, metric: str, trend_method: str = 'linear'):
    """Format and display trend analysis report."""
    print(f"\n{'='*80}")
    print(f"Yearly Warmness Trend Analysis Report - {method_name.upper()} Method")
    print(f"Metric: {metric.upper()}, Analysis Method: {trend_method.upper()}")
    print(f"{'='*80}\n")
    
    # Filter out 2024
    data = results_df[results_df['year'] != 2024].sort_values('year').copy()
    
    if trend_method == 'linear':
        trend_stats = analyze_linear_trend(results_df)
        
        print("Linear Regression Trend Analysis:")
        print(f"  Years Analyzed: {trend_stats.get('years_analyzed', 'N/A')}")
        print(f"  Year Range: {trend_stats.get('year_range', ('N/A', 'N/A'))[0]} - {trend_stats.get('year_range', ('N/A', 'N/A'))[1]}")
        print(f"  Slope: {trend_stats.get('slope', 0):.6f} per year")
        print(f"  Trend Magnitude: {trend_stats.get('trend_magnitude', 0):.4f} per decade")
        print(f"  R-squared: {trend_stats.get('r_squared', 0):.4f}")
        print(f"  P-value: {trend_stats.get('p_value', 1):.6f}")
        
        # Interpret significance
        p_val = trend_stats.get('p_value', 1)
        if p_val < 0.01:
            sig_level = "Highly Significant (p < 0.01)"
        elif p_val < 0.05:
            sig_level = "Significant (p < 0.05)"
        else:
            sig_level = "Not Significant (p >= 0.05)"
        print(f"  Significance: {sig_level}")
        
        # Trend direction
        direction = trend_stats.get('trend_direction', 'unknown')
        if 'warming' in direction:
            print(f"  Trend Direction: WARMING")
        elif 'cooling' in direction:
            print(f"  Trend Direction: COOLING")
        else:
            print(f"  Trend Direction: NO SIGNIFICANT TREND")
        
        print(f"  95% Confidence Interval: ({trend_stats.get('confidence_interval_95', (0, 0))[0]:.6f}, {trend_stats.get('confidence_interval_95', (0, 0))[1]:.6f})")
        
    elif trend_method == 'mann-kendall':
        trend_stats = analyze_mann_kendall_trend(results_df)
        
        print("Mann-Kendall Trend Test:")
        print(f"  Kendall's Tau: {trend_stats.get('tau', 0):.4f}")
        print(f"  P-value: {trend_stats.get('p_value', 1):.6f}")
        print(f"  Z-statistic: {trend_stats.get('z_statistic', 0):.4f}")
        
        # Interpret significance
        p_val = trend_stats.get('p_value', 1)
        if p_val < 0.01:
            sig_level = "Highly Significant (p < 0.01)"
        elif p_val < 0.05:
            sig_level = "Significant (p < 0.05)"
        else:
            sig_level = "Not Significant (p >= 0.05)"
        print(f"  Significance: {sig_level}")
        
        # Trend direction
        direction = trend_stats.get('trend_direction', 'unknown')
        if 'warming' in direction:
            print(f"  Trend Direction: WARMING")
        elif 'cooling' in direction:
            print(f"  Trend Direction: COOLING")
        else:
            print(f"  Trend Direction: NO SIGNIFICANT TREND")
    
    elif trend_method == 'moving-avg':
        trend_stats = analyze_moving_average_trend(results_df)
        
        print("Moving Average Trend Analysis:")
        for key, value in trend_stats.items():
            if isinstance(value, dict) and 'trend_per_decade' in value:
                window = key.replace('ma_', '')
                print(f"  {window}-Year Moving Average:")
                print(f"    Trend Change: {value.get('trend_change', 0):.4f}")
                print(f"    Trend per Decade: {value.get('trend_per_decade', 0):.4f}")
                print(f"    First Value: {value.get('first_value', 0):.4f}")
                print(f"    Last Value: {value.get('last_value', 0):.4f}")
                print(f"    Year Span: {value.get('year_span', 0)} years")
    
    print(f"\n{'='*80}\n")
    
    return trend_stats


def handle_pca_trends(args):
    """Handle PCA trend analysis."""
    csv_path = args.csv_path or "daily_temparatures.csv"
    metric = args.metric or 'all'
    trend_method = args.trend_method or 'linear'
    
    # Load and prepare data
    yearly_data = load_full_year_data(csv_path)
    features_df = extract_yearly_features_for_all_years(yearly_data, metric=metric)
    
    # Score using PCA
    results = score_yearly_warmness_pca(features_df)
    
    # Perform trend analysis
    trend_stats = format_trend_report(results, 'pca', metric, trend_method)
    
    # Generate plot if requested
    if args.plot:
        filename = args.plot_file or f'pca_{metric}_{trend_method}.png'
        plot_file = get_plot_path('analyze-yearly-trends', filename)
        plot_yearly_trend_analysis(results, 'pca', metric, trend_method, trend_stats, plot_file)
    
    # Export if requested
    if args.output == 'json':
        import json
        output_file = args.output_file or f'analyze_yearly_trends_pca_{metric}_{trend_method}.json'
        with open(output_file, 'w') as f:
            json.dump(trend_stats, f, indent=2, default=str)
        print(f"Results exported to {output_file}")


def handle_clustering_trends(args):
    """Handle clustering trend analysis."""
    csv_path = args.csv_path or "daily_temparatures.csv"
    metric = args.metric or 'all'
    trend_method = args.trend_method or 'linear'
    n_clusters = args.clusters or 3
    
    # Load and prepare data
    yearly_data = load_full_year_data(csv_path)
    features_df = extract_yearly_features_for_all_years(yearly_data, metric=metric)
    
    # Score using clustering
    results = score_yearly_warmness_clustering(features_df, n_clusters=n_clusters)
    
    # Perform trend analysis
    trend_stats = format_trend_report(results, 'clustering', metric, trend_method)
    
    # Generate plot if requested
    if args.plot:
        filename = args.plot_file or f'clustering_{metric}_{trend_method}.png'
        plot_file = get_plot_path('analyze-yearly-trends', filename)
        plot_yearly_trend_analysis(results, 'clustering', metric, trend_method, trend_stats, plot_file)
    
    # Export if requested
    if args.output == 'json':
        import json
        output_file = args.output_file or f'analyze_yearly_trends_clustering_{metric}_{trend_method}.json'
        with open(output_file, 'w') as f:
            json.dump(trend_stats, f, indent=2, default=str)
        print(f"Results exported to {output_file}")


def handle_weighted_trends(args):
    """Handle weighted trend analysis."""
    csv_path = args.csv_path or "daily_temparatures.csv"
    metric = args.metric or 'all'
    trend_method = args.trend_method or 'linear'
    
    # Load and prepare data
    yearly_data = load_full_year_data(csv_path)
    features_df = extract_yearly_features_for_all_years(yearly_data, metric=metric)
    
    # Score using weighted features
    results = score_yearly_warmness_weighted(features_df)
    
    # Perform trend analysis
    trend_stats = format_trend_report(results, 'weighted', metric, trend_method)
    
    # Generate plot if requested
    if args.plot:
        filename = args.plot_file or f'weighted_{metric}_{trend_method}.png'
        plot_file = get_plot_path('analyze-yearly-trends', filename)
        plot_yearly_trend_analysis(results, 'weighted', metric, trend_method, trend_stats, plot_file)
    
    # Export if requested
    if args.output == 'json':
        import json
        output_file = args.output_file or f'analyze_yearly_trends_weighted_{metric}_{trend_method}.json'
        with open(output_file, 'w') as f:
            json.dump(trend_stats, f, indent=2, default=str)
        print(f"Results exported to {output_file}")


def setup_subparsers(subparsers):
    """Set up subcommand parsers for analyze-yearly-trends."""
    
    # PCA subcommand
    pca_parser = subparsers.add_parser('pca', help='Analyze trends for PCA method')
    pca_parser.add_argument('--metric', choices=['max', 'mean', 'min', 'all'], default='all',
                           help='Temperature metric (default: all)')
    pca_parser.add_argument('--trend-method', choices=['linear', 'mann-kendall', 'moving-avg'], 
                           default='linear', help='Trend analysis method (default: linear)')
    pca_parser.add_argument('--plot', action='store_true', help='Generate trend visualization')
    pca_parser.add_argument('--plot-file', help='Output file path for plot (PNG format)')
    pca_parser.add_argument('--csv-path', help='Path to temperature CSV file')
    pca_parser.add_argument('--output', choices=['json'], help='Export format')
    pca_parser.add_argument('--output-file', help='Output file path (for json)')
    pca_parser.set_defaults(func=handle_pca_trends)
    
    # Clustering subcommand
    clustering_parser = subparsers.add_parser('clustering', help='Analyze trends for clustering method')
    clustering_parser.add_argument('--metric', choices=['max', 'mean', 'min', 'all'], default='all',
                                  help='Temperature metric (default: all)')
    clustering_parser.add_argument('--trend-method', choices=['linear', 'mann-kendall', 'moving-avg'], 
                                  default='linear', help='Trend analysis method (default: linear)')
    clustering_parser.add_argument('--plot', action='store_true', help='Generate trend visualization')
    clustering_parser.add_argument('--plot-file', help='Output file path for plot (PNG format)')
    clustering_parser.add_argument('--csv-path', help='Path to temperature CSV file')
    clustering_parser.add_argument('--clusters', type=int, default=3, help='Number of clusters (default: 3)')
    clustering_parser.add_argument('--output', choices=['json'], help='Export format')
    clustering_parser.add_argument('--output-file', help='Output file path (for json)')
    clustering_parser.set_defaults(func=handle_clustering_trends)
    
    # Weighted subcommand
    weighted_parser = subparsers.add_parser('weighted', help='Analyze trends for weighted method')
    weighted_parser.add_argument('--metric', choices=['max', 'mean', 'min', 'all'], default='all',
                                help='Temperature metric (default: all)')
    weighted_parser.add_argument('--trend-method', choices=['linear', 'mann-kendall', 'moving-avg'], 
                                default='linear', help='Trend analysis method (default: linear)')
    weighted_parser.add_argument('--plot', action='store_true', help='Generate trend visualization')
    weighted_parser.add_argument('--plot-file', help='Output file path for plot (PNG format)')
    weighted_parser.add_argument('--csv-path', help='Path to temperature CSV file')
    weighted_parser.add_argument('--output', choices=['json'], help='Export format')
    weighted_parser.add_argument('--output-file', help='Output file path (for json)')
    weighted_parser.set_defaults(func=handle_weighted_trends)


def main(args):
    """Main entry point for analyze-yearly-trends command."""
    if hasattr(args, 'func'):
        args.func(args)
    else:
        print("Error: No subcommand specified")
        sys.exit(1)

