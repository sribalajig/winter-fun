"""Command router for score-yearly-warmness command."""

import argparse
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.data_loader import load_full_year_data
from utils.visualization import plot_yearly_warmness_scores, get_plot_path
from commands.score_yearly_warmness.features import extract_yearly_features_for_all_years
from commands.score_yearly_warmness.methods.pca import score_yearly_warmness_pca
from commands.score_yearly_warmness.methods.clustering import score_yearly_warmness_clustering
from commands.score_yearly_warmness.methods.weighted import score_yearly_warmness_weighted


def format_output_table(results_df, method_name: str, metric: str):
    """Format results as a table."""
    print(f"\n{'='*80}")
    print(f"Yearly Warmness Rankings (Method: {method_name.upper()}, Metric: {metric.upper()})")
    print(f"{'='*80}")
    
    # Determine which temp columns to show
    temp_cols = []
    if 'yearly_mean_temp' in results_df.columns:
        temp_cols.append('Mean Temp')
    if 'yearly_max_temp' in results_df.columns:
        temp_cols.append('Max Temp')
    if 'yearly_min_temp' in results_df.columns:
        temp_cols.append('Min Temp')
    
    header = f"{'Rank':<6} {'Year':<6} {'Score':<12}"
    for col in temp_cols:
        header += f" {col:<12}"
    print(header)
    print("-" * 80)
    
    for _, row in results_df.iterrows():
        line = f"{int(row['rank']):<6} {int(row['year']):<6} {row['score']:<12.4f}"
        if 'yearly_mean_temp' in results_df.columns:
            line += f" {row.get('yearly_mean_temp', 0):<12.2f}"
        if 'yearly_max_temp' in results_df.columns:
            line += f" {row.get('yearly_max_temp', 0):<12.2f}"
        if 'yearly_min_temp' in results_df.columns:
            line += f" {row.get('yearly_min_temp', 0):<12.2f}"
        print(line)
    
    print(f"\n{'='*80}\n")


def export_to_csv(results_df, output_path: str):
    """Export results to CSV."""
    results_df.to_csv(output_path, index=False)
    print(f"Results exported to {output_path}")


def export_to_json(results_df, output_path: str):
    """Export results to JSON."""
    import json
    results_dict = results_df.to_dict(orient='records')
    with open(output_path, 'w') as f:
        json.dump(results_dict, f, indent=2)
    print(f"Results exported to {output_path}")


def handle_pca(args):
    """Handle PCA subcommand."""
    csv_path = args.csv_path or "daily_temparatures.csv"
    metric = args.metric or 'all'
    
    # Load and prepare data
    yearly_data = load_full_year_data(csv_path)
    features_df = extract_yearly_features_for_all_years(yearly_data, metric=metric)
    
    # Score using PCA
    results = score_yearly_warmness_pca(features_df)
    
    # Generate plot if requested
    if args.plot:
        filename = args.plot_file or f'pca_{metric}.png'
        plot_file = get_plot_path('score-yearly-warmness', filename)
        plot_yearly_warmness_scores(results, 'pca', metric, plot_file)
    
    # Output
    if args.output == 'csv':
        export_to_csv(results, args.output_file or f'score_yearly_warmness_pca_{metric}.csv')
    elif args.output == 'json':
        export_to_json(results, args.output_file or f'score_yearly_warmness_pca_{metric}.json')
    else:
        format_output_table(results, 'pca', metric)


def handle_clustering(args):
    """Handle clustering subcommand."""
    csv_path = args.csv_path or "daily_temparatures.csv"
    metric = args.metric or 'all'
    n_clusters = args.clusters or 3
    
    # Load and prepare data
    yearly_data = load_full_year_data(csv_path)
    features_df = extract_yearly_features_for_all_years(yearly_data, metric=metric)
    
    # Score using clustering
    results = score_yearly_warmness_clustering(features_df, n_clusters=n_clusters)
    
    # Generate plot if requested
    if args.plot:
        filename = args.plot_file or f'clustering_{metric}.png'
        plot_file = get_plot_path('score-yearly-warmness', filename)
        plot_yearly_warmness_scores(results, 'clustering', metric, plot_file)
    
    # Output
    if args.output == 'csv':
        export_to_csv(results, args.output_file or f'score_yearly_warmness_clustering_{metric}.csv')
    elif args.output == 'json':
        export_to_json(results, args.output_file or f'score_yearly_warmness_clustering_{metric}.json')
    else:
        format_output_table(results, 'clustering', metric)


def handle_weighted(args):
    """Handle weighted subcommand."""
    csv_path = args.csv_path or "daily_temparatures.csv"
    metric = args.metric or 'all'
    
    # Load and prepare data
    yearly_data = load_full_year_data(csv_path)
    features_df = extract_yearly_features_for_all_years(yearly_data, metric=metric)
    
    # Score using weighted features
    results = score_yearly_warmness_weighted(features_df)
    
    # Generate plot if requested
    if args.plot:
        filename = args.plot_file or f'weighted_{metric}.png'
        plot_file = get_plot_path('score-yearly-warmness', filename)
        plot_yearly_warmness_scores(results, 'weighted', metric, plot_file)
    
    # Output
    if args.output == 'csv':
        export_to_csv(results, args.output_file or f'score_yearly_warmness_weighted_{metric}.csv')
    elif args.output == 'json':
        export_to_json(results, args.output_file or f'score_yearly_warmness_weighted_{metric}.json')
    else:
        format_output_table(results, 'weighted', metric)


def setup_subparsers(subparsers):
    """Set up subcommand parsers for score-yearly-warmness."""
    
    # PCA subcommand
    pca_parser = subparsers.add_parser('pca', help='Score yearly warmness using PCA method')
    pca_parser.add_argument('--metric', choices=['max', 'mean', 'min', 'all'], default='all',
                           help='Temperature metric to focus on (default: all)')
    pca_parser.add_argument('--output', choices=['table', 'csv', 'json'], default='table',
                           help='Output format (default: table)')
    pca_parser.add_argument('--output-file', help='Output file path (for csv/json)')
    pca_parser.add_argument('--csv-path', help='Path to temperature CSV file')
    pca_parser.add_argument('--plot', action='store_true', help='Generate bar chart visualization')
    pca_parser.add_argument('--plot-file', help='Output file path for plot (PNG format)')
    pca_parser.set_defaults(func=handle_pca)
    
    # Clustering subcommand
    clustering_parser = subparsers.add_parser('clustering', help='Score yearly warmness using clustering method')
    clustering_parser.add_argument('--metric', choices=['max', 'mean', 'min', 'all'], default='all',
                                  help='Temperature metric to focus on (default: all)')
    clustering_parser.add_argument('--output', choices=['table', 'csv', 'json'], default='table',
                                  help='Output format (default: table)')
    clustering_parser.add_argument('--output-file', help='Output file path (for csv/json)')
    clustering_parser.add_argument('--csv-path', help='Path to temperature CSV file')
    clustering_parser.add_argument('--clusters', type=int, default=3,
                                  help='Number of clusters (default: 3)')
    clustering_parser.add_argument('--plot', action='store_true', help='Generate bar chart visualization')
    clustering_parser.add_argument('--plot-file', help='Output file path for plot (PNG format)')
    clustering_parser.set_defaults(func=handle_clustering)
    
    # Weighted subcommand
    weighted_parser = subparsers.add_parser('weighted', help='Score yearly warmness using weighted features method')
    weighted_parser.add_argument('--metric', choices=['max', 'mean', 'min', 'all'], default='all',
                                help='Temperature metric to focus on (default: all)')
    weighted_parser.add_argument('--output', choices=['table', 'csv', 'json'], default='table',
                                help='Output format (default: table)')
    weighted_parser.add_argument('--output-file', help='Output file path (for csv/json)')
    weighted_parser.add_argument('--csv-path', help='Path to temperature CSV file')
    weighted_parser.add_argument('--plot', action='store_true', help='Generate bar chart visualization')
    weighted_parser.add_argument('--plot-file', help='Output file path for plot (PNG format)')
    weighted_parser.set_defaults(func=handle_weighted)


def main(args):
    """Main entry point for score-yearly-warmness command."""
    if hasattr(args, 'func'):
        args.func(args)
    else:
        print("Error: No subcommand specified")
        sys.exit(1)

