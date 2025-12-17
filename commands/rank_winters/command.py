"""Command router for rank-winters command."""

import argparse
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.data_loader import load_winter_data
from utils.visualization import plot_year_wise_scores, get_plot_path
from commands.rank_winters.features import extract_features_for_all_winters
from commands.rank_winters.methods.pca import rank_winters_pca
from commands.rank_winters.methods.clustering import rank_winters_clustering
from commands.rank_winters.methods.weighted import rank_winters_weighted


def format_output_table(results_df, method_name: str):
    """Format results as a table."""
    print(f"\n{'='*80}")
    print(f"Winter Rankings (Method: {method_name.upper()})")
    print(f"{'='*80}")
    print(f"\n{'Rank':<6} {'Year':<6} {'Score':<12} {'Mean Temp':<12} {'Min Temp':<12} {'Coldest Day':<12}")
    print("-" * 80)
    
    for _, row in results_df.iterrows():
        print(f"{int(row['rank']):<6} {int(row['year']):<6} {row['score']:<12.4f} "
              f"{row['mean_temp']:<12.2f} {row['min_temp']:<12.2f} {row['coldest_day']:<12.2f}")
    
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
    
    # Load and prepare data
    winter_data = load_winter_data(csv_path)
    features_df = extract_features_for_all_winters(winter_data)
    
    # Rank using PCA
    results = rank_winters_pca(features_df)
    
    # Generate plot if requested
    if args.plot:
        filename = args.plot_file or f'pca_scores.png'
        plot_file = get_plot_path('rank-winters', filename)
        plot_year_wise_scores(results, 'pca', plot_file)
    
    # Output
    if args.output == 'csv':
        export_to_csv(results, args.output_file or 'rank_winters_pca.csv')
    elif args.output == 'json':
        export_to_json(results, args.output_file or 'rank_winters_pca.json')
    else:
        format_output_table(results, 'pca')


def handle_clustering(args):
    """Handle clustering subcommand."""
    csv_path = args.csv_path or "daily_temparatures.csv"
    n_clusters = args.clusters or 3
    
    # Load and prepare data
    winter_data = load_winter_data(csv_path)
    features_df = extract_features_for_all_winters(winter_data)
    
    # Rank using clustering
    results = rank_winters_clustering(features_df, n_clusters=n_clusters)
    
    # Generate plot if requested
    if args.plot:
        filename = args.plot_file or f'clustering_scores.png'
        plot_file = get_plot_path('rank-winters', filename)
        plot_year_wise_scores(results, 'clustering', plot_file)
    
    # Output
    if args.output == 'csv':
        export_to_csv(results, args.output_file or 'rank_winters_clustering.csv')
    elif args.output == 'json':
        export_to_json(results, args.output_file or 'rank_winters_clustering.json')
    else:
        format_output_table(results, 'clustering')


def handle_weighted(args):
    """Handle weighted subcommand."""
    csv_path = args.csv_path or "daily_temparatures.csv"
    
    # Load and prepare data
    winter_data = load_winter_data(csv_path)
    features_df = extract_features_for_all_winters(winter_data)
    
    # Rank using weighted features
    results = rank_winters_weighted(features_df)
    
    # Generate plot if requested
    if args.plot:
        filename = args.plot_file or f'weighted_scores.png'
        plot_file = get_plot_path('rank-winters', filename)
        plot_year_wise_scores(results, 'weighted', plot_file)
    
    # Output
    if args.output == 'csv':
        export_to_csv(results, args.output_file or 'rank_winters_weighted.csv')
    elif args.output == 'json':
        export_to_json(results, args.output_file or 'rank_winters_weighted.json')
    else:
        format_output_table(results, 'weighted')


def setup_subparsers(subparsers):
    """Set up subcommand parsers for rank-winters."""
    
    # PCA subcommand
    pca_parser = subparsers.add_parser('pca', help='Rank winters using PCA method')
    pca_parser.add_argument('--output', choices=['table', 'csv', 'json'], default='table',
                           help='Output format (default: table)')
    pca_parser.add_argument('--output-file', help='Output file path (for csv/json)')
    pca_parser.add_argument('--csv-path', help='Path to temperature CSV file')
    pca_parser.add_argument('--plot', action='store_true',
                           help='Generate bar chart visualization')
    pca_parser.add_argument('--plot-file', help='Output file path for plot (PNG format)')
    pca_parser.set_defaults(func=handle_pca)
    
    # Clustering subcommand
    clustering_parser = subparsers.add_parser('clustering', help='Rank winters using clustering method')
    clustering_parser.add_argument('--output', choices=['table', 'csv', 'json'], default='table',
                                  help='Output format (default: table)')
    clustering_parser.add_argument('--output-file', help='Output file path (for csv/json)')
    clustering_parser.add_argument('--csv-path', help='Path to temperature CSV file')
    clustering_parser.add_argument('--clusters', type=int, default=3,
                                  help='Number of clusters (default: 3)')
    clustering_parser.add_argument('--plot', action='store_true',
                                   help='Generate bar chart visualization')
    clustering_parser.add_argument('--plot-file', help='Output file path for plot (PNG format)')
    clustering_parser.set_defaults(func=handle_clustering)
    
    # Weighted subcommand
    weighted_parser = subparsers.add_parser('weighted', help='Rank winters using weighted features method')
    weighted_parser.add_argument('--output', choices=['table', 'csv', 'json'], default='table',
                                help='Output format (default: table)')
    weighted_parser.add_argument('--output-file', help='Output file path (for csv/json)')
    weighted_parser.add_argument('--csv-path', help='Path to temperature CSV file')
    weighted_parser.add_argument('--plot', action='store_true',
                                help='Generate bar chart visualization')
    weighted_parser.add_argument('--plot-file', help='Output file path for plot (PNG format)')
    weighted_parser.set_defaults(func=handle_weighted)


def main(args):
    """Main entry point for rank-winters command."""
    if hasattr(args, 'func'):
        args.func(args)
    else:
        print("Error: No subcommand specified")
        sys.exit(1)

