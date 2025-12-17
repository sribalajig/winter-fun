"""Command router for compare-decembers command."""

import argparse
import sys
from pathlib import Path
from typing import List

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from commands.analyze_december.analysis import analyze_december


def get_temperature_label(percentile: float) -> str:
    """Get temperature label based on percentile (from cold end)."""
    if not isinstance(percentile, (int, float)):
        return 'N/A'
    
    if percentile < 15:
        return "Very cold"
    elif percentile < 33:
        return "Cold"
    elif percentile < 67:
        return "Moderate"
    elif percentile < 85:
        return "Warm"
    else:
        return "Very warm"


def format_comparison_table(years: List[int]):
    """Generate and display a compact comparison table for multiple years."""
    
    # Collect data for all years
    table_data = []
    
    for year in years:
        try:
            result = analyze_december(year, method='pca')
            stats = result.get('statistics', {})
            rankings = result.get('rankings', {})
            
            row = {
                'year': year,
                'mean_temp': stats.get('mean_temp', 0),
                'max_temp': stats.get('max_temp', 0),
                'min_temp': stats.get('min_temp', 0),
            }
            
            # Add PCA ranking data
            if 'pca' in rankings:
                pca_data = rankings['pca']
                row['pca_rank'] = pca_data.get('rank', 'N/A')
                row['pca_percentile'] = pca_data.get('percentile', 0)
                row['pca_total'] = pca_data.get('total_years', 0)
                row['label'] = get_temperature_label(row['pca_percentile'])
            
            table_data.append(row)
        except Exception as e:
            print(f"Error analyzing {year}: {e}", file=sys.stderr)
            continue
    
    if not table_data:
        print("No data to display")
        return
    
    # Print compact table
    print("\n" + "="*80)
    print(f"December Comparison Table ({years[0]}-{years[-1]})")
    print("="*80)
    
    # Header
    header = f"{'Year':<6} {'Mean°C':<8} {'Max°C':<7} {'Min°C':<7} {'Rank':<10} {'Percentile':<12} {'Label':<12}"
    print(header)
    print("-" * 80)
    
    # Data rows
    for row in table_data:
        pca_rank_str = f"{row.get('pca_rank', 'N/A')}/{row.get('pca_total', 0)}" if row.get('pca_rank') != 'N/A' else 'N/A'
        pca_pct = f"{row.get('pca_percentile', 0):.1f}%" if isinstance(row.get('pca_percentile'), (int, float)) else 'N/A'
        label = row.get('label', 'N/A')
        
        print(f"{row['year']:<6} {row['mean_temp']:<8.2f} {row['max_temp']:<7.1f} {row['min_temp']:<7.1f} "
              f"{pca_rank_str:<10} {pca_pct:<12} {label:<12}")
    
    print("="*80 + "\n")


def handle_compare_decembers(args):
    """Handle compare-decembers command."""
    start_year = args.start_year
    end_year = args.end_year
    
    years = list(range(start_year, end_year + 1))
    
    format_comparison_table(years)


def setup_parser(parser):
    """Set up parser for compare-decembers command."""
    parser.add_argument('start_year', type=int, help='Start year (e.g., 2015)')
    parser.add_argument('end_year', type=int, help='End year (e.g., 2024)')
    parser.set_defaults(func=handle_compare_decembers)


def main(args):
    """Main entry point for compare-decembers command."""
    if hasattr(args, 'func'):
        args.func(args)
    else:
        print("Error: Start and end years not specified")
        sys.exit(1)

