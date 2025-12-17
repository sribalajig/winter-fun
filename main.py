#!/usr/bin/env python3
"""Main entry point for temperature analysis commands."""

import argparse
import sys
from pathlib import Path

# Add commands directory to path
sys.path.insert(0, str(Path(__file__).parent))

from commands.rank_winters.command import setup_subparsers, main as rank_winters_main
from commands.analyze_trends.command import setup_subparsers as setup_trends_subparsers, main as analyze_trends_main
from commands.score_yearly_warmness.command import setup_subparsers as setup_score_yearly_subparsers, main as score_yearly_warmness_main
from commands.analyze_yearly_trends.command import setup_subparsers as setup_analyze_yearly_subparsers, main as analyze_yearly_trends_main
from commands.analyze_december.command import setup_parser as setup_analyze_december_parser, main as analyze_december_main
from commands.compare_decembers.command import setup_parser as setup_compare_decembers_parser, main as compare_decembers_main


def main():
    """Main entry point with command router."""
    parser = argparse.ArgumentParser(
        description='Temperature analysis tool for Bangalore data',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Rank winters command
    rank_winters_parser = subparsers.add_parser(
        'rank-winters',
        help='Rank winters from coldest to warmest'
    )
    rank_winters_subparsers = rank_winters_parser.add_subparsers(
        dest='subcommand',
        help='Ranking method'
    )
    setup_subparsers(rank_winters_subparsers)
    
    # Analyze trends command
    analyze_trends_parser = subparsers.add_parser(
        'analyze-trends',
        help='Analyze trends in winter rankings'
    )
    analyze_trends_subparsers = analyze_trends_parser.add_subparsers(
        dest='subcommand',
        help='Ranking method to analyze'
    )
    setup_trends_subparsers(analyze_trends_subparsers)
    
    # Score yearly warmness command
    score_yearly_parser = subparsers.add_parser(
        'score-yearly-warmness',
        help='Score yearly warmness using ML-based methods'
    )
    score_yearly_subparsers = score_yearly_parser.add_subparsers(
        dest='subcommand',
        help='Scoring method'
    )
    setup_score_yearly_subparsers(score_yearly_subparsers)
    
    # Analyze yearly trends command
    analyze_yearly_parser = subparsers.add_parser(
        'analyze-yearly-trends',
        help='Analyze trends in yearly warmness scores'
    )
    analyze_yearly_subparsers = analyze_yearly_parser.add_subparsers(
        dest='subcommand',
        help='Scoring method to analyze'
    )
    setup_analyze_yearly_subparsers(analyze_yearly_subparsers)
    
    # Analyze December command
    analyze_december_parser = subparsers.add_parser(
        'analyze-december',
        help='Analyze a specific December compared to historical data'
    )
    setup_analyze_december_parser(analyze_december_parser)
    
    # Compare Decembers command
    compare_decembers_parser = subparsers.add_parser(
        'compare-decembers',
        help='Compare multiple Decembers in a compact table format'
    )
    setup_compare_decembers_parser(compare_decembers_parser)
    
    args = parser.parse_args()
    
    # Route to appropriate command handler
    if args.command == 'rank-winters':
        rank_winters_main(args)
    elif args.command == 'analyze-trends':
        analyze_trends_main(args)
    elif args.command == 'score-yearly-warmness':
        score_yearly_warmness_main(args)
    elif args.command == 'analyze-yearly-trends':
        analyze_yearly_trends_main(args)
    elif args.command == 'analyze-december':
        analyze_december_main(args)
    elif args.command == 'compare-decembers':
        compare_decembers_main(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()

