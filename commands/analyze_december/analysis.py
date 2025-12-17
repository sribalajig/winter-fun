"""Analysis logic for December comparison."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional

from utils.data_loader import load_temperature_data, get_december_data, load_winter_data
from commands.rank_winters.features import extract_features, extract_features_for_all_winters
from commands.rank_winters.methods.pca import rank_winters_pca
from commands.rank_winters.methods.clustering import rank_winters_clustering
from commands.rank_winters.methods.weighted import rank_winters_weighted


def load_december_for_year(year: int, csv_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load December data for a specific year.
    
    Args:
        year: Year to load (e.g., 2025)
        csv_path: Optional path to CSV file (default: december_2025_forecast.csv for 2025, else main CSV)
        
    Returns:
        DataFrame containing December data for the specified year
    """
    if csv_path:
        df = load_temperature_data(csv_path)
    elif year == 2025:
        # Try to load from december_2025_forecast.csv
        forecast_path = Path("december_2025_forecast.csv")
        if forecast_path.exists():
            df = load_temperature_data(str(forecast_path))
        else:
            raise FileNotFoundError(f"december_2025_forecast.csv not found for year {year}")
    elif year == 2024:
        # Try to load from december_2024_forecast.csv
        forecast_path = Path("december_2024_forecast.csv")
        if forecast_path.exists():
            df = load_temperature_data(str(forecast_path))
        else:
            # Fall back to main CSV
            df = load_temperature_data("daily_temparatures.csv")
    else:
        # Load from main CSV and extract December for that year
        df = load_temperature_data("daily_temparatures.csv")
    
    december_df = get_december_data(df)
    december_by_year = december_df[december_df['Year'] == year]
    
    if len(december_by_year) == 0:
        raise ValueError(f"No December data found for year {year}")
    
    return december_by_year.sort_values('Date').reset_index(drop=True)


def calculate_december_statistics(december_data: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate basic statistics for December data.
    
    Args:
        december_data: DataFrame containing December data for a single year
        
    Returns:
        Dictionary with statistics
    """
    daily_means = december_data['Temp Mean'].dropna().values
    daily_max = december_data['Temp Max'].dropna().values
    daily_min = december_data['Temp Min'].dropna().values
    
    if len(daily_means) == 0:
        return {}
    
    stats = {
        'max_temp': np.nanmax(daily_max),
        'min_temp': np.nanmin(daily_min),
        'mean_temp': np.nanmean(daily_means),
        'median_temp': np.nanmedian(daily_means),
        'std_temp': np.nanstd(daily_means),
        'variance_temp': np.nanvar(daily_means),
        'range_temp': np.nanmax(daily_max) - np.nanmin(daily_min),
        'coldest_day': np.nanmin(daily_min),
        'warmest_day': np.nanmax(daily_max),
    }
    
    return stats


def analyze_december(
    year: int,
    csv_path: Optional[str] = None,
    method: str = 'all'
) -> Dict:
    """
    Analyze a specific December compared to historical data.
    
    Args:
        year: Year to analyze (e.g., 2025)
        csv_path: Optional path to December CSV file
        method: Ranking method to use (pca/clustering/weighted/all)
        
    Returns:
        Dictionary with analysis results
    """
    # Load December data for the specified year
    december_data = load_december_for_year(year, csv_path)
    
    # Calculate basic statistics
    stats = calculate_december_statistics(december_data)
    
    # Extract features
    features = extract_features(december_data)
    
    # Load historical December data
    historical_data = load_winter_data("daily_temparatures.csv")
    historical_features = extract_features_for_all_winters(historical_data)
    
    # Add the target year's features to historical features for ranking
    features_df = historical_features.copy()
    # Convert features dict to Series and ensure all columns match
    features_series = pd.Series(features)
    # Align with existing columns
    for col in features_df.columns:
        if col not in features_series:
            features_series[col] = np.nan
    features_df.loc[year] = features_series[features_df.columns]
    
    results = {
        'year': year,
        'statistics': stats,
        'features': features,
        'rankings': {},
        'cluster_assignment': None,
        'percentile_position': {}
    }
    
    # Rank using specified method(s)
    if method in ['pca', 'all']:
        try:
            rankings_pca = rank_winters_pca(features_df)
            target_rank = rankings_pca[rankings_pca['year'] == year]
            if len(target_rank) > 0:
                rank = int(target_rank['rank'].iloc[0])
                score = float(target_rank['score'].iloc[0])
                total_years = len(rankings_pca)
                percentile = (rank - 1) / total_years * 100  # Percentile from cold end (lower = colder)
                
                results['rankings']['pca'] = {
                    'rank': rank,
                    'score': score,
                    'total_years': total_years,
                    'percentile': percentile
                }
                results['percentile_position']['pca'] = percentile
        except Exception as e:
            results['rankings']['pca'] = {'error': str(e)}
    
    if method in ['clustering', 'all']:
        try:
            rankings_clustering = rank_winters_clustering(features_df, n_clusters=3)
            target_rank = rankings_clustering[rankings_clustering['year'] == year]
            if len(target_rank) > 0:
                rank = int(target_rank['rank'].iloc[0])
                score = float(target_rank['score'].iloc[0])
                cluster = int(target_rank['cluster'].iloc[0])
                total_years = len(rankings_clustering)
                percentile = (rank - 1) / total_years * 100  # Percentile from cold end (lower = colder)
                
                results['rankings']['clustering'] = {
                    'rank': rank,
                    'score': score,
                    'cluster': cluster,
                    'total_years': total_years,
                    'percentile': percentile
                }
                results['cluster_assignment'] = cluster
                results['percentile_position']['clustering'] = percentile
                
                # Get cluster characteristics
                cluster_data = rankings_clustering[rankings_clustering['cluster'] == cluster]
                
                # Calculate mean temperature for all clusters
                all_cluster_means = {}
                for c in range(3):
                    c_data = rankings_clustering[rankings_clustering['cluster'] == c]
                    if 'mean_temp' in c_data.columns and len(c_data) > 0:
                        all_cluster_means[c] = float(c_data['mean_temp'].mean())
                
                results['cluster_characteristics'] = {
                    'cluster_number': cluster,
                    'cluster_size': len(cluster_data),
                    'mean_temp_in_cluster': float(cluster_data['mean_temp'].mean()) if 'mean_temp' in cluster_data.columns else None,
                    'typical_years': sorted(cluster_data['year'].head(10).tolist())
                }
                results['all_cluster_means'] = all_cluster_means
        except Exception as e:
            results['rankings']['clustering'] = {'error': str(e)}
    
    if method in ['weighted', 'all']:
        try:
            rankings_weighted = rank_winters_weighted(features_df)
            target_rank = rankings_weighted[rankings_weighted['year'] == year]
            if len(target_rank) > 0:
                rank = int(target_rank['rank'].iloc[0])
                score = float(target_rank['score'].iloc[0])
                total_years = len(rankings_weighted)
                percentile = (rank - 1) / total_years * 100  # Percentile from cold end (lower = colder)
                
                results['rankings']['weighted'] = {
                    'rank': rank,
                    'score': score,
                    'total_years': total_years,
                    'percentile': percentile
                }
                results['percentile_position']['weighted'] = percentile
        except Exception as e:
            results['rankings']['weighted'] = {'error': str(e)}
    
    return results

