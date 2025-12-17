"""Feature engineering for winter temperature analysis."""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict


def extract_features(december_data: pd.DataFrame) -> Dict[str, float]:
    """
    Extract comprehensive features from December temperature data.
    
    Args:
        december_data: DataFrame containing December data for a single year
        
    Returns:
        Dictionary of feature names to values
    """
    # Get daily mean temperatures, filtering out NaN values
    daily_means = december_data['Temp Mean'].dropna().values
    daily_max = december_data['Temp Max'].dropna().values
    daily_min = december_data['Temp Min'].dropna().values
    
    # If no valid data, return NaN for all features
    if len(daily_means) == 0:
        return {key: np.nan for key in [
            'mean', 'median', 'min', 'max', 'std', 'variance', 'range',
            'percentile_10', 'percentile_25', 'percentile_50', 'percentile_75', 'percentile_90',
            'coldest_day', 'warmest_day', 'temp_swing',
            'days_below_15', 'days_below_18', 'days_below_20',
            'skewness', 'kurtosis', 'first_half_mean', 'second_half_mean', 'half_difference'
        ]}
    
    features = {}
    
    # Basic statistics (using nan-aware functions)
    features['mean'] = np.nanmean(daily_means) if len(daily_means) > 0 else np.nan
    features['median'] = np.nanmedian(daily_means) if len(daily_means) > 0 else np.nan
    features['min'] = np.nanmin(daily_means) if len(daily_means) > 0 else np.nan
    features['max'] = np.nanmax(daily_means) if len(daily_means) > 0 else np.nan
    
    # Variance measures
    features['std'] = np.nanstd(daily_means) if len(daily_means) > 0 else 0.0
    features['variance'] = np.nanvar(daily_means) if len(daily_means) > 0 else 0.0
    features['range'] = features['max'] - features['min'] if not (np.isnan(features['max']) or np.isnan(features['min'])) else np.nan
    
    # Percentile features
    percentiles = [10, 25, 50, 75, 90]
    for p in percentiles:
        if len(daily_means) > 0:
            features[f'percentile_{p}'] = np.nanpercentile(daily_means, p)
        else:
            features[f'percentile_{p}'] = np.nan
    
    # Extreme values
    features['coldest_day'] = np.nanmin(daily_min) if len(daily_min) > 0 else np.nan
    features['warmest_day'] = np.nanmax(daily_max) if len(daily_max) > 0 else np.nan
    features['temp_swing'] = features['warmest_day'] - features['coldest_day'] if not (np.isnan(features['warmest_day']) or np.isnan(features['coldest_day'])) else np.nan
    
    # Cold day metrics (count of days below thresholds)
    features['days_below_15'] = np.sum(daily_means < 15)
    features['days_below_18'] = np.sum(daily_means < 18)
    features['days_below_20'] = np.sum(daily_means < 20)
    
    # Distribution features
    if len(daily_means) > 3:  # Need at least 3 points for skewness/kurtosis
        features['skewness'] = stats.skew(daily_means, nan_policy='omit')
        features['kurtosis'] = stats.kurtosis(daily_means, nan_policy='omit')
    else:
        features['skewness'] = 0.0
        features['kurtosis'] = 0.0
    
    # Time-based features: early vs late December
    mid_point = len(daily_means) // 2
    first_half = daily_means[:mid_point]
    second_half = daily_means[mid_point:]
    
    features['first_half_mean'] = np.nanmean(first_half) if len(first_half) > 0 else features['mean']
    features['second_half_mean'] = np.nanmean(second_half) if len(second_half) > 0 else features['mean']
    features['half_difference'] = features['first_half_mean'] - features['second_half_mean'] if not (np.isnan(features['first_half_mean']) or np.isnan(features['second_half_mean'])) else np.nan
    
    return features


def extract_features_for_all_winters(winter_data: Dict[int, pd.DataFrame]) -> pd.DataFrame:
    """
    Extract features for all winters.
    
    Args:
        winter_data: Dictionary mapping year to December DataFrame
        
    Returns:
        DataFrame with years as index and features as columns
    """
    all_features = []
    years = []
    
    for year, december_df in sorted(winter_data.items()):
        features = extract_features(december_df)
        features['year'] = year
        all_features.append(features)
        years.append(year)
    
    df = pd.DataFrame(all_features)
    df.set_index('year', inplace=True)
    
    return df

