"""Feature engineering for yearly temperature analysis."""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict


def extract_yearly_features(year_data: pd.DataFrame, metric: str = 'all') -> Dict[str, float]:
    """
    Extract comprehensive features from full year temperature data.
    
    Args:
        year_data: DataFrame containing full year data for a single year
        metric: 'max', 'mean', 'min', or 'all' to focus on specific temperature type
        
    Returns:
        Dictionary of feature names to values
    """
    features = {}
    
    # Get temperature columns based on metric
    if metric == 'max':
        temp_cols = ['Temp Max']
    elif metric == 'min':
        temp_cols = ['Temp Min']
    elif metric == 'mean':
        temp_cols = ['Temp Mean']
    else:  # 'all'
        temp_cols = ['Temp Max', 'Temp Mean', 'Temp Min']
    
    # Monthly statistics (12 months)
    for month in range(1, 13):
        month_data = year_data[year_data['Month'] == month]
        if len(month_data) > 0:
            for temp_col in temp_cols:
                if temp_col in month_data.columns:
                    month_temps = month_data[temp_col].dropna().values
                    if len(month_temps) > 0:
                        col_name = temp_col.replace('Temp ', '').lower()
                        features[f'month_{month:02d}_{col_name}_mean'] = np.nanmean(month_temps)
                        features[f'month_{month:02d}_{col_name}_min'] = np.nanmin(month_temps)
                        features[f'month_{month:02d}_{col_name}_max'] = np.nanmax(month_temps)
    
    # Seasonal patterns (Bangalore seasons)
    # Winter: Dec (12), Jan (1), Feb (2)
    # Spring: Mar (3), Apr (4), May (5)
    # Summer: Jun (6), Jul (7), Aug (8)
    # Monsoon: Sep (9), Oct (10), Nov (11)
    
    seasons = {
        'winter': [12, 1, 2],
        'spring': [3, 4, 5],
        'summer': [6, 7, 8],
        'monsoon': [9, 10, 11]
    }
    
    for season_name, months in seasons.items():
        season_data = year_data[year_data['Month'].isin(months)]
        if len(season_data) > 0:
            for temp_col in temp_cols:
                if temp_col in season_data.columns:
                    season_temps = season_data[temp_col].dropna().values
                    if len(season_temps) > 0:
                        col_name = temp_col.replace('Temp ', '').lower()
                        features[f'season_{season_name}_{col_name}_mean'] = np.nanmean(season_temps)
                        features[f'season_{season_name}_{col_name}_min'] = np.nanmin(season_temps)
                        features[f'season_{season_name}_{col_name}_max'] = np.nanmax(season_temps)
    
    # Yearly aggregates
    for temp_col in temp_cols:
        if temp_col in year_data.columns:
            all_temps = year_data[temp_col].dropna().values
            if len(all_temps) > 0:
                col_name = temp_col.replace('Temp ', '').lower()
                
                # Basic statistics
                features[f'yearly_{col_name}_mean'] = np.nanmean(all_temps)
                features[f'yearly_{col_name}_median'] = np.nanmedian(all_temps)
                features[f'yearly_{col_name}_min'] = np.nanmin(all_temps)
                features[f'yearly_{col_name}_max'] = np.nanmax(all_temps)
                features[f'yearly_{col_name}_std'] = np.nanstd(all_temps)
                features[f'yearly_{col_name}_range'] = features[f'yearly_{col_name}_max'] - features[f'yearly_{col_name}_min']
                
                # Percentiles
                for p in [10, 25, 50, 75, 90]:
                    features[f'yearly_{col_name}_percentile_{p}'] = np.nanpercentile(all_temps, p)
    
    # Hottest and coldest months
    monthly_means = {}
    for month in range(1, 13):
        month_data = year_data[year_data['Month'] == month]
        if len(month_data) > 0 and 'Temp Mean' in month_data.columns:
            month_mean = month_data['Temp Mean'].dropna().mean()
            if not np.isnan(month_mean):
                monthly_means[month] = month_mean
    
    if monthly_means:
        hottest_month = max(monthly_means, key=monthly_means.get)
        coldest_month = min(monthly_means, key=monthly_means.get)
        features['hottest_month'] = hottest_month
        features['coldest_month'] = coldest_month
        features['hottest_month_temp'] = monthly_means[hottest_month]
        features['coldest_month_temp'] = monthly_means[coldest_month]
        features['monthly_temp_swing'] = monthly_means[hottest_month] - monthly_means[coldest_month]
    
    # Variability across months
    if monthly_means:
        month_values = list(monthly_means.values())
        features['monthly_temp_std'] = np.std(month_values)
        features['monthly_temp_variance'] = np.var(month_values)
    
    # Extreme values
    if 'Temp Max' in year_data.columns:
        max_temps = year_data['Temp Max'].dropna().values
        if len(max_temps) > 0:
            features['highest_max_temp'] = np.nanmax(max_temps)
            features['days_above_35'] = np.sum(max_temps > 35)
            features['days_above_30'] = np.sum(max_temps > 30)
    
    if 'Temp Min' in year_data.columns:
        min_temps = year_data['Temp Min'].dropna().values
        if len(min_temps) > 0:
            features['lowest_min_temp'] = np.nanmin(min_temps)
            features['days_below_15'] = np.sum(min_temps < 15)
            features['days_below_18'] = np.sum(min_temps < 18)
    
    return features


def extract_yearly_features_for_all_years(
    yearly_data: Dict[int, pd.DataFrame],
    metric: str = 'all'
) -> pd.DataFrame:
    """
    Extract features for all years.
    
    Args:
        yearly_data: Dictionary mapping year to full year DataFrame
        metric: 'max', 'mean', 'min', or 'all' to focus on specific temperature type
        
    Returns:
        DataFrame with years as index and features as columns
    """
    all_features = []
    years = []
    
    for year, year_df in sorted(yearly_data.items()):
        features = extract_yearly_features(year_df, metric=metric)
        features['year'] = year
        all_features.append(features)
        years.append(year)
    
    df = pd.DataFrame(all_features)
    df.set_index('year', inplace=True)
    
    return df

