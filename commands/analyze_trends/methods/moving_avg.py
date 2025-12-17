"""Moving average trend analysis."""

import numpy as np
import pandas as pd
from typing import Dict, Tuple


def calculate_moving_average(data: pd.Series, window: int) -> pd.Series:
    """
    Calculate moving average.
    
    Args:
        data: Series of values
        window: Window size for moving average
        
    Returns:
        Series with moving average values
    """
    return data.rolling(window=window, center=True).mean()


def analyze_moving_average_trend(results_df: pd.DataFrame, windows: list = [5, 10]) -> Dict:
    """
    Perform moving average trend analysis.
    
    Args:
        results_df: DataFrame with 'year' and 'score' columns
        windows: List of window sizes for moving averages
        
    Returns:
        Dictionary with moving average statistics
    """
    # Filter out 2024 and sort by year
    data = results_df[results_df['year'] != 2024].sort_values('year').copy()
    
    if len(data) < max(windows):
        return {
            'error': 'insufficient_data',
            'message': f'Need at least {max(windows)} years of data'
        }
    
    years = data['year'].values
    scores = data['score'].values
    
    results = {}
    
    for window in windows:
        if len(data) >= window:
            ma = calculate_moving_average(pd.Series(scores), window)
            
            # Calculate trend in moving average (first vs last valid values)
            valid_ma = ma.dropna()
            if len(valid_ma) >= 2:
                first_value = valid_ma.iloc[0]
                last_value = valid_ma.iloc[-1]
                trend_change = last_value - first_value
                
                # Get corresponding years
                first_idx = valid_ma.index[0]
                last_idx = valid_ma.index[-1]
                first_year = years[first_idx]
                last_year = years[last_idx]
                year_span = last_year - first_year
                
                # Trend per decade
                trend_per_decade = (trend_change / year_span) * 10 if year_span > 0 else 0
                
                results[f'ma_{window}'] = {
                    'values': valid_ma.values.tolist(),
                    'years': years[valid_ma.index].tolist(),
                    'trend_change': trend_change,
                    'trend_per_decade': trend_per_decade,
                    'first_value': first_value,
                    'last_value': last_value,
                    'year_span': year_span
                }
    
    return results

