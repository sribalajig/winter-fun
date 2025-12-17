"""Linear regression trend analysis."""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict


def analyze_linear_trend(results_df: pd.DataFrame) -> Dict:
    """
    Perform linear regression trend analysis.
    
    Args:
        results_df: DataFrame with 'year' and 'score' columns
        
    Returns:
        Dictionary with trend statistics
    """
    # Filter out 2024 and sort by year
    data = results_df[results_df['year'] != 2024].sort_values('year').copy()
    
    if len(data) < 2:
        return {
            'slope': np.nan,
            'intercept': np.nan,
            'p_value': np.nan,
            'r_squared': np.nan,
            'trend_direction': 'insufficient_data',
            'trend_magnitude': np.nan,
            'confidence_interval_95': (np.nan, np.nan)
        }
    
    years = data['year'].values
    scores = data['score'].values
    
    # Perform linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(years, scores)
    r_squared = r_value ** 2
    
    # Calculate confidence interval for slope (95%)
    t_critical = stats.t.ppf(0.975, len(years) - 2)  # 95% confidence, n-2 degrees of freedom
    ci_lower = slope - t_critical * std_err
    ci_upper = slope + t_critical * std_err
    
    # Determine trend direction
    if p_value < 0.01:
        if slope > 0:
            trend_direction = 'warming_highly_significant'
        else:
            trend_direction = 'cooling_highly_significant'
    elif p_value < 0.05:
        if slope > 0:
            trend_direction = 'warming_significant'
        else:
            trend_direction = 'cooling_significant'
    else:
        trend_direction = 'no_significant_trend'
    
    # Calculate trend magnitude per decade
    trend_per_decade = slope * 10
    
    return {
        'slope': slope,
        'intercept': intercept,
        'p_value': p_value,
        'r_squared': r_squared,
        'std_err': std_err,
        'trend_direction': trend_direction,
        'trend_magnitude': trend_per_decade,
        'confidence_interval_95': (ci_lower, ci_upper),
        'years_analyzed': len(years),
        'year_range': (int(years.min()), int(years.max()))
    }

