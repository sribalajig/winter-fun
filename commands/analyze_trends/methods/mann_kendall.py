"""Mann-Kendall trend test."""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict


def mann_kendall_test(x: np.ndarray, y: np.ndarray) -> Dict:
    """
    Perform Mann-Kendall trend test.
    
    Args:
        x: Independent variable (years)
        y: Dependent variable (scores)
        
    Returns:
        Dictionary with test statistics
    """
    n = len(y)
    if n < 3:
        return {
            'tau': np.nan,
            'p_value': np.nan,
            'trend_direction': 'insufficient_data',
            'z_statistic': np.nan
        }
    
    # Calculate Kendall's tau
    tau, p_value = stats.kendalltau(x, y)
    
    # Determine trend direction
    if p_value < 0.01:
        if tau > 0:
            trend_direction = 'warming_highly_significant'
        else:
            trend_direction = 'cooling_highly_significant'
    elif p_value < 0.05:
        if tau > 0:
            trend_direction = 'warming_significant'
        else:
            trend_direction = 'cooling_significant'
    else:
        trend_direction = 'no_significant_trend'
    
    # Calculate Z statistic for Mann-Kendall
    # Standard formula for Mann-Kendall Z
    s = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            s += np.sign(y[j] - y[i])
    
    # Variance of S
    var_s = n * (n - 1) * (2 * n + 5) / 18
    
    # Z statistic
    if s > 0:
        z_stat = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z_stat = (s + 1) / np.sqrt(var_s)
    else:
        z_stat = 0
    
    return {
        'tau': tau,
        'p_value': p_value,
        'trend_direction': trend_direction,
        'z_statistic': z_stat,
        's_statistic': s
    }


def analyze_mann_kendall_trend(results_df: pd.DataFrame) -> Dict:
    """
    Perform Mann-Kendall trend analysis.
    
    Args:
        results_df: DataFrame with 'year' and 'score' columns
        
    Returns:
        Dictionary with trend statistics
    """
    # Filter out 2024 and sort by year
    data = results_df[results_df['year'] != 2024].sort_values('year').copy()
    
    if len(data) < 3:
        return {
            'tau': np.nan,
            'p_value': np.nan,
            'trend_direction': 'insufficient_data',
            'z_statistic': np.nan
        }
    
    years = data['year'].values
    scores = data['score'].values
    
    return mann_kendall_test(years, scores)

