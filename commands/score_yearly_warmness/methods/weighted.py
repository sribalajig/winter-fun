"""Weighted feature-based scoring method for yearly warmness."""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler


def score_yearly_warmness_weighted(features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Score yearly warmness using weighted features.
    
    Uses linear regression to learn feature weights based on maximum temperature
    as the target, then applies these weights to create a composite warmness score.
    
    Args:
        features_df: DataFrame with features for each year (year as index)
        
    Returns:
        DataFrame with years ranked by warmness score (coolest first, warmest last)
    """
    # Separate features from year index
    feature_columns = [col for col in features_df.columns if col != 'year']
    
    # Drop rows with any NaN values
    features_clean = features_df[feature_columns].dropna()
    
    if len(features_clean) == 0:
        raise ValueError("No valid data after removing NaN values")
    
    X = features_clean.values
    
    # Use maximum temperature as target (proxy for warmness)
    # Prefer yearly_max_mean, fallback to yearly_mean_mean
    if 'yearly_max_mean' in features_clean.columns:
        y = features_clean['yearly_max_mean'].values
    elif 'yearly_mean_mean' in features_clean.columns:
        y = features_clean['yearly_mean_mean'].values
    else:
        # Fallback: use first feature
        y = features_clean.iloc[:, 0].values
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train linear regression to learn feature importance
    reg = LinearRegression()
    reg.fit(X_scaled, y)
    
    # Create composite score: weighted sum of features
    # Higher score = warmer year
    scores = reg.predict(X_scaled)
    
    results = pd.DataFrame({
        'year': features_clean.index,
        'score': scores,
    })
    
    # Add yearly aggregates if available
    if 'yearly_mean_mean' in features_clean.columns:
        results['yearly_mean_temp'] = features_clean['yearly_mean_mean'].values
    if 'yearly_max_mean' in features_clean.columns:
        results['yearly_max_temp'] = features_clean['yearly_max_mean'].values
    if 'yearly_min_mean' in features_clean.columns:
        results['yearly_min_temp'] = features_clean['yearly_min_mean'].values
    
    # Sort by score (ascending - lower score = cooler, higher = warmer)
    results = results.sort_values('score', ascending=True).reset_index(drop=True)
    results['rank'] = range(1, len(results) + 1)
    
    return results

