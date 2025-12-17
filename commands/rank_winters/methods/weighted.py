"""Weighted feature-based ranking method for winters."""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from typing import Tuple


def rank_winters_weighted(features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Rank winters using weighted features.
    
    Uses linear regression to learn feature weights based on minimum temperature
    as the target, then applies these weights to create a composite coldness score.
    
    Args:
        features_df: DataFrame with features for each winter (year as index)
        
    Returns:
        DataFrame with years ranked by coldness score (coldest first)
    """
    # Separate features from year index
    feature_columns = [col for col in features_df.columns if col != 'year']
    
    # Drop rows with any NaN values
    features_clean = features_df[feature_columns].dropna()
    
    if len(features_clean) == 0:
        raise ValueError("No valid data after removing NaN values")
    
    X = features_clean.values
    
    # Use minimum temperature as target (proxy for coldness)
    # We want to learn which features best predict coldness
    y = features_clean['min'].values
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train linear regression to learn feature importance
    reg = LinearRegression()
    reg.fit(X_scaled, y)
    
    # The learned coefficients represent feature importance for coldness
    # Features with negative coefficients contribute to coldness
    # Features with positive coefficients contribute to warmth
    
    # Create composite score: weighted sum of features
    # Lower score = colder winter
    scores = X_scaled @ reg.coef_
    
    # Invert if needed (we want lower scores for colder winters)
    # Since we're predicting min temp, lower min temp = colder
    # So we can use the score directly, or negate it
    # Actually, let's use the predicted min temp as the score
    # Lower predicted min = colder
    scores = reg.predict(X_scaled)
    
    results = pd.DataFrame({
        'year': features_clean.index,
        'score': scores,
        'mean_temp': features_clean['mean'].values,
        'min_temp': features_clean['min'].values,
        'coldest_day': features_clean['coldest_day'].values,
    })
    
    # Sort by score (ascending - lower score = colder)
    results = results.sort_values('score', ascending=True).reset_index(drop=True)
    results['rank'] = range(1, len(results) + 1)
    
    return results

