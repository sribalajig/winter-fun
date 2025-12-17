"""PCA-based scoring method for yearly warmness."""

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def score_yearly_warmness_pca(features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Score yearly warmness using Principal Component Analysis.
    
    The first principal component captures the most variance in the data,
    which should correspond to the warmness pattern.
    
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
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply PCA - use first component to capture most variance
    pca = PCA(n_components=1)
    pca_scores = pca.fit_transform(X_scaled)
    
    # The first principal component score represents the warmness
    # Higher values = warmer years
    results = pd.DataFrame({
        'year': features_clean.index,
        'score': pca_scores.flatten(),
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

