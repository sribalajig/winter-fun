"""PCA-based ranking method for winters."""

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from typing import Tuple


def rank_winters_pca(features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Rank winters using Principal Component Analysis.
    
    The first principal component captures the most variance in the data,
    which should correspond to the coldness pattern.
    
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
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply PCA - use first component to capture most variance
    pca = PCA(n_components=1)
    pca_scores = pca.fit_transform(X_scaled)
    
    # The first principal component score represents the coldness
    # Lower values = colder winters
    results = pd.DataFrame({
        'year': features_clean.index,
        'score': pca_scores.flatten(),
        'mean_temp': features_clean['mean'].values,
        'min_temp': features_clean['min'].values,
        'coldest_day': features_clean['coldest_day'].values,
    })
    
    # Sort by score (ascending - lower score = colder)
    results = results.sort_values('score', ascending=True).reset_index(drop=True)
    results['rank'] = range(1, len(results) + 1)
    
    return results

