"""Clustering-based scoring method for yearly warmness."""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def score_yearly_warmness_clustering(features_df: pd.DataFrame, n_clusters: int = 3) -> pd.DataFrame:
    """
    Score yearly warmness using K-means clustering.
    
    Years are clustered into groups, then ranked by cluster centroid temperature.
    
    Args:
        features_df: DataFrame with features for each year (year as index)
        n_clusters: Number of clusters to use (default: 3)
        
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
    
    # Apply K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    # Calculate cluster centroids in original feature space
    cluster_centroids = scaler.inverse_transform(kmeans.cluster_centers_)
    
    # Find mean temperature index in feature columns (prefer yearly_mean_mean)
    if 'yearly_mean_mean' in feature_columns:
        mean_temp_idx = feature_columns.index('yearly_mean_mean')
    elif 'yearly_max_mean' in feature_columns:
        mean_temp_idx = feature_columns.index('yearly_max_mean')
    else:
        # Fallback to first feature
        mean_temp_idx = 0
    
    cluster_mean_temps = cluster_centroids[:, mean_temp_idx]
    
    # Rank clusters by their mean temperature (cooler clusters first)
    cluster_ranking = np.argsort(cluster_mean_temps)
    cluster_to_rank = {cluster: rank + 1 for rank, cluster in enumerate(cluster_ranking)}
    
    # Assign scores based on cluster membership and distance from centroid
    scores = []
    for i, cluster in enumerate(clusters):
        # Base score is cluster rank
        base_score = cluster_to_rank[cluster]
        
        # Adjust by distance from centroid (closer to warm centroid = higher score)
        centroid = kmeans.cluster_centers_[cluster]
        distance = np.linalg.norm(X_scaled[i] - centroid)
        
        # Normalize distance and add as fine-tuning factor
        # Years in warmer clusters with smaller distances get higher scores
        score = base_score + (distance / 10.0)  # Scale down distance impact
        
        scores.append(score)
    
    results = pd.DataFrame({
        'year': features_clean.index,
        'score': scores,
        'cluster': clusters,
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

