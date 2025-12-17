"""Clustering-based ranking method for winters."""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from typing import Tuple


def rank_winters_clustering(features_df: pd.DataFrame, n_clusters: int = 3) -> pd.DataFrame:
    """
    Rank winters using K-means clustering.
    
    Winters are clustered into groups, then ranked by cluster centroid temperature.
    
    Args:
        features_df: DataFrame with features for each winter (year as index)
        n_clusters: Number of clusters to use (default: 3)
        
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
    
    # Apply K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    # Calculate cluster centroids in original feature space
    cluster_centroids = scaler.inverse_transform(kmeans.cluster_centers_)
    
    # Find mean temperature index in feature columns
    mean_temp_idx = feature_columns.index('mean')
    cluster_mean_temps = cluster_centroids[:, mean_temp_idx]
    
    # Rank clusters by their mean temperature (colder clusters first)
    cluster_ranking = np.argsort(cluster_mean_temps)
    cluster_to_rank = {cluster: rank + 1 for rank, cluster in enumerate(cluster_ranking)}
    
    # Assign scores based on cluster membership and distance from centroid
    scores = []
    for i, cluster in enumerate(clusters):
        # Base score is cluster rank
        base_score = cluster_to_rank[cluster]
        
        # Adjust by distance from centroid (closer to cold centroid = lower score)
        centroid = kmeans.cluster_centers_[cluster]
        distance = np.linalg.norm(X_scaled[i] - centroid)
        
        # Normalize distance and add as fine-tuning factor
        # Winters in colder clusters with smaller distances get lower scores
        score = base_score + (distance / 10.0)  # Scale down distance impact
        
        scores.append(score)
    
    results = pd.DataFrame({
        'year': features_clean.index,
        'score': scores,
        'cluster': clusters,
        'mean_temp': features_clean['mean'].values,
        'min_temp': features_clean['min'].values,
        'coldest_day': features_clean['coldest_day'].values,
    })
    
    # Sort by score (ascending - lower score = colder)
    results = results.sort_values('score', ascending=True).reset_index(drop=True)
    results['rank'] = range(1, len(results) + 1)
    
    return results

