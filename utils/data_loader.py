"""Data loading utilities for temperature analysis."""

import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple


def load_temperature_data(csv_path: str = "daily_temparatures.csv") -> pd.DataFrame:
    """
    Load temperature data from CSV file.
    
    Args:
        csv_path: Path to the CSV file
        
    Returns:
        DataFrame with parsed dates and temperature data
    """
    df = pd.read_csv(csv_path)
    
    # Parse date column (format: DD-MM-YYYY)
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
    
    # Convert temperature columns to numeric, handling any non-numeric values
    df['Temp Max'] = pd.to_numeric(df['Temp Max'], errors='coerce')
    df['Temp Min'] = pd.to_numeric(df['Temp Min'], errors='coerce')
    
    # Extract year and month for easier filtering
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    
    # Calculate daily mean temperature (only for rows with valid temperatures)
    df['Temp Mean'] = (df['Temp Max'] + df['Temp Min']) / 2
    
    return df


def get_december_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter data to only December data.
    
    Args:
        df: Full temperature DataFrame
        
    Returns:
        DataFrame containing only December data
    """
    return df[df['Month'] == 12].copy()


def group_by_year(december_df: pd.DataFrame) -> Dict[int, pd.DataFrame]:
    """
    Group December data by year.
    
    Args:
        december_df: DataFrame containing December data
        
    Returns:
        Dictionary mapping year to DataFrame of that year's December data
    """
    grouped = {}
    for year, group in december_df.groupby('Year'):
        grouped[year] = group.sort_values('Date').reset_index(drop=True)
    return grouped


def load_winter_data(csv_path: str = "daily_temparatures.csv") -> Dict[int, pd.DataFrame]:
    """
    Load and prepare winter (December) data grouped by year.
    
    Args:
        csv_path: Path to the CSV file
        
    Returns:
        Dictionary mapping year to DataFrame of that year's December data
    """
    df = load_temperature_data(csv_path)
    december_df = get_december_data(df)
    return group_by_year(december_df)


def group_full_year_by_year(df: pd.DataFrame) -> Dict[int, pd.DataFrame]:
    """
    Group full year data by year.
    
    Args:
        df: Full temperature DataFrame
        
    Returns:
        Dictionary mapping year to DataFrame of that year's full data
    """
    grouped = {}
    for year, group in df.groupby('Year'):
        grouped[year] = group.sort_values('Date').reset_index(drop=True)
    return grouped


def load_full_year_data(csv_path: str = "daily_temparatures.csv") -> Dict[int, pd.DataFrame]:
    """
    Load and prepare full year data grouped by year.
    
    Args:
        csv_path: Path to the CSV file
        
    Returns:
        Dictionary mapping year to DataFrame of that year's full data (all 12 months)
    """
    df = load_temperature_data(csv_path)
    return group_full_year_by_year(df)

