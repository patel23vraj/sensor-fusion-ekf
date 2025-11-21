"""
Utility functions for sensor fusion EKF system.
"""
import numpy as np
import pandas as pd
import os
import time
from typing import Dict, Any, Tuple
from contextlib import contextmanager

def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    np.random.seed(seed)

def ensure_dirs() -> None:
    """Create necessary directories if they don't exist."""
    dirs = ['data', 'outputs', 'outputs/plots', 'outputs/logs']
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)

def save_csv(data: pd.DataFrame, filepath: str) -> None:
    """Save DataFrame to CSV file."""
    ensure_dirs()
    data.to_csv(filepath, index=False)

def load_csv(filepath: str) -> pd.DataFrame:
    """Load DataFrame from CSV file."""
    return pd.read_csv(filepath)

@contextmanager
def Timer(description: str = "Operation"):
    """Context manager for timing operations."""
    start = time.time()
    yield
    elapsed = time.time() - start
    print(f"{description} completed in {elapsed:.3f} seconds")

def normalize_angle(angle: float) -> float:
    """Normalize angle to [-π, π] range."""
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle < -np.pi:
        angle += 2 * np.pi
    return angle

def rotation_matrix_2d(theta: float) -> np.ndarray:
    """Create 2D rotation matrix."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])

def rotation_matrix_3d(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Create 3D rotation matrix from Euler angles (ZYX convention)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    
    R = np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [-sp, cp*sr, cp*cr]
    ])
    return R

def compute_rmse(true_values: np.ndarray, estimated_values: np.ndarray) -> float:
    """Compute Root Mean Square Error."""
    return np.sqrt(np.mean((true_values - estimated_values)**2))

def compute_mae(true_values: np.ndarray, estimated_values: np.ndarray) -> float:
    """Compute Mean Absolute Error."""
    return np.mean(np.abs(true_values - estimated_values))

def create_summary_dict(ground_truth: pd.DataFrame, estimates: pd.DataFrame) -> Dict[str, Any]:
    """Create performance summary dictionary."""
    summary = {}
    
    # Position RMSE
    pos_rmse_x = compute_rmse(ground_truth['x'].values, estimates['x'].values)
    pos_rmse_y = compute_rmse(ground_truth['y'].values, estimates['y'].values)
    pos_rmse = np.sqrt(pos_rmse_x**2 + pos_rmse_y**2)
    
    # Velocity RMSE
    vel_rmse_x = compute_rmse(ground_truth['vx'].values, estimates['vx'].values)
    vel_rmse_y = compute_rmse(ground_truth['vy'].values, estimates['vy'].values)
    vel_rmse = np.sqrt(vel_rmse_x**2 + vel_rmse_y**2)
    
    # Heading RMSE
    heading_errors = []
    for gt_yaw, est_yaw in zip(ground_truth['yaw'].values, estimates['yaw'].values):
        error = normalize_angle(est_yaw - gt_yaw)
        heading_errors.append(error)
    heading_rmse = np.sqrt(np.mean(np.array(heading_errors)**2))
    
    summary.update({
        'position_rmse_m': pos_rmse,
        'velocity_rmse_ms': vel_rmse,
        'heading_rmse_rad': heading_rmse,
        'heading_rmse_deg': np.degrees(heading_rmse),
        'position_rmse_x_m': pos_rmse_x,
        'position_rmse_y_m': pos_rmse_y,
        'velocity_rmse_x_ms': vel_rmse_x,
        'velocity_rmse_y_ms': vel_rmse_y
    })
    
    return summary