"""
Visualization functions for sensor fusion results.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Optional, Tuple
try:
    from .utils import ensure_dirs, normalize_angle
except ImportError:
    from utils import ensure_dirs, normalize_angle

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def plot_trajectory_2d(ground_truth: pd.DataFrame, estimates: pd.DataFrame, 
                      gps_data: Optional[pd.DataFrame] = None, 
                      save_path: str = 'outputs/plots/trajectory_2d.png') -> None:
    """
    Plot 2D trajectory comparison.
    
    Args:
        ground_truth: Ground truth DataFrame
        estimates: Fused estimates DataFrame
        gps_data: Optional GPS measurements DataFrame
        save_path: Path to save plot
    """
    ensure_dirs()
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # Plot ground truth
    ax.plot(ground_truth['x'], ground_truth['y'], 'g-', linewidth=2, 
            label='Ground Truth', alpha=0.8)
    
    # Plot fused estimates
    ax.plot(estimates['x'], estimates['y'], 'b-', linewidth=2, 
            label='EKF Estimate', alpha=0.8)
    
    # Plot GPS measurements if available
    if gps_data is not None:
        valid_gps = gps_data[gps_data['valid']]
        ax.scatter(valid_gps['x'], valid_gps['y'], c='red', s=20, 
                  alpha=0.6, label='GPS Measurements')
    
    # Mark start and end points
    ax.plot(ground_truth['x'].iloc[0], ground_truth['y'].iloc[0], 
            'go', markersize=10, label='Start')
    ax.plot(ground_truth['x'].iloc[-1], ground_truth['y'].iloc[-1], 
            'rs', markersize=10, label='End')
    
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_title('2D Trajectory Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_time_series(ground_truth: pd.DataFrame, estimates: pd.DataFrame,
                    save_path: str = 'outputs/plots/time_series.png') -> None:
    """
    Plot time series of position, velocity, and orientation.
    
    Args:
        ground_truth: Ground truth DataFrame
        estimates: Fused estimates DataFrame
        save_path: Path to save plot
    """
    ensure_dirs()
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    
    # Position
    axes[0, 0].plot(ground_truth['time'], ground_truth['x'], 'g-', label='Ground Truth')
    axes[0, 0].plot(estimates['time'], estimates['x'], 'b--', label='EKF Estimate')
    axes[0, 0].set_ylabel('X Position (m)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(ground_truth['time'], ground_truth['y'], 'g-', label='Ground Truth')
    axes[0, 1].plot(estimates['time'], estimates['y'], 'b--', label='EKF Estimate')
    axes[0, 1].set_ylabel('Y Position (m)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Velocity
    axes[1, 0].plot(ground_truth['time'], ground_truth['vx'], 'g-', label='Ground Truth')
    axes[1, 0].plot(estimates['time'], estimates['vx'], 'b--', label='EKF Estimate')
    axes[1, 0].set_ylabel('X Velocity (m/s)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(ground_truth['time'], ground_truth['vy'], 'g-', label='Ground Truth')
    axes[1, 1].plot(estimates['time'], estimates['vy'], 'b--', label='EKF Estimate')
    axes[1, 1].set_ylabel('Y Velocity (m/s)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Orientation
    axes[2, 0].plot(ground_truth['time'], np.degrees(ground_truth['yaw']), 'g-', label='Ground Truth')
    axes[2, 0].plot(estimates['time'], np.degrees(estimates['yaw']), 'b--', label='EKF Estimate')
    axes[2, 0].set_ylabel('Yaw (degrees)')
    axes[2, 0].set_xlabel('Time (s)')
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)
    
    # Speed
    gt_speed = np.sqrt(ground_truth['vx']**2 + ground_truth['vy']**2)
    est_speed = np.sqrt(estimates['vx']**2 + estimates['vy']**2)
    axes[2, 1].plot(ground_truth['time'], gt_speed, 'g-', label='Ground Truth')
    axes[2, 1].plot(estimates['time'], est_speed, 'b--', label='EKF Estimate')
    axes[2, 1].set_ylabel('Speed (m/s)')
    axes[2, 1].set_xlabel('Time (s)')
    axes[2, 1].legend()
    axes[2, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Time Series Comparison')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_errors(ground_truth: pd.DataFrame, estimates: pd.DataFrame,
               save_path: str = 'outputs/plots/errors.png') -> None:
    """
    Plot estimation errors over time.
    
    Args:
        ground_truth: Ground truth DataFrame
        estimates: Fused estimates DataFrame
        save_path: Path to save plot
    """
    ensure_dirs()
    
    # Interpolate ground truth to estimate timestamps
    gt_interp = pd.DataFrame()
    gt_interp['time'] = estimates['time']
    for col in ['x', 'y', 'vx', 'vy', 'yaw']:
        gt_interp[col] = np.interp(estimates['time'], ground_truth['time'], ground_truth[col])
    
    # Compute errors
    pos_error = np.sqrt((estimates['x'] - gt_interp['x'])**2 + 
                       (estimates['y'] - gt_interp['y'])**2)
    vel_error = np.sqrt((estimates['vx'] - gt_interp['vx'])**2 + 
                       (estimates['vy'] - gt_interp['vy'])**2)
    
    # Heading error with angle wrapping
    heading_errors = []
    for est_yaw, gt_yaw in zip(estimates['yaw'], gt_interp['yaw']):
        error = normalize_angle(est_yaw - gt_yaw)
        heading_errors.append(np.degrees(abs(error)))
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # Position error
    axes[0].plot(estimates['time'], pos_error, 'r-', linewidth=1.5)
    axes[0].set_ylabel('Position Error (m)')
    axes[0].set_title('Estimation Errors')
    axes[0].grid(True, alpha=0.3)
    
    # Velocity error
    axes[1].plot(estimates['time'], vel_error, 'b-', linewidth=1.5)
    axes[1].set_ylabel('Velocity Error (m/s)')
    axes[1].grid(True, alpha=0.3)
    
    # Heading error
    axes[2].plot(estimates['time'], heading_errors, 'g-', linewidth=1.5)
    axes[2].set_ylabel('Heading Error (degrees)')
    axes[2].set_xlabel('Time (s)')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_sensor_comparison(ground_truth: pd.DataFrame, estimates: pd.DataFrame,
                          gps_data: pd.DataFrame, mag_data: pd.DataFrame,
                          save_path: str = 'outputs/plots/sensor_comparison.png') -> None:
    """
    Plot comparison of raw sensor data vs fused estimates.
    
    Args:
        ground_truth: Ground truth DataFrame
        estimates: Fused estimates DataFrame
        gps_data: GPS measurements DataFrame
        mag_data: Magnetometer measurements DataFrame
        save_path: Path to save plot
    """
    ensure_dirs()
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # GPS vs Fused Position X
    valid_gps = gps_data[gps_data['valid']]
    axes[0, 0].plot(ground_truth['time'], ground_truth['x'], 'g-', label='Ground Truth', alpha=0.8)
    axes[0, 0].scatter(valid_gps['time'], valid_gps['x'], c='red', s=20, alpha=0.6, label='GPS')
    axes[0, 0].plot(estimates['time'], estimates['x'], 'b-', label='EKF Fused', alpha=0.8)
    axes[0, 0].set_ylabel('X Position (m)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # GPS vs Fused Position Y
    axes[0, 1].plot(ground_truth['time'], ground_truth['y'], 'g-', label='Ground Truth', alpha=0.8)
    axes[0, 1].scatter(valid_gps['time'], valid_gps['y'], c='red', s=20, alpha=0.6, label='GPS')
    axes[0, 1].plot(estimates['time'], estimates['y'], 'b-', label='EKF Fused', alpha=0.8)
    axes[0, 1].set_ylabel('Y Position (m)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Magnetometer vs Fused Heading
    axes[1, 0].plot(ground_truth['time'], np.degrees(ground_truth['yaw']), 'g-', 
                   label='Ground Truth', alpha=0.8)
    axes[1, 0].scatter(mag_data['time'], np.degrees(mag_data['yaw']), c='orange', s=10, 
                      alpha=0.6, label='Magnetometer')
    axes[1, 0].plot(estimates['time'], np.degrees(estimates['yaw']), 'b-', 
                   label='EKF Fused', alpha=0.8)
    axes[1, 0].set_ylabel('Heading (degrees)')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # GPS availability
    gps_available = gps_data['valid'].astype(int)
    axes[1, 1].plot(gps_data['time'], gps_available, 'r-', linewidth=2)
    axes[1, 1].set_ylabel('GPS Available')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylim(-0.1, 1.1)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Sensor Data vs Fused Estimates')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_rmse_summary(metrics: Dict[str, float], 
                     save_path: str = 'outputs/plots/rmse_summary.png') -> None:
    """
    Plot RMSE summary bar chart.
    
    Args:
        metrics: Dictionary with performance metrics
        save_path: Path to save plot
    """
    ensure_dirs()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Position RMSE
    pos_metrics = ['position_rmse_x_m', 'position_rmse_y_m', 'position_rmse_m']
    pos_values = [metrics[key] for key in pos_metrics]
    pos_labels = ['X', 'Y', 'Total']
    
    bars1 = axes[0].bar(pos_labels, pos_values, color=['skyblue', 'lightcoral', 'gold'])
    axes[0].set_ylabel('RMSE (m)')
    axes[0].set_title('Position RMSE')
    axes[0].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars1, pos_values):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.2f}', ha='center', va='bottom')
    
    # Velocity RMSE
    vel_metrics = ['velocity_rmse_x_ms', 'velocity_rmse_y_ms', 'velocity_rmse_ms']
    vel_values = [metrics[key] for key in vel_metrics]
    vel_labels = ['X', 'Y', 'Total']
    
    bars2 = axes[1].bar(vel_labels, vel_values, color=['skyblue', 'lightcoral', 'gold'])
    axes[1].set_ylabel('RMSE (m/s)')
    axes[1].set_title('Velocity RMSE')
    axes[1].grid(True, alpha=0.3)
    
    for bar, value in zip(bars2, vel_values):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{value:.3f}', ha='center', va='bottom')
    
    # Heading RMSE
    heading_values = [metrics['heading_rmse_deg']]
    heading_labels = ['Heading']
    
    bars3 = axes[2].bar(heading_labels, heading_values, color=['lightgreen'])
    axes[2].set_ylabel('RMSE (degrees)')
    axes[2].set_title('Heading RMSE')
    axes[2].grid(True, alpha=0.3)
    
    for bar, value in zip(bars3, heading_values):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def save_all_plots(ground_truth: pd.DataFrame, estimates: pd.DataFrame,
                  gps_data: pd.DataFrame, mag_data: pd.DataFrame,
                  metrics: Dict[str, float]) -> None:
    """
    Generate and save all visualization plots.
    
    Args:
        ground_truth: Ground truth DataFrame
        estimates: Fused estimates DataFrame
        gps_data: GPS measurements DataFrame
        mag_data: Magnetometer measurements DataFrame
        metrics: Performance metrics dictionary
    """
    print("Generating plots...")
    
    plot_trajectory_2d(ground_truth, estimates, gps_data)
    plot_time_series(ground_truth, estimates)
    plot_errors(ground_truth, estimates)
    plot_sensor_comparison(ground_truth, estimates, gps_data, mag_data)
    plot_rmse_summary(metrics)
    
    print("✓ All plots saved to outputs/plots/")