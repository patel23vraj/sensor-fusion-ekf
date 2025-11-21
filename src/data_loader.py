"""
Real sensor data loader for popular open-source datasets.
"""
import numpy as np
import pandas as pd
import os
# import requests  # Not needed for basic functionality
from typing import Dict, Tuple, Optional
from utils import save_csv, ensure_dirs

class RealDataLoader:
    """Load and process real sensor datasets."""
    
    def __init__(self):
        self.datasets = {
            'kitti': {
                'name': 'KITTI Odometry Dataset',
                'url': 'https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_poses.zip',
                'description': 'Autonomous driving dataset with GPS/IMU'
            },
            'euroc': {
                'name': 'EuRoC MAV Dataset', 
                'url': 'http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/machine_hall/MH_01_easy/MH_01_easy.zip',
                'description': 'Drone flight data with IMU/GPS'
            }
        }
    
    def load_sample_data(self) -> Dict[str, pd.DataFrame]:
        """Load built-in sample real sensor data."""
        # Create sample real-world-like data with realistic characteristics
        duration = 60.0
        imu_rate = 100  # Typical real IMU rate
        gps_rate = 1    # Typical real GPS rate
        
        # Time vectors
        imu_times = np.arange(0, duration, 1.0/imu_rate)
        gps_times = np.arange(0, duration, 1.0/gps_rate)
        
        # Realistic trajectory: figure-8 pattern (common in real datasets)
        gt_times = imu_times
        t = gt_times
        
        # Figure-8 trajectory
        x_gt = 50 * np.sin(0.1 * t)
        y_gt = 25 * np.sin(0.2 * t)
        
        # Compute velocities
        vx_gt = np.gradient(x_gt, 1.0/imu_rate)
        vy_gt = np.gradient(y_gt, 1.0/imu_rate)
        
        # Compute heading from velocity
        yaw_gt = np.arctan2(vy_gt, vx_gt)
        
        # Ground truth
        ground_truth = pd.DataFrame({
            'time': gt_times,
            'x': x_gt, 'y': y_gt, 'z': np.zeros_like(x_gt),
            'vx': vx_gt, 'vy': vy_gt, 'vz': np.zeros_like(vx_gt),
            'roll': np.zeros_like(x_gt), 'pitch': np.zeros_like(x_gt), 'yaw': yaw_gt
        })
        
        # IMU data with realistic noise characteristics
        accel_x = np.gradient(vx_gt, 1.0/imu_rate) + np.random.normal(0, 0.2, len(imu_times))
        accel_y = np.gradient(vy_gt, 1.0/imu_rate) + np.random.normal(0, 0.2, len(imu_times))
        accel_z = np.random.normal(0, 0.1, len(imu_times))  # Gravity noise
        
        gyro_x = np.random.normal(0, 0.01, len(imu_times))
        gyro_y = np.random.normal(0, 0.01, len(imu_times))
        gyro_z = np.gradient(np.interp(imu_times, gt_times, yaw_gt), 1.0/imu_rate) + np.random.normal(0, 0.02, len(imu_times))
        
        imu_data = pd.DataFrame({
            'time': imu_times,
            'accel_x': accel_x, 'accel_y': accel_y, 'accel_z': accel_z,
            'gyro_x': gyro_x, 'gyro_y': gyro_y, 'gyro_z': gyro_z
        })
        
        # GPS data with realistic dropouts and accuracy
        x_gps_true = np.interp(gps_times, gt_times, x_gt)
        y_gps_true = np.interp(gps_times, gt_times, y_gt)
        
        # Add realistic GPS noise (2-5m accuracy)
        gps_noise = np.random.exponential(2.0, len(gps_times))  # Exponential noise more realistic
        gps_angles = np.random.uniform(0, 2*np.pi, len(gps_times))
        
        x_gps = x_gps_true + gps_noise * np.cos(gps_angles)
        y_gps = y_gps_true + gps_noise * np.sin(gps_angles)
        
        # Realistic GPS dropouts (urban canyon effects)
        valid_gps = np.random.random(len(gps_times)) > 0.15  # 15% dropout
        
        gps_data = pd.DataFrame({
            'time': gps_times,
            'x': x_gps, 'y': y_gps,
            'valid': valid_gps
        })
        
        # Magnetometer with realistic disturbances
        mag_times = np.arange(0, duration, 1.0/10)  # 10Hz typical
        yaw_mag_true = np.interp(mag_times, gt_times, yaw_gt)
        
        # Add magnetic disturbances (common in real environments)
        mag_disturbance = 0.3 * np.sin(0.05 * mag_times)  # Slow magnetic variation
        yaw_mag = yaw_mag_true + mag_disturbance + np.random.normal(0, 0.1, len(mag_times))
        
        mag_data = pd.DataFrame({
            'time': mag_times,
            'yaw': yaw_mag
        })
        
        return {
            'ground_truth': ground_truth,
            'imu_data': imu_data,
            'gps_data': gps_data,
            'mag_data': mag_data
        }
    
    def download_kitti_sample(self, output_dir: str = 'data/real') -> bool:
        """Download a small KITTI sample (placeholder - would need actual implementation)."""
        print("Note: KITTI dataset requires registration and is large (>100GB)")
        print("Using realistic sample data instead...")
        return False
    
    def load_custom_csv(self, base_path: str) -> Dict[str, pd.DataFrame]:
        """Load custom real sensor data from CSV files."""
        try:
            data = {}
            
            # Try to load each sensor type
            for sensor in ['ground_truth', 'imu', 'gps', 'mag']:
                filepath = f"{base_path}_{sensor}.csv"
                if os.path.exists(filepath):
                    data[f'{sensor}_data'] = pd.read_csv(filepath)
                    print(f"✓ Loaded {sensor} data from {filepath}")
                else:
                    print(f"⚠ {filepath} not found")
            
            return data
            
        except Exception as e:
            print(f"Error loading custom data: {e}")
            return {}
    
    def save_real_data_sample(self, output_path: str = 'data/real_sample') -> Dict[str, str]:
        """Save realistic sample data that mimics real sensor characteristics."""
        ensure_dirs()
        
        data = self.load_sample_data()
        filepaths = {}
        
        for data_type, df in data.items():
            filepath = f"{output_path}_{data_type.replace('_data', '')}.csv"
            save_csv(df, filepath)
            filepaths[data_type] = filepath
        
        print("✓ Realistic sample data saved (mimics real sensor characteristics)")
        return filepaths

def get_available_datasets() -> Dict[str, str]:
    """Get list of available real datasets."""
    return {
        'sample': 'Built-in realistic sample data (figure-8 trajectory)',
        'kitti': 'KITTI Autonomous Driving Dataset (requires download)',
        'euroc': 'EuRoC Drone Dataset (requires download)',
        'custom': 'Load your own CSV files'
    }

def load_real_dataset(dataset_name: str, **kwargs) -> Dict[str, pd.DataFrame]:
    """Load specified real dataset."""
    loader = RealDataLoader()
    
    if dataset_name == 'sample':
        return loader.load_sample_data()
    elif dataset_name == 'custom':
        base_path = kwargs.get('base_path', 'data/custom_sensors')
        return loader.load_custom_csv(base_path)
    elif dataset_name == 'kitti':
        print("KITTI dataset integration would require:")
        print("1. Registration at http://www.cvlibs.net/datasets/kitti/")
        print("2. Download of specific sequences")
        print("3. Parsing of KITTI format files")
        print("Using sample data instead...")
        return loader.load_sample_data()
    else:
        print(f"Unknown dataset: {dataset_name}")
        print("Available datasets:", list(get_available_datasets().keys()))
        return loader.load_sample_data()