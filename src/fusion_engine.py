"""
Fusion engine that orchestrates sensor data processing through EKF.
"""
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
try:
    from .ekf import ExtendedKalmanFilter
    from .utils import save_csv, create_summary_dict, Timer
    from . import params
except ImportError:
    from ekf import ExtendedKalmanFilter
    from utils import save_csv, create_summary_dict, Timer
    import params

class FusionEngine:
    """Main fusion engine that processes sensor streams through EKF."""
    
    def __init__(self, dim_mode: str = "2D"):
        """
        Initialize fusion engine.
        
        Args:
            dim_mode: "2D" or "3D" state estimation mode
        """
        self.dim_mode = dim_mode
        self.ekf = ExtendedKalmanFilter(dim_mode)
        
        # Data storage
        self.imu_data = None
        self.gps_data = None
        self.mag_data = None
        self.ground_truth = None
        
        # Results
        self.estimates = []
        self.timestamps = []
        
        # Sensor data indices for stepping through time
        self.gps_idx = 0
        self.mag_idx = 0
    
    def load_sensor_data(self, imu_data: pd.DataFrame, gps_data: pd.DataFrame, 
                        mag_data: pd.DataFrame, ground_truth: Optional[pd.DataFrame] = None) -> None:
        """
        Load sensor data from DataFrames.
        
        Args:
            imu_data: IMU DataFrame with columns [time, accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z]
            gps_data: GPS DataFrame with columns [time, x, y, valid]
            mag_data: Magnetometer DataFrame with columns [time, yaw]
            ground_truth: Optional ground truth DataFrame
        """
        self.imu_data = imu_data.copy()
        self.gps_data = gps_data.copy()
        self.mag_data = mag_data.copy()
        self.ground_truth = ground_truth.copy() if ground_truth is not None else None
        
        # Reset indices
        self.gps_idx = 0
        self.mag_idx = 0
        
        # Initialize EKF state with first GPS measurement if available
        if len(self.gps_data) > 0 and self.gps_data.iloc[0]['valid']:
            initial_state = np.zeros(self.ekf.state_dim)
            initial_state[0] = self.gps_data.iloc[0]['x']  # x
            initial_state[1] = self.gps_data.iloc[0]['y']  # y
            self.ekf.state = initial_state
    
    def load_from_csv(self, base_path: str) -> None:
        """
        Load sensor data from CSV files.
        
        Args:
            base_path: Base path for CSV files (without extension)
        """
        imu_data = pd.read_csv(f"{base_path}_imu.csv")
        gps_data = pd.read_csv(f"{base_path}_gps.csv")
        mag_data = pd.read_csv(f"{base_path}_mag.csv")
        
        try:
            ground_truth = pd.read_csv(f"{base_path}_ground_truth.csv")
        except FileNotFoundError:
            ground_truth = None
        
        self.load_sensor_data(imu_data, gps_data, mag_data, ground_truth)
    
    def run(self, verbose: bool = False) -> pd.DataFrame:
        """
        Run the fusion process.
        
        Args:
            verbose: Print progress information
            
        Returns:
            DataFrame with fused estimates
        """
        if self.imu_data is None:
            raise ValueError("No sensor data loaded. Call load_sensor_data() first.")
        
        with Timer("Sensor fusion"):
            self.estimates = []
            self.timestamps = []
            
            # Process at IMU rate (highest frequency)
            dt = 1.0 / params.IMU_RATE
            
            for i, row in self.imu_data.iterrows():
                current_time = row['time']
                
                if verbose and i % 1000 == 0:
                    print(f"Processing time: {current_time:.2f}s")
                
                # EKF prediction step
                self.ekf.predict(dt)
                
                # Check for GPS measurement
                self._process_gps_measurement(current_time)
                
                # Check for magnetometer measurement
                self._process_mag_measurement(current_time)
                
                # Log current estimate
                self._log_estimate(current_time)
        
        # Convert to DataFrame
        estimates_df = pd.DataFrame(self.estimates)
        estimates_df['time'] = self.timestamps
        
        return estimates_df
    
    def _process_gps_measurement(self, current_time: float) -> None:
        """Process GPS measurement if available at current time."""
        # Check if we have a GPS measurement at this time
        while (self.gps_idx < len(self.gps_data) and 
               abs(self.gps_data.iloc[self.gps_idx]['time'] - current_time) < 1e-6):
            
            gps_row = self.gps_data.iloc[self.gps_idx]
            
            # Only use valid GPS measurements
            if gps_row['valid']:
                z_gps = np.array([gps_row['x'], gps_row['y']])
                self.ekf.update_gps(z_gps)
            
            self.gps_idx += 1
    
    def _process_mag_measurement(self, current_time: float) -> None:
        """Process magnetometer measurement if available at current time."""
        # Check if we have a magnetometer measurement at this time
        while (self.mag_idx < len(self.mag_data) and 
               abs(self.mag_data.iloc[self.mag_idx]['time'] - current_time) < 1e-6):
            
            mag_row = self.mag_data.iloc[self.mag_idx]
            z_mag = mag_row['yaw']
            self.ekf.update_magnetometer(z_mag)
            
            self.mag_idx += 1
    
    def _log_estimate(self, timestamp: float) -> None:
        """Log current state estimate."""
        state = self.ekf.get_state()
        
        if self.dim_mode == "2D":
            estimate = {
                'x': state[0],
                'y': state[1],
                'vx': state[2],
                'vy': state[3],
                'yaw': state[4],
                'z': 0.0,
                'vz': 0.0,
                'roll': 0.0,
                'pitch': 0.0
            }
        else:  # 3D
            estimate = {
                'x': state[0],
                'y': state[1],
                'z': state[2],
                'vx': state[3],
                'vy': state[4],
                'vz': state[5],
                'roll': state[6],
                'pitch': state[7],
                'yaw': state[8]
            }
        
        self.estimates.append(estimate)
        self.timestamps.append(timestamp)
    
    def compute_metrics(self, estimates_df: pd.DataFrame) -> Dict[str, float]:
        """
        Compute performance metrics against ground truth.
        
        Args:
            estimates_df: DataFrame with fused estimates
            
        Returns:
            Dictionary with performance metrics
        """
        if self.ground_truth is None:
            raise ValueError("No ground truth data available for metrics computation.")
        
        # Interpolate ground truth to estimate timestamps
        gt_interp = pd.DataFrame()
        gt_interp['time'] = estimates_df['time']
        
        for col in ['x', 'y', 'vx', 'vy', 'yaw']:
            gt_interp[col] = np.interp(estimates_df['time'], 
                                     self.ground_truth['time'], 
                                     self.ground_truth[col])
        
        # Compute metrics
        metrics = create_summary_dict(gt_interp, estimates_df)
        
        return metrics
    
    def save_results(self, estimates_df: pd.DataFrame, filepath: str) -> None:
        """
        Save fusion results to CSV.
        
        Args:
            estimates_df: DataFrame with fused estimates
            filepath: Output CSV file path
        """
        save_csv(estimates_df, filepath)