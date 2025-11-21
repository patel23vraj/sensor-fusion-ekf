"""
Sensor data simulator for IMU, GPS, and magnetometer.
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
try:
    from . import params
    from .utils import normalize_angle, save_csv
except ImportError:
    import params
    from utils import normalize_angle, save_csv

class SensorSimulator:
    """Simulates realistic sensor data with noise and dropouts."""
    
    def __init__(self, scenario: str = 'circular_turn', duration: float = 30.0, seed: int = 42):
        """
        Initialize sensor simulator.
        
        Args:
            scenario: Trajectory scenario ('constant_velocity', 'circular_turn', 'acceleration_burst')
            duration: Simulation duration in seconds
            seed: Random seed for reproducibility
        """
        self.scenario = scenario
        self.duration = duration
        self.seed = seed
        np.random.seed(seed)
        
        if scenario not in params.SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}")
        
        self.scenario_params = params.SCENARIOS[scenario]
        
        # Time vectors for different sensors
        self.imu_times = np.arange(0, duration, 1.0/params.IMU_RATE)
        self.gps_times = np.arange(0, duration, 1.0/params.GPS_RATE)
        self.mag_times = np.arange(0, duration, 1.0/params.MAG_RATE)
        
        # Ground truth trajectory
        self.ground_truth = None
        self.imu_data = None
        self.gps_data = None
        self.mag_data = None
    
    def generate_trajectory(self) -> pd.DataFrame:
        """Generate ground truth trajectory based on scenario."""
        times = self.imu_times  # Use highest rate for ground truth
        n_points = len(times)
        
        # Initialize arrays
        x = np.zeros(n_points)
        y = np.zeros(n_points)
        z = np.zeros(n_points)  # Always 0 for 2D scenarios
        vx = np.zeros(n_points)
        vy = np.zeros(n_points)
        vz = np.zeros(n_points)  # Always 0 for 2D scenarios
        yaw = np.zeros(n_points)
        roll = np.zeros(n_points)  # Always 0 for 2D scenarios
        pitch = np.zeros(n_points)  # Always 0 for 2D scenarios
        
        if self.scenario == 'constant_velocity':
            # Straight line motion
            vel = self.scenario_params['velocity']
            direction = self.scenario_params['direction']
            
            vx[:] = vel * np.cos(direction)
            vy[:] = vel * np.sin(direction)
            yaw[:] = direction
            
            x = np.cumsum(vx) * (1.0/params.IMU_RATE)
            y = np.cumsum(vy) * (1.0/params.IMU_RATE)
            
        elif self.scenario == 'circular_turn':
            # Circular motion
            radius = self.scenario_params['radius']
            omega = self.scenario_params['angular_velocity']
            
            for i, t in enumerate(times):
                angle = omega * t
                x[i] = radius * np.cos(angle)
                y[i] = radius * np.sin(angle)
                vx[i] = -radius * omega * np.sin(angle)
                vy[i] = radius * omega * np.cos(angle)
                yaw[i] = normalize_angle(angle + np.pi/2)
                
        elif self.scenario == 'acceleration_burst':
            # Acceleration then constant velocity
            v0 = self.scenario_params['initial_velocity']
            accel = self.scenario_params['acceleration']
            burst_duration = self.scenario_params['burst_duration']
            
            for i, t in enumerate(times):
                if t <= burst_duration:
                    # Acceleration phase
                    vx[i] = v0 + accel * t
                    x[i] = v0 * t + 0.5 * accel * t**2
                else:
                    # Constant velocity phase
                    v_final = v0 + accel * burst_duration
                    x_burst_end = v0 * burst_duration + 0.5 * accel * burst_duration**2
                    vx[i] = v_final
                    x[i] = x_burst_end + v_final * (t - burst_duration)
                
                vy[i] = 0.0
                y[i] = 0.0
                yaw[i] = 0.0
        
        self.ground_truth = pd.DataFrame({
            'time': times,
            'x': x, 'y': y, 'z': z,
            'vx': vx, 'vy': vy, 'vz': vz,
            'roll': roll, 'pitch': pitch, 'yaw': yaw
        })
        
        return self.ground_truth
    
    def generate_imu_data(self) -> pd.DataFrame:
        """Generate IMU accelerometer and gyroscope data."""
        if self.ground_truth is None:
            self.generate_trajectory()
        
        n_points = len(self.imu_times)
        dt = 1.0 / params.IMU_RATE
        
        # Compute accelerations from velocity derivatives
        accel_x = np.gradient(self.ground_truth['vx'].values, dt)
        accel_y = np.gradient(self.ground_truth['vy'].values, dt)
        accel_z = np.zeros(n_points)  # No vertical acceleration
        
        # Compute angular velocities from yaw derivatives
        gyro_x = np.zeros(n_points)  # No roll rate
        gyro_y = np.zeros(n_points)  # No pitch rate
        gyro_z = np.gradient(self.ground_truth['yaw'].values, dt)
        
        # Add noise and bias
        accel_bias_x = np.random.normal(0, params.IMU_ACCEL_BIAS_STD)
        accel_bias_y = np.random.normal(0, params.IMU_ACCEL_BIAS_STD)
        accel_bias_z = np.random.normal(0, params.IMU_ACCEL_BIAS_STD)
        
        gyro_bias_x = np.random.normal(0, params.IMU_GYRO_BIAS_STD)
        gyro_bias_y = np.random.normal(0, params.IMU_GYRO_BIAS_STD)
        gyro_bias_z = np.random.normal(0, params.IMU_GYRO_BIAS_STD)
        
        accel_x_noisy = accel_x + accel_bias_x + np.random.normal(0, params.IMU_ACCEL_NOISE_STD, n_points)
        accel_y_noisy = accel_y + accel_bias_y + np.random.normal(0, params.IMU_ACCEL_NOISE_STD, n_points)
        accel_z_noisy = accel_z + accel_bias_z + np.random.normal(0, params.IMU_ACCEL_NOISE_STD, n_points)
        
        gyro_x_noisy = gyro_x + gyro_bias_x + np.random.normal(0, params.IMU_GYRO_NOISE_STD, n_points)
        gyro_y_noisy = gyro_y + gyro_bias_y + np.random.normal(0, params.IMU_GYRO_NOISE_STD, n_points)
        gyro_z_noisy = gyro_z + gyro_bias_z + np.random.normal(0, params.IMU_GYRO_NOISE_STD, n_points)
        
        self.imu_data = pd.DataFrame({
            'time': self.imu_times,
            'accel_x': accel_x_noisy,
            'accel_y': accel_y_noisy,
            'accel_z': accel_z_noisy,
            'gyro_x': gyro_x_noisy,
            'gyro_y': gyro_y_noisy,
            'gyro_z': gyro_z_noisy
        })
        
        return self.imu_data
    
    def generate_gps_data(self) -> pd.DataFrame:
        """Generate GPS position data with noise and dropouts."""
        if self.ground_truth is None:
            self.generate_trajectory()
        
        n_points = len(self.gps_times)
        
        # Interpolate ground truth to GPS timestamps
        x_true = np.interp(self.gps_times, self.ground_truth['time'], self.ground_truth['x'])
        y_true = np.interp(self.gps_times, self.ground_truth['time'], self.ground_truth['y'])
        
        # Add noise
        x_noisy = x_true + np.random.normal(0, params.GPS_POSITION_NOISE_STD, n_points)
        y_noisy = y_true + np.random.normal(0, params.GPS_POSITION_NOISE_STD, n_points)
        
        # Add dropouts
        valid = np.random.random(n_points) > params.GPS_DROPOUT_PROB
        
        self.gps_data = pd.DataFrame({
            'time': self.gps_times,
            'x': x_noisy,
            'y': y_noisy,
            'valid': valid
        })
        
        return self.gps_data
    
    def generate_mag_data(self) -> pd.DataFrame:
        """Generate magnetometer heading data."""
        if self.ground_truth is None:
            self.generate_trajectory()
        
        n_points = len(self.mag_times)
        
        # Interpolate ground truth heading to magnetometer timestamps
        yaw_true = np.interp(self.mag_times, self.ground_truth['time'], self.ground_truth['yaw'])
        
        # Add noise
        yaw_noisy = yaw_true + np.random.normal(0, params.MAG_HEADING_NOISE_STD, n_points)
        
        # Normalize angles
        yaw_noisy = np.array([normalize_angle(angle) for angle in yaw_noisy])
        
        self.mag_data = pd.DataFrame({
            'time': self.mag_times,
            'yaw': yaw_noisy
        })
        
        return self.mag_data
    
    def save_to_csv(self, base_path: str = 'data/sensor_streams') -> Dict[str, str]:
        """Save all sensor data to CSV files."""
        if self.ground_truth is None:
            self.generate_trajectory()
        if self.imu_data is None:
            self.generate_imu_data()
        if self.gps_data is None:
            self.generate_gps_data()
        if self.mag_data is None:
            self.generate_mag_data()
        
        filepaths = {}
        
        # Save ground truth
        gt_path = f"{base_path}_ground_truth.csv"
        save_csv(self.ground_truth, gt_path)
        filepaths['ground_truth'] = gt_path
        
        # Save sensor data
        imu_path = f"{base_path}_imu.csv"
        save_csv(self.imu_data, imu_path)
        filepaths['imu'] = imu_path
        
        gps_path = f"{base_path}_gps.csv"
        save_csv(self.gps_data, gps_path)
        filepaths['gps'] = gps_path
        
        mag_path = f"{base_path}_mag.csv"
        save_csv(self.mag_data, mag_path)
        filepaths['mag'] = mag_path
        
        return filepaths