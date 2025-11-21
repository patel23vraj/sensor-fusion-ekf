"""
Central configuration parameters for sensor fusion EKF system.
"""
import numpy as np
from typing import Dict, Any

# Sensor sampling rates (Hz)
IMU_RATE = 200
GPS_RATE = 5
MAG_RATE = 50

# Simulation parameters
DEFAULT_DURATION = 30.0  # seconds
DEFAULT_SEED = 42

# Noise parameters
IMU_ACCEL_NOISE_STD = 0.1  # m/s²
IMU_GYRO_NOISE_STD = 0.01  # rad/s
IMU_ACCEL_BIAS_STD = 0.05  # m/s²
IMU_GYRO_BIAS_STD = 0.005  # rad/s

GPS_POSITION_NOISE_STD = 2.0  # meters
GPS_DROPOUT_PROB = 0.05  # 5% chance of dropout

MAG_HEADING_NOISE_STD = 0.05  # radians (~3 degrees)

# EKF initial covariances
INITIAL_POSITION_STD = 10.0  # meters
INITIAL_VELOCITY_STD = 2.0   # m/s
INITIAL_HEADING_STD = 0.1    # radians

# Process noise (Q matrix diagonal values)
PROCESS_POSITION_NOISE = 0.1  # m²
PROCESS_VELOCITY_NOISE = 0.5  # (m/s)²
PROCESS_HEADING_NOISE = 0.01  # rad²

# Measurement noise (R matrix diagonal values)
GPS_MEASUREMENT_NOISE = GPS_POSITION_NOISE_STD**2  # m²
MAG_MEASUREMENT_NOISE = MAG_HEADING_NOISE_STD**2   # rad²

# Scenario parameters
SCENARIOS = {
    'constant_velocity': {
        'velocity': 5.0,  # m/s
        'direction': 0.0  # radians
    },
    'circular_turn': {
        'radius': 50.0,   # meters
        'angular_velocity': 0.1  # rad/s
    },
    'acceleration_burst': {
        'initial_velocity': 2.0,  # m/s
        'acceleration': 2.0,      # m/s²
        'burst_duration': 5.0     # seconds
    }
}

def get_process_noise_matrix(dim_mode: str) -> np.ndarray:
    """Get process noise matrix Q for EKF."""
    if dim_mode == "2D":
        # State: [x, y, vx, vy, yaw]
        Q = np.diag([
            PROCESS_POSITION_NOISE,  # x
            PROCESS_POSITION_NOISE,  # y
            PROCESS_VELOCITY_NOISE,  # vx
            PROCESS_VELOCITY_NOISE,  # vy
            PROCESS_HEADING_NOISE    # yaw
        ])
    else:  # 3D
        # State: [x, y, z, vx, vy, vz, roll, pitch, yaw]
        Q = np.diag([
            PROCESS_POSITION_NOISE,  # x
            PROCESS_POSITION_NOISE,  # y
            PROCESS_POSITION_NOISE,  # z
            PROCESS_VELOCITY_NOISE,  # vx
            PROCESS_VELOCITY_NOISE,  # vy
            PROCESS_VELOCITY_NOISE,  # vz
            PROCESS_HEADING_NOISE,   # roll
            PROCESS_HEADING_NOISE,   # pitch
            PROCESS_HEADING_NOISE    # yaw
        ])
    return Q

def get_measurement_noise_matrix(sensor_type: str) -> np.ndarray:
    """Get measurement noise matrix R for specific sensor."""
    if sensor_type == "gps":
        return np.diag([GPS_MEASUREMENT_NOISE, GPS_MEASUREMENT_NOISE])
    elif sensor_type == "magnetometer":
        return np.array([[MAG_MEASUREMENT_NOISE]])
    else:
        raise ValueError(f"Unknown sensor type: {sensor_type}")

def get_initial_covariance(dim_mode: str) -> np.ndarray:
    """Get initial state covariance matrix P0."""
    if dim_mode == "2D":
        P0 = np.diag([
            INITIAL_POSITION_STD**2,  # x
            INITIAL_POSITION_STD**2,  # y
            INITIAL_VELOCITY_STD**2,  # vx
            INITIAL_VELOCITY_STD**2,  # vy
            INITIAL_HEADING_STD**2    # yaw
        ])
    else:  # 3D
        P0 = np.diag([
            INITIAL_POSITION_STD**2,  # x
            INITIAL_POSITION_STD**2,  # y
            INITIAL_POSITION_STD**2,  # z
            INITIAL_VELOCITY_STD**2,  # vx
            INITIAL_VELOCITY_STD**2,  # vy
            INITIAL_VELOCITY_STD**2,  # vz
            INITIAL_HEADING_STD**2,   # roll
            INITIAL_HEADING_STD**2,   # pitch
            INITIAL_HEADING_STD**2    # yaw
        ])
    return P0