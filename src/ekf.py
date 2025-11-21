"""
Extended Kalman Filter implementation for sensor fusion.
"""
import numpy as np
from typing import Optional, Tuple
try:
    from . import params
    from .utils import normalize_angle
except ImportError:
    import params
    from utils import normalize_angle

class ExtendedKalmanFilter:
    """Extended Kalman Filter for 2D/3D state estimation."""
    
    def __init__(self, dim_mode: str = "2D", initial_state: Optional[np.ndarray] = None):
        """
        Initialize Extended Kalman Filter.
        
        Args:
            dim_mode: "2D" for [x,y,vx,vy,yaw] or "3D" for [x,y,z,vx,vy,vz,roll,pitch,yaw]
            initial_state: Initial state vector (if None, uses zeros)
        """
        self.dim_mode = dim_mode
        
        if dim_mode == "2D":
            self.state_dim = 5
            self.state = np.zeros(5) if initial_state is None else initial_state.copy()
        elif dim_mode == "3D":
            self.state_dim = 9
            self.state = np.zeros(9) if initial_state is None else initial_state.copy()
        else:
            raise ValueError("dim_mode must be '2D' or '3D'")
        
        # Initialize covariance matrix
        self.P = params.get_initial_covariance(dim_mode)
        
        # Process and measurement noise matrices
        self.Q = params.get_process_noise_matrix(dim_mode)
        self.R_gps = params.get_measurement_noise_matrix("gps")
        self.R_mag = params.get_measurement_noise_matrix("magnetometer")
        
        # Regularization parameter
        self.eps = 1e-9
    
    def predict(self, dt: float, u: Optional[np.ndarray] = None) -> None:
        """
        Prediction step of EKF.
        
        Args:
            dt: Time step
            u: Control input (not used in current implementation)
        """
        # State transition model
        F = self._get_state_transition_matrix(dt)
        
        # Predict state
        self.state = F @ self.state
        
        # Normalize angles
        if self.dim_mode == "2D":
            self.state[4] = normalize_angle(self.state[4])  # yaw
        else:  # 3D
            self.state[6] = normalize_angle(self.state[6])  # roll
            self.state[7] = normalize_angle(self.state[7])  # pitch
            self.state[8] = normalize_angle(self.state[8])  # yaw
        
        # Predict covariance
        self.P = F @ self.P @ F.T + self.Q
        
        # Add regularization
        self.P += self.eps * np.eye(self.state_dim)
        
        # Ensure positive definiteness
        self._regularize_covariance()
    
    def update_gps(self, z_pos: np.ndarray) -> None:
        """
        Update step with GPS position measurement.
        
        Args:
            z_pos: GPS position measurement [x, y]
        """
        # Measurement model: H maps state to position
        H = np.zeros((2, self.state_dim))
        H[0, 0] = 1.0  # x
        H[1, 1] = 1.0  # y
        
        # Predicted measurement
        h = H @ self.state
        
        # Innovation
        y = z_pos - h
        
        # Innovation covariance
        S = H @ self.P @ H.T + self.R_gps
        
        # Kalman gain
        K = self.P @ H.T @ np.linalg.inv(S)
        
        # Update state
        self.state = self.state + K @ y
        
        # Update covariance (Joseph form for numerical stability)
        I_KH = np.eye(self.state_dim) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R_gps @ K.T
        
        # Normalize angles after update
        if self.dim_mode == "2D":
            self.state[4] = normalize_angle(self.state[4])
        else:
            self.state[6] = normalize_angle(self.state[6])
            self.state[7] = normalize_angle(self.state[7])
            self.state[8] = normalize_angle(self.state[8])
        
        self._regularize_covariance()
    
    def update_magnetometer(self, z_heading: float) -> None:
        """
        Update step with magnetometer heading measurement.
        
        Args:
            z_heading: Magnetometer heading measurement (radians)
        """
        # Measurement model: H maps state to heading
        H = np.zeros((1, self.state_dim))
        if self.dim_mode == "2D":
            H[0, 4] = 1.0  # yaw
            predicted_heading = self.state[4]
        else:  # 3D
            H[0, 8] = 1.0  # yaw
            predicted_heading = self.state[8]
        
        # Innovation with angle wrapping
        y = np.array([normalize_angle(z_heading - predicted_heading)])
        
        # Innovation covariance
        S = H @ self.P @ H.T + self.R_mag
        
        # Kalman gain
        K = self.P @ H.T @ np.linalg.inv(S)
        
        # Update state
        self.state = self.state + K @ y
        
        # Update covariance (Joseph form)
        I_KH = np.eye(self.state_dim) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R_mag @ K.T
        
        # Normalize angles after update
        if self.dim_mode == "2D":
            self.state[4] = normalize_angle(self.state[4])
        else:
            self.state[6] = normalize_angle(self.state[6])
            self.state[7] = normalize_angle(self.state[7])
            self.state[8] = normalize_angle(self.state[8])
        
        self._regularize_covariance()
    
    def update_imu(self, z_accel: np.ndarray, z_gyro: np.ndarray) -> None:
        """
        Update step with IMU data (currently not implemented as measurement update).
        
        Args:
            z_accel: Accelerometer measurement [ax, ay, az]
            z_gyro: Gyroscope measurement [gx, gy, gz]
        """
        # For simplicity, IMU data is not used as direct measurement
        # In a full implementation, this would involve complex non-linear models
        pass
    
    def get_state(self) -> np.ndarray:
        """Get current state estimate."""
        return self.state.copy()
    
    def get_covariance(self) -> np.ndarray:
        """Get current covariance matrix."""
        return self.P.copy()
    
    def get_error_ellipse(self, confidence: float = 0.95) -> Tuple[float, float, float]:
        """
        Get error ellipse parameters for position uncertainty.
        
        Args:
            confidence: Confidence level (0.95 for 95%)
            
        Returns:
            (width, height, angle) of error ellipse
        """
        # Extract position covariance (2x2)
        P_pos = self.P[:2, :2]
        
        # Eigenvalue decomposition
        eigenvals, eigenvecs = np.linalg.eigh(P_pos)
        
        # Sort by eigenvalue
        order = eigenvals.argsort()[::-1]
        eigenvals = eigenvals[order]
        eigenvecs = eigenvecs[:, order]
        
        # Chi-square value for confidence level
        chi2_val = 5.991 if confidence == 0.95 else 9.210  # 2 DOF
        
        # Ellipse parameters
        width = 2 * np.sqrt(chi2_val * eigenvals[0])
        height = 2 * np.sqrt(chi2_val * eigenvals[1])
        angle = np.arctan2(eigenvecs[1, 0], eigenvecs[0, 0])
        
        return width, height, angle
    
    def _get_state_transition_matrix(self, dt: float) -> np.ndarray:
        """Get state transition matrix F for linear motion model."""
        if self.dim_mode == "2D":
            # State: [x, y, vx, vy, yaw]
            F = np.eye(5)
            F[0, 2] = dt  # x += vx * dt
            F[1, 3] = dt  # y += vy * dt
            # yaw remains constant (no gyro integration in this simple model)
        else:  # 3D
            # State: [x, y, z, vx, vy, vz, roll, pitch, yaw]
            F = np.eye(9)
            F[0, 3] = dt  # x += vx * dt
            F[1, 4] = dt  # y += vy * dt
            F[2, 5] = dt  # z += vz * dt
            # Angles remain constant
        
        return F
    
    def _regularize_covariance(self) -> None:
        """Ensure covariance matrix remains positive definite."""
        # Clip eigenvalues to reasonable range
        eigenvals, eigenvecs = np.linalg.eigh(self.P)
        eigenvals = np.clip(eigenvals, 1e-6, 1e6)
        self.P = eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
        
        # Ensure symmetry
        self.P = 0.5 * (self.P + self.P.T)