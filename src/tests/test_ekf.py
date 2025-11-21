"""
Unit tests for Extended Kalman Filter.
"""
import pytest
import numpy as np
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ekf import ExtendedKalmanFilter
from utils import normalize_angle
import params

@pytest.fixture
def ekf_2d():
    """Create 2D EKF instance for testing."""
    return ExtendedKalmanFilter(dim_mode="2D")

@pytest.fixture
def ekf_3d():
    """Create 3D EKF instance for testing."""
    return ExtendedKalmanFilter(dim_mode="3D")

def test_ekf_initialization_2d(ekf_2d):
    """Test 2D EKF initialization."""
    assert ekf_2d.dim_mode == "2D"
    assert ekf_2d.state_dim == 5
    assert ekf_2d.state.shape == (5,)
    assert ekf_2d.P.shape == (5, 5)
    assert ekf_2d.Q.shape == (5, 5)
    
    # Check that covariance is positive definite
    eigenvals = np.linalg.eigvals(ekf_2d.P)
    assert np.all(eigenvals > 0)

def test_ekf_initialization_3d(ekf_3d):
    """Test 3D EKF initialization."""
    assert ekf_3d.dim_mode == "3D"
    assert ekf_3d.state_dim == 9
    assert ekf_3d.state.shape == (9,)
    assert ekf_3d.P.shape == (9, 9)
    assert ekf_3d.Q.shape == (9, 9)
    
    # Check that covariance is positive definite
    eigenvals = np.linalg.eigvals(ekf_3d.P)
    assert np.all(eigenvals > 0)

def test_perfect_prediction_no_noise(ekf_2d):
    """Test prediction with no process noise should be nearly perfect."""
    # Set initial state
    initial_state = np.array([0.0, 0.0, 1.0, 0.0, 0.0])  # [x, y, vx, vy, yaw]
    ekf_2d.state = initial_state.copy()
    
    # Set process noise to zero
    ekf_2d.Q = np.zeros_like(ekf_2d.Q)
    
    # Predict for 1 second
    dt = 1.0
    ekf_2d.predict(dt)
    
    # Expected state after 1 second: x should increase by vx*dt
    expected_state = np.array([1.0, 0.0, 1.0, 0.0, 0.0])
    
    # Should be very close (within numerical precision)
    np.testing.assert_allclose(ekf_2d.state, expected_state, atol=1e-10)

def test_gps_update_reduces_uncertainty(ekf_2d):
    """Test that GPS update reduces position uncertainty."""
    # Store initial position uncertainty
    initial_pos_var = ekf_2d.P[0, 0] + ekf_2d.P[1, 1]
    
    # Perform GPS update
    gps_measurement = np.array([5.0, 3.0])
    ekf_2d.update_gps(gps_measurement)
    
    # Position uncertainty should be reduced
    final_pos_var = ekf_2d.P[0, 0] + ekf_2d.P[1, 1]
    assert final_pos_var < initial_pos_var
    
    # State should be updated towards measurement
    assert abs(ekf_2d.state[0] - 5.0) < abs(0.0 - 5.0)  # x closer to measurement
    assert abs(ekf_2d.state[1] - 3.0) < abs(0.0 - 3.0)  # y closer to measurement

def test_magnetometer_update_reduces_heading_uncertainty(ekf_2d):
    """Test that magnetometer update reduces heading uncertainty."""
    # Store initial heading uncertainty
    initial_heading_var = ekf_2d.P[4, 4]
    
    # Perform magnetometer update
    mag_measurement = 0.5  # radians
    ekf_2d.update_magnetometer(mag_measurement)
    
    # Heading uncertainty should be reduced
    final_heading_var = ekf_2d.P[4, 4]
    assert final_heading_var < initial_heading_var
    
    # State heading should be updated towards measurement
    assert abs(ekf_2d.state[4] - 0.5) < abs(0.0 - 0.5)

def test_covariance_stays_positive_definite(ekf_2d):
    """Test that covariance matrix remains positive definite after operations."""
    # Perform multiple operations
    for i in range(10):
        ekf_2d.predict(0.1)
        
        if i % 3 == 0:
            gps_measurement = np.array([i * 0.5, i * 0.3])
            ekf_2d.update_gps(gps_measurement)
        
        if i % 2 == 0:
            mag_measurement = i * 0.1
            ekf_2d.update_magnetometer(mag_measurement)
        
        # Check positive definiteness
        eigenvals = np.linalg.eigvals(ekf_2d.P)
        assert np.all(eigenvals > 0), f"Covariance not positive definite at iteration {i}"

def test_angle_normalization_2d(ekf_2d):
    """Test that angles are properly normalized in 2D mode."""
    # Set state with large angle
    ekf_2d.state[4] = 4 * np.pi  # yaw
    
    # Predict (should normalize angle)
    ekf_2d.predict(0.1)
    
    # Angle should be normalized to [-π, π]
    assert -np.pi <= ekf_2d.state[4] <= np.pi
    
    # Test with magnetometer update
    mag_measurement = -3 * np.pi
    ekf_2d.update_magnetometer(mag_measurement)
    
    # Angle should still be normalized
    assert -np.pi <= ekf_2d.state[4] <= np.pi

def test_angle_normalization_3d(ekf_3d):
    """Test that angles are properly normalized in 3D mode."""
    # Set state with large angles
    ekf_3d.state[6] = 3 * np.pi   # roll
    ekf_3d.state[7] = -4 * np.pi  # pitch
    ekf_3d.state[8] = 5 * np.pi   # yaw
    
    # Predict (should normalize angles)
    ekf_3d.predict(0.1)
    
    # All angles should be normalized to [-π, π]
    assert -np.pi <= ekf_3d.state[6] <= np.pi  # roll
    assert -np.pi <= ekf_3d.state[7] <= np.pi  # pitch
    assert -np.pi <= ekf_3d.state[8] <= np.pi  # yaw

def test_get_state_returns_copy(ekf_2d):
    """Test that get_state returns a copy, not reference."""
    original_state = ekf_2d.get_state()
    original_state[0] = 999.0  # Modify returned state
    
    # Original EKF state should be unchanged
    assert ekf_2d.state[0] != 999.0

def test_get_covariance_returns_copy(ekf_2d):
    """Test that get_covariance returns a copy, not reference."""
    original_P = ekf_2d.get_covariance()
    original_P[0, 0] = 999.0  # Modify returned covariance
    
    # Original EKF covariance should be unchanged
    assert ekf_2d.P[0, 0] != 999.0

def test_error_ellipse_computation(ekf_2d):
    """Test error ellipse computation."""
    # Set known covariance for position
    ekf_2d.P[0, 0] = 4.0  # x variance
    ekf_2d.P[1, 1] = 1.0  # y variance
    ekf_2d.P[0, 1] = 0.0  # no correlation
    ekf_2d.P[1, 0] = 0.0
    
    width, height, angle = ekf_2d.get_error_ellipse()
    
    # Should return reasonable values
    assert width > 0
    assert height > 0
    assert -np.pi <= angle <= np.pi

def test_state_transition_matrix_2d(ekf_2d):
    """Test state transition matrix computation for 2D."""
    dt = 0.1
    F = ekf_2d._get_state_transition_matrix(dt)
    
    # Check dimensions
    assert F.shape == (5, 5)
    
    # Check structure (identity with velocity integration)
    expected_F = np.eye(5)
    expected_F[0, 2] = dt  # x += vx * dt
    expected_F[1, 3] = dt  # y += vy * dt
    
    np.testing.assert_allclose(F, expected_F)

def test_state_transition_matrix_3d(ekf_3d):
    """Test state transition matrix computation for 3D."""
    dt = 0.1
    F = ekf_3d._get_state_transition_matrix(dt)
    
    # Check dimensions
    assert F.shape == (9, 9)
    
    # Check structure
    expected_F = np.eye(9)
    expected_F[0, 3] = dt  # x += vx * dt
    expected_F[1, 4] = dt  # y += vy * dt
    expected_F[2, 5] = dt  # z += vz * dt
    
    np.testing.assert_allclose(F, expected_F)

def test_invalid_dim_mode():
    """Test that invalid dimension mode raises error."""
    with pytest.raises(ValueError):
        ExtendedKalmanFilter(dim_mode="4D")

if __name__ == '__main__':
    pytest.main([__file__])