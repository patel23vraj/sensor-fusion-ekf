"""
Integration tests for the complete fusion pipeline.
"""
import pytest
import numpy as np
import pandas as pd
import os
import sys
import tempfile
import shutil

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator import SensorSimulator
from fusion_engine import FusionEngine
from utils import set_seed, create_summary_dict
import params

@pytest.fixture
def temp_dir():
    """Create temporary directory for test files."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)

@pytest.fixture
def sample_simulation():
    """Create sample simulation data for testing."""
    set_seed(42)
    simulator = SensorSimulator(
        scenario='circular_turn',
        duration=10.0,  # Short duration for fast tests
        seed=42
    )
    
    ground_truth = simulator.generate_trajectory()
    imu_data = simulator.generate_imu_data()
    gps_data = simulator.generate_gps_data()
    mag_data = simulator.generate_mag_data()
    
    return {
        'simulator': simulator,
        'ground_truth': ground_truth,
        'imu_data': imu_data,
        'gps_data': gps_data,
        'mag_data': mag_data
    }

def test_end_to_end_simulation_fusion(sample_simulation):
    """Test complete pipeline: simulate → fuse → verify."""
    # Get simulation data
    sim_data = sample_simulation
    
    # Create fusion engine
    fusion_engine = FusionEngine(dim_mode="2D")
    
    # Load sensor data
    fusion_engine.load_sensor_data(
        sim_data['imu_data'],
        sim_data['gps_data'],
        sim_data['mag_data'],
        sim_data['ground_truth']
    )
    
    # Run fusion
    estimates = fusion_engine.run(verbose=False)
    
    # Verify results
    assert isinstance(estimates, pd.DataFrame)
    assert len(estimates) > 0
    assert 'time' in estimates.columns
    assert 'x' in estimates.columns
    assert 'y' in estimates.columns
    
    # Compute metrics
    metrics = fusion_engine.compute_metrics(estimates)
    assert 'position_rmse_m' in metrics
    assert 'velocity_rmse_ms' in metrics
    assert 'heading_rmse_rad' in metrics
    
    # Reasonable performance on synthetic data
    assert metrics['position_rmse_m'] < 5.0  # Less than 5m RMSE

def test_2d_mode_produces_correct_state_vector(sample_simulation):
    """Test that 2D mode produces 5-element state vector."""
    sim_data = sample_simulation
    
    fusion_engine = FusionEngine(dim_mode="2D")
    fusion_engine.load_sensor_data(
        sim_data['imu_data'],
        sim_data['gps_data'],
        sim_data['mag_data'],
        sim_data['ground_truth']
    )
    
    estimates = fusion_engine.run(verbose=False)
    
    # Check that we have the expected columns for 2D mode
    expected_cols = ['x', 'y', 'vx', 'vy', 'yaw', 'z', 'vz', 'roll', 'pitch']
    for col in expected_cols:
        assert col in estimates.columns
    
    # Z, vz, roll, pitch should be zero in 2D mode
    assert np.allclose(estimates['z'], 0.0)
    assert np.allclose(estimates['vz'], 0.0)
    assert np.allclose(estimates['roll'], 0.0)
    assert np.allclose(estimates['pitch'], 0.0)

def test_3d_mode_produces_correct_state_vector(sample_simulation):
    """Test that 3D mode produces 9-element state vector."""
    sim_data = sample_simulation
    
    fusion_engine = FusionEngine(dim_mode="3D")
    fusion_engine.load_sensor_data(
        sim_data['imu_data'],
        sim_data['gps_data'],
        sim_data['mag_data'],
        sim_data['ground_truth']
    )
    
    estimates = fusion_engine.run(verbose=False)
    
    # Check that we have all expected columns for 3D mode
    expected_cols = ['x', 'y', 'z', 'vx', 'vy', 'vz', 'roll', 'pitch', 'yaw']
    for col in expected_cols:
        assert col in estimates.columns

def test_output_csv_has_correct_columns(sample_simulation, temp_dir):
    """Test that output CSV has correct columns."""
    sim_data = sample_simulation
    
    fusion_engine = FusionEngine(dim_mode="2D")
    fusion_engine.load_sensor_data(
        sim_data['imu_data'],
        sim_data['gps_data'],
        sim_data['mag_data'],
        sim_data['ground_truth']
    )
    
    estimates = fusion_engine.run(verbose=False)
    
    # Save to CSV
    output_path = os.path.join(temp_dir, 'test_output.csv')
    fusion_engine.save_results(estimates, output_path)
    
    # Load and verify
    loaded_data = pd.read_csv(output_path)
    
    expected_columns = ['time', 'x', 'y', 'z', 'vx', 'vy', 'vz', 'roll', 'pitch', 'yaw']
    for col in expected_columns:
        assert col in loaded_data.columns

def test_circular_trajectory_rmse_performance():
    """Test RMSE performance on synthetic circular trajectory."""
    set_seed(42)
    
    # Create circular trajectory simulation
    simulator = SensorSimulator(
        scenario='circular_turn',
        duration=20.0,
        seed=42
    )
    
    ground_truth = simulator.generate_trajectory()
    imu_data = simulator.generate_imu_data()
    gps_data = simulator.generate_gps_data()
    mag_data = simulator.generate_mag_data()
    
    # Run fusion
    fusion_engine = FusionEngine(dim_mode="2D")
    fusion_engine.load_sensor_data(imu_data, gps_data, mag_data, ground_truth)
    estimates = fusion_engine.run(verbose=False)
    
    # Compute metrics
    metrics = fusion_engine.compute_metrics(estimates)
    
    # Performance should be reasonable on synthetic data
    assert metrics['position_rmse_m'] < 3.0, f"Position RMSE too high: {metrics['position_rmse_m']:.2f}m"
    assert metrics['heading_rmse_deg'] < 5.0, f"Heading RMSE too high: {metrics['heading_rmse_deg']:.2f}°"

def test_fusion_handles_gps_dropouts():
    """Test that fusion handles GPS dropouts gracefully."""
    set_seed(42)
    
    # Create simulation with high GPS dropout rate
    simulator = SensorSimulator(scenario='constant_velocity', duration=10.0, seed=42)
    
    ground_truth = simulator.generate_trajectory()
    imu_data = simulator.generate_imu_data()
    gps_data = simulator.generate_gps_data()
    mag_data = simulator.generate_mag_data()
    
    # Artificially increase GPS dropouts
    gps_data['valid'] = np.random.random(len(gps_data)) > 0.7  # 70% dropout rate
    
    # Run fusion
    fusion_engine = FusionEngine(dim_mode="2D")
    fusion_engine.load_sensor_data(imu_data, gps_data, mag_data, ground_truth)
    
    # Should not crash even with many dropouts
    estimates = fusion_engine.run(verbose=False)
    
    # Should still produce estimates
    assert len(estimates) > 0
    assert not estimates['x'].isna().any()
    assert not estimates['y'].isna().any()

def test_different_scenarios():
    """Test fusion with different trajectory scenarios."""
    scenarios = ['constant_velocity', 'circular_turn', 'acceleration_burst']
    
    for scenario in scenarios:
        set_seed(42)
        
        simulator = SensorSimulator(scenario=scenario, duration=5.0, seed=42)
        ground_truth = simulator.generate_trajectory()
        imu_data = simulator.generate_imu_data()
        gps_data = simulator.generate_gps_data()
        mag_data = simulator.generate_mag_data()
        
        fusion_engine = FusionEngine(dim_mode="2D")
        fusion_engine.load_sensor_data(imu_data, gps_data, mag_data, ground_truth)
        
        # Should run without errors
        estimates = fusion_engine.run(verbose=False)
        
        # Should produce reasonable results
        assert len(estimates) > 0
        assert not estimates['x'].isna().any()
        assert not estimates['y'].isna().any()
        
        # Compute metrics
        metrics = fusion_engine.compute_metrics(estimates)
        assert metrics['position_rmse_m'] < 10.0  # Reasonable bound

def test_csv_save_load_roundtrip(sample_simulation, temp_dir):
    """Test saving and loading sensor data via CSV."""
    sim_data = sample_simulation
    
    # Save simulation data to CSV
    base_path = os.path.join(temp_dir, 'test_sensors')
    filepaths = sim_data['simulator'].save_to_csv(base_path)
    
    # Verify files were created
    for sensor, filepath in filepaths.items():
        assert os.path.exists(filepath)
    
    # Load data back and run fusion
    fusion_engine = FusionEngine(dim_mode="2D")
    fusion_engine.load_from_csv(base_path)
    
    estimates = fusion_engine.run(verbose=False)
    
    # Should produce same results as direct loading
    assert len(estimates) > 0

def test_no_ground_truth_handling(sample_simulation):
    """Test fusion when no ground truth is available."""
    sim_data = sample_simulation
    
    fusion_engine = FusionEngine(dim_mode="2D")
    
    # Load without ground truth
    fusion_engine.load_sensor_data(
        sim_data['imu_data'],
        sim_data['gps_data'],
        sim_data['mag_data'],
        ground_truth=None
    )
    
    # Should run without errors
    estimates = fusion_engine.run(verbose=False)
    assert len(estimates) > 0
    
    # Should handle missing ground truth gracefully
    with pytest.raises(ValueError):
        fusion_engine.compute_metrics(estimates)

def test_empty_sensor_data_handling():
    """Test handling of empty sensor data."""
    fusion_engine = FusionEngine(dim_mode="2D")
    
    # Should raise error when no data is loaded
    with pytest.raises(ValueError):
        fusion_engine.run()

def test_sensor_timing_synchronization(sample_simulation):
    """Test that sensors are properly synchronized in time."""
    sim_data = sample_simulation
    
    # Check that sensor timestamps are reasonable
    imu_dt = np.diff(sim_data['imu_data']['time'])
    gps_dt = np.diff(sim_data['gps_data']['time'])
    mag_dt = np.diff(sim_data['mag_data']['time'])
    
    # IMU should be at ~200Hz (5ms intervals)
    assert np.allclose(imu_dt, 1.0/params.IMU_RATE, atol=1e-6)
    
    # GPS should be at ~5Hz (200ms intervals)
    assert np.allclose(gps_dt, 1.0/params.GPS_RATE, atol=1e-6)
    
    # Magnetometer should be at ~50Hz (20ms intervals)
    assert np.allclose(mag_dt, 1.0/params.MAG_RATE, atol=1e-6)

if __name__ == '__main__':
    pytest.main([__file__])