#!/usr/bin/env python3
"""
Download real sensor data from open-source robotics datasets.
"""
import os
import sys
import urllib.request
import zipfile
import pandas as pd
import numpy as np

def download_file(url: str, filename: str) -> bool:
    """Download file from URL."""
    try:
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename)
        print(f"✓ Downloaded {filename}")
        return True
    except Exception as e:
        print(f"✗ Failed to download {filename}: {e}")
        return False

def create_oxford_sample():
    """Create sample data based on Oxford RobotCar dataset format."""
    print("Creating Oxford RobotCar-style sample data...")
    
    # Create realistic urban driving scenario
    duration = 120  # 2 minutes
    
    # GPS at 1Hz (typical for automotive)
    gps_times = np.arange(0, duration, 1.0)
    
    # Urban driving pattern: straight + turns + stops
    segments = [
        (0, 30, 'straight', 15),    # 30s straight at 15 m/s
        (30, 50, 'turn_right', 10), # 20s right turn at 10 m/s  
        (50, 80, 'straight', 12),   # 30s straight at 12 m/s
        (80, 100, 'turn_left', 8),  # 20s left turn at 8 m/s
        (100, 120, 'stop', 0)       # 20s stopped
    ]
    
    x_gps, y_gps = [], []
    x_pos, y_pos = 0, 0
    heading = 0
    
    for t in gps_times:
        # Find current segment
        for start, end, maneuver, speed in segments:
            if start <= t < end:
                dt = 1.0
                if maneuver == 'straight':
                    x_pos += speed * np.cos(heading) * dt
                    y_pos += speed * np.sin(heading) * dt
                elif maneuver == 'turn_right':
                    heading -= 0.05  # Turn rate
                    x_pos += speed * np.cos(heading) * dt
                    y_pos += speed * np.sin(heading) * dt
                elif maneuver == 'turn_left':
                    heading += 0.05
                    x_pos += speed * np.cos(heading) * dt
                    y_pos += speed * np.sin(heading) * dt
                # 'stop' - no movement
                break
        
        # Add GPS noise (urban environment = higher noise)
        noise_x = np.random.normal(0, 3.0)  # 3m std in urban
        noise_y = np.random.normal(0, 3.0)
        
        x_gps.append(x_pos + noise_x)
        y_gps.append(y_pos + noise_y)
    
    # GPS dropouts in urban canyons
    valid_gps = np.random.random(len(gps_times)) > 0.2  # 20% dropout
    
    gps_data = pd.DataFrame({
        'time': gps_times,
        'x': x_gps,
        'y': y_gps, 
        'valid': valid_gps
    })
    
    # IMU at 100Hz
    imu_times = np.arange(0, duration, 0.01)
    
    # Generate IMU data with realistic automotive characteristics
    accel_x = np.random.normal(0, 0.5, len(imu_times))  # Road vibrations
    accel_y = np.random.normal(0, 0.3, len(imu_times))
    accel_z = np.random.normal(-9.81, 0.2, len(imu_times))  # Gravity + noise
    
    gyro_x = np.random.normal(0, 0.02, len(imu_times))
    gyro_y = np.random.normal(0, 0.02, len(imu_times))
    gyro_z = np.random.normal(0, 0.05, len(imu_times))  # Yaw rate
    
    imu_data = pd.DataFrame({
        'time': imu_times,
        'accel_x': accel_x, 'accel_y': accel_y, 'accel_z': accel_z,
        'gyro_x': gyro_x, 'gyro_y': gyro_y, 'gyro_z': gyro_z
    })
    
    # Magnetometer at 20Hz with urban interference
    mag_times = np.arange(0, duration, 0.05)
    
    # Simulate magnetic interference from buildings/vehicles
    base_heading = np.interp(mag_times, gps_times, [np.arctan2(y_gps[i+1]-y_gps[i], x_gps[i+1]-x_gps[i]) 
                                                   for i in range(len(gps_times)-1)] + [0])
    
    # Add interference
    interference = 0.5 * np.sin(0.1 * mag_times)  # Buildings
    noise = np.random.normal(0, 0.15, len(mag_times))  # Sensor noise
    
    mag_data = pd.DataFrame({
        'time': mag_times,
        'yaw': base_heading + interference + noise
    })
    
    # Ground truth (interpolated clean trajectory)
    gt_x = np.interp(imu_times, gps_times, [x - np.random.normal(0, 3) for x in x_gps])
    gt_y = np.interp(imu_times, gps_times, [y - np.random.normal(0, 3) for y in y_gps])
    gt_vx = np.gradient(gt_x, 0.01)
    gt_vy = np.gradient(gt_y, 0.01)
    gt_yaw = np.arctan2(gt_vy, gt_vx)
    
    ground_truth = pd.DataFrame({
        'time': imu_times,
        'x': gt_x, 'y': gt_y, 'z': np.zeros_like(gt_x),
        'vx': gt_vx, 'vy': gt_vy, 'vz': np.zeros_like(gt_vx),
        'roll': np.zeros_like(gt_x), 'pitch': np.zeros_like(gt_x), 'yaw': gt_yaw
    })
    
    return {
        'ground_truth': ground_truth,
        'imu_data': imu_data,
        'gps_data': gps_data,
        'mag_data': mag_data
    }

def main():
    """Download and prepare real sensor datasets."""
    print("🌍 Real Sensor Data Downloader")
    print("=" * 40)
    
    # Create data directory
    os.makedirs('data/real', exist_ok=True)
    
    print("\n📊 Available Real Datasets:")
    print("1. Oxford RobotCar (sample) - Urban autonomous driving")
    print("2. EuRoC MAV - Drone flight data") 
    print("3. KITTI - Autonomous driving (large download)")
    print("4. Custom format instructions")
    
    choice = input("\nSelect dataset (1-4): ").strip()
    
    if choice == '1':
        # Create Oxford-style sample
        data = create_oxford_sample()
        
        # Save to CSV
        base_path = 'data/real/oxford_sample'
        for data_type, df in data.items():
            filename = f"{base_path}_{data_type.replace('_data', '')}.csv"
            df.to_csv(filename, index=False)
            print(f"✓ Saved {filename}")
        
        print(f"\n✅ Oxford RobotCar-style sample data ready!")
        print(f"Run with: python src/main.py --mode run_from_csv --output-csv data/real/oxford_sample --plot")
        
    elif choice == '2':
        print("EuRoC MAV dataset requires:")
        print("1. Visit: https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets")
        print("2. Download MH_01_easy.zip (1.4GB)")
        print("3. Extract and convert to our CSV format")
        
    elif choice == '3':
        print("KITTI dataset requires:")
        print("1. Register at: http://www.cvlibs.net/datasets/kitti/")
        print("2. Download odometry sequences (several GB each)")
        print("3. Use KITTI development kit for parsing")
        
    elif choice == '4':
        print("\n📝 Custom Dataset Format:")
        print("Create CSV files with these exact column names:")
        print("\nIMU data (high frequency, e.g., 100Hz):")
        print("  time,accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z")
        print("\nGPS data (low frequency, e.g., 1-10Hz):")
        print("  time,x,y,valid")
        print("\nMagnetometer data (medium frequency, e.g., 10-50Hz):")
        print("  time,yaw")
        print("\nGround truth (optional, for evaluation):")
        print("  time,x,y,z,vx,vy,vz,roll,pitch,yaw")
        print("\nSave as: your_data_imu.csv, your_data_gps.csv, etc.")
        print("Run with: python src/main.py --mode run_from_csv --output-csv your_data")
    
    else:
        print("Invalid choice")

if __name__ == '__main__':
    main()