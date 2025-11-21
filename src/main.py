"""
Main entry point for sensor fusion EKF system.
"""
import argparse
import sys
import os
from typing import Dict, Any

# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from .simulator import SensorSimulator
    from .fusion_engine import FusionEngine
    from .visualizer import save_all_plots
    from .utils import set_seed, ensure_dirs, Timer
    from .data_loader import load_real_dataset, get_available_datasets
    from . import params
except ImportError:
    from simulator import SensorSimulator
    from fusion_engine import FusionEngine
    from visualizer import save_all_plots
    from utils import set_seed, ensure_dirs, Timer
    from data_loader import load_real_dataset, get_available_datasets
    import params

def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Sensor Fusion EKF System')
    
    parser.add_argument('--mode', choices=['simulate', 'run_from_csv', 'real_data'], 
                       default='simulate',
                       help='Mode: generate new data, use existing CSV, or load real dataset')
    
    parser.add_argument('--dataset', 
                       choices=['sample', 'kitti', 'euroc', 'custom'],
                       default='sample',
                       help='Real dataset to use (only with --mode real_data)')
    
    parser.add_argument('--scenario', 
                       choices=['constant_velocity', 'circular_turn', 'acceleration_burst'],
                       default='circular_turn',
                       help='Trajectory scenario for simulation')
    
    parser.add_argument('--dim', choices=['2D', '3D'], default='2D',
                       help='State dimensionality')
    
    parser.add_argument('--duration', type=float, default=30.0,
                       help='Simulation duration in seconds')
    
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    parser.add_argument('--output-csv', default='data/sensor_streams',
                       help='Base path for sensor data CSV files')
    
    parser.add_argument('--plot', action='store_true',
                       help='Generate visualization plots')
    
    parser.add_argument('--verbose', action='store_true',
                       help='Print debug information')
    
    return parser.parse_args()

def run_real_data(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Load real sensor dataset.
    
    Args:
        args: Parsed command line arguments
        
    Returns:
        Dictionary with real data results
    """
    if args.verbose:
        print(f"Loading real dataset: {args.dataset}")
    
    # Load real dataset
    with Timer("Real data loading"):
        real_data = load_real_dataset(args.dataset)
    
    # Save to CSV
    filepaths = {}
    for data_type, df in real_data.items():
        if data_type.endswith('_data'):
            sensor_name = data_type.replace('_data', '')
            filepath = f"{args.output_csv}_{sensor_name}.csv"
            df.to_csv(filepath, index=False)
            filepaths[sensor_name] = filepath
    
    if args.verbose:
        print(f"✓ Real sensor data saved:")
        for sensor, path in filepaths.items():
            print(f"  {sensor}: {path}")
    
    return {
        'ground_truth': real_data.get('ground_truth'),
        'imu_data': real_data.get('imu_data'), 
        'gps_data': real_data.get('gps_data'),
        'mag_data': real_data.get('mag_data'),
        'filepaths': filepaths
    }

def run_simulation(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Run sensor simulation.
    
    Args:
        args: Parsed command line arguments
        
    Returns:
        Dictionary with simulation results
    """
    if args.verbose:
        print(f"Running simulation: {args.scenario}, {args.duration}s, seed={args.seed}")
    
    # Create simulator
    simulator = SensorSimulator(
        scenario=args.scenario,
        duration=args.duration,
        seed=args.seed
    )
    
    # Generate all sensor data
    with Timer("Data generation"):
        ground_truth = simulator.generate_trajectory()
        imu_data = simulator.generate_imu_data()
        gps_data = simulator.generate_gps_data()
        mag_data = simulator.generate_mag_data()
    
    # Save to CSV
    filepaths = simulator.save_to_csv(args.output_csv)
    
    if args.verbose:
        print(f"✓ Sensor data saved:")
        for sensor, path in filepaths.items():
            print(f"  {sensor}: {path}")
    
    return {
        'ground_truth': ground_truth,
        'imu_data': imu_data,
        'gps_data': gps_data,
        'mag_data': mag_data,
        'filepaths': filepaths
    }

def run_fusion(args: argparse.Namespace, sim_results: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Run sensor fusion.
    
    Args:
        args: Parsed command line arguments
        sim_results: Optional simulation results (if None, loads from CSV)
        
    Returns:
        Dictionary with fusion results
    """
    if args.verbose:
        print(f"Running fusion in {args.dim} mode")
    
    # Create fusion engine
    fusion_engine = FusionEngine(dim_mode=args.dim)
    
    # Load data
    if sim_results is not None:
        # Use simulation results directly
        fusion_engine.load_sensor_data(
            sim_results['imu_data'],
            sim_results['gps_data'],
            sim_results['mag_data'],
            sim_results['ground_truth']
        )
    else:
        # Load from CSV
        fusion_engine.load_from_csv(args.output_csv)
    
    # Run fusion
    estimates = fusion_engine.run(verbose=args.verbose)
    
    # Compute metrics
    if fusion_engine.ground_truth is not None:
        metrics = fusion_engine.compute_metrics(estimates)
    else:
        metrics = {}
    
    # Save results
    results_path = 'outputs/logs/fusion_results.csv'
    fusion_engine.save_results(estimates, results_path)
    
    if args.verbose:
        print(f"✓ Fusion results saved to {results_path}")
    
    return {
        'estimates': estimates,
        'metrics': metrics,
        'ground_truth': fusion_engine.ground_truth,
        'imu_data': fusion_engine.imu_data,
        'gps_data': fusion_engine.gps_data,
        'mag_data': fusion_engine.mag_data
    }

def print_summary(metrics: Dict[str, float], args: argparse.Namespace) -> None:
    """Print performance summary."""
    print("\n" + "="*60)
    print("SENSOR FUSION EKF - PERFORMANCE SUMMARY")
    print("="*60)
    
    print(f"Scenario: {args.scenario}")
    print(f"Duration: {args.duration}s")
    print(f"Mode: {args.dim}")
    print(f"Seed: {args.seed}")
    
    if metrics:
        print(f"\nPerformance Metrics:")
        print(f"  Position RMSE: {metrics['position_rmse_m']:.3f} m")
        print(f"  Velocity RMSE: {metrics['velocity_rmse_ms']:.3f} m/s")
        print(f"  Heading RMSE:  {metrics['heading_rmse_deg']:.2f}° ({metrics['heading_rmse_rad']:.4f} rad)")
        
        print(f"\nDetailed Position RMSE:")
        print(f"  X: {metrics['position_rmse_x_m']:.3f} m")
        print(f"  Y: {metrics['position_rmse_y_m']:.3f} m")
        
        print(f"\nDetailed Velocity RMSE:")
        print(f"  X: {metrics['velocity_rmse_x_ms']:.3f} m/s")
        print(f"  Y: {metrics['velocity_rmse_y_ms']:.3f} m/s")
    
    print(f"\nOutput Files:")
    print(f"  Sensor data: data/")
    print(f"  Fusion results: outputs/logs/")
    if args.plot:
        print(f"  Plots: outputs/plots/")
    
    print("="*60)

def main():
    """Main function."""
    args = parse_arguments()
    
    # Set random seed
    set_seed(args.seed)
    
    # Ensure output directories exist
    ensure_dirs()
    
    # Run simulation, load real data, or use existing CSV
    sim_results = None
    if args.mode == 'simulate':
        sim_results = run_simulation(args)
    elif args.mode == 'real_data':
        sim_results = run_real_data(args)
    elif not os.path.exists(f"{args.output_csv}_imu.csv"):
        print(f"Error: CSV files not found at {args.output_csv}_*.csv")
        print("Run with --mode simulate or --mode real_data to generate data first.")
        sys.exit(1)
    
    # Run fusion
    fusion_results = run_fusion(args, sim_results)
    
    # Generate plots
    if args.plot and fusion_results['ground_truth'] is not None:
        save_all_plots(
            fusion_results['ground_truth'],
            fusion_results['estimates'],
            fusion_results['gps_data'],
            fusion_results['mag_data'],
            fusion_results['metrics']
        )
    
    # Print summary
    print_summary(fusion_results['metrics'], args)

if __name__ == '__main__':
    main()