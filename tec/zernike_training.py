"""
Zernike-based iterative TEC correction using influence functions.

This module provides functions for iterative surface correction using TEC
influence functions and Zernike decomposition for monitoring convergence.
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import os
import sys

# Add paths for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from define_tec_influence import TECInfluenceLibrary
from interferometer.config import get_mirror_params
from interferometer.interferometer_utils import measure_and_process_surface
from shared.General_zernike_matrix import General_zernike_matrix
from shared.zernike_utils import get_M_and_C


def iterative_tec_correction(lib, measure_and_process_surface, apply_tec_commands_func,
                             target_rms=0.05, max_iterations=5, damping=0.5, 
                             mode='heating', method='svd', regularization=0.01,
                             settling_time=60, plot=True, save_path=None):
    """
    Iteratively correct surface using TEC influence functions.
    
    This function performs closed-loop correction by:
    1. Measuring the current surface error
    2. Computing optimal TEC commands using the influence library
    3. Applying commands with damping
    4. Waiting for thermal settling
    5. Repeating until target RMS is achieved or max iterations reached
    
    Parameters
    ----------
    lib : TECInfluenceLibrary
        Pre-loaded TEC influence library
    measure_surface_func : callable
        Function that returns current surface as 500x500 array (microns)
        Signature: surface = measure_surface_func()
    apply_tec_commands_func : callable
        Function that applies TEC commands
        Signature: apply_tec_commands_func(tec_commands, mode)
        where tec_commands is array of length n_tecs
    target_rms : float
        Target RMS error in microns (default: 0.05)
    max_iterations : int
        Maximum number of correction iterations (default: 5)
    damping : float
        Damping factor between 0 and 1. Lower values are more conservative.
        (default: 0.5)
    mode : str
        'heating' or 'cooling' (default: 'heating')
    method : str
        'svd' or 'direct' (default: 'svd')
    regularization : float
        Regularization parameter for SVD (default: 0.01)
    settling_time : float
        Time to wait after applying commands in seconds (default: 60)
    plot : bool
        Whether to plot results (default: True)
    save_path : str or None
        Path to save results (default: None)
        
    Returns
    -------
    results : dict
        Dictionary containing:
        - 'converged': bool, whether target RMS was achieved
        - 'final_rms': float, final RMS error
        - 'iterations': int, number of iterations performed
        - 'rms_history': list of RMS values at each iteration
        - 'pv_history': list of PV values at each iteration
        - 'command_history': list of TEC commands applied at each iteration
        - 'surface_history': list of measured surfaces at each iteration
        - 'zernike_history': list of Zernike coefficients at each iteration
        
    """
    print("=" * 70)
    print("Starting Iterative TEC Correction")
    print("=" * 70)
    print(f"Target RMS: {target_rms:.3f} μm")
    print(f"Max iterations: {max_iterations}")
    print(f"Damping factor: {damping}")
    print(f"Mode: {mode}")
    print(f"Method: {method}")
    print(f"Settling time: {settling_time} seconds")
    print()
    
    # Pre-compute control matrix (do this once to save time)
    print("Computing control matrix...")
    if method == 'svd':
        ctrl = lib.build_svd_control_matrix(mode=mode, regularization=regularization)
    else:
        ctrl = {'A': lib.build_tec_control_matrix(mode=mode, normalize=True, valid_pixels_only=True)[0],
                'valid_mask': lib.build_tec_control_matrix(mode=mode, normalize=True, valid_pixels_only=True)[1]}
    print()
    
    # Initialize history tracking
    rms_history = []
    pv_history = []
    command_history = []
    surface_history = []
    zernike_history = []
    
    converged = False
    
    for iteration in range(max_iterations):
        print(f"Iteration {iteration + 1}/{max_iterations}")
        print("-" * 70)
        
        # Measure current surface
        print("  Measuring surface...")
        current_surface = measure_surface_func()
        surface_history.append(current_surface.copy())
        
        # Compute metrics
        valid_data = current_surface[~np.isnan(current_surface)]
        rms = np.std(valid_data)
        pv = np.ptp(valid_data)
        
        rms_history.append(rms)
        pv_history.append(pv)
        
        print(f"  RMS: {rms:.4f} μm")
        print(f"  P-V: {pv:.4f} μm")
        
        # Compute Zernike coefficients for monitoring
        try:
            # Get mirror parameters for Zernike decomposition
            # You may need to pass these as parameters if different from default
            mirror_num = "10"  # Adjust as needed
            config = get_mirror_params(mirror_num)
            clear_outer, clear_inner = config["OD"], config["ID"]
            Z = General_zernike_matrix(44, int(clear_outer * 1e6), int(clear_inner * 1e6))
            
            M, C = get_M_and_C(current_surface, Z)
            zernike_history.append(C.copy())
            print(f"  Top Zernikes: Z4={C[3]:.3f}, Z5={C[4]:.3f}, Z6={C[5]:.3f}")
        except Exception as e:
            print(f"  Warning: Could not compute Zernikes: {e}")
            zernike_history.append(None)
        
        # Check convergence
        if rms < target_rms:
            print(f"\n✓ Target RMS achieved! ({rms:.4f} < {target_rms:.4f} μm)")
            converged = True
            break
        
        # Compute correction
        print(f"  Computing TEC commands...")
        if method == 'svd':
            current_flat = current_surface[ctrl['valid_mask']].flatten()
            delta_commands = ctrl['A_pinv'] @ (-current_flat)
        else:
            current_flat = current_surface[ctrl['valid_mask']].flatten()
            delta_commands = np.linalg.lstsq(ctrl['A'], -current_flat, rcond=None)[0]
        
        # Apply damping
        delta_commands *= damping
        
        command_history.append(delta_commands.copy())
        
        # Print command summary
        max_cmd_idx = np.argmax(np.abs(delta_commands))
        print(f"  Max command: TEC {max_cmd_idx + 1} = {delta_commands[max_cmd_idx]:.4f}")
        print(f"  Command RMS: {np.std(delta_commands):.4f}")
        
        # Apply commands
        print(f"  Applying TEC commands...")
        apply_tec_commands_func(delta_commands, mode)
        
        # Wait for settling
        if iteration < max_iterations - 1:  # Don't wait after last iteration
            print(f"  Waiting {settling_time} seconds for thermal settling...")
            time.sleep(settling_time)
        
        print()
    
    # Final measurement
    if not converged:
        print("Maximum iterations reached without convergence.")
        print("Performing final measurement...")
        final_surface = measure_surface_func()
        surface_history.append(final_surface.copy())
        
        valid_data = final_surface[~np.isnan(final_surface)]
        final_rms = np.std(valid_data)
        final_pv = np.ptp(valid_data)
        
        rms_history.append(final_rms)
        pv_history.append(final_pv)
        
        print(f"Final RMS: {final_rms:.4f} μm")
        print(f"Final P-V: {final_pv:.4f} μm")
    else:
        final_rms = rms_history[-1]
    
    # Compile results
    results = {
        'converged': converged,
        'final_rms': final_rms,
        'iterations': len(rms_history),
        'rms_history': rms_history,
        'pv_history': pv_history,
        'command_history': command_history,
        'surface_history': surface_history,
        'zernike_history': zernike_history
    }
    
    # Plot results
    if plot:
        plot_correction_results(results, save_path)
    
    # Save results
    if save_path is not None:
        import pickle
        results_file = os.path.join(save_path, 'correction_results.pkl')
        with open(results_file, 'wb') as f:
            pickle.dump(results, f)
        print(f"\nResults saved to: {results_file}")
    
    return results


def plot_correction_results(results, save_path=None):
    """
    Plot the results of iterative TEC correction.
    
    Parameters
    ----------
    results : dict
        Results dictionary from iterative_tec_correction
    save_path : str or None
        Path to save plots (default: None)
    """
    fig = plt.figure(figsize=(15, 10))
    
    # Plot 1: RMS and PV history
    ax1 = plt.subplot(2, 3, 1)
    iterations = np.arange(len(results['rms_history']))
    ax1.plot(iterations, results['rms_history'], 'o-', label='RMS', linewidth=2)
    ax1.plot(iterations, results['pv_history'], 's-', label='P-V', linewidth=2)
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Surface Error (μm)')
    ax1.set_title('Convergence History')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Initial surface
    ax2 = plt.subplot(2, 3, 2)
    if len(results['surface_history']) > 0:
        im2 = ax2.imshow(results['surface_history'][0], cmap='RdBu_r')
        ax2.set_title(f"Initial Surface\nRMS={results['rms_history'][0]:.4f} μm")
        plt.colorbar(im2, ax=ax2, label='μm')
    
    # Plot 3: Final surface
    ax3 = plt.subplot(2, 3, 3)
    if len(results['surface_history']) > 0:
        im3 = ax3.imshow(results['surface_history'][-1], cmap='RdBu_r')
        ax3.set_title(f"Final Surface\nRMS={results['rms_history'][-1]:.4f} μm")
        plt.colorbar(im3, ax=ax3, label='μm')
    
    # Plot 4: Command history
    ax4 = plt.subplot(2, 3, 4)
    if len(results['command_history']) > 0:
        commands_array = np.array(results['command_history'])
        for tec_num in range(commands_array.shape[1]):
            ax4.plot(iterations[:len(commands_array)], commands_array[:, tec_num], 
                    alpha=0.5, linewidth=1)
        ax4.set_xlabel('Iteration')
        ax4.set_ylabel('TEC Command')
        ax4.set_title('TEC Command History')
        ax4.grid(True, alpha=0.3)
    
    # Plot 5: Zernike coefficients evolution
    ax5 = plt.subplot(2, 3, 5)
    if results['zernike_history'] and results['zernike_history'][0] is not None:
        zernikes = np.array([z for z in results['zernike_history'] if z is not None])
        # Plot first few Zernikes
        for i in range(min(8, zernikes.shape[1])):
            ax5.plot(iterations[:len(zernikes)], zernikes[:, i], 
                    'o-', label=f'Z{i+1}', linewidth=1.5)
        ax5.set_xlabel('Iteration')
        ax5.set_ylabel('Coefficient (μm)')
        ax5.set_title('Zernike Coefficients')
        ax5.legend(ncol=2, fontsize=8)
        ax5.grid(True, alpha=0.3)
    
    # Plot 6: Improvement percentage
    ax6 = plt.subplot(2, 3, 6)
    if len(results['rms_history']) > 1:
        improvement = (1 - np.array(results['rms_history']) / results['rms_history'][0]) * 100
        ax6.plot(iterations, improvement, 'o-', linewidth=2, color='green')
        ax6.set_xlabel('Iteration')
        ax6.set_ylabel('Improvement (%)')
        ax6.set_title('RMS Improvement')
        ax6.grid(True, alpha=0.3)
        ax6.axhline(0, color='k', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is not None:
        plot_file = os.path.join(save_path, 'correction_plots.png')
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        print(f"Plots saved to: {plot_file}")
    
    plt.show()


def single_step_correction(lib, current_surface, mode='heating', method='svd', 
                          regularization=0.01, n_modes=None):
    """
    Compute single-step TEC correction for a given surface error.
    
    This is a simplified version of iterative_tec_correction for cases where
    you just want to compute the commands without applying them.
    """
    return lib.compute_optimal_tec_commands(
        current_surface, 
        mode=mode, 
        method=method, 
        regularization=regularization, 
        n_modes=n_modes
    )


# Example usage
if __name__ == "__main__":
    print("Zernike Training - Iterative TEC Correction")
    print("=" * 70)
    
    # Load TEC influence library
    lib = TECInfluenceLibrary()
    lib_path = "C:/Users/lfast-admin/Documents/mirrors/M10/tec_influence_library.pkl"
    
    if os.path.exists(lib_path):
        lib.load(lib_path)
        print(f"Loaded library from: {lib_path}")
        lib.list_instances()
    else:
        print(f"Library not found at: {lib_path}")
        print("Please create the library first using define_tec_influence.py")
        sys.exit(1)
    
        
    def apply_tec_commands(commands, mode):
        """
        Placeholder function for applying TEC commands.
        Replace with your actual TEC control code.
        """
        print(f"    [Simulated TEC command application in {mode} mode]")
        print(f"    Commands: {commands[:5]}... (showing first 5)")
        # In real implementation, send commands to TEC controller
        pass

    # Mirror configuration
    mirror_num = "10"
    config = get_mirror_params(mirror_num)
    clear_aperture_outer, clear_aperture_inner = config["OD"], config["ID"]

    # Create Zernike matrix
    Z = General_zernike_matrix(44, int(clear_aperture_outer * 1e6), int(clear_aperture_inner * 1e6))

    zern_coef = 3
    zern_amp = 0.4
    zern_addition = Z[1][:,:, zern_coef] * zern_amp  # Add zernike error

    #Set take_new=False for troubleshooting
    measurement_result = measure_and_process_surface(mirror_num=mirror_num, Z=Z, number_alignment_iterations=3, plot_results=False, take_new=False)
    test_surface = measurement_result["processed_surface"]

    result = single_step_correction(lib, zern_addition-test_surface, mode='heating', method='svd')
    
    print(f"\nCurrent RMS: {np.nanstd(test_surface):.4f} μm")
    print(f"Predicted residual RMS: {result['residual_rms']:.4f} μm")
    print(f"Correction RMS: {result['correction_rms']:.4f} μm")
    print(f"\nRecommended TEC commands:")
    for i, cmd in enumerate(result['tec_commands'], start=1):
        if abs(cmd) > 0.01:  # Only show significant commands
            print(f"  TEC {i:2d}: {cmd:+.4f}")
    
    # Uncomment to run iterative correction (requires real hardware)
    results = iterative_tec_correction(
        lib, 
        measure_surface, 
        apply_tec_commands,
        target_rms=0.05,
        max_iterations=10,
        damping=0.3,
        mode='heating',
        method='svd',
        settling_time=60,
        plot=True
    )
