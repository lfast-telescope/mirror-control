"""
Example script showing how to use the TEC Influence Library.

This demonstrates:
1. Creating an influence library from tec_training.py data
2. Analyzing individual TEC influence maps
3. Predicting surface corrections
4. Computing optimal TEC commands
5. Saving and loading the library
"""

import numpy as np
import matplotlib.pyplot as plt
from define_TEC_influence import TECInfluenceLibrary, create_influence_library_from_training

# =============================================================================
# EXAMPLE 1: Create library from tec_training.py output
# =============================================================================

def example_create_library():
    """Create influence library from training data."""
    
    # Path to your test folder (update this!)
    test_folder = "C:/Users/lfast-admin/Documents/mirrors/M10/20251022/test_1"
    
    # Mirror M10 parameters
    in_to_m = 25.4e-3
    OD = 31.9 * in_to_m
    ID = 3 * in_to_m
    clear_outer = 0.47 * OD  # 47% of outer diameter
    clear_inner = ID
    
    # Create library
    print("Creating TEC influence library...")
    lib = create_influence_library_from_training(
        test_folder,
        output_file='tec_influence_M10.pkl',
        clear_outer=clear_outer,
        clear_inner=clear_inner
    )
    
    return lib


# =============================================================================
# EXAMPLE 2: Load existing library and analyze
# =============================================================================

def example_load_and_analyze():
    """Load existing library and print statistics."""
    
    lib = TECInfluenceLibrary()
    lib.load('tec_influence_M10.pkl')
    
    print("\n" + "="*60)
    print("TEC INFLUENCE STATISTICS")
    print("="*60)
    
    # Analyze each TEC
    for tec_num in range(1, 25):
        heating_stats = lib.get_statistics(tec_num, 'heating')
        cooling_stats = lib.get_statistics(tec_num, 'cooling')
        
        print(f"\nTEC {tec_num:2d}:")
        print(f"  Heating (cmd={heating_stats['tec_command']:+.2f}): "
              f"RMS={heating_stats['rms']*1e9:.1f} nm, "
              f"PV={heating_stats['pv']*1e9:.1f} nm")
        print(f"  Cooling (cmd={cooling_stats['tec_command']:+.2f}): "
              f"RMS={cooling_stats['rms']*1e9:.1f} nm, "
              f"PV={cooling_stats['pv']*1e9:.1f} nm")
    
    return lib


# =============================================================================
# EXAMPLE 3: Visualize influence maps
# =============================================================================

def example_visualize_influence(lib, tec_num=5):
    """Plot influence maps for a specific TEC."""
    
    # Get influence maps (normalized by command)
    heating_map = lib.get_influence_map(tec_num, mode='heating', normalize=True)
    cooling_map = lib.get_influence_map(tec_num, mode='cooling', normalize=True)
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Heating
    im1 = axes[0].imshow(heating_map * 1e9, cmap='RdBu_r', origin='lower')
    axes[0].set_title(f'TEC {tec_num} - Heating Influence\n(nm per unit command)')
    plt.colorbar(im1, ax=axes[0], label='Height (nm)')
    
    # Cooling
    im2 = axes[1].imshow(cooling_map * 1e9, cmap='RdBu_r', origin='lower')
    axes[1].set_title(f'TEC {tec_num} - Cooling Influence\n(nm per unit command)')
    plt.colorbar(im2, ax=axes[1], label='Height (nm)')
    
    # Difference
    diff = heating_map - cooling_map
    im3 = axes[2].imshow(diff * 1e9, cmap='RdBu_r', origin='lower')
    axes[2].set_title(f'TEC {tec_num} - Difference\n(Heating - Cooling)')
    plt.colorbar(im3, ax=axes[2], label='Height (nm)')
    
    plt.tight_layout()
    plt.savefig(f'tec_{tec_num}_influence_maps.png', dpi=150)
    print(f"Saved visualization to tec_{tec_num}_influence_maps.png")
    plt.show()


# =============================================================================
# EXAMPLE 4: Predict surface from TEC commands
# =============================================================================

def example_predict_surface(lib):
    """Predict surface correction from TEC commands."""
    
    # Example: Apply heating to TECs 5, 10, 15
    tec_commands = np.zeros(24)
    tec_commands[4] = 2.0   # TEC 5 at +2.0
    tec_commands[9] = 1.5   # TEC 10 at +1.5
    tec_commands[14] = 2.5  # TEC 15 at +2.5
    
    # Predict surface
    predicted_surface = lib.predict_surface_correction(tec_commands, mode='heating')
    
    # Plot
    plt.figure(figsize=(10, 8))
    plt.imshow(predicted_surface * 1e9, cmap='RdBu_r', origin='lower')
    plt.colorbar(label='Height (nm)')
    plt.title('Predicted Surface Correction\n(TECs 5, 10, 15 heating)')
    plt.tight_layout()
    plt.savefig('predicted_surface.png', dpi=150)
    print(f"Predicted surface RMS: {np.nanstd(predicted_surface)*1e9:.2f} nm")
    print(f"Predicted surface PV: {(np.nanmax(predicted_surface) - np.nanmin(predicted_surface))*1e9:.2f} nm")
    plt.show()


# =============================================================================
# EXAMPLE 5: Compute optimal TEC commands for target correction
# =============================================================================

def example_compute_optimal_commands(lib):
    """Compute optimal TEC commands to achieve a target surface."""
    
    # Create a synthetic target (e.g., remove a tilt or defocus)
    # In practice, this would be your measured aberration
    x = np.linspace(-1, 1, 500)
    y = np.linspace(-1, 1, 500)
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X**2 + Y**2)
    
    # Example: Defocus-like target (parabola)
    target_surface = (R**2 - 0.5) * 100e-9  # 100 nm amplitude
    target_surface[R > 1] = np.nan  # Mask outside aperture
    
    # Compute optimal commands
    optimal_commands = lib.compute_optimal_commands(
        target_surface, 
        mode='heating',
        regularization=0.01  # Small regularization to prevent extreme commands
    )
    
    print("\nOptimal TEC Commands:")
    for i, cmd in enumerate(optimal_commands, start=1):
        if abs(cmd) > 0.01:  # Only print significant commands
            print(f"  TEC {i:2d}: {cmd:+.3f}")
    
    # Verify prediction
    predicted = lib.predict_surface_correction(optimal_commands, mode='heating')
    residual = target_surface - predicted
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    im1 = axes[0].imshow(target_surface * 1e9, cmap='RdBu_r', origin='lower')
    axes[0].set_title('Target Surface')
    plt.colorbar(im1, ax=axes[0], label='Height (nm)')
    
    im2 = axes[1].imshow(predicted * 1e9, cmap='RdBu_r', origin='lower')
    axes[1].set_title('Predicted Correction')
    plt.colorbar(im2, ax=axes[1], label='Height (nm)')
    
    im3 = axes[2].imshow(residual * 1e9, cmap='RdBu_r', origin='lower')
    axes[2].set_title('Residual Error')
    plt.colorbar(im3, ax=axes[2], label='Height (nm)')
    
    plt.tight_layout()
    plt.savefig('optimal_commands_result.png', dpi=150)
    
    print(f"\nTarget RMS: {np.nanstd(target_surface)*1e9:.2f} nm")
    print(f"Predicted RMS: {np.nanstd(predicted)*1e9:.2f} nm")
    print(f"Residual RMS: {np.nanstd(residual)*1e9:.2f} nm")
    
    plt.show()
    
    return optimal_commands


# =============================================================================
# EXAMPLE 6: Compare all TEC influence maps
# =============================================================================

def example_compare_all_tecs(lib, mode='heating'):
    """Create a summary plot of all TEC influence maps."""
    
    fig, axes = plt.subplots(4, 6, figsize=(18, 12))
    axes = axes.flatten()
    
    for tec_num in range(1, 25):
        influence_map = lib.get_influence_map(tec_num, mode=mode, normalize=True)
        stats = lib.get_statistics(tec_num, mode)
        
        ax = axes[tec_num - 1]
        im = ax.imshow(influence_map * 1e9, cmap='RdBu_r', origin='lower', 
                      vmin=-50, vmax=50)  # Fixed scale for comparison
        ax.set_title(f'TEC {tec_num}\nRMS={stats["rms"]*1e9:.1f}nm', fontsize=8)
        ax.axis('off')
    
    plt.tight_layout()
    fig.colorbar(im, ax=axes, label='Height (nm)', shrink=0.8)
    plt.savefig(f'all_tecs_{mode}_influence.png', dpi=150)
    print(f"Saved comparison plot to all_tecs_{mode}_influence.png")
    plt.show()


# =============================================================================
# MAIN - Run examples
# =============================================================================

if __name__ == "__main__":
    
    print("TEC Influence Library - Examples")
    print("="*60)
    
    # Choose which examples to run
    CREATE_NEW = False  # Set to True to create library from scratch
    LOAD_AND_ANALYZE = True
    VISUALIZE = True
    PREDICT = True
    OPTIMIZE = True
    COMPARE_ALL = True
    
    lib = None
    
    if CREATE_NEW:
        print("\n1. Creating new library from training data...")
        lib = example_create_library()
    
    if LOAD_AND_ANALYZE:
        print("\n2. Loading and analyzing existing library...")
        lib = example_load_and_analyze()
    
    if lib is None:
        print("No library loaded. Set CREATE_NEW or LOAD_AND_ANALYZE to True.")
    else:
        if VISUALIZE:
            print("\n3. Visualizing TEC 5 influence maps...")
            example_visualize_influence(lib, tec_num=5)
        
        if PREDICT:
            print("\n4. Predicting surface from commands...")
            example_predict_surface(lib)
        
        if OPTIMIZE:
            print("\n5. Computing optimal commands...")
            example_compute_optimal_commands(lib)
        
        if COMPARE_ALL:
            print("\n6. Comparing all TECs...")
            example_compare_all_tecs(lib, mode='heating')
    
    print("\n" + "="*60)
    print("Examples complete!")
