# SVD-Based TEC Control Reference

## Overview

The `TECInfluenceLibrary` class now includes robust SVD-based control matrix methods for computing optimal TEC commands to correct mirror surface errors. The `zernike_training.py` module provides iterative correction capabilities.

## New Methods in TECInfluenceLibrary

### 1. `build_tec_control_matrix()`

Builds a basic control matrix where each column represents one TEC's influence function.

```python
A, valid_mask = lib.build_tec_control_matrix(
    mode='heating',           # 'heating' or 'cooling'
    normalize=True,           # Normalize by TEC command values
    valid_pixels_only=True    # Only include pixels valid across all TECs
)
```

**Returns:**
- `A`: Control matrix (n_pixels × n_tecs)
- `valid_mask`: Boolean mask of valid pixels (500×500)

**Matrix Structure:**
- Each column = influence function of one TEC (flattened)
- Each row = response at one pixel location
- Equation: `surface_change = A @ tec_commands`

---

### 2. `build_svd_control_matrix()` ⭐

**Recommended approach** - Creates a robust pseudo-inverse using SVD with regularization.

```python
ctrl = lib.build_svd_control_matrix(
    mode='heating',           # 'heating' or 'cooling'
    n_modes=20,              # Number of SVD modes to keep (None = auto)
    regularization=0.01      # Tikhonov regularization parameter
)
```

**Returns dictionary with:**
- `A`: Control matrix (n_pixels × n_tecs)
- `A_pinv`: Pseudo-inverse for computing commands (n_tecs × n_pixels)
- `U`, `S`, `Vt`: SVD components
- `valid_mask`: Boolean mask of valid pixels
- `n_modes`: Number of modes kept
- `condition_number`: Matrix condition number
- `mode`: Mode used

**Key Parameters:**

**`n_modes`**: Number of SVD modes to retain
- `None`: Auto-select (keeps modes with σ > 1% of σ_max)
- Low value (5-10): Very stable, may under-correct
- Medium value (15-25): Good balance
- High value (>25): More aggressive correction, less stable

**`regularization`**: Tikhonov regularization parameter
- Controls noise amplification in small singular value directions
- Formula: `σ_inv = σ / (σ² + λ²)`
- 0.001: Minimal regularization (trust measurements)
- 0.01: Standard (recommended)
- 0.1: Heavy regularization (very conservative)

**Usage Example:**
```python
# Build control matrix
ctrl = lib.build_svd_control_matrix(mode='heating', n_modes=20, regularization=0.01)

# Measure surface
current_surface = measure_surface()  # Your measurement function
target_flat = current_surface[ctrl['valid_mask']].flatten()

# Compute optimal commands
tec_commands = ctrl['A_pinv'] @ (-target_flat)

# Apply commands
apply_tec_commands(tec_commands)
```

---

### 3. `compute_optimal_tec_commands()`

High-level interface that combines everything in one call.

```python
result = lib.compute_optimal_tec_commands(
    target_surface,          # 500×500 surface error array (μm)
    mode='heating',          # 'heating' or 'cooling'
    method='svd',           # 'svd' or 'direct'
    regularization=0.01,    # For SVD method
    n_modes=None            # For SVD method (None = auto)
)
```

**Returns dictionary with:**
- `tec_commands`: Optimal TEC command values (length 24)
- `predicted_correction`: Predicted surface after correction (500×500)
- `residual_rms`: Expected residual RMS error (μm)
- `correction_rms`: RMS of correction applied (μm)
- `control_matrix`: Control matrix or SVD dict used

**Example:**
```python
current_surface = measure_surface()
result = lib.compute_optimal_tec_commands(current_surface, mode='heating', method='svd')

print(f"Current RMS: {np.nanstd(current_surface):.3f} μm")
print(f"Predicted residual: {result['residual_rms']:.3f} μm")
print(f"Improvement: {(1 - result['residual_rms']/np.nanstd(current_surface))*100:.1f}%")

# Apply the commands
for tec_num, cmd in enumerate(result['tec_commands'], start=1):
    set_tec_command(tec_num, cmd, mode='heating')
```

---

## Iterative Correction (zernike_training.py)

### `iterative_tec_correction()`

Performs closed-loop iterative correction until target RMS is achieved.

```python
from zernike_training import iterative_tec_correction

results = iterative_tec_correction(
    lib,                      # TECInfluenceLibrary instance
    measure_surface_func,     # Function: () -> 500×500 surface array
    apply_tec_commands_func,  # Function: (commands, mode) -> None
    target_rms=0.05,         # Target RMS in microns
    max_iterations=5,        # Maximum iterations
    damping=0.5,             # Damping factor (0-1)
    mode='heating',          # 'heating' or 'cooling'
    method='svd',            # 'svd' or 'direct'
    regularization=0.01,     # SVD regularization
    settling_time=60,        # Wait time after applying commands (seconds)
    plot=True,               # Plot convergence
    save_path=None           # Path to save results
)
```

**Returns dictionary with:**
- `converged`: Whether target RMS was achieved
- `final_rms`: Final RMS error
- `iterations`: Number of iterations performed
- `rms_history`: RMS at each iteration
- `pv_history`: P-V at each iteration
- `command_history`: TEC commands at each iteration
- `surface_history`: Measured surfaces at each iteration
- `zernike_history`: Zernike coefficients at each iteration

**Example Implementation:**

```python
# Define measurement function
def measure_surface():
    # Your interferometer measurement code
    surface = acquire_interferogram()
    processed = process_surface(surface)
    return processed  # 500×500 array in microns

# Define TEC command function
def apply_tec_commands(commands, mode):
    for tec_num, cmd in enumerate(commands, start=1):
        tec_controller.set_command(tec_num, cmd, mode)

# Load library
lib = TECInfluenceLibrary()
lib.load('tec_influence_library.pkl')

# Run iterative correction
results = iterative_tec_correction(
    lib, 
    measure_surface, 
    apply_tec_commands,
    target_rms=0.05,
    max_iterations=10,
    damping=0.3,
    settling_time=120
)

print(f"Converged: {results['converged']}")
print(f"Final RMS: {results['final_rms']:.4f} μm")
print(f"Improvement: {(1-results['final_rms']/results['rms_history'][0])*100:.1f}%")
```

---

## Parameter Selection Guide

### Damping Factor

Controls how aggressively corrections are applied:

- **0.2-0.3**: Very conservative, slow convergence, very stable
- **0.4-0.6**: Moderate (recommended starting point)
- **0.7-0.9**: Aggressive, faster convergence, risk of oscillation
- **1.0**: No damping (not recommended for first iteration)

**Recommendation:** Start with 0.3-0.5, increase if convergence is too slow and surface measurements are stable.

### Number of SVD Modes

Determines model complexity:

- **Too few** (<10): Under-fitting, won't correct all modes
- **Optimal** (15-25): Good balance, robust to noise
- **Too many** (>30): Over-fitting, amplifies measurement noise

**How to choose:**
1. Examine singular value spectrum: `plt.semilogy(ctrl['S'], 'o-')`
2. Look for "elbow" where values drop sharply
3. Keep modes above the noise floor
4. Use `condition_number` as guide (prefer <100)

### Regularization Parameter

Controls noise sensitivity:

- **Small** (0.001-0.005): Trust measurements, less stable
- **Medium** (0.01-0.05): Standard, good for typical noise levels
- **Large** (0.1-1.0): Very stable, may under-correct

**Rule of thumb:** 
- If measurements are very clean: 0.001-0.01
- If measurements are noisy: 0.01-0.1
- If corrections oscillate: increase regularization

---

## Workflow Examples

### 1. Single-Shot Correction

```python
# Load library
lib = TECInfluenceLibrary()
lib.load('tec_influence_library.pkl')

# Measure surface
surface = measure_surface()

# Compute commands
result = lib.compute_optimal_tec_commands(
    surface, 
    mode='heating', 
    method='svd',
    regularization=0.01,
    n_modes=20
)

# Review prediction
print(f"Current RMS: {np.nanstd(surface):.3f} μm")
print(f"Predicted RMS after correction: {result['residual_rms']:.3f} μm")

# Visualize
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(surface, cmap='RdBu_r')
axes[0].set_title('Current Surface')
axes[1].imshow(result['predicted_correction'], cmap='RdBu_r')
axes[1].set_title('Predicted Correction')
axes[2].imshow(surface + result['predicted_correction'], cmap='RdBu_r')
axes[2].set_title('Predicted Result')
plt.show()

# Apply if satisfied
if input("Apply correction? (y/n): ") == 'y':
    apply_tec_commands(result['tec_commands'], mode='heating')
```

### 2. Iterative Correction with Monitoring

```python
from zernike_training import iterative_tec_correction

results = iterative_tec_correction(
    lib,
    measure_surface,
    apply_tec_commands,
    target_rms=0.05,
    max_iterations=10,
    damping=0.3,
    mode='heating',
    method='svd',
    regularization=0.01,
    settling_time=120,
    plot=True,
    save_path='./correction_results/'
)

# Analyze convergence
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
plt.plot(results['rms_history'], 'o-', linewidth=2, markersize=8)
plt.axhline(0.05, color='r', linestyle='--', label='Target')
plt.xlabel('Iteration')
plt.ylabel('RMS Error (μm)')
plt.title('Convergence History')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

### 3. Parameter Optimization

```python
# Test different parameter combinations
param_grid = {
    'n_modes': [10, 15, 20, 25],
    'regularization': [0.001, 0.01, 0.1]
}

best_rms = np.inf
best_params = {}

for n_modes in param_grid['n_modes']:
    for reg in param_grid['regularization']:
        ctrl = lib.build_svd_control_matrix(
            mode='heating',
            n_modes=n_modes,
            regularization=reg
        )
        
        # Test on current surface
        target_flat = current_surface[ctrl['valid_mask']].flatten()
        commands = ctrl['A_pinv'] @ (-target_flat)
        predicted = ctrl['A'] @ commands
        residual_rms = np.std(target_flat + predicted)
        
        print(f"n_modes={n_modes}, reg={reg}: residual_rms={residual_rms:.4f}")
        
        if residual_rms < best_rms:
            best_rms = residual_rms
            best_params = {'n_modes': n_modes, 'regularization': reg}

print(f"\nBest parameters: {best_params}")
print(f"Best predicted RMS: {best_rms:.4f} μm")
```

---

## Troubleshooting

### Problem: Correction oscillates between iterations

**Solutions:**
- Reduce damping factor (try 0.2-0.3)
- Increase regularization (try 0.05-0.1)
- Reduce number of SVD modes
- Increase settling time

### Problem: Poor convergence / under-correction

**Solutions:**
- Increase damping factor (try 0.6-0.8)
- Reduce regularization (try 0.001-0.005)
- Increase number of SVD modes
- Check TEC influence library quality
- Verify TEC commands are being applied correctly

### Problem: Large residual errors

**Possible causes:**
- TEC influence functions don't span the error modes
- Measurement drift during characterization
- Non-linear TEC response
- Spatial registration errors

**Solutions:**
- Re-characterize TEC influence library
- Use rotation correction (`lib.delta_theta`)
- Check for systematic errors in measurement
- Consider using both heating and cooling modes

### Problem: High condition number (>1000)

**Solutions:**
- Reduce number of SVD modes
- Increase regularization
- Check for nearly-identical TEC influence patterns
- Remove redundant or poorly-characterized TECs

---

## Best Practices

1. **Always start conservative:**
   - Low damping (0.3)
   - Medium regularization (0.01-0.05)
   - Moderate mode count (15-20)

2. **Verify before applying:**
   - Check predicted correction magnitude
   - Ensure commands are reasonable
   - Review `condition_number` and `residual_rms`

3. **Monitor convergence:**
   - Track RMS history
   - Watch for oscillations
   - Check Zernike coefficient evolution

4. **Allow thermal settling:**
   - Minimum 60 seconds
   - Longer for large corrections (120-300 seconds)
   - Monitor temperature stability

5. **Save results:**
   - Always save correction history
   - Document parameter choices
   - Keep measurement data

6. **Validate library periodically:**
   - Re-measure select TEC influences
   - Check for drift over time
   - Update library as needed

---

## References

- Main implementation: `define_tec_influence.py`
- Iterative correction: `zernike_training.py`
- Multi-instance guide: `MULTI_INSTANCE_IMPLEMENTATION.md`
- Quick reference: `QUICK_REFERENCE.md`
