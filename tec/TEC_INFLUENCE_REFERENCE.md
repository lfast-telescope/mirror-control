# TEC Influence Library - Quick Reference

## Overview

The `TECInfluenceLibrary` class stores and manipulates TEC influence functions as **500×500 pixel delta maps** (surface height changes in meters), rather than using a Zernike basis.

## Data Structure

```python
TECInfluenceLibrary
├── surface_influence        # Main influence maps
│   ├── 'heating': (24, 500, 500) array
│   └── 'cooling': (24, 500, 500) array
├── baselines                # Baseline surfaces for each TEC
│   └── {tec_num: (500, 500) array}
├── surfaces                 # Full measured surfaces (optional)
│   ├── 'baseline': {tec_num: surface}
│   ├── 'heating': {tec_num: surface}
│   └── 'cooling': {tec_num: surface}
└── tec_commands             # Command values used
    ├── 'heating': (24,) array
    └── 'cooling': (24,) array
```

## Quick Start

### 1. Create Library from Training Data

```python
from define_TEC_influence import create_influence_library_from_training

# Path to your tec_training.py output folder
test_folder = "C:/Users/.../mirrors/M10/20251022/test_1"

# Mirror parameters
in_to_m = 25.4e-3
clear_outer = 0.47 * 31.9 * in_to_m  # M10 clear aperture
clear_inner = 3 * in_to_m

# Create and save library
lib = create_influence_library_from_training(
    test_folder,
    output_file='tec_influence_M10.pkl',
    clear_outer=clear_outer,
    clear_inner=clear_inner
)
```

### 2. Load Existing Library

```python
from define_TEC_influence import TECInfluenceLibrary

lib = TECInfluenceLibrary()
lib.load('tec_influence_M10.pkl')
```

### 3. Get Individual Influence Map

```python
# Get normalized influence map for TEC 5 heating
influence = lib.get_influence_map(5, mode='heating', normalize=True)
# Returns: (500, 500) array in meters per unit command

# Get statistics
stats = lib.get_statistics(5, 'heating')
print(f"RMS: {stats['rms']*1e9:.1f} nm")
print(f"PV: {stats['pv']*1e9:.1f} nm")
```

### 4. Predict Surface from Commands

```python
import numpy as np

# Define TEC commands (24 values)
commands = np.zeros(24)
commands[4] = 2.0   # TEC 5 at +2.0
commands[9] = 1.5   # TEC 10 at +1.5

# Predict resulting surface
predicted_surface = lib.predict_surface_correction(commands, mode='heating')
# Returns: (500, 500) array in meters
```

### 5. Compute Optimal Commands for Target Surface

```python
# You have a target surface correction (500x500 array in meters)
target_surface = ...  # Your measured aberration

# Compute optimal TEC commands
optimal_commands = lib.compute_optimal_commands(
    target_surface,
    mode='heating',
    regularization=0.01  # Optional L2 regularization
)
# Returns: (24,) array of TEC commands
```

## Key Methods

| Method | Description | Returns |
|--------|-------------|---------|
| `load_from_training_data(folder)` | Load all 72 measurements from tec_training.py output | None |
| `get_influence_map(tec_num, mode, normalize)` | Get influence map for one TEC | (500, 500) array |
| `get_all_influence_maps(mode, normalize)` | Get all influence maps | (24, 500, 500) array |
| `predict_surface_correction(commands, mode)` | Predict surface from commands | (500, 500) array |
| `compute_optimal_commands(target, mode, reg)` | Compute optimal commands for target | (24,) array |
| `get_statistics(tec_num, mode)` | Get stats for one TEC | dict |
| `save(filename)` | Save to pickle file | None |
| `load(filename)` | Load from pickle file | None |
| `save_hdf5(filename)` | Save to HDF5 (more efficient) | None |
| `load_hdf5(filename)` | Load from HDF5 | None |

## Units

- **Surface heights**: meters (m)
- **TEC commands**: arbitrary units (as used in tec_training.py)
- **Influence maps**: meters per unit command (when normalized)

## File Formats

### Pickle (.pkl)
```python
lib.save('tec_influence_M10.pkl')
lib.load('tec_influence_M10.pkl')
```
- Simple, pure Python
- ~50-100 MB file size

### HDF5 (.h5) - Recommended for large datasets
```python
lib.save_hdf5('tec_influence_M10.h5')
lib.load_hdf5('tec_influence_M10.h5')
```
- More efficient compression
- ~30-60 MB file size
- Requires `h5py` package

## Expected Data Format from tec_training.py

Your test folder should contain:
```
test_folder/
├── 1/
│   ├── step_info.txt        # "duration: X seconds, TEC: Y, command: Z"
│   └── averaged_surface.npy # 500x500 array
├── 2/
│   ├── step_info.txt
│   └── averaged_surface.npy
...
└── 72/
    ├── step_info.txt
    └── averaged_surface.npy
```

Steps 1-72 represent:
- Steps 1, 4, 7, ..., 70: TEC 1-24 baseline (command = 0)
- Steps 2, 5, 8, ..., 71: TEC 1-24 heating (command > 0)
- Steps 3, 6, 9, ..., 72: TEC 1-24 cooling (command < 0)

## Working with the Data

### Convert to nanometers for plotting
```python
influence_nm = lib.get_influence_map(5, 'heating') * 1e9
```

### Access raw arrays directly
```python
# All heating influence maps (normalized)
heating_maps = lib.surface_influence['heating']  # (24, 500, 500)

# All TEC command values
heating_commands = lib.tec_commands['heating']  # (24,)

# Baseline for TEC 10
baseline_10 = lib.baselines[10]  # (500, 500)
```

### Mask invalid pixels
```python
influence = lib.get_influence_map(5, 'heating')
valid_mask = ~np.isnan(influence)
valid_pixels = influence[valid_mask]
```

## Common Workflows

### 1. Analyze TEC Characterization
```python
lib = TECInfluenceLibrary()
lib.load('tec_influence_M10.pkl')

for tec_num in range(1, 25):
    stats = lib.get_statistics(tec_num, 'heating')
    print(f"TEC {tec_num}: RMS={stats['rms']*1e9:.1f} nm")
```

### 2. Correct a Measured Aberration
```python
# Load your measured mirror surface
measured_surface = ...  # (500, 500) array

# Compute optimal TEC commands
commands = lib.compute_optimal_commands(
    measured_surface, 
    mode='heating',
    regularization=0.01
)

# Predict corrected surface
corrected = measured_surface - lib.predict_surface_correction(commands, 'heating')
```

### 3. Test Command Sensitivity
```python
# Test effect of different command amplitudes
for amplitude in [0.5, 1.0, 2.0, 3.0]:
    commands = np.zeros(24)
    commands[4] = amplitude  # TEC 5
    
    predicted = lib.predict_surface_correction(commands, 'heating')
    rms = np.nanstd(predicted)
    print(f"Amplitude {amplitude}: RMS = {rms*1e9:.1f} nm")
```

## Tips

1. **Normalize influence maps** when comparing TECs (set `normalize=True`)
2. **Use regularization** when computing optimal commands to prevent extreme values
3. **Save to HDF5** for better compression on large datasets
4. **Check statistics** before using influence maps (look for outliers)
5. **Mask NaN pixels** when computing corrections

## Troubleshooting

### "ModuleNotFoundError: No module named 'interferometer'"
Add sys.path configuration:
```python
import sys
import os
sys.path.append(os.path.abspath('path/to/mirror_control'))
```

### File size too large
Use HDF5 format instead of pickle:
```python
lib.save_hdf5('library.h5')  # Instead of .pkl
```

### Missing measurements
Check that all 72 step folders exist and contain `step_info.txt` and surface data.

### Extreme command values in optimization
Increase regularization parameter:
```python
commands = lib.compute_optimal_commands(target, regularization=0.1)
```
