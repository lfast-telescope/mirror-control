# TECInfluenceLibrary - Quick Reference

## Basic Usage (Single Instance - Backward Compatible)

```python
from tec.define_tec_influence import TECInfluenceLibrary
from interferometer.config import get_mirror_params
from shared.General_zernike_matrix import General_zernike_matrix

# Setup
mirror_num = "10"
config = get_mirror_params(mirror_num)
clear_outer, clear_inner = config["OD"], config["ID"]
Z = General_zernike_matrix(44, int(clear_outer * 1e6), int(clear_inner * 1e6))

# Load from training data
lib = TECInfluenceLibrary()
lib.load_from_training_data(
    test_folder_path="C:/path/to/training/data",
    clear_outer=clear_outer,
    clear_inner=clear_inner,
    Z=Z
)

# Save
lib.save('tec_influence_M10.pkl')

# Load
lib2 = TECInfluenceLibrary()
lib2.load('tec_influence_M10.pkl')
```

## Getting Influence Maps

```python
# Single TEC
heating_map = lib.get_influence_map(5, mode='heating')  # 500x500 array
cooling_map = lib.get_influence_map(5, mode='cooling')

# All TECs
all_heating = lib.get_all_influence_maps(mode='heating', normalize=True)  # (24, 500, 500)

# Statistics
stats = lib.get_statistics(5, 'heating')
# Returns: {'rms': ..., 'pv': ..., 'mean': ..., 'max': ..., 'min': ..., 
#           'n_valid_pixels': ..., 'tec_command': ...}
```

## Prediction and Optimization

```python
# Predict surface from TEC commands
commands = np.zeros(24)
commands[4] = 2.5   # TEC 5 at 2.5 command
commands[10] = -1.0  # TEC 11 at -1.0 command
predicted_surface = lib.predict_surface_correction(commands, mode='heating')

# Compute optimal commands for target surface
target_surface = measured_error  # Your 500x500 target correction
optimal_commands = lib.compute_optimal_commands(
    target_surface, 
    mode='heating',
    regularization=0.001  # Optional L2 regularization
)
```

## Multi-Instance Usage

```python
# Create multi-instance library
lib = TECInfluenceLibrary()

# Load multiple instances
idx1 = lib.load_from_training_data(folder1, instance_id="oct28_full", ...)
idx2 = lib.load_from_training_data(folder2, instance_id="oct29_partial", ...)
idx3 = lib.load_from_training_data(folder3, instance_id="nov01_retest", ...)

# List instances
lib.list_instances()

# Get coverage
coverage = lib.get_coverage_matrix()
# coverage['heating']  -> (n_instances, 24) boolean array
# coverage['cooling']  -> (n_instances, 24) boolean array

# Get available TECs for an instance
tecs = lib.get_available_tecs("oct28_full", mode='heating')
# Returns: [1, 2, 3, ..., 24]

# Get map from specific instance
map = lib.get_influence_map_from_instance("oct28_full", 5, mode='heating')
map = lib.get_influence_map_from_instance(0, 5, mode='heating')  # By index

# Average across instances
averaged = lib.get_averaged_influence_map(5, mode='heating')  # All instances
averaged = lib.get_averaged_influence_map(
    5, 
    mode='heating',
    instance_ids=["oct28_full", "nov01_retest"]  # Specific instances
)
averaged = lib.get_averaged_influence_map(
    5,
    mode='heating', 
    instance_ids=["oct28_full", "nov01_retest"],
    weights=[0.3, 0.7]  # Weighted average
)

# Compare TEC across instances
pvs = lib.compare_tec_across_instances(4, 'heating', 'PV')
# Returns: {'oct28_full': 1.23, 'oct29_partial': 1.45, ...}

rms_values = lib.compare_tec_across_instances(4, 'heating', 'RMS')

# Print formatted comparison
lib.print_tec_comparison(4, 'heating', 'PV')
lib.print_tec_comparison(4, 'heating', 'RMS', sort_by_value=True)

# Access instance metadata
instance = lib.get_instance("oct28_full")  # By ID
instance = lib.get_instance(0)              # By index
print(instance['test_path'])
print(instance['heating'].keys())  # Available TECs
instance['metadata']['temperature'] = 20.5  # Add metadata
```

## Plotting Examples

```python
import matplotlib.pyplot as plt

# Simple plot
heating = lib.get_influence_map(5, mode='heating')
cooling = lib.get_influence_map(5, mode='cooling')

fig, ax = plt.subplots(1, 2, constrained_layout=True, figsize=(10, 4))
im1 = ax[0].imshow(heating, cmap='RdBu_r')
im2 = ax[1].imshow(cooling, cmap='RdBu_r')
ax[0].set_title('Heating')
ax[1].set_title('Cooling')
plt.colorbar(im2, ax=ax[1], label='Surface delta (um)')
plt.show()

# Compare instances
oct28 = lib.get_influence_map_from_instance("oct28_full", 5, 'heating')
nov01 = lib.get_influence_map_from_instance("nov01_retest", 5, 'heating')
diff = nov01 - oct28

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].imshow(oct28, cmap='RdBu_r')
ax[0].set_title('Oct 28')
ax[1].imshow(nov01, cmap='RdBu_r')
ax[1].set_title('Nov 01')
ax[2].imshow(diff, cmap='RdBu_r')
ax[2].set_title(f'Difference (RMS={np.nanstd(diff):.3f} um)')
plt.show()
```

## Common Workflows

### Workflow 1: Initial Characterization
```python
lib = TECInfluenceLibrary()
lib.load_from_training_data(training_folder, clear_outer, clear_inner, Z)
lib.save('tec_influence.pkl')
```

### Workflow 2: Adding More Measurements
```python
lib = TECInfluenceLibrary()
lib.load('tec_influence.pkl')  # Load existing
lib.load_from_training_data(new_folder, instance_id="remeasure", ...)  # Add new
lib.save('tec_influence.pkl')  # Save updated
```

### Workflow 3: Comparing Measurements
```python
lib = TECInfluenceLibrary()
lib.load_from_training_data(folder1, instance_id="morning", ...)
lib.load_from_training_data(folder2, instance_id="evening", ...)

for tec in range(1, 25):
    morning = lib.get_influence_map_from_instance("morning", tec)
    evening = lib.get_influence_map_from_instance("evening", tec)
    drift = evening - morning
    print(f"TEC {tec} drift: RMS={np.nanstd(drift):.3f} um")
```

### Workflow 4: Using Best Available Data
```python
lib = TECInfluenceLibrary()
lib.load_from_training_data(full_run, instance_id="full", ...)
lib.load_from_training_data(tec12_retest, instance_id="tec12_fix", ...)

# For most TECs, use full run
# For TEC 12, use the retest
influence_maps = {}
for tec in range(1, 25):
    if tec == 12:
        influence_maps[tec] = lib.get_influence_map_from_instance("tec12_fix", tec)
    else:
        influence_maps[tec] = lib.get_influence_map_from_instance("full", tec)
```

### Workflow 5: Removing Bad Measurements
```python
lib = TECInfluenceLibrary()
lib.load('tec_influence.pkl')

# Remove specific measurement (e.g., TEC 4 cooling from oct28 instance)
lib.remove_measurement("oct28_full", 4, "cooling")

# Remove TEC from all instances (e.g., found TEC 12 is bad everywhere)
lib.remove_tec_all_instances(12, "heating")

# Remove entire instance
lib.remove_instance("bad_run")

# Clean up any empty instances
lib.clean_empty_instances()

# Save cleaned library
lib.save('tec_influence_cleaned.pkl')
```

## Data Structure

### Instance Dictionary
```python
instance = {
    'id': 'oct28_full',                    # String identifier
    'test_path': '/path/to/data',          # Full path to training data
    'date': '2025-10-28',                  # Date string (optional)
    'heating': {                           # Heating influence maps
        1: np.array([500, 500]),          # Only measured TECs
        2: np.array([500, 500]),
        # ... (sparse, only measured TECs)
    },
    'cooling': {                           # Cooling influence maps
        1: np.array([500, 500]),
        2: np.array([500, 500]),
        # ...
    },
    'tec_commands': {                      # Command values used
        'heating': {1: 0.6, 2: 0.6, ...},
        'cooling': {1: -0.6, 2: -0.6, ...}
    },
    'step_mapping': {                      # Measurement sequence
        1: (1, 'baseline'),
        2: (1, 'heating'),
        3: (1, 'cooling'),
        # ...
    },
    'metadata': {}                         # User-defined metadata
}
```

## Error Handling

```python
# Check if instance exists
try:
    map = lib.get_influence_map_from_instance("nonexistent", 5)
except ValueError as e:
    print(f"Instance not found: {e}")

# Check if TEC measured in instance
available = lib.get_available_tecs("oct28_full", mode='heating')
if 5 not in available:
    print("TEC 5 not measured in this instance")
else:
    map = lib.get_influence_map_from_instance("oct28_full", 5)

# Safely average across instances
try:
    averaged = lib.get_averaged_influence_map(5, mode='heating')
except ValueError as e:
    print(f"No data available for averaging: {e}")
```

## Method Reference

### Loading/Saving
- `load_from_training_data(path, instance_id, clear_outer, clear_inner, Z)` - Load training data
- `save(filename)` - Save library to pickle file
- `load(filename)` - Load library from pickle file

### Single-Instance (Legacy)
- `get_influence_map(tec_num, mode)` - Get single TEC map
- `get_all_influence_maps(mode, normalize)` - Get all TEC maps
- `get_statistics(tec_num, mode)` - Get map statistics
- `predict_surface_correction(commands, mode)` - Predict surface
- `compute_optimal_commands(target, mode, regularization)` - Optimize commands

### Multi-Instance Access
- `get_instance(instance_id)` - Get instance dict
- `get_influence_map_from_instance(instance_id, tec_num, mode)` - Get map from specific instance
- `get_averaged_influence_map(tec_num, mode, instance_ids, weights)` - Average across instances
- `get_available_tecs(instance_id, mode)` - List available TECs
- `get_coverage_matrix()` - Get coverage boolean arrays
- `list_instances()` - Print summary of all instances
- `compare_tec_across_instances(tec_num, mode, metric)` - Compare metric across instances
- `print_tec_comparison(tec_num, mode, metric, sort_by_value)` - Print formatted comparison

### Multi-Instance Removal
- `remove_measurement(instance_id, tec_num, mode)` - Remove specific TEC from instance
- `remove_tec_all_instances(tec_num, mode)` - Remove TEC from all instances
- `remove_instance(instance_id)` - Remove entire instance
- `clean_empty_instances()` - Remove instances with no measurements

### Internal
- `_parse_step_info(step_path)` - Parse step_info.txt
- `_get_interpolated_baseline(tec_num, step, baselines, measurements)` - Interpolate baseline
- `_enable_legacy_mode()` - Populate legacy attributes
