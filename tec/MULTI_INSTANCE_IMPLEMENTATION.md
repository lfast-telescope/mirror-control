# Multi-Instance TEC Influence Library Implementation

## Overview

The `TECInfluenceLibrary` class has been refactored to support **multiple measurement instances** while maintaining full backward compatibility with existing single-instance code.

## Key Changes

### 1. **Multi-Instance Data Structure**

**Before (Single Instance):**
```python
self.surface_influence = {
    'heating': np.zeros((24, 500, 500)),
    'cooling': np.zeros((24, 500, 500))
}
```

**After (Multi-Instance):**
```python
self.instances = [
    {
        'id': 'oct28_full',
        'test_path': '/path/to/data',
        'date': '2025-10-28',
        'heating': {tec_num: 500x500 array},  # Only measured TECs
        'cooling': {tec_num: 500x500 array},
        'tec_commands': {'heating': {...}, 'cooling': {...}},
        'step_mapping': {step_num: (tec_num, mode)},
        'metadata': {}
    },
    # ... more instances
]
```

### 2. **Sparse TEC Coverage**

Each instance only stores TECs that were actually measured:
- ✅ No wasted memory for unmeasured TECs
- ✅ Supports partial characterization runs
- ✅ Easy to combine multiple sessions

### 3. **Legacy Compatibility Layer**

All existing code continues to work! When you load the first instance, legacy attributes are automatically populated:
```python
lib = TECInfluenceLibrary()
lib.load_from_training_data(folder)  # Populates legacy attributes

# All old code still works:
heating_map = lib.get_influence_map(5, mode='heating')
stats = lib.get_statistics(5, 'heating')
predicted = lib.predict_surface_correction(commands)
```

## New Multi-Instance API

### Loading Multiple Instances

```python
lib = TECInfluenceLibrary()

# Instance 1: Full characterization from Oct 28
idx1 = lib.load_from_training_data(
    test_folder_1,
    instance_id="oct28_full",
    clear_outer=clear_outer,
    clear_inner=clear_inner,
    Z=Z
)

# Instance 2: Partial re-characterization (e.g., only TECs 1-12)
idx2 = lib.load_from_training_data(
    test_folder_2,
    instance_id="oct29_partial",
    clear_outer=clear_outer,
    clear_inner=clear_inner,
    Z=Z
)

# Instance 3: High-temperature measurement
idx3 = lib.load_from_training_data(
    test_folder_3,
    instance_id="high_temp_test",
    clear_outer=clear_outer,
    clear_inner=clear_inner,
    Z=Z
)
```

### Accessing Specific Instances

```python
# Get influence map from specific instance
heating_map = lib.get_influence_map_from_instance("oct28_full", 5, mode='heating')

# Or by index
heating_map = lib.get_influence_map_from_instance(0, 5, mode='heating')

# Get instance metadata
instance = lib.get_instance("oct28_full")
print(f"Test path: {instance['test_path']}")
print(f"Available TECs: {list(instance['heating'].keys())}")
```

### Averaging Across Instances

```python
# Average TEC 5 heating across all instances that have it
averaged_map = lib.get_averaged_influence_map(5, mode='heating')

# Average across specific instances
averaged_map = lib.get_averaged_influence_map(
    5, 
    mode='heating',
    instance_ids=["oct28_full", "oct29_partial"]
)

# Weighted average
averaged_map = lib.get_averaged_influence_map(
    5,
    mode='heating',
    instance_ids=["oct28_full", "oct29_partial"],
    weights=[0.7, 0.3]  # Weight more recent measurement higher
)
```

### Coverage Analysis

```python
# List all instances
lib.list_instances()
# Output:
# TEC Influence Library: 2 instances
# ======================================================================
# [0] oct28_full
#     Path: C:/Users/.../20251028_134756/
#     Heating TECs: 24, Cooling TECs: 24
#     Heating: [1, 2, 3, ..., 24]
#     Cooling: [1, 2, 3, ..., 24]
#
# [1] oct29_partial
#     Path: C:/Users/.../20251029_145623/
#     Heating TECs: 12, Cooling TECs: 12
#     Heating: [1, 2, 3, ..., 12]
#     Cooling: [1, 2, 3, ..., 12]

# Get coverage matrix
coverage = lib.get_coverage_matrix()
# coverage['heating'] is (n_instances, 24) boolean array
# coverage['cooling'] is (n_instances, 24) boolean array

# Check which instances have a specific TEC
tec_num = 5
instances_with_tec5 = np.where(coverage['heating'][:, tec_num - 1])[0]

# Get available TECs for a specific instance
available = lib.get_available_tecs("oct29_partial", mode='heating')
# Returns: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
```

### Saving and Loading

```python
# Save entire multi-instance library
lib.save('tec_multi_instance.pkl')

# Load multi-instance library
lib2 = TECInfluenceLibrary()
lib2.load('tec_multi_instance.pkl')
# Automatically lists all instances after loading
```

## Use Cases

### Use Case 1: Tracking Thermal Drift Over Time

Characterize the mirror multiple times to see how influence functions change:

```python
lib = TECInfluenceLibrary()

# Morning measurement
lib.load_from_training_data(morning_folder, instance_id="morning_8am")

# Afternoon measurement (after thermal soak)
lib.load_from_training_data(afternoon_folder, instance_id="afternoon_2pm")

# Evening measurement
lib.load_from_training_data(evening_folder, instance_id="evening_8pm")

# Compare TEC 5 across time
morning_map = lib.get_influence_map_from_instance("morning_8am", 5)
afternoon_map = lib.get_influence_map_from_instance("afternoon_2pm", 5)
evening_map = lib.get_influence_map_from_instance("evening_8pm", 5)

# Compute drift
drift_afternoon = afternoon_map - morning_map
drift_evening = evening_map - morning_map
```

### Use Case 2: Incremental Characterization

Characterize a few TECs at a time (faster sessions):

```python
lib = TECInfluenceLibrary()

# Session 1: TECs 1-8
lib.load_from_training_data(session1_folder, instance_id="tecs_1_to_8")

# Session 2: TECs 9-16
lib.load_from_training_data(session2_folder, instance_id="tecs_9_to_16")

# Session 3: TECs 17-24
lib.load_from_training_data(session3_folder, instance_id="tecs_17_to_24")

# Now you have all 24 TECs across 3 sessions
coverage = lib.get_coverage_matrix()
print(f"Total coverage: {np.sum(coverage['heating'])} measurements")
```

### Use Case 3: Re-characterizing Suspicious TECs

```python
lib = TECInfluenceLibrary()

# Full characterization
lib.load_from_training_data(full_folder, instance_id="full_char")

# Notice TEC 12 looks weird, re-measure it
lib.load_from_training_data(tec12_folder, instance_id="tec12_remeasure")

# Compare old vs new
old_map = lib.get_influence_map_from_instance("full_char", 12)
new_map = lib.get_influence_map_from_instance("tec12_remeasure", 12)

difference = new_map - old_map
print(f"RMS difference: {np.nanstd(difference)} um")

# Use the new measurement
best_map = new_map
```

### Use Case 4: Environmental Conditions

```python
lib = TECInfluenceLibrary()

# Characterize at different temperatures
lib.load_from_training_data(cold_folder, instance_id="5C_ambient")
lib.load_from_training_data(room_folder, instance_id="20C_ambient")
lib.load_from_training_data(hot_folder, instance_id="35C_ambient")

# Instance metadata can store conditions
lib.instances[0]['metadata']['temperature_C'] = 5
lib.instances[1]['metadata']['temperature_C'] = 20
lib.instances[2]['metadata']['temperature_C'] = 35

# Average across all temperatures for robust influence function
averaged = lib.get_averaged_influence_map(5, mode='heating')
```

## Migration Guide

### Existing Single-Instance Code

**No changes needed!** Your existing code will continue to work:

```python
# OLD CODE (still works)
lib = TECInfluenceLibrary()
lib.load_from_training_data(folder, clear_outer, clear_inner, Z)
heating_map = lib.get_influence_map(5, mode='heating')
stats = lib.get_statistics(5, 'heating')
lib.save('tec_influence.pkl')
```

### Migrating to Multi-Instance

```python
# NEW CODE (multi-instance aware)
lib = TECInfluenceLibrary()

# Load first instance (enables legacy mode automatically)
idx1 = lib.load_from_training_data(
    folder1, 
    instance_id="run1",  # NEW: instance ID
    clear_outer=clear_outer,
    clear_inner=clear_inner,
    Z=Z
)

# Load additional instances
idx2 = lib.load_from_training_data(folder2, instance_id="run2", ...)

# Use new multi-instance methods
lib.list_instances()
coverage = lib.get_coverage_matrix()
averaged = lib.get_averaged_influence_map(5, mode='heating')

# Legacy methods still work (use first instance)
heating_map = lib.get_influence_map(5, mode='heating')
```

## Implementation Details

### Data Storage

**Memory efficiency:**
- Old: 24 TECs × 2 modes × 500 × 500 × 8 bytes ≈ **48 MB per instance** (even if some TECs unmeasured)
- New: Only measured TECs × 2 modes × 500 × 500 × 8 bytes ≈ **variable** (typically same ~48 MB if all TECs measured, but can be much less for partial runs)

**File size:**
- Pickle serialization of all instances
- Compression available via `protocol=pickle.HIGHEST_PROTOCOL`
- Multiple instances increase file size proportionally

### Legacy Mode

When `load_from_training_data()` is called for the first time, or when `load()` loads a file:
1. `_enable_legacy_mode()` is called
2. Legacy attributes are populated from instance[0]:
   - `self.surface_influence`
   - `self.tec_commands`
   - `self.measurement_info`
   - `self.data_path`
3. All legacy methods check and enable legacy mode if needed

### Backward Compatibility

**Saved files:**
- Old format: Not compatible (stores arrays, not instances)
- New format: Always saves instances list
- **Breaking change**: Old pickle files won't load in new code (need to re-process training data)

**API:**
- All public methods from old version still exist
- Legacy methods work identically (use first instance)
- New methods added (don't break existing code)

## Best Practices

### 1. Use Descriptive Instance IDs

```python
# GOOD
instance_id = "20251028_full_characterization"
instance_id = "tec5_remeasure_after_heating_issue"
instance_id = "cold_soak_5C_ambient"

# BAD
instance_id = "test1"
instance_id = "data"
instance_id = "new"
```

### 2. Store Metadata

```python
instance = lib.get_instance("oct28_full")
instance['metadata']['temperature_C'] = 20.5
instance['metadata']['operator'] = "Jane Doe"
instance['metadata']['mirror_coating_age_days'] = 45
instance['metadata']['notes'] = "Good alignment, stable during measurement"
```

### 3. Check Coverage Before Using

```python
# Before averaging
available = lib.get_available_tecs(instance_id, mode='heating')
if 5 not in available:
    print(f"TEC 5 not measured in instance {instance_id}")
    # Use different instance or skip

# Before accessing specific instance
try:
    map = lib.get_influence_map_from_instance(inst_id, tec_num, mode)
except ValueError as e:
    print(f"Error: {e}")
    # Handle missing data
```

### 4. Use Averaging for Robustness

```python
# Instead of using a single measurement
single_map = lib.get_influence_map_from_instance("oct28", 5)

# Use averaged across multiple runs for robustness
averaged_map = lib.get_averaged_influence_map(5, mode='heating')
```

## Removing Measurements

Sometimes you need to remove bad measurements from your library:

### Remove Specific Measurement from Instance

```python
lib = TECInfluenceLibrary()
lib.load('tec_influence.pkl')

# Remove TEC 4 cooling from oct28 instance
lib.remove_measurement("oct28_full", 4, "cooling")

# Can also use instance index
lib.remove_measurement(0, 4, "cooling")

# Returns True if removed, False if not found
success = lib.remove_measurement("oct28_full", 4, "cooling")
```

### Remove TEC from All Instances

```python
# If you discover TEC 12 is faulty across all measurements
lib.remove_tec_all_instances(12, "heating")
lib.remove_tec_all_instances(12, "cooling")

# Returns count of instances affected
count = lib.remove_tec_all_instances(12, "heating")
print(f"Removed from {count} instances")
```

### Remove Entire Instance

```python
# Remove a bad measurement session
lib.remove_instance("bad_alignment_run")

# Or by index
lib.remove_instance(2)  # Remove third instance

# Returns True if removed, False if not found
success = lib.remove_instance("bad_run")
```

### Clean Up Empty Instances

```python
# After removing measurements, some instances might be empty
# Clean them up automatically
removed = lib.clean_empty_instances()
print(f"Removed {removed} empty instances")
```

### Complete Example: Quality Control Workflow

```python
lib = TECInfluenceLibrary()
lib.load('tec_influence.pkl')

# Check RMS of all measurements
for i, instance in enumerate(lib.instances):
    print(f"\nInstance {i}: {instance['id']}")
    for tec_num in instance['heating'].keys():
        delta = instance['heating'][tec_num]
        rms = np.nanstd(delta)
        pv = np.nanmax(delta) - np.nanmin(delta)
        print(f"  TEC {tec_num} heating: RMS={rms:.3f} um, PV={pv:.3f} um")
        
        # Flag suspicious measurements
        if rms > 2.0:  # Threshold
            print(f"    WARNING: High RMS!")
            # Remove if desired
            # lib.remove_measurement(i, tec_num, "heating")

# Remove known bad TEC
lib.remove_tec_all_instances(17, "cooling")  # TEC 17 cooling is broken

# Remove test run
lib.remove_instance("test_run_dont_use")

# Clean up
lib.clean_empty_instances()

# Save cleaned library
lib.save('tec_influence_cleaned.pkl')
```

## Summary

The multi-instance implementation provides:
- ✅ **Flexibility**: Multiple characterization runs, partial coverage
- ✅ **Efficiency**: Sparse storage (only measured TECs)
- ✅ **Backward compatibility**: All existing code works
- ✅ **Analysis tools**: Coverage matrix, averaging, instance comparison
- ✅ **Robustness**: Combine measurements for better influence functions
- ✅ **Metadata**: Track conditions, dates, operators
- ✅ **Quality control**: Remove bad measurements, instances, or TECs

All while maintaining the simple single-instance API for basic usage!
