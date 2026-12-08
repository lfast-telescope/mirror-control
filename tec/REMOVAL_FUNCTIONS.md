# TEC Influence Library - Removal Functions Reference

## Overview

The TECInfluenceLibrary supports removing measurements at three different levels:
1. **Single measurement** - Remove one TEC from one instance
2. **TEC across all instances** - Remove one TEC from all instances
3. **Entire instance** - Remove a complete measurement session

## Quick Examples

```python
from tec.define_tec_influence import TECInfluenceLibrary

lib = TECInfluenceLibrary()
lib.load('tec_influence.pkl')

# Remove TEC 4 cooling from oct28 instance
lib.remove_measurement("oct28_full", 4, "cooling")

# Remove TEC 12 heating from ALL instances
lib.remove_tec_all_instances(12, "heating")

# Remove entire instance
lib.remove_instance("bad_alignment_run")

# Clean up empty instances
lib.clean_empty_instances()

# Save cleaned library
lib.save('tec_influence_cleaned.pkl')
```

## Function Reference

### `remove_measurement(instance_id, tec_num, mode)`

Remove a specific TEC measurement from a single instance.

**Arguments:**
- `instance_id` (str or int): Instance ID or index
- `tec_num` (int): TEC number (1-24)
- `mode` (str): 'heating' or 'cooling'

**Returns:** `bool` - True if removed, False if not found

**Example:**
```python
# By instance ID
lib.remove_measurement("oct28_full", 4, "cooling")

# By instance index
lib.remove_measurement(0, 4, "cooling")

# Check return value
if lib.remove_measurement("oct28", 5, "heating"):
    print("Successfully removed")
```

---

### `remove_tec_all_instances(tec_num, mode)`

Remove a specific TEC measurement from ALL instances.

**Arguments:**
- `tec_num` (int): TEC number (1-24)
- `mode` (str): 'heating' or 'cooling'

**Returns:** `int` - Number of instances where measurement was removed

**Example:**
```python
# Remove TEC 12 heating from all instances
count = lib.remove_tec_all_instances(12, "heating")
print(f"Removed from {count} instances")

# Remove both modes
lib.remove_tec_all_instances(12, "heating")
lib.remove_tec_all_instances(12, "cooling")
```

---

### `remove_instance(instance_id)`

Remove an entire instance from the library.

**Arguments:**
- `instance_id` (str or int): Instance ID or index

**Returns:** `bool` - True if removed, False if not found

**Example:**
```python
# By ID
lib.remove_instance("bad_alignment_run")

# By index (0-based)
lib.remove_instance(2)  # Remove third instance
```

---

### `clean_empty_instances()`

Remove instances with no measurements.

**Returns:** `int` - Number of instances removed

**Example:**
```python
removed = lib.clean_empty_instances()
print(f"Removed {removed} empty instances")
```

## Complete Workflows

### Quality Control Workflow

```python
import numpy as np
from tec.define_tec_influence import TECInfluenceLibrary

lib = TECInfluenceLibrary()
lib.load('tec_influence.pkl')

# Define quality threshold
RMS_THRESHOLD = 2.0  # microns

# Check all measurements
for i, instance in enumerate(lib.instances):
    instance_id = instance['id']
    
    for tec_num in list(instance['heating'].keys()):
        delta = instance['heating'][tec_num]
        rms = np.nanstd(delta)
        
        if rms > RMS_THRESHOLD:
            print(f"Removing {instance_id} TEC {tec_num} heating (RMS={rms:.3f})")
            lib.remove_measurement(instance_id, tec_num, "heating")

# Clean up
lib.clean_empty_instances()
lib.save('tec_influence_qc.pkl')
```

### Remove Bad TEC from All Data

```python
lib = TECInfluenceLibrary()
lib.load('tec_influence.pkl')

# TEC 17 is faulty - remove completely
lib.remove_tec_all_instances(17, "heating")
lib.remove_tec_all_instances(17, "cooling")

lib.save('tec_influence_no_tec17.pkl')
```

### Remove Test Instances

```python
lib = TECInfluenceLibrary()
lib.load('tec_influence.pkl')

# Remove all test runs
test_runs = ["test_1", "test_2", "calibration", "debug"]
for test_id in test_runs:
    lib.remove_instance(test_id)

lib.save('tec_influence_production.pkl')
```

## Important Notes

⚠️ **Cannot Undo**: Always work on a copy! Save with a new filename.

```python
# SAFE
lib.load('original.pkl')
lib.remove_measurement(...)
lib.save('modified.pkl')  # Don't overwrite original!

# UNSAFE
lib.load('original.pkl')
lib.remove_measurement(...)
lib.save('original.pkl')  # Original lost!
```

**Legacy Mode**: Automatically updated after removals if instance 0 is affected.

**Coverage Matrix**: Updated in real-time after each removal.

**Averaging**: Results change after removing instances from averaging pool.
