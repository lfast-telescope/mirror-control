#%%
import numpy as np
import pickle
import os
import sys
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, rotate
import csv

# Add paths for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from interferometer.data_loader import load_single_surface
from interferometer.config import get_mirror_params
from shared.General_zernike_matrix import General_zernike_matrix
#%%
class TECInfluenceLibrary:
    """
    Multi-instance TEC influence function library using 500x500 pixel delta maps.
    
    Each instance represents a separate characterization run. Instances can have
    different TECs measured, allowing for partial coverage and multiple measurement
    sessions to be combined.
    
    Structure:
        instances = [
            {
                'id': 'run_name',
                'test_path': '/path/to/data',
                'date': 'YYYY-MM-DD',
                'heating': {tec_num: 500x500 array},
                'cooling': {tec_num: 500x500 array},
                'tec_commands': {'heating': {tec_num: value}, 'cooling': {tec_num: value}},
                'step_mapping': {step_num: (tec_num, mode)},
                'metadata': {}
            },
            ...
        ]
    """
    
    def __init__(self, n_tecs=24, figure_shape=(500, 500)):
        self.n_tecs = n_tecs
        self.figure_shape = figure_shape
        self.instances = []  # List of measurement instances
        
        self.data_path = None
        self.surface_influence = None
        self.tec_commands = None
        self.measurement_info = None
        self.surfaces = None
        self.delta_theta = None        
    
    def _parse_step_info(self, step_path):
        """Parse step_info.txt to extract TEC number, mode, and command."""
        info_file = os.path.join(step_path, 'step_info.txt')
        if not os.path.exists(info_file):
            raise FileNotFoundError(f"step_info.txt not found in {step_path}")
        
        with open(info_file, 'r') as f:
            txt = f.read()
        
        # Parse format: "Step: 1, Duration: 600 seconds  TEC: 1, Command: 0.6"
        txt_words = txt.split(' ')
        duration = int(txt_words[3])
        tec_num = int(txt_words[7][:-1])  # Remove trailing comma
        tec_cmd = float(txt_words[9])
        
        # Determine mode based on command value
        if tec_cmd == 0:
            mode = 'baseline'
        elif tec_cmd > 0:
            mode = 'heating'
        else:
            mode = 'cooling'
        
        return {
            'tec_num': tec_num,
            'mode': mode,
            'tec_command': tec_cmd,
            'duration': duration
        }

    def load_from_training_data(self, test_folder_path, instance_id=None, 
                                clear_outer=None, clear_inner=None, Z=None):
        """
        Load all 72 measurements from tec_training.py output and add as new instance.
        Uses interpolated baselines to account for drift during characterization.
        
        Args:
            test_folder_path: Path to the test folder containing steps 1-72
            instance_id: Optional identifier for this instance (defaults to folder name)
            clear_outer: Outer clear aperture radius (meters)
            clear_inner: Inner clear aperture radius (meters)
            Z: Zernike matrix (optional, passed to load_single_surface)
            
        Returns:
            Index of the newly added instance
        """
        if instance_id is None:
            instance_id = os.path.basename(test_folder_path)
        
        print(f"\nLoading TEC training data from: {test_folder_path}")
        print(f"Instance ID: {instance_id}")
        
        # Create new instance structure
        instance = {
            'id': instance_id,
            'test_path': test_folder_path,
            'date': None,  # Could parse from folder name
            'heating': {},  # {tec_num: 500x500 array}
            'cooling': {},  # {tec_num: 500x500 array}
            'tec_commands': {'heating': {}, 'cooling': {}},
            'step_mapping': {},  # {step_num: (tec_num, mode)}
            'metadata': {'heating': {}, 'cooling': {}}
        }

        set_of_folders = [int(folder) for folder in os.listdir(test_folder_path) if folder.isdigit()]
        sorted_steps = np.sort(set_of_folders)
        
        # Storage for measurements during loading
        measurements = {}  # {step: {'surface': array, 'info': dict}}
        baseline_steps = []  # List of step numbers with baselines
        
        # ===== PASS 1: Load all measurements and identify baselines =====
        print("\nPass 1: Loading all measurements...")
        for step in sorted_steps:
            step_path = os.path.join(test_folder_path, str(step))
            
            # Parse step information
            try:
                info = self._parse_step_info(step_path)
            except FileNotFoundError:
                print(f"Warning: step_info.txt not found for step {step}, skipping")
                continue
                
            tec_num = info['tec_num']
            mode = info['mode']
            tec_cmd = info['tec_command']
            
            # Store step mapping
            instance['step_mapping'][step] = (tec_num, mode)
            
            print(f"Step {step}: TEC {tec_num}, mode={mode}, command={tec_cmd}")
            
            # Load surface measurement
            try:
                surface = load_single_surface(
                    step_path, 
                    filename='averaged_surface.npy',
                    clear_outer=clear_outer,
                    clear_inner=clear_inner,
                    Z=Z
                )
            except Exception as e:
                print(f"Error loading surface for step {step}: {e}")
                continue
            
            # Store measurement
            measurements[step] = {
                'surface': surface,
                'info': info
            }
            
            # Track baseline steps for each TEC
            if mode == 'baseline':
                baseline_steps.append(step)
        
        print(f"\nLoaded {len(measurements)} total measurements")
        print(f"Found baselines for {len(baseline_steps)} TECs")
        
        # ===== PASS 2: Compute deltas using interpolated baselines =====
        print("\nPass 2: Computing deltas with interpolated baselines...")
        
        for step in sorted_steps:
            if step not in measurements:
                continue
                
            info = measurements[step]['info']
            surface = measurements[step]['surface']
            tec_num = info['tec_num']
            mode = info['mode']
            tec_cmd = info['tec_command']
            
            # Skip baselines (they're used for interpolation only)
            if mode == 'baseline':
                continue
            
            # Get interpolated baseline for this TEC
            interpolated_baseline = self._get_interpolated_baseline(
                tec_num, step, baseline_steps, measurements
            )
            
            if interpolated_baseline is None:
                print(f"Warning: Could not compute baseline for TEC {tec_num} at step {step}")
                continue
            
            # Compute delta
            delta = surface - interpolated_baseline
            pv = np.nanmax(np.abs(delta))
            # Store in instance (only if this TEC was measured)
            instance[mode][tec_num] = delta
            instance['tec_commands'][mode][tec_num] = tec_cmd
            instance["metadata"][mode][tec_num] = {
                'PV': pv
            }
            print(f"  TEC {tec_num} {mode}: Delta PV = {pv:.3f} um")
        
        # Add instance to library
        self.instances.append(instance)
        instance_index = len(self.instances) - 1
        
        print(f"\nInstance '{instance_id}' added successfully!")
        print(f"  - Instance index: {instance_index}")
        print(f"  - Heating TECs: {list(instance['heating'].keys())}")
        print(f"  - Cooling TECs: {list(instance['cooling'].keys())}")
        
        return instance_index
    
    def _get_interpolated_baseline(self, tec_num, current_step, baseline_steps, measurements):
        """
        Get interpolated baseline for a TEC at a given step.
        Uses mean of previous and subsequent baselines.
        
        Args:
            tec_num: TEC number
            current_step: Current measurement step
            baseline_steps: Dict mapping tec_num to list of baseline step numbers
            measurements: Dict of all loaded measurements
            
        Returns:
            Interpolated baseline surface (500x500 array) or None if unavailable
        """
        if len(baseline_steps) == 0:
            return None

        baseline_step_list = np.array(sorted(baseline_steps))

        # Find previous and subsequent baselines

        previous_baseline = np.max(baseline_step_list[baseline_step_list<current_step]) if np.any(baseline_step_list<current_step) else None
        subsequent_baseline = np.min(baseline_step_list[baseline_step_list>current_step]) if np.any(baseline_step_list>current_step) else None
        previous_surface = measurements[previous_baseline]['surface'] if previous_baseline is not None else None
        subsequent_surface = measurements[subsequent_baseline]['surface'] if subsequent_baseline is not None else None

        # Compute interpolated baseline
        if previous_baseline is not None and subsequent_baseline is not None:
            # Both available: use mean
            return (previous_surface + subsequent_surface) / 2.0
        elif previous_baseline is not None:
            # Only previous available: use it
            print(f"  Warning: Using only previous baseline for TEC {tec_num} (no subsequent)")
            return previous_surface
        elif subsequent_baseline is not None:
            # Only subsequent available: use it
            print(f"  Warning: Using only subsequent baseline for TEC {tec_num} (no previous)")
            return subsequent_surface
        else:
            # No baselines available
            return None
        
    def get_instance(self, instance_id):
        """
        Get instance by ID or index.
        
        Args:
            instance_id: Instance ID (string) or index (int)
            
        Returns:
            Instance dictionary or None if not found
        """
        if isinstance(instance_id, int):
            if 0 <= instance_id < len(self.instances):
                return self.instances[instance_id]
            return None
        
        for inst in self.instances:
            if inst['id'] == instance_id:
                return inst
        return None
    
    def get_influence_map_from_instance(self, instance_id, tec_num, mode='heating'):
        """
        Get influence map for specific instance and TEC.
        
        Args:
            instance_id: Instance ID (string) or index (int)
            tec_num: TEC number (1-24)
            mode: 'heating' or 'cooling'
            
        Returns:
            500x500 influence delta array
        """
        instance = self.get_instance(instance_id)
        if instance is None:
            raise ValueError(f"Instance {instance_id} not found")
        
        if tec_num not in instance[mode]:
            raise ValueError(f"TEC {tec_num} {mode} not available in instance {instance_id}")
        
        return instance[mode][tec_num].copy()
    
    def get_averaged_influence_map(self, tec_num, mode='heating', 
                                   instance_ids=None, weights=None):
        """
        Get averaged influence map across multiple instances.
        
        Args:
            tec_num: TEC number (1-24)
            mode: 'heating' or 'cooling'
            instance_ids: List of instance IDs to average (None = all instances)
            weights: Optional weights for averaging
            
        Returns:
            500x500 averaged influence map
        """
        if instance_ids is None:
            instance_ids = list(range(len(self.instances)))
        
        maps = []
        for inst_id in instance_ids:
            try:
                maps.append(self.get_influence_map_from_instance(inst_id, tec_num, mode))
            except ValueError:
                continue  # Skip instances without this TEC
        
        if len(maps) == 0:
            raise ValueError(f"No data for TEC {tec_num} {mode}")
        
        maps = np.array(maps)
        
        if weights is None:
            return np.mean(maps, axis=0)
        else:
            return np.average(maps, axis=0, weights=weights)
    
    def get_available_tecs(self, instance_id, mode='heating'):
        """
        Get list of TECs available for an instance.
        
        Args:
            instance_id: Instance ID (string) or index (int)
            mode: 'heating' or 'cooling'
            
        Returns:
            List of TEC numbers
        """
        instance = self.get_instance(instance_id)
        if instance is None:
            raise ValueError(f"Instance {instance_id} not found")
        
        return sorted(list(instance[mode].keys()))
    
    def get_coverage_matrix(self):
        """
        Get matrix showing which TECs are measured in which instances.
        
        Returns:
            Dictionary with 'heating' and 'cooling' coverage matrices
            Shape: (n_instances, n_tecs) boolean arrays
        """
        coverage = {
            'heating': np.zeros((len(self.instances), self.n_tecs), dtype=bool),
            'cooling': np.zeros((len(self.instances), self.n_tecs), dtype=bool)
        }
        
        for i, inst in enumerate(self.instances):
            for tec_num in inst['heating'].keys():
                coverage['heating'][i, tec_num - 1] = True
            for tec_num in inst['cooling'].keys():
                coverage['cooling'][i, tec_num - 1] = True
        
        return coverage
    
    def list_instances(self):
        """Print summary of all instances."""
        print(f"\nTEC Influence Library: {len(self.instances)} instances")
        print("=" * 70)
        
        for i, inst in enumerate(self.instances):
            n_heating = len(inst['heating'])
            n_cooling = len(inst['cooling'])
            print(f"[{i}] {inst['id']}")
            print(f"    Path: {inst['test_path']}")
            print(f"    Heating TECs: {n_heating}, Cooling TECs: {n_cooling}")
            if n_heating > 0:
                print(f"    Heating: {sorted(inst['heating'].keys())}")
            if n_cooling > 0:
                print(f"    Cooling: {sorted(inst['cooling'].keys())}")
            print()
    
        
    def remove_measurement(self, instance_id, tec_num, mode):
        """
        Remove a specific TEC measurement from an instance.
        
        Args:
            instance_id: Instance ID (string) or index (int)
            tec_num: TEC number (1-24) to remove
            mode: 'heating' or 'cooling'
            
        Returns:
            True if measurement was removed, False if not found
            
        """
        instance = self.get_instance(instance_id)
        if instance is None:
            raise ValueError(f"Instance {instance_id} not found")
        
        if tec_num not in instance[mode]:
            print(f"Warning: TEC {tec_num} {mode} not found in instance {instance_id}")
            return False
        
        # Remove the measurement
        del instance[mode][tec_num]
        
        # Also remove from tec_commands
        if tec_num in instance['tec_commands'][mode]:
            del instance['tec_commands'][mode][tec_num]
        
        # Also remove metadata if it exists
        if tec_num in instance['metadata'].get(mode, {}):
            del instance['metadata'][mode][tec_num]

        print(f"Removed TEC {tec_num} {mode} from instance {instance_id}")
                
        return True
        
    def remove_instance(self, instance_id):
        """
        Remove an entire instance from the library.
        
        Args:
            instance_id: Instance ID (string) or index (int)
            
        Returns:
            True if instance was removed, False if not found
        """
        if isinstance(instance_id, int):
            if 0 <= instance_id < len(self.instances):
                removed = self.instances.pop(instance_id)
                print(f"Removed instance [{instance_id}] '{removed['id']}'")
                                
                return True
            else:
                print(f"Warning: Instance index {instance_id} out of range")
                return False
        
        # String ID
        for i, inst in enumerate(self.instances):
            if inst['id'] == instance_id:
                removed = self.instances.pop(i)
                print(f"Removed instance '{removed['id']}'")
                                
                return True
        
        print(f"Warning: Instance '{instance_id}' not found")
        return False
        
    def save(self, filename='tec_influence_library.pkl'):
        """
        Save library to file (saves all instances).
        
        Args:
            filename: Output filename
        """
        print(f"Saving TEC influence library to: {filename}")
        
        # Save all instances
        save_data = {
            'instances': self.instances,
            'n_tecs': self.n_tecs,
            'figure_shape': self.figure_shape
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(save_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        # Print file size
        file_size_mb = os.path.getsize(filename) / (1024 * 1024)
        print(f"Saved successfully ({file_size_mb:.2f} MB)")
        print(f"  - {len(self.instances)} instance(s)")
    
    def load(self, filename='tec_influence_library.pkl'):
        """
        Load library from file.
        
        Args:
            filename: Input filename
        """
        print(f"Loading TEC influence library from: {filename}")
        
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        
        self.instances = data['instances']
        self.n_tecs = data['n_tecs']
        self.figure_shape = data['figure_shape']
                
        print(f"Loaded successfully!")
        print(f"  - {len(self.instances)} instance(s)")
        print(f"  - {self.n_tecs} TECs")
        print(f"  - Surface shape: {self.figure_shape}")
        
        self.list_instances()

    def return_all_pv(self):
        pv_holder = []
        for instance in self.instances:
            for mode in ['heating', 'cooling']:
                for tec_num, data in instance["metadata"][mode].items():
                    pv = data['PV']
                    pv_holder.append(pv)
        return pv_holder

    def compute_tec_locations(self, number_pixels=39, instance_ids=None):
        """
        Compute the spatial location of each TEC based on its maximum influence.
        
        For each TEC, this method:
        1. Gets averaged influence maps for heating and cooling
        2. Finds the center of the top N most influential pixels
        3. Computes mean location and polar coordinates (rho, theta)
        
        Parameters
        ----------
        number_pixels : int, optional
            Number of highest-influence pixels to average for location calculation.
            Default is 39.
        instance_ids : list of str or None, optional
            List of instance IDs to include in averaging. If None, uses all instances.
            Default is None.
            
        Returns
        -------
        tec_locations : dict
            Dictionary mapping TEC numbers to location information:
            {
                tec_num: {
                    'heating': (y, x),      # Centroid of heating influence
                    'cooling': (y, x),      # Centroid of cooling influence
                    'mean': (y, x),         # Mean of heating/cooling, y-flipped for rho/theta
                    'rho': float,           # Normalized radial distance from center
                    'theta': float          # Angle from center (radians)
                }
            }
            
        Notes
        -----
        - Coordinates are in image space (y, x) compatible with plt.imshow()
        - The 'mean' location has its y-axis flipped for rho/theta calculations
        - rho is normalized by image height (0 at center, ~0.5 at edge for circular mirror)
        - theta is computed using arctan2 in image coordinates
        
        """
        tec_locations = {}
        
        for tec_num in range(1, self.n_tecs + 1):
            # Get averaged influence maps
            heating_map = self.get_averaged_influence_map(tec_num, mode='heating', instance_ids=instance_ids)
            cooling_map = self.get_averaged_influence_map(tec_num, mode='cooling', instance_ids=instance_ids)
            
            # Skip if both maps are None (TEC not measured)
            if heating_map is None and cooling_map is None:
                continue
            
            # Handle case where only one mode is available
            if heating_map is None:
                heating_map = np.zeros_like(cooling_map)
            if cooling_map is None:
                cooling_map = np.zeros_like(heating_map)
            
            # Find location of max influence
            heating_flat = np.abs(np.where(~np.isnan(heating_map), heating_map, 0)).flatten()
            cooling_flat = np.abs(np.where(~np.isnan(cooling_map), cooling_map, 0)).flatten()
            
            heating_args = np.argsort(heating_flat)[-number_pixels:]
            cooling_args = np.argsort(cooling_flat)[-number_pixels:]
            
            heating_2d_args = np.unravel_index(heating_args, heating_map.shape)
            cooling_2d_args = np.unravel_index(cooling_args, cooling_map.shape)
            
            max_heating_loc = (np.mean(heating_2d_args[0]), np.mean(heating_2d_args[1]))
            max_cooling_loc = (np.mean(cooling_2d_args[0]), np.mean(cooling_2d_args[1]))
            
            mean_loc = ((max_heating_loc[0] + max_cooling_loc[0]) / 2, 
                       (max_heating_loc[1] + max_cooling_loc[1]) / 2)
            
            # Currently images agree in plt.imshow() space, but not in rho/theta space
            mean_loc = (heating_map.shape[0] - mean_loc[0], mean_loc[1])  # Flip y-axis for rho/theta calculations
            
            tec_locations[tec_num] = {
                "heating": max_heating_loc,
                "cooling": max_cooling_loc,
                "mean": mean_loc,
                "rho": np.sqrt((mean_loc[0] - heating_map.shape[0] / 2)**2 + 
                              (mean_loc[1] - heating_map.shape[1] / 2)**2) / heating_map.shape[0],
                "theta": np.arctan2(mean_loc[0] - heating_map.shape[0] / 2, 
                                   mean_loc[1] - heating_map.shape[1] / 2)
            }
        
        return tec_locations

    def build_tec_control_matrix(self, mode='heating', normalize=True, valid_pixels_only=True):
        """
        Build TEC control matrix for least-squares surface correction.
        
        Each column is the influence function of one TEC (flattened).
        
        Parameters
        ----------
        mode : str
            'heating' or 'cooling'
        normalize : bool
            Normalize each influence by its TEC command value
        valid_pixels_only : bool
            Only include pixels that are valid (not NaN) across all TECs
            
        Returns
        -------
        A : ndarray
            Control matrix, shape (n_pixels, n_tecs)
        valid_mask : ndarray
            Boolean mask of valid pixels (only if valid_pixels_only=True)
        """
        n_tecs = self.n_tecs
        
        if mode == 'symmetric':
            if valid_pixels_only:
                A_h, mask_h = self.build_tec_control_matrix(mode='heating', normalize=normalize, valid_pixels_only=True)
                A_c, mask_c = self.build_tec_control_matrix(mode='cooling', normalize=normalize, valid_pixels_only=True)
                common_mask = mask_h & mask_c
                # Extract columns for common mask
                A_h_common = np.zeros((np.sum(common_mask), n_tecs))
                A_c_common = np.zeros((np.sum(common_mask), n_tecs))
                idx_h = common_mask[mask_h]
                idx_c = common_mask[mask_c]
                A_h_common = A_h[idx_h, :]
                A_c_common = A_c[idx_c, :]
                A_sym = 0.5 * (A_h_common - A_c_common)
                return A_sym, common_mask
            else:
                A_h = self.build_tec_control_matrix(mode='heating', normalize=normalize, valid_pixels_only=False)
                A_c = self.build_tec_control_matrix(mode='cooling', normalize=normalize, valid_pixels_only=False)
                A_sym = 0.5 * (A_h - A_c)
                return A_sym

        # Get all influence maps
        influence_maps = []
        for tec_num in range(1, n_tecs + 1):
            try:
                inf_map = self.get_averaged_influence_map(tec_num, mode=mode)
                if inf_map is None:
                    # TEC not measured, use zeros
                    influence_maps.append(np.zeros(self.figure_shape))
                else:
                    influence_maps.append(inf_map)
            except (ValueError, KeyError):
                # TEC not measured, use zeros
                influence_maps.append(np.zeros(self.figure_shape))
        
        influence_maps = np.array(influence_maps)  # Shape: (24, 500, 500)
        
        # Normalize by command values if requested
        if normalize:
            for tec_num in range(1, n_tecs + 1):
                # Get typical command value from first instance
                cmd_value = None
                for inst in self.instances:
                    if tec_num in inst['tec_commands'][mode]:
                        cmd_value = inst['tec_commands'][mode][tec_num]
                        break
                if cmd_value is not None and cmd_value != 0:
                    influence_maps[tec_num - 1] /= cmd_value
        
        if valid_pixels_only:
            # Find pixels that are valid (not NaN) across ALL TECs
            valid_mask = np.all(~np.isnan(influence_maps), axis=0)
            n_valid = np.sum(valid_mask)
            
            # Build matrix: (n_valid_pixels, n_tecs)
            A = np.zeros((n_valid, n_tecs))
            for i in range(n_tecs):
                A[:, i] = influence_maps[i][valid_mask]
            
            return A, valid_mask
        else:
            # Flatten everything, replace NaN with 0
            A = np.zeros((np.prod(self.figure_shape), n_tecs))
            for i in range(n_tecs):
                flat = influence_maps[i].flatten()
                A[:, i] = np.where(np.isnan(flat), 0, flat)
            
            return A

    def build_svd_control_matrix(self, mode='heating', n_modes=None, regularization=0.01):
        """
        Build robust TEC control matrix using SVD.
        
        Uses Singular Value Decomposition to create a pseudo-inverse that's robust
        to measurement noise and ill-conditioning. Supports mode truncation and
        Tikhonov regularization.
        
        Parameters
        ----------
        mode : str
            'heating' or 'cooling'
        n_modes : int or None
            Number of SVD modes to keep. If None, keeps all modes with singular
            values > 1% of maximum singular value.
        regularization : float
            Tikhonov regularization parameter. Larger values = more stable but
            less accurate. Typical range: 0.001 to 0.1.
            
        Returns
        -------
        control_dict : dict
            Dictionary containing:
            - 'A': Control matrix (n_pixels, n_tecs)
            - 'A_pinv': Pseudo-inverse for correction (n_tecs, n_pixels)
            - 'U': Left singular vectors
            - 'S': Singular values
            - 'Vt': Right singular vectors
            - 'valid_mask': Boolean mask of valid pixels
            - 'n_modes': Number of modes kept
            - 'condition_number': Condition number of truncated matrix
            - 'mode': Mode used ('heating' or 'cooling')
            
        Notes
        -----
        The pseudo-inverse includes Tikhonov regularization:
            S_inv[i] = S[i] / (S[i]^2 + regularization^2)
            
        This prevents amplification of measurement noise in directions
        corresponding to small singular values.
        
        """
        # Build control matrix
        A, valid_mask = self.build_tec_control_matrix(mode=mode, normalize=True, valid_pixels_only=True)
        
        print(f"Building SVD control matrix for {mode} mode...")
        print(f"  Matrix shape: {A.shape} ({A.shape[0]} pixels, {A.shape[1]} TECs)")
        
        # Perform SVD: A = U @ diag(S) @ Vt
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        
        # Determine modes to keep
        if n_modes is None:
            # Keep modes with singular values > 1% of max
            threshold = 0.01 * S[0]
            n_modes = np.sum(S > threshold)
        
        n_modes = min(n_modes, len(S))  # Can't keep more modes than available
        
        condition_number = S[0] / S[n_modes - 1] if n_modes > 0 else np.inf
        
        print(f"  Singular values: max={S[0]:.2e}, min={S[-1]:.2e}")
        print(f"  Keeping {n_modes}/{len(S)} SVD modes")
        print(f"  Condition number: {condition_number:.2e}")
        print(f"  Regularization: {regularization}")
        
        # Build pseudo-inverse with regularization
        S_inv = np.zeros_like(S)
        for i in range(n_modes):
            S_inv[i] = S[i] / (S[i]**2 + regularization**2)
        
        # A_pinv = Vt.T @ diag(S_inv) @ U.T
        A_pinv = Vt.T @ np.diag(S_inv) @ U.T
        
        return {
            'A': A,
            'A_pinv': A_pinv,
            'U': U,
            'S': S,
            'Vt': Vt,
            'valid_mask': valid_mask,
            'n_modes': n_modes,
            'condition_number': condition_number,
            'mode': mode
        }

    def compute_optimal_tec_commands(self, target_surface, mode='heating', 
                                     method='svd', regularization=0.01, n_modes=None):
        """
        Compute optimal TEC commands to correct a target surface error.
        
        Parameters
        ----------
        target_surface : ndarray
            Surface error to correct (500x500 array in microns)
        mode : str
            'heating' or 'cooling'
        method : str
            'direct' (least-squares) or 'svd' (SVD with regularization)
        regularization : float
            Regularization parameter for SVD method (default: 0.01)
        n_modes : int or None
            Number of SVD modes to use (None = auto-select)
            
        Returns
        -------
        result : dict
            Dictionary containing:
            - 'tec_commands': Optimal TEC command values (length n_tecs)
            - 'predicted_correction': Predicted surface after correction (500x500)
            - 'residual_rms': Expected residual RMS error (microns)
            - 'correction_rms': RMS of the correction applied (microns)
            - 'control_matrix': Control matrix or SVD dict used
            
        """
        if method == 'svd':
            ctrl = self.build_svd_control_matrix(mode=mode, n_modes=n_modes, 
                                                 regularization=regularization)
            target_flat = target_surface[ctrl['valid_mask']].flatten()
            tec_commands = ctrl['A_pinv'] @ (-target_flat)
            predicted_flat = ctrl['A'] @ tec_commands
            residual_rms = np.std(target_flat + predicted_flat)
            correction_rms = np.std(predicted_flat)
            
            # Reconstruct full surface
            predicted_correction = np.full(self.figure_shape, np.nan)
            predicted_correction[ctrl['valid_mask']] = predicted_flat
            
            control_matrix = ctrl
            
        elif method == 'direct':
            A, valid_mask = self.build_tec_control_matrix(mode=mode, normalize=True, valid_pixels_only=True)
            target_flat = target_surface[valid_mask].flatten()
            tec_commands = np.linalg.lstsq(A, -target_flat, rcond=None)[0]
            predicted_flat = A @ tec_commands
            residual_rms = np.std(target_flat + predicted_flat)
            correction_rms = np.std(predicted_flat)
            
            predicted_correction = np.full(self.figure_shape, np.nan)
            predicted_correction[valid_mask] = predicted_flat
            
            control_matrix = {'A': A, 'valid_mask': valid_mask}
            
        else:
            raise ValueError(f"Unknown method: {method}. Use 'direct' or 'svd'.")
        
        return {
            'tec_commands': tec_commands,
            'predicted_correction': predicted_correction,
            'residual_rms': residual_rms,
            'correction_rms': correction_rms,
            'control_matrix': control_matrix
        }

# Example usage function
#%%
if __name__ == "__main__":
    
    # Get mirror parameters from config
    mirror_num = "10"
    config = get_mirror_params(mirror_num)
    clear_outer, clear_inner = config["OD"], config["ID"]
    Z = General_zernike_matrix(44, int(clear_outer * 1e6), int(clear_inner * 1e6))
    
    mirror_path = "C:/Users/lfast-admin/Documents/mirrors/M10/"
    list_of_dates = os.listdir(mirror_path)[-7:-1]

    lib = TECInfluenceLibrary()

    for date in list_of_dates:
        if not os.path.isdir(os.path.join(mirror_path, date)):
            continue

        tests_in_date = os.listdir(os.path.join(mirror_path, date))
        for test in tests_in_date:
            test_folder = os.path.join(mirror_path, date, test)
            if not os.path.isdir(test_folder) or not len(os.listdir(test_folder)) > 2:
                continue
            print(f"Found test folder: {test_folder}")

            # Load data into library
            lib.load_from_training_data(test_folder, instance_id=test, clear_outer=clear_outer, clear_inner=clear_inner, Z=Z)
    
    #%%
    median_pv = np.median(lib.return_all_pv())
    print(f"Median PV across all TEC measurements: {median_pv:.3f} um")

    #Identify and remove problem measurements
    for instance in lib.instances:
        for mode in ['heating']:
            for tec_num, data in list(instance["metadata"][mode].items()):
                pv = data['PV']
                if pv < 0.5*median_pv:
                    cooling_pv = instance["metadata"]["cooling"].get(tec_num, None)
                    if cooling_pv is not None and cooling_pv['PV'] < 0.5*median_pv:
                        print(f"Low PV detected: Instance '{instance['id']}', TEC {tec_num} cooling PV = {cooling_pv['PV']:.3f} um, heating PV = {pv:.3f} um")
                        # If low PV found in heating and cooling, remove measurement
                        lib.remove_measurement(instance['id'], tec_num, 'heating')
                        lib.remove_measurement(instance['id'], tec_num, 'cooling')

    #%% Define location of each TEC based on max influence

    number_pixels = 39 #how many pixels to average for max location
    tec_locations = lib.compute_tec_locations(number_pixels=number_pixels)

    #Compare with expected TEC centroid csv
    tec_centroid_path = "C:/Users/lfast-admin/Documents/LFAST_TEC/PMC_GUI/tables/mirror_configs/M1_N10_Config.csv"
    with open(tec_centroid_path, 'r') as f:
        reader = csv.DictReader(f)
        expected_locations = {}
        for row in reader:
            tec_id = int(row['TEC'])
            expected_locations[tec_id] = {
                "theta": float(row['theta']),
                "rho": float(row['rho'])
            }

    #Compute average delta theta between measured and expected
    measured_theta = [tec_locations[tec_num]["theta"] for tec_num in np.arange(1,25)]
    expected_theta = [expected_locations[tec_num]["theta"] for tec_num in np.arange(1,25)]
    delta_theta = np.mean([expected - measured for measured, expected in zip(measured_theta, expected_theta)])
    lib.delta_theta = delta_theta

    lib.save(os.path.join(mirror_path, "tec_influence_library.pkl"))

    #We want to define the mirror surface such that the TEC locations match the expected locations
    #Therefore, each influence function needs to be rotated by delta_theta
    #This will enforce uniformity of coordinates and Zernike fitting when mirror is moved
    #However right now all infuence functions are averaged in their original orientation, 
    # so the position needs to be maintained through all instances
    #rotated_heating_map = rotate(heating_map, np.degrees(delta_theta), reshape=False, order=1, mode='nearest')
