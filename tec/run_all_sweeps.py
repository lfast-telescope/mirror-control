"""
mirror_control/tec/run_all_sweeps.py

Standalone runner script to perform sweep_analysis and regenerate surfaces across all 4 requested sweeps:
1. M10 20260921-22 (stitched 289 steps)
2. M10 20251028 (20251028_134756)
3. M10 20250801 (20250801_154332)
4. M9 20240928 (sweep_20240928)

Evaluates clocking angle for each sweep independently and ensures averaged_surface.png
and average_surface.png are generated for all steps.
"""

import sys
from pathlib import Path

# Add mirror_control to path
MC_ROOT = Path(__file__).resolve().parent.parent
if str(MC_ROOT) not in sys.path:
    sys.path.insert(0, str(MC_ROOT))
if str(MC_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(MC_ROOT.parent))

from tec.sweep_analysis import run_all_requested_sweeps

if __name__ == "__main__":
    print("=" * 80)
    print("Executing All Requested Mirror Sweeps Analysis")
    print("=" * 80)
    run_all_requested_sweeps(recompute=True, parallel=True, max_workers=8)
