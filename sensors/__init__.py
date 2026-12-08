"""
mirror_control.sensors

Wavefront sensing modalities and adapters:
- MockWavefrontSensor (deterministic testing)
- InterferometerSensor (4Sight WebService4D adapter)
- NeuralCwfsSensor (RODCNN PyTorch inference)
- HilSimSensor (Hardware-in-the-Loop optical seeing simulator)
"""

from .mock_sensor import MockWavefrontSensor
from .interferometer_sensor import InterferometerSensor, identify_pupil

try:
    from .neural_cwfs_sensor import NeuralCwfsSensor
except ImportError:
    NeuralCwfsSensor = None

try:
    from .hil_sim_sensor import HilSimSensor
except ImportError:
    HilSimSensor = None

__all__ = [
    "MockWavefrontSensor",
    "InterferometerSensor",
    "NeuralCwfsSensor",
    "HilSimSensor",
    "identify_pupil",
]

