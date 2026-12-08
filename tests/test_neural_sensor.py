"""
mirror_control.tests.test_neural_sensor

Unit tests verifying:
- RODCNN checkpoint loading on cuda:0 / CPU
- NeuralCwfsSensor output formatting (36 elements, Z1..Z4 zeroed)
- Forward inference on synthetic PSF frames
"""

import os
import unittest
import numpy as np

try:
    import torch
    from mirror_control.sensors.neural_cwfs_sensor import NeuralCwfsSensor
    HAS_TORCH = True
except ImportError:
    torch = None
    NeuralCwfsSensor = None
    HAS_TORCH = False



class TestNeuralCwfsSensor(unittest.TestCase):

    def setUp(self):
        if not HAS_TORCH:
            self.skipTest("PyTorch is not installed")
        self.checkpoint_path = r"C:\Users\lfast-admin\Documents\git\checkpoints\rodcnn\final_wfe32.0nm.pt"
        if not os.path.exists(self.checkpoint_path):
            self.skipTest(f"Checkpoint not found at {self.checkpoint_path}")


    def test_checkpoint_load_and_device(self):
        """Verify model loads on GPU if available and sets eval mode."""
        sensor = NeuralCwfsSensor(checkpoint_path=self.checkpoint_path)
        expected_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.assertEqual(sensor.device.type, torch.device(expected_device).type)
        self.assertFalse(sensor.model.training)

    def test_prediction_output_shape_and_placeholders(self):
        """Verify inference outputs a 36-element vector with Z1..Z4 zeroed."""
        sensor = NeuralCwfsSensor(checkpoint_path=self.checkpoint_path)

        # Create dummy 256x256 PSF frames
        rng = np.random.default_rng(42)
        I1 = rng.uniform(0.0, 1.0, size=(256, 256)).astype(np.float32)
        I2 = rng.uniform(0.0, 1.0, size=(256, 256)).astype(np.float32)

        meas = sensor.predict_from_psf_frames(I1, I2)

        self.assertEqual(meas.zernikes.shape, (36,))
        # Assert Z1..Z4 (indices 0..3) are strictly 0.0 placeholders
        np.testing.assert_array_equal(meas.zernikes[0:4], np.zeros(4))
        # Assert higher order modes are finite
        self.assertTrue(np.all(np.isfinite(meas.zernikes[4:36])))
        self.assertEqual(meas.sensor_name, "neural_cwfs")


if __name__ == "__main__":
    unittest.main()
