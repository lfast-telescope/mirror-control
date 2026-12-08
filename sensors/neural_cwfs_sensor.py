"""
mirror_control.sensors.neural_cwfs_sensor

Concrete adapter wrapping the nn_WFS RODCNN neural network for curvature wavefront sensing.
Evaluates paired intra/extra-focal PSF frames on GPU and returns standard 36-element Zernikes (metres OPD).
"""

import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import numpy as np
import torch

from ..interfaces.sensor import BaseWavefrontSensor, WavefrontMeasurement

# Ensure nn_WFS is on path
MC_ROOT = Path(__file__).resolve().parent.parent
NN_WFS_DIR = next(
    (p for p in (MC_ROOT.parent / "nn_WFS", MC_ROOT.parent / "nn-WFS", MC_ROOT / "nn_WFS") if p.is_dir()),
    MC_ROOT.parent / "nn_WFS",
)
if str(NN_WFS_DIR) not in sys.path:
    sys.path.insert(0, str(NN_WFS_DIR))

from models.cnn_cwfs import RODCNN


class NeuralCwfsSensor(BaseWavefrontSensor):
    """
    Curvature Wavefront Sensor using RODCNN deep neural inference.
    """

    def __init__(
        self,
        checkpoint_path: str = r"C:\Users\lfast-admin\Documents\git\checkpoints\rodcnn\final_wfe32.0nm.pt",
        device: Optional[str] = None,
        camera_driver: Optional[object] = None,
    ):
        if device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.checkpoint_path = checkpoint_path
        self.camera_driver = camera_driver

        # Load model checkpoint
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"RODCNN checkpoint not found: {self.checkpoint_path}")

        print(f"[NeuralCwfsSensor] Loading checkpoint from {self.checkpoint_path} on {self.device}...")
        ck = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)

        cfg_model = ck.get("config", {}).get("model", {})
        base_ch = cfg_model.get("base_ch", 48)
        stage_blocks = cfg_model.get("stage_blocks", 2)
        stem_stride = cfg_model.get("stem_stride", 2)
        n_outputs = cfg_model.get("n_outputs", 33)
        dropout = cfg_model.get("dropout", 0.0)

        self.model = RODCNN(
            base_ch=base_ch,
            stage_blocks=stage_blocks,
            stem_stride=stem_stride,
            dropout=dropout,
            n_outputs=n_outputs,
        )

        state_dict = ck.get("model_state") or ck.get("model_state_dict") or ck
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        # Label normalization parameters (trained in nanometres)
        self.z_score_labels = ck.get("z_score_labels", True)
        label_mean = ck.get("label_mean")
        if label_mean is not None:
            lm_t = torch.as_tensor(label_mean, device=self.device, dtype=torch.float32)
            if lm_t.shape[0] == 36 and n_outputs == 33:
                lm_t = lm_t[3:36]
            self.label_mean = lm_t
        else:
            self.label_mean = None

        label_std = ck.get("label_std")
        if label_std is not None:
            ls_t = torch.as_tensor(label_std, device=self.device, dtype=torch.float32)
            if ls_t.shape[0] == 36 and n_outputs == 33:
                ls_t = ls_t[3:36]
            self.label_std = ls_t
        else:
            self.label_std = None

        self.last_images: Optional[Dict[str, np.ndarray]] = None

    def predict_from_psf_frames(
        self,
        I1: Union[np.ndarray, torch.Tensor],
        I2: Union[np.ndarray, torch.Tensor],
    ) -> WavefrontMeasurement:
        """
        Evaluate pair of intra/extra-focal PSF frames and predict 36-element Zernikes in metres OPD.

        Args:
            I1: Intra-focal frame(s) of shape (H, W) or (B, H, W) or (B, 1, H, W).
            I2: Extra-focal frame(s) of shape (H, W) or (B, H, W) or (B, 1, H, W).

        Returns:
            WavefrontMeasurement with 36-element Zernikes (metres OPD), Z1..Z4 zeroed.
        """
        t1 = torch.as_tensor(I1, dtype=torch.float32, device=self.device)
        t2 = torch.as_tensor(I2, dtype=torch.float32, device=self.device)

        if t1.ndim == 2:
            t1 = t1.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
            t2 = t2.unsqueeze(0).unsqueeze(0)
        elif t1.ndim == 3:
            t1 = t1.unsqueeze(1)  # (B, 1, H, W)
            t2 = t2.unsqueeze(1)

        with torch.no_grad():
            preds = self.model(t1, t2)  # (B^2, 33) or (B, 33)
            pred_mean = preds.mean(dim=0)  # (33,)

            # Un-normalize if trained with z-score labels (labels were in nm)
            if self.z_score_labels and self.label_std is not None:
                pred_nm = pred_mean * self.label_std + (self.label_mean if self.label_mean is not None else 0.0)
            else:
                pred_nm = pred_mean

            pred_nm_np = pred_nm.cpu().numpy()

        # Map 33 outputs (Z4..Z36) to 36-element array (Z1..Z36)
        # Note: In training data, outputs are Z4..Z36.
        # Output 0 is Z4 (defocus), Outputs 1..32 are Z5..Z36.
        z_36 = np.zeros(36, dtype=np.float64)
        # Convert nm to metres:
        z_36[4:36] = pred_nm_np[1:33] * 1e-9

        # Enforce zeroed placeholders for Z1..Z4
        z_36[0:4] = 0.0

        raw_dict = None
        if isinstance(I1, np.ndarray):
            raw_dict = {"I1": I1, "I2": I2}

        return WavefrontMeasurement(
            zernikes=z_36,
            sensor_name=self.get_sensor_name(),
            raw_images=raw_dict,
            quality_metric=float(torch.norm(pred_mean).item()),
        )

    def acquire_wavefront(self) -> WavefrontMeasurement:
        """Acquire frames from camera driver if available, else raise."""
        if self.camera_driver is None:
            raise NotImplementedError(
                "Direct acquire_wavefront() requires camera_driver. "
                "Use predict_from_psf_frames(I1, I2) for simulated or buffered frames."
            )
        I1, I2 = self.camera_driver.acquire_defocus_pair()
        return self.predict_from_psf_frames(I1, I2)

    def get_sensor_name(self) -> str:
        return "neural_cwfs"
