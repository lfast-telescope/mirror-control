"""
Unit tests for mirror_control.interferometer.foursight_manager
"""

import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from mirror_control.interferometer import foursight_manager


class TestFoursightManager(unittest.TestCase):
    def test_clean_remote_ipc_mock(self):
        with patch.object(Path, "exists", return_value=True), patch.object(
            Path, "glob", return_value=[]
        ):
            cleaned = foursight_manager.clean_remote_ipc()
            self.assertEqual(cleaned, 0)

    @patch("requests.get")
    def test_ping_4sight_functional_success(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = '<?xml version="1.0" encoding="utf-8"?><string xmlns="http://www.4dtechnology.com">0.115</string>'
        mock_get.return_value = mock_resp

        ok, exposure = foursight_manager.ping_4sight_functional()
        self.assertTrue(ok)
        self.assertEqual(exposure, "0.115")

    @patch("requests.get")
    def test_ping_4sight_functional_timeout(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = '<?xml version="1.0" encoding="utf-8"?><string xmlns="http://www.4dtechnology.com">timeout</string>'
        mock_get.return_value = mock_resp

        ok, reason = foursight_manager.ping_4sight_functional()
        self.assertFalse(ok)
        self.assertIn("timeout", reason.lower())

    def test_ping_4sight_functional_dry_run(self):
        ok, res = foursight_manager.ping_4sight_functional(dry_run=True)
        self.assertTrue(ok)
        self.assertIn("dry-run", res)

    def test_terminate_4sight_dry_run(self):
        res = foursight_manager.terminate_4sight(dry_run=True, quiet_delay_s=0.0)
        self.assertTrue(res)

    def test_launch_4sight_dry_run(self):
        res = foursight_manager.launch_4sight(dry_run=True, wait_ready_s=1.0)
        self.assertTrue(res)

    def test_recycle_4sight_dry_run(self):
        res = foursight_manager.recycle_4sight(dry_run=True)
        self.assertTrue(res)

    def test_ensure_healthy_dry_run(self):
        res = foursight_manager.ensure_healthy(dry_run=True)
        self.assertTrue(res)


if __name__ == "__main__":
    unittest.main()

