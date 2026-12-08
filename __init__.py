"""
Mirror control submodule for LFAST telescope.
"""

# Expose main submodules for easier imports
from . import interferometer
from . import shared

__all__ = ['interferometer', 'shared']
