"""Pytest configuration: enforces CPU-only test execution and Windows Conda MKL DLL path."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

_conda_bin = Path(sys.prefix) / "Library" / "bin"
if hasattr(os, "add_dll_directory") and _conda_bin.is_dir():
    os.add_dll_directory(str(_conda_bin))
