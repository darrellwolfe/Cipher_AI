"""Double-click launcher for Cipher's desktop GUI."""

import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)

from gui import launch_gui


if __name__ == "__main__":
    launch_gui()
