import sys
import tarfile
from pathlib import Path

import jsbsim

# Find JSBSim's aircraft folder inside the active venv
aircraft_dir = Path(jsbsim.__file__).parent / "aircraft"
aircraft_dir.mkdir(exist_ok=True)

# Unpack every .tgz in models/ (or the paths passed as arguments)
repo = Path(__file__).resolve().parent.parent
archives = [Path(a) for a in sys.argv[1:]] or sorted((repo / "models").glob("*.tgz"))

for archive in archives:
    with tarfile.open(archive) as tar:
        tar.extractall(aircraft_dir)
    print(f"Installed {archive.name} -> {aircraft_dir}")