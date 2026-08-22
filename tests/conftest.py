import sys
from pathlib import Path

repo_dir = Path(__file__).resolve().parent.parent
scripts_dir = repo_dir / "Offroad_Segmentation_Scripts"

if str(repo_dir) not in sys.path:
    sys.path.insert(0, str(repo_dir))
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))
