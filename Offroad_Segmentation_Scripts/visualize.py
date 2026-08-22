"""
Backward Compatibility Proxy for Offroad_Segmentation_Scripts/visualize.py.
Intercepts legacy script invocation and routes to offroad_perception core package.
"""

import sys
import os
import warnings
from offroad_perception import colorize_directory


def main():
    warnings.warn(
        "Offroad_Segmentation_Scripts/visualize.py is deprecated and will be removed in a future release. "
        "Please use 'python -m offroad_perception.cli colorize -i <input_dir>' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    print("\n[Compatibility Proxy] Redirecting legacy visualization invocation to offroad_perception core package...\n")

    input_folder = sys.argv[1] if len(sys.argv) > 1 else "predictions/masks"
    if not os.path.exists(input_folder) and not input_folder.strip():
        input_folder = "predictions/masks"

    output_folder = os.path.join(input_folder, "colorized")
    colorize_directory(input_dir=input_folder, output_dir=output_folder)


if __name__ == "__main__":
    main()
