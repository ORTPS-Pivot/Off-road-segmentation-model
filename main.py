"""
Main entry point for Off-Road Terrain Perception pipeline.
Forward command line invocation to offroad_perception.cli.
"""

import sys
from offroad_perception.cli import main

if __name__ == "__main__":
    main(sys.argv[1:])
