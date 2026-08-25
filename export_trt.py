#!/usr/bin/env python3
"""
Standalone export tool for building calibrated INT8 TensorRT engine with FP16 fallback.
"""

from trt_exporter.exporter import main

if __name__ == "__main__":
    main()
