from setuptools import setup, find_packages

setup(
    name="offroad_perception",
    version="1.0.0",
    description="Modular Off-Road Terrain Perception Package with Declarative YAML Configuration",
    packages=find_packages(),
    entry_points={
        "console_scripts": [
            "offroad-perception=offroad_perception.cli:main",
        ],
    },
    python_requires=">=3.10",
)
