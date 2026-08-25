import os
from glob import glob
from setuptools import setup, find_packages

package_name = 'offroad_terrain_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['tests', 'tests.*']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('lib/' + package_name, ['scripts/terrain_perception_node']),
    ],
    install_requires=[
        'setuptools',
        'torch',
        'torchvision',
        'numpy',
        'opencv-python',
        'pillow',
        'tqdm',
    ],
    zip_safe=True,
    maintainer='Autonomous Offroad Team',
    maintainer_email='dev@offroad.ai',
    description='Modular Off-Road Terrain Perception and Vision Detections Package',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'terrain_perception_node = offroad_terrain_perception.ros_node:main',
        ],
    },
)
