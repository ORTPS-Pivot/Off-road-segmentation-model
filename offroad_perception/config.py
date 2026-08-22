"""
Configuration management module for Off-Road Terrain Perception package.
Loads and validates declarative YAML configurations.
"""

import os
from pathlib import Path
import yaml
from typing import Union, Dict, Any, Optional


class ConfigDict(dict):
    """Dictionary subclass supporting attribute access (dot notation)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for key, value in self.items():
            if isinstance(value, dict) and not isinstance(value, ConfigDict):
                self[key] = ConfigDict(value)

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'ConfigDict' object has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(value, dict) and not isinstance(value, ConfigDict):
            value = ConfigDict(value)
        self[name] = value

    def __delattr__(self, name: str) -> None:
        try:
            del self[name]
        except KeyError:
            raise AttributeError(f"'ConfigDict' object has no attribute '{name}'")


class Config(ConfigDict):
    """Main Configuration class for training and evaluation pipelines."""

    def __init__(self, config_data: Dict[str, Any]):
        super().__init__(config_data)
        self.validate()

    def validate(self) -> None:
        """Validate pipeline parameters loaded from YAML configuration."""
        # Ensure taxonomy settings exist and enforce canonical 11 classes
        if "taxonomy" not in self:
            raise ValueError("Configuration missing required section: 'taxonomy'")

        num_classes = self.taxonomy.get("num_classes")
        if num_classes != 11:
            raise ValueError(f"Canonical taxonomy requires exactly 11 classes, got {num_classes}")

        class_names = self.taxonomy.get("class_names", [])
        if len(class_names) != 11:
            raise ValueError(f"Canonical class_names list must contain 11 items, got {len(class_names)}")

        # Enforce spatial dimension alignment with backbone patch requirements
        if "spatial" in self:
            patch_size = self.spatial.get("patch_size", 14)
            width = self.spatial.get("input_width")
            height = self.spatial.get("input_height")

            if patch_size > 1:
                aligned_w = int(((width) // patch_size) * patch_size)
                aligned_h = int(((height) // patch_size) * patch_size)

                if aligned_w != width or aligned_h != height:
                    print(
                        f"[Config Warning] Spatial dimensions ({width}x{height}) adjusted "
                        f"to align with patch size {patch_size} -> ({aligned_w}x{aligned_h})"
                    )
                    self.spatial.input_width = aligned_w
                    self.spatial.input_height = aligned_h

    def to_dict(self) -> Dict[str, Any]:
        """Convert ConfigDict back to standard python dictionary."""
        res = {}
        for k, v in self.items():
            if isinstance(v, ConfigDict):
                res[k] = v.to_dict()
            else:
                res[k] = v
        return res


def get_default_config_path() -> Path:
    """Locate the default configuration YAML file."""
    package_dir = Path(__file__).resolve().parent
    repo_dir = package_dir.parent
    default_yaml = repo_dir / "configs" / "default_config.yaml"
    if default_yaml.exists():
        return default_yaml
    raise FileNotFoundError(f"Default configuration file not found at {default_yaml}")


def load_config(config_path_or_dict: Optional[Union[str, Path, Dict[str, Any]]] = None) -> Config:
    """
    Load configuration from YAML file path or dictionary.
    
    Args:
        config_path_or_dict: File path to YAML configuration or config dictionary.
                             If None, loads default_config.yaml.
    Returns:
        Config object.
    """
    if config_path_or_dict is None:
        config_path = get_default_config_path()
        with open(config_path, "r") as f:
            data = yaml.safe_load(f)
    elif isinstance(config_path_or_dict, (str, Path)):
        config_path = Path(config_path_or_dict)
        if not config_path.exists():
            # Try looking relative to repo root
            package_dir = Path(__file__).resolve().parent
            repo_dir = package_dir.parent
            alt_path = repo_dir / config_path
            if alt_path.exists():
                config_path = alt_path
            else:
                raise FileNotFoundError(f"Configuration file not found: {config_path_or_dict}")
        with open(config_path, "r") as f:
            data = yaml.safe_load(f)
    elif isinstance(config_path_or_dict, dict):
        data = config_path_or_dict
    else:
        raise TypeError(f"Invalid config source type: {type(config_path_or_dict)}")

    return Config(data)
