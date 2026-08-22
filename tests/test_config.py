import pytest
import tempfile
import yaml
from pathlib import Path
from offroad_perception.config import load_config, Config, get_default_config_path


def test_load_default_config():
    config = load_config()
    assert isinstance(config, Config)
    assert config.taxonomy.num_classes == 11
    assert len(config.taxonomy.class_names) == 11
    assert config.spatial.patch_size == 14


def test_spatial_dimension_alignment():
    # Pass unaligned dimensions (e.g. 500 x 300) with patch size 14
    custom_dict = {
        "dataset": {
            "train_dir": "train",
            "val_dir": "val",
            "test_dir": "test",
        },
        "taxonomy": {
            "num_classes": 11,
            "class_names": [f"Class_{i}" for i in range(11)],
        },
        "spatial": {
            "input_width": 500,
            "input_height": 300,
            "patch_size": 14,
        },
        "model": {"arch": "dinov2_convnext"},
        "training": {"batch_size": 2, "epochs": 1, "learning_rate": 0.0001},
        "output": {"output_dir": "out"}
    }
    config = load_config(custom_dict)
    # 500 // 14 * 14 = 490
    # 300 // 14 * 14 = 294
    assert config.spatial.input_width == 490
    assert config.spatial.input_height == 294


def test_invalid_taxonomy_num_classes():
    custom_dict = {
        "dataset": {"train_dir": "train", "val_dir": "val", "test_dir": "test"},
        "taxonomy": {
            "num_classes": 10,  # Invalid (must be 11)
            "class_names": [f"Class_{i}" for i in range(10)],
        },
    }
    with pytest.raises(ValueError, match="Canonical taxonomy requires exactly 11 classes"):
        load_config(custom_dict)


def test_load_from_yaml_file():
    custom_data = {
        "dataset": {"train_dir": "train", "val_dir": "val", "test_dir": "test"},
        "taxonomy": {
            "num_classes": 11,
            "class_names": [f"Class_{i}" for i in range(11)],
        },
        "spatial": {"input_width": 280, "input_height": 140, "patch_size": 14},
        "model": {"arch": "dinov2_convnext"},
        "training": {"batch_size": 2, "epochs": 1, "learning_rate": 0.0001},
        "output": {"output_dir": "out"}
    }
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.dump(custom_data, f)
        temp_path = f.name

    config = load_config(temp_path)
    assert config.spatial.input_width == 280
    assert config.spatial.input_height == 140
    Path(temp_path).unlink()
