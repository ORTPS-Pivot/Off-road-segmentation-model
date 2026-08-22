import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from offroad_perception.config import Config, load_config
from offroad_perception.trainer import Trainer
from offroad_perception.evaluator import Evaluator


def test_trainer_and_evaluator_pipeline():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        # Setup dataset directories
        train_dir = tmp_path / "train"
        val_dir = tmp_path / "val"
        test_dir = tmp_path / "test"

        for d in (train_dir, val_dir, test_dir):
            (d / "Color_Images").mkdir(parents=True)
            (d / "Segmentation").mkdir(parents=True)

            # Create 2 dummy samples per directory
            for i in range(2):
                img = Image.fromarray(np.ones((70, 140, 3), dtype=np.uint8) * 100)
                mask = Image.fromarray(np.array([[0, 100], [600, 10000]], dtype=np.uint16))

                img.save(d / "Color_Images" / f"sample_{i}.png")
                mask.save(d / "Segmentation" / f"sample_{i}.png")

        # Custom config for fast test run
        config_data = {
            "dataset": {
                "train_dir": str(train_dir),
                "val_dir": str(val_dir),
                "test_dir": str(test_dir),
            },
            "taxonomy": {
                "num_classes": 11,
                "class_names": [
                    "Background", "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes",
                    "Ground Clutter", "Flowers", "Logs", "Rocks", "Landscape", "Sky"
                ],
                "raw_value_map": {
                    0: 0, 100: 1, 200: 2, 300: 3, 500: 4, 550: 5,
                    600: 6, 700: 7, 800: 8, 7100: 9, 10000: 10
                },
                "color_palette": [[i * 20, i * 20, i * 20] for i in range(11)]
            },
            "spatial": {
                "input_width": 140,
                "input_height": 70,
                "patch_size": 14
            },
            "model": {
                "arch": "deeplabv3",  # Fast lightweight model for test
                "backbone": "deeplabv3_resnet50",
                "checkpoint_path": str(tmp_path / "model.pth")
            },
            "training": {
                "batch_size": 2,
                "epochs": 1,
                "learning_rate": 0.001,
                "optimizer": "AdamW",
                "use_amp": False,
                "num_workers": 0
            },
            "output": {
                "output_dir": str(tmp_path / "predictions"),
                "masks_dir": str(tmp_path / "predictions" / "masks"),
                "masks_color_dir": str(tmp_path / "predictions" / "masks_color"),
                "overlay_dir": str(tmp_path / "predictions" / "overlay"),
                "reports_dir": str(tmp_path / "train_stats")
            }
        }

        config = Config(config_data)

        # 1. Run Trainer
        trainer = Trainer(config)
        train_res = trainer.train()
        assert "train_loss" in train_res
        assert (tmp_path / "model.pth").exists()

        # 2. Run Evaluator
        evaluator = Evaluator(config, checkpoint_path=tmp_path / "model.pth")
        eval_res = evaluator.evaluate()
        assert "mean_iou" in eval_res
        assert (tmp_path / "predictions" / "masks" / "sample_0.png").exists()
        assert (tmp_path / "predictions" / "overlay" / "sample_0.png").exists()
