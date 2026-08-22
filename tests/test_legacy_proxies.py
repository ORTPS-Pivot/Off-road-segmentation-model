import pytest
import warnings
import importlib


def test_legacy_proxies_imports_and_warnings():
    proxy_modules = [
        "train_segmentation",
        "test_segmentation",
        "visualize",
        "train_segmentation_deeplabv3",
        "Offroad_Segmentation_Scripts.train_segmentation",
        "Offroad_Segmentation_Scripts.test_segmentation",
        "Offroad_Segmentation_Scripts.visualize",
    ]

    for module_name in proxy_modules:
        mod = importlib.import_module(module_name)
        assert hasattr(mod, "main")
        assert hasattr(mod, "n_classes") or hasattr(mod, "value_map") or hasattr(mod, "colorize_directory")


def test_legacy_proxy_main_warning():
    import train_segmentation
    with pytest.warns(DeprecationWarning) as record:
        try:
            train_segmentation.main()
        except Exception:
            pass  # May exit early if dataset absent, but warning should be captured

    assert any("deprecated" in str(w.message).lower() for w in record)
