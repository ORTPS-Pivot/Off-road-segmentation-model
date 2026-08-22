import torch
from offroad_perception.models import SegmentationHeadConvNeXt, build_deeplabv3_model, build_model
from offroad_perception.config import load_config


def test_segmentation_head_convnext():
    batch_size = 2
    embed_dim = 384
    token_w = 34
    token_h = 19
    out_channels = 11

    model = SegmentationHeadConvNeXt(
        in_channels=embed_dim,
        out_channels=out_channels,
        tokenW=token_w,
        tokenH=token_h
    )

    dummy_tokens = torch.randn(batch_size, token_w * token_h, embed_dim)
    logits = model(dummy_tokens)

    assert logits.shape == (batch_size, out_channels, token_h, token_w)


def test_deeplabv3_model():
    config = load_config("configs/deeplabv3_config.yaml")
    model = build_deeplabv3_model(config)
    model.eval()

    dummy_img = torch.randn(1, 3, 224, 224)
    output = model(dummy_img)["out"]

    assert output.shape == (1, 11, 224, 224)
