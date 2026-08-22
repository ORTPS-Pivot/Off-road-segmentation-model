import pytest
import torch
import torch.nn.functional as F

from offroad_segmentation.model import SegmentationHeadConvNeXt
from offroad_segmentation.taxonomy import N_CLASSES


@pytest.mark.parametrize("batch_size", [1, 2, 4])
@pytest.mark.parametrize("h_img, w_img", [(270, 476), (182, 336), (224, 224)])
def test_spatial_tensor_shape_invariants(batch_size, h_img, w_img):
    """
    Assert tensor shape invariants across patch token extraction, 2D feature map reshaping,
    classification heads, and bilinear logit interpolation stages.
    """
    patch_size = 14
    tokenH = h_img // patch_size
    tokenW = w_img // patch_size
    num_tokens = tokenH * tokenW
    embed_dim = 384  # DINOv2 ViT-S/14 embedding dimension

    # 1. Synthetic Patch Tokens Extraction Stage
    tokens = torch.randn(batch_size, num_tokens, embed_dim)
    assert tokens.shape == (batch_size, num_tokens, embed_dim), (
        f"Patch tokens shape mismatch. Expected ({batch_size}, {num_tokens}, {embed_dim}), got {tokens.shape}"
    )

    # 2. Reshaping Stage to 2D Feature Map (B, C, tokenH, tokenW)
    reshaped = tokens.reshape(batch_size, tokenH, tokenW, embed_dim).permute(0, 3, 1, 2)
    assert reshaped.shape == (batch_size, embed_dim, tokenH, tokenW), (
        f"Reshaped 2D feature map shape mismatch. Expected ({batch_size}, {embed_dim}, {tokenH}, {tokenW}), got {reshaped.shape}"
    )

    # 3. ConvNeXt Segmentation Head Classifier Pass
    head = SegmentationHeadConvNeXt(
        in_channels=embed_dim,
        out_channels=N_CLASSES,
        tokenW=tokenW,
        tokenH=tokenH
    )
    logits = head(tokens)
    assert logits.shape == (batch_size, N_CLASSES, tokenH, tokenW), (
        f"Segmentation head logits shape mismatch. Expected ({batch_size}, {N_CLASSES}, {tokenH}, {tokenW}), got {logits.shape}"
    )

    # 4. Bilinear Logit Interpolation Stage
    interpolated = F.interpolate(
        logits,
        size=(h_img, w_img),
        mode="bilinear",
        align_corners=False
    )
    assert interpolated.shape == (batch_size, N_CLASSES, h_img, w_img), (
        f"Interpolated logits shape mismatch. Expected ({batch_size}, {N_CLASSES}, {h_img}, {w_img}), got {interpolated.shape}"
    )

    # Argmax prediction mask shape invariant
    pred_masks = torch.argmax(interpolated, dim=1)
    assert pred_masks.shape == (batch_size, h_img, w_img), (
        f"Predicted mask shape mismatch. Expected ({batch_size}, {h_img}, {w_img}), got {pred_masks.shape}"
    )


def test_invalid_token_count_assertion():
    """Verify that reshaping fails with explicit error if token count does not match tokenH * tokenW."""
    head = SegmentationHeadConvNeXt(in_channels=384, out_channels=11, tokenW=10, tokenH=10)
    # 10 * 10 = 100 tokens expected, pass 50 tokens
    invalid_tokens = torch.randn(1, 50, 384)

    with pytest.raises(RuntimeError):
        _ = head(invalid_tokens)
