"""Function-preserving transfer from M03B to the large M04D encoder."""

import torch
from torch import nn


def copy_wider(source, target):
    """Duplicate features and heads, with two independent copies of each linear map."""
    weights = {}
    for key, value in source.state_dict().items():
        if value.ndim == 4:  # patch convolution
            weights[key] = torch.cat([value, value], dim=0)
        elif value.ndim == 2 and value.shape[0] > 1:  # linear weights
            weights[key] = torch.block_diag(value, value)
        else:  # biases, norms, layer scales, class token and position table
            weights[key] = torch.cat([value, value], dim=-1)
    target.load_state_dict(weights)


def enlarge_encoder(model, *, depth=20):
    """Widen the checkpoint's 12 blocks and insert identity blocks in four stages."""
    from rfdetr.models.backbone.dinov2_with_windowed_attn import (
        WindowedDinov2WithRegistersBackbone,
        WindowedDinov2WithRegistersConfig,
    )

    if depth not in (12, 20):
        raise ValueError("Use depth 20 for M04D or 12 for the width-only probe")
    backbone = model.backbone[0]
    original = backbone.encoder.encoder
    stage_size = depth // 4
    # Each stage inherits three blocks. At depth 20 the two new blocks start
    # with zero residual scales. Extra global layers bring cost close to M04B.
    inherited = {}
    global_layers = {3, 8, 13} if depth == 20 else set()
    for index, block in enumerate(original.encoder.layer):
        destination = (index // 3) * stage_size + index % 3
        inherited[destination] = block
        if index not in original.config.window_block_indexes:
            global_layers.add(destination)
    config = WindowedDinov2WithRegistersConfig(
        hidden_size=768,
        num_attention_heads=12,
        num_hidden_layers=depth,
        num_windows=2,
        window_block_indexes=[i for i in range(depth) if i not in global_layers],
        out_features=[f"stage{i * stage_size}" for i in range(1, 5)],
        patch_size=16,
        image_size=512,
        num_register_tokens=0,
        layer_norm_eps=original.config.layer_norm_eps,
        return_dict=False,
    )
    config._attn_implementation = original.config._attn_implementation
    larger = WindowedDinov2WithRegistersBackbone(config)
    copy_wider(original.embeddings, larger.embeddings)
    copy_wider(original.layernorm, larger.layernorm)
    for index, block in enumerate(larger.encoder.layer):
        if index in inherited:
            copy_wider(inherited[index], block)
        else:
            nn.init.zeros_(block.layer_scale1.lambda1)
            nn.init.zeros_(block.layer_scale2.lambda1)
    backbone.encoder.encoder = larger
    backbone.encoder._out_feature_channels = [768] * 4

    # Sum to one to preserve the forward map. Give the copies different gradients.
    merge = backbone.projector.stages[0][0].cv1
    weights = merge.conv.weight.detach().unflatten(1, (4, 384))
    merge.conv = nn.Conv2d(4 * 768, 256, kernel_size=1, bias=False)
    with torch.no_grad():
        split = torch.cat([0.625 * weights, 0.375 * weights], dim=2)
        merge.conv.weight.copy_(split.flatten(1, 2))
