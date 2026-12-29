"""Transfer a patch projection to a denser grid and keep edge candidates."""

import torch
from torch import nn

from milestone02.train import prepare_images
from milestone03.training import HotspotScenes


def patch_products(config, first=0, size=16):
    """Sum outer products over 16 spectra. All three input channels are identical."""
    scenes = HotspotScenes(config | {"samples_per_epoch": first + 16}, epoch=0)
    products = torch.zeros(size**2, size**2, dtype=torch.float64)
    for index in range(first, first + 16):
        image, _ = scenes[index]
        inputs = prepare_images(torch.as_tensor(image[None]), 512, "cpu")
        # Center the old kernel on the new cells, including those at the edges.
        pixels = nn.functional.unfold(
            inputs[:, :1], size, padding=size // 4, stride=size // 2
        )[0]
        pixels = pixels.double()
        products += pixels @ pixels.T
    return products


def fitted_kernel(weights, products, strength=1e-4):
    """Approximate each filter with a kernel half as wide at its center."""
    size = weights.shape[-1]
    pad = size // 4
    center = torch.arange(size**2).reshape(size, size)[pad:-pad, pad:-pad].flatten()
    cross = products[center]
    gram = cross[:, center]
    # Fit one linear map from the central pixels to the whole patch.
    ridge = strength * gram.diagonal().mean()
    transfer = torch.linalg.solve(
        gram + ridge * torch.eye(len(center), dtype=gram.dtype), cross
    )
    small = weights.flatten(2) @ transfer.T.to(weights)
    return small.unflatten(2, (size // 2, size // 2))


def patch_projection(model):
    return model.backbone[0].encoder.encoder.embeddings.patch_embeddings.projection


def dense_grid(model, kernel=None, *, stride=8, zero_border=False):
    """Halve stride. Optionally replace the kernel or zero-pad it for a control."""
    encoder = model.backbone[0].encoder
    embeddings = encoder.encoder.embeddings
    patches = embeddings.patch_embeddings
    conv = patches.projection
    # RF-DETR uses patch_size for the position grid and window reshapes.
    encoder.patch_size = embeddings.patch_size = embeddings.config.patch_size = stride
    pad = (conv.kernel_size[0] - stride) // 2
    with torch.no_grad():
        if kernel is not None and not zero_border:
            patches.projection = nn.Conv2d(
                conv.in_channels,
                conv.out_channels,
                kernel_size=stride,
                stride=stride,
                device=conv.weight.device,
                dtype=conv.weight.dtype,
            )
            patches.projection.weight.copy_(kernel)
            patches.projection.bias.copy_(conv.bias)
        else:
            conv.stride = (stride, stride)
            conv.padding = (pad, pad)
            if zero_border:
                conv.weight.copy_(nn.functional.pad(kernel, (pad,) * 4))


def grid_priors(memory, mask, shapes, unsigmoid=False):
    """Single-scale RF-DETR priors, retaining every unpadded cell center."""
    if unsigmoid or len(shapes) != 1:
        raise ValueError("M04 uses one grid of normalized box references")
    height, width = shapes[0]
    valid = ~mask.reshape(-1, height, width)
    size = torch.stack((valid[:, 0, :].sum(1), valid[:, :, 0].sum(1)), dim=-1)
    y, x = torch.meshgrid(
        torch.arange(height, device=memory.device),
        torch.arange(width, device=memory.device),
        indexing="ij",
    )
    cells = torch.stack((x, y), dim=-1).reshape(1, -1, 2)
    xy = (cells + 0.5) / size[:, None].clamp_min(1)
    priors = torch.cat((xy, torch.full_like(xy, 0.05)), dim=-1).to(memory)
    return memory.masked_fill(mask[..., None], 0), priors.masked_fill(
        mask[..., None], 0
    )
