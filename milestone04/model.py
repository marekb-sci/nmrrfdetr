"""One or four ranked localization candidates per token on a shared grid."""

import torch
from torch import nn

from milestone02.model import build, load_resized_weights
from milestone03.model import ParallelProposals
from milestone04.encoder import enlarge_encoder
from milestone04.patches import (
    dense_grid,
    fitted_kernel,
    grid_priors,
    patch_products,
    patch_projection,
)


class GridProposals(ParallelProposals):
    """Reuse the M03B ranking and decoder, changing only the priors and slot features."""

    proposal_inputs = staticmethod(grid_priors)

    def __init__(self, base, config):
        super().__init__(
            base, config["initial_offsets_px"], config["extra_slot_logit_bias"]
        )
        self.gru = None
        if config["gru_hidden"]:
            hidden = config["gru_hidden"]
            self.gru = nn.GRUCell(256, hidden)
            self.readout = nn.Linear(hidden, 256)
            nn.init.zeros_(self.readout.weight)
            nn.init.zeros_(self.readout.bias)

    def slot_features(self, tokens):
        features = super().slot_features(tokens)
        if self.gru is None:
            return features

        # Each (spectrum, token) has a separate state. Only slots share history.
        state = None
        outputs = []
        for feature in features:
            state = self.gru(feature.flatten(0, 1), state)
            outputs.append(feature + self.readout(state).reshape_as(feature))
        return outputs


def keep_first_slot(model):
    """Keep the original projection and classifier, including their learned weights."""
    head = model.transformer
    head.base.enc_output = head.base.enc_output[:1]
    head.base.enc_out_class_embed = head.base.enc_out_class_embed[:1]
    head.slots = 1
    head.offsets = head.offsets[:1].clone()


def refine_grid(model, config, *, fit):
    """Keep the original filter for overlap or approximate it on the middle half."""
    stride = config["stride_px"]
    kernel = None
    if config["patch_size_px"] == stride:
        original = patch_projection(model).weight.detach().cpu()
        if fit:
            products = patch_products(config, size=original.shape[-1])
            kernel = fitted_kernel(original, products, config["transfer_ridge"])
        else:
            # A saved checkpoint supplies the values. Only the shape matters.
            kernel = original[:, :, :stride, :stride]
    dense_grid(model, kernel, stride=stride)


def build_detector(config, initial_weights=None):
    """Expand M02 or continue M04C. Evaluation only needs the saved model's shapes."""
    device = config["device"]
    model, criterion, settings = build(
        "A",
        device,
        config["resolution"],
        config["queries"],
        keypoint_loss_weight=config["keypoint_loss_weight"],
    )
    continuation = config.get("init_variant") == "M04C"
    if initial_weights is not None and not continuation:
        load_resized_weights(model, initial_weights)
    # Load the whole parent strictly before dropping any modules. Reloading a
    # trained M04K checkpoint builds just the one saved slot from the start.
    source = config
    if continuation and initial_weights is not None:
        offsets = initial_weights["transformer.offsets"] * config["resolution"]
        source = config | {"initial_offsets_px": offsets.tolist()}
    model.transformer = GridProposals(model.transformer, source)

    if continuation:
        # M04C already has four slots per token and a learned 8 px patch kernel.
        refine_grid(model, {"patch_size_px": 8, "stride_px": 8}, fit=False)
        if initial_weights is not None:
            model.load_state_dict(initial_weights)
            if config["slots_per_token"] == 1:
                keep_first_slot(model)
        if config["stride_px"] == 4:
            refine_grid(model, config, fit=initial_weights is not None)
    elif config["stride_px"] == 8:
        refine_grid(model, config, fit=initial_weights is not None)
    if config["encoder_width"] == 768:
        enlarge_encoder(model, depth=config["encoder_depth"])

    encoder = model.backbone[0].encoder.encoder
    if config.get("activation_checkpointing"):
        encoder.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    # The RF-DETR constructor describes the original Nano. Save the actual changes.
    settings.update(
        patch_size=config["patch_size_px"],
        stride_px=config["stride_px"],
        encoder_width=encoder.config.hidden_size,
        encoder_depth=encoder.config.num_hidden_layers,
        encoder_heads=encoder.config.num_attention_heads,
        window_block_indexes=encoder.config.window_block_indexes,
        out_feature_indexes=[
            int(s.removeprefix("stage")) for s in encoder.config.out_features
        ],
        gru_hidden=config["gru_hidden"],
        slots_per_token=config["slots_per_token"],
        activation_checkpointing=bool(config.get("activation_checkpointing")),
    )
    return model.to(device), criterion, settings


def load_detector(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["settings"] | {
        "device": device,
        "checkpoint_epoch": checkpoint["epoch"],
    }
    model, _, _ = build_detector(config)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), config
