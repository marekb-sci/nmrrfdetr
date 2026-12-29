"""Head A continuation and parallel proposals on RF-DETR Nano's single feature map."""

from copy import deepcopy

import torch
from torch import nn

from milestone02.model import build, load_resized_weights
from milestone02.realistic_density import CROP_SIZE


class RandomContentAssignment:
    """Permute content at the decoder entrance, after localization is complete."""

    def __init__(self, seed):
        # A separate stream leaves the data loader and dropout RNGs alone.
        self.train_rng = torch.Generator().manual_seed(seed)
        self.eval_seed = seed + 1

    def __call__(self, decoder, args, kwargs):
        content, memory = args
        batch, queries = content.shape[:2]
        rng = self.train_rng
        if not decoder.training:
            rng = torch.Generator().manual_seed(self.eval_seed)
        order = torch.stack(
            [torch.randperm(queries, generator=rng) for _ in range(batch)]
        ).to(content.device)
        rows = torch.arange(batch, device=content.device)[:, None]
        # GroupPose derives six keypoint embeddings from each content query.
        # Their spatial references and the refined boxes stay in rank order.
        kwargs["tgt_keypoints"] = kwargs["tgt_keypoints"][rows, order]
        return (content[rows, order], memory), kwargs


def refine_boxes(prior, delta):
    """RF-DETR's box reparameterization, in fractions of the image."""
    center = prior[..., :2] + delta[..., :2] * prior[..., 2:]
    size = prior[..., 2:] * delta[..., 2:].exp()
    return torch.cat((center, size), dim=-1)


def first_ranks(token_ids, num_tokens):
    """Map each top-Q winner to the highest-scoring winner from its token."""
    batch, queries = token_ids.shape
    ranks = torch.arange(queries, device=token_ids.device).expand_as(token_ids)
    first = token_ids.new_full((batch, num_tokens), queries)
    first.scatter_reduce_(1, token_ids, ranks, reduce="amin")
    return first.gather(1, token_ids)


class ParallelProposals(nn.Module):
    """Change first-stage selection only. Decoder attention still sees 32 × 32 tokens."""

    def __init__(
        self,
        base,
        offsets_px,
        logit_bias,
        *,
        shared_localization=False,
        shared_projection=False,
    ):
        super().__init__()
        if not base.bbox_reparam or base.group_detr != 1 or base.num_registers:
            raise ValueError("This experiment uses the single-group Nano box decoder")
        self.base = base
        self.slots = len(offsets_px)
        self.shared_localization = shared_localization
        self.shared_projection = shared_projection
        if shared_projection and not shared_localization:
            raise ValueError("M03F shares localization as well as the projection")
        if shared_localization and any(offset != [0, 0] for offset in offsets_px):
            raise ValueError("Shared localization needs zero offsets for every slot")
        # All variants initialize the four classifiers exactly as in M03B.
        for _ in offsets_px[1:]:
            if not shared_projection:
                base.enc_output.append(deepcopy(base.enc_output[0]))
            classifier = deepcopy(base.enc_out_class_embed[0])
            with torch.no_grad():
                classifier.bias.add_(logit_bias)
                classifier.weight.add_(0.001 * torch.randn_like(classifier.weight))
            base.enc_out_class_embed.append(classifier)
        self.register_buffer("offsets", torch.tensor(offsets_px).float() / CROP_SIZE)

    @property
    def enc_out_class_embed(self):
        # LWDETR checks for the encoder head even when we return selected logits.
        return self.base.enc_out_class_embed

    def slot_features(self, tokens):
        base = self.base
        return [base.enc_output_norm[0](layer(tokens)) for layer in base.enc_output]

    def select(self, tokens, priors):
        base = self.base
        features = self.slot_features(tokens)
        # In M03F the four classifiers read the same tensor, projected once.
        logits = [
            classifier(features[0] if self.shared_projection else features[i])
            for i, classifier in enumerate(self.enc_out_class_embed)
        ]

        # Flatten in token-major order. All slots compete for the same query budget.
        logits = torch.stack(logits, dim=2).flatten(1, 2)
        selected = logits.max(-1).values.topk(base.num_queries, dim=1).indices
        self.token_ids = selected // self.slots
        self.slot_ids = selected % self.slots
        batch = torch.arange(len(tokens), device=tokens.device)[:, None]
        if self.shared_localization:
            # Only the original projection supplies geometry, even if a
            # different slot has the highest score.
            chosen = features[0][batch, self.token_ids]
        else:
            chosen = torch.stack(features, dim=2).flatten(1, 2)[batch, selected]
        boxes = refine_boxes(
            priors[batch, self.token_ids], base.enc_out_bbox_embed[0](chosen)
        )
        xy = boxes[..., :2] + self.offsets[self.slot_ids]
        # Return the selected logits themselves so the encoder loss trains each scorer.
        return chosen, torch.cat((xy, boxes[..., 2:]), dim=-1), logits[batch, selected]

    @staticmethod
    def proposal_inputs(memory, mask, shapes):
        from rfdetr.models.transformer import gen_encoder_output_proposals

        return gen_encoder_output_proposals(memory, mask, shapes, unsigmoid=False)

    def forward(
        self, srcs, masks, pos_embeds, refpoint_embed, query_feat, cross_attn_srcs=None
    ):
        """Single-scale GroupPose path from the pinned RF-DETR Transformer.forward."""
        if len(srcs) != 1 or cross_attn_srcs is not None:
            raise ValueError("Parallel proposals expect one shared feature map")
        base = self.base
        memory = srcs[0].flatten(2).transpose(1, 2).contiguous()
        mask = masks[0].flatten(1)
        shapes = [tuple(srcs[0].shape[-2:])]
        tokens, priors = self.proposal_inputs(memory, mask, shapes)
        features, boxes, logits = self.select(tokens, priors)

        # Keep the native encoder keypoint supervision and detached decoder references.
        kp_memory = base.keypoint_query_initializer_enc(features)
        delta = base.enc_out_keypoint_embed[0](kp_memory)
        delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
        xy = boxes[..., None, :2] + delta[..., :2] * boxes[..., None, 2:]
        keypoints = torch.cat((xy, delta[..., 2:]), dim=-1)
        queries = query_feat.unsqueeze(0).expand(len(memory), -1, -1).contiguous()
        if self.shared_localization:
            # A separate learned box adjustment per rank would break the tie.
            refpoint_embed = refpoint_embed[first_ranks(self.token_ids, memory.size(1))]
        hs, refs, kp_hs = base.decoder(
            queries,
            memory,
            memory_key_padding_mask=mask,
            pos=pos_embeds[0].flatten(2).transpose(1, 2).contiguous(),
            refpoints_unsigmoid=refine_boxes(boxes.detach(), refpoint_embed),
            level_start_index=torch.zeros(1, device=memory.device, dtype=torch.long),
            spatial_shapes=torch.tensor(shapes, device=memory.device),
            spatial_shapes_hw=shapes,
            valid_ratios=base.get_valid_ratio(masks[0])[:, None].to(memory.dtype),
            tgt_keypoints=base.keypoint_query_initializer(queries),
            init_kp_ref_xy=xy.detach(),
        )[:3]
        return hs, refs, features, boxes, kp_hs, keypoints, kp_memory, logits


def build_detector(config, initial_weights=None):
    """Transfer A-single before adding slots. Saved M03 weights load directly afterwards."""
    model, criterion, model_config = build(
        "A",
        config["device"],
        CROP_SIZE,
        config["queries"],
        keypoint_loss_weight=config["keypoint_loss_weight"],
    )
    if initial_weights is not None:
        load_resized_weights(model, initial_weights)
    if "random_content_seed" in config:
        model.content_assignment = RandomContentAssignment(
            config["random_content_seed"]
        )
        model.transformer.decoder.register_forward_pre_hook(
            model.content_assignment, with_kwargs=True
        )
    if config["slots_per_token"] == 4:
        model.transformer = ParallelProposals(
            model.transformer,
            config["initial_offsets_px"],
            config["extra_slot_logit_bias"],
            shared_localization=config.get("shared_localization", False),
            shared_projection=config.get("shared_projection", False),
        ).to(config["device"])
    return model, criterion, model_config


def load_detector(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["settings"] | {"device": device}
    model, _, _ = build_detector(config)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), config
