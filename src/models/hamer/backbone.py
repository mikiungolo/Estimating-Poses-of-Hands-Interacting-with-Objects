"""
ViT Backbone for HaMeR (based on timm/vit_base_patch16_224).
Feature extractor for hand-centered crops.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import timm


class ViTBackbone(nn.Module):
    """
    Wrapper ViT backbone for HaMeR.
    Extracts spatial feature maps from hand-centered RGB crops.
    """

    def __init__(
        self,
        model_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
        freeze: bool = False,
        out_indices: tuple[int, ...] = (11,),
    ):
        super().__init__()
        self.model_name = model_name
        self.out_indices = out_indices

        # Use timm.create_model for proper pretrained loading
        self.vit = timm.create_model(model_name, pretrained=pretrained, num_classes=0)

        if freeze:
            for param in self.vit.parameters():
                param.requires_grad = False

        self.embed_dim = self.vit.embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) - hand-centered crops
        Returns:
            feature_maps: (B, embed_dim, H/16, W/16)
        """
        # Use timm's forward_features to get patch tokens (without CLS)
        # Returns (B, num_patches, embed_dim)
        features = self.vit.forward_features(x)

        # features is (B, num_patches + 1, embed_dim) with CLS token at index 0
        # Remove CLS token and reshape to spatial
        patch_tokens = features[:, 1:]  # (B, num_patches, embed_dim)
        B, N, C = patch_tokens.shape
        H = W = int(N ** 0.5)  # assumes square
        feature_maps = patch_tokens.transpose(1, 2).reshape(B, C, H, W)

        # Store for HaMeR forward
        self.last_feat_maps = feature_maps
        return feature_maps

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract global features (CLS token)."""
        features = self.vit.forward_features(x)
        cls_token = features[:, 0]  # (B, embed_dim)
        return cls_token


def create_vit_backbone(config) -> ViTBackbone:
    """Factory from config.

    pretrained=True loads timm ImageNet weights for the ViT backbone.
    `load_pretrained_weights()` is then called right after to overlay the official
    HaMeR checkpoint; any keys whose shape doesn't match (e.g. pos_embed token count)
    are skipped gracefully, so this never crashes.
    """
    return ViTBackbone(
        model_name=config.hamer.backbone,
        pretrained=True,
        freeze=config.hoi.freeze_backbone,
    )
