import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class PatchCoreModel(nn.Module):
    def __init__(self, backbone='resnet18'):
        super().__init__()
        self.backbone_name = backbone

        if backbone == 'resnet18':
            # FIX: Use non-deprecated weights API (replaces pretrained=True)
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

            # Freeze all backbone weights — no gradients needed
            for param in self.backbone.parameters():
                param.requires_grad = False

            self.features = {}

            # Register hooks to capture intermediate feature maps
            def get_features(name):
                def hook(model, input, output):
                    self.features[name] = output
                return hook

            self.backbone.layer2.register_forward_hook(get_features('layer2'))
            self.backbone.layer3.register_forward_hook(get_features('layer3'))

        elif backbone == 'dinov2':
            self.backbone = torch.hub.load(
                'facebookresearch/dinov2', 'dinov2_vits14', pretrained=True
            )
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, x):
        if self.backbone_name == 'resnet18':
            # Forward pass triggers the registered hooks
            _ = self.backbone(x)

            layer2_feat = self.features['layer2']  # (B, 128, H2, W2)
            layer3_feat = self.features['layer3']  # (B, 256, H3, W3)

            # Upsample layer3 to match layer2 spatial resolution
            layer3_feat_resized = F.interpolate(
                layer3_feat,
                size=layer2_feat.shape[2:],
                mode='bilinear',
                align_corners=False
            )

            # FIX BUG #1: L2-normalize each layer independently before concatenation.
            # This is the mathematically correct PatchCore multi-scale fusion strategy.
            # The previous approach (0.5 * layer3) distorted Euclidean distances because
            # cdist is not scale-invariant — scaled dimensions contribute less variance.
            layer2_norm = F.normalize(layer2_feat, p=2, dim=1)  # (B, 128, H2, W2)
            layer3_norm = F.normalize(layer3_feat_resized, p=2, dim=1)  # (B, 256, H2, W2)

            fused_features = torch.cat([layer2_norm, layer3_norm], dim=1)  # (B, 384, H2, W2)

            B, C, H, W = fused_features.shape

            # Convert spatial feature map to patch embeddings: (B*H*W, C)
            patch_features = fused_features.permute(0, 2, 3, 1).reshape(-1, C)

            return patch_features, (H, W)

        elif self.backbone_name == 'dinov2':
            ret = self.backbone(x, is_training=False)
            tokens = ret['x_norm_patchtokens']
            B, N, C = tokens.shape
            H = W = int(N ** 0.5)
            patch_features = tokens.reshape(-1, C)
            return patch_features, (H, W)
