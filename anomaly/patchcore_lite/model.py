import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class PatchCoreModel(nn.Module):
    def __init__(self, backbone='resnet18'):
        super().__init__()
        self.backbone_name = backbone
        
        if backbone == 'resnet18':
            # Load pretrained ResNet18
            self.backbone = models.resnet18(pretrained=True)
            
            # Freeze all weights
            for param in self.backbone.parameters():
                param.requires_grad = False
                
            self.features = {}
            
            # Register hooks to extract intermediate features
            def get_features(name):
                def hook(model, input, output):
                    self.features[name] = output
                return hook
                
            self.backbone.layer2.register_forward_hook(get_features('layer2'))
            self.backbone.layer3.register_forward_hook(get_features('layer3'))
            
        elif backbone == 'dinov2':
            self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', pretrained=True)
            for param in self.backbone.parameters():
                param.requires_grad = False
        
    def forward(self, x):
        if self.backbone_name == 'resnet18':
            # We don't care about the final classification output,
            # but running forward triggers the hooks.
            _ = self.backbone(x)
            
            layer2_feat = self.features['layer2'] # (B, 128, H2, W2)
            layer3_feat = self.features['layer3'] # (B, 256, H3, W3)
            
            # Resize layer3 features to match layer2 spatial dimensions
            layer3_feat_resized = F.interpolate(
                layer3_feat, 
                size=layer2_feat.shape[2:], 
                mode='bilinear', 
                align_corners=False
            )
            
            # [FIX] Balanced Multi-Layer Feature Fusion
            # Concatenate features along channel dimension, scaling layer3 by 0.5
            fused_features = torch.cat([layer2_feat, 0.5 * layer3_feat_resized], dim=1) # (B, 128+256, H2, W2)
            
            B, C, H, W = fused_features.shape
            
            # Convert to patch embeddings
            # Reshape to (B * H * W, C)
            patch_features = fused_features.permute(0, 2, 3, 1).reshape(-1, C)
            
            return patch_features, (H, W)
            
        elif self.backbone_name == 'dinov2':
            ret = self.backbone(x, is_training=False)
            tokens = ret['x_norm_patchtokens']
            B, N, C = tokens.shape
            H = W = int(N ** 0.5)
            patch_features = tokens.reshape(-1, C)
            return patch_features, (H, W)
