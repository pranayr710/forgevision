import torch
import torch.nn as nn
import torchvision.models as models

class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        weights = models.Wide_ResNet50_2_Weights.IMAGENET1K_V1
        self.backbone = models.wide_resnet50_2(weights=weights)
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        self.features = []
        def hook_fn(module, input, output):
            self.features.append(output)
        self.backbone.layer1.register_forward_hook(hook_fn)
        self.backbone.layer2.register_forward_hook(hook_fn)
        self.backbone.layer3.register_forward_hook(hook_fn)

    def forward(self, x):
        self.features = []
        with torch.no_grad():
            _ = self.backbone(x)
        
        l1, l2, l3 = self.features
        pool = nn.AvgPool2d(3, stride=1, padding=1)
        l1 = pool(l1)
        l2 = pool(l2)
        l3 = pool(l3)
        
        l2 = nn.functional.interpolate(l2, size=l1.shape[2:], mode='bilinear', align_corners=False)
        l3 = nn.functional.interpolate(l3, size=l1.shape[2:], mode='bilinear', align_corners=False)
        
        return torch.cat([l1, l2, l3], dim=1)
