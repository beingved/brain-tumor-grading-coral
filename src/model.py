"""ConvNeXt-V2 backbone with a CORAL ordinal head (Cao et al., 2020)."""
import torch
import torch.nn as nn
import timm

class OrdinalConvNeXt(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        # ImageNet-pretrained ConvNeXt-V2 Base, used as a feature extractor (classifier removed)
        self.backbone = timm.create_model('convnextv2_base', pretrained=True, num_classes=0)
        
        # Heavy dropout before the head: the dataset is small relative to the backbone
        self.dropout = nn.Dropout(p=0.5)
        
        # CORAL head: K-1 binary logits that share weights, so predictions stay rank-consistent
        self.ordinal_head = nn.Linear(self.backbone.num_features, num_classes - 1)
        
    def forward(self, x):
        features = self.backbone(x)
        features = self.dropout(features) 
        logits = self.ordinal_head(features)
        return logits