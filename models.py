import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torchvision.ops import SqueezeExcitation
import math

class ECA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        k = int(abs((math.log2(channels)+1)/2))
        k = k if k % 2 else k+1
        self.conv = nn.Conv1d(1, 1, k, padding=k//2, bias=False)
    def forward(self, x):
        a = self.conv(x.mean((2,3)).unsqueeze(1)).sigmoid().squeeze(1)
        return x * a[:,:,None,None]

class MixStyle(nn.Module):
    def __init__(self, p=.5, alpha=.1):
        super().__init__()
        self.p, self.alpha = p, alpha
    def forward(self, x):
        if not self.training or x.size(0)<2 or torch.rand(()).item() >= self.p:
            return x
        mu = x.mean((2,3), keepdim=True).detach()
        sig = (x.var((2,3), keepdim=True, unbiased=False)+1e-6).sqrt().detach()
        a = torch.distributions.Beta(self.alpha,self.alpha).sample((x.size(0),1,1,1)).to(x)
        idx = torch.randperm(x.size(0), device=x.device)
        return (x-mu)/sig*(a*sig+(1-a)*sig[idx])+a*mu+(1-a)*mu[idx]

def replace_se(module):
    for name, child in list(module.named_children()):
        if isinstance(child, SqueezeExcitation):
            setattr(module,name,ECA(child.fc1.in_channels))
        else:
            replace_se(child)

CONFIGS = {'M1':(False,False,False),'M2':(True,False,False),'M3':(False,True,False),'M4':(False,False,True),'M5':(True,True,True)}

def build_model(model_id, num_classes=4, pretrained=False):
    eca,mix,_ = CONFIGS[model_id]
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    if eca:
        replace_se(model.features)
    if mix:
        for i in (2,3):
            model.features[i] = nn.Sequential(model.features[i], MixStyle())
    model.classifier[1] = nn.Linear(model.classifier[1].in_features,num_classes)
    return model

class WeightedFocalLoss(nn.Module):
    def __init__(self, weights, gamma=2):
        super().__init__()
        self.register_buffer('weights',torch.as_tensor(weights,dtype=torch.float32))
        self.gamma = gamma
    def forward(self, logits, targets):
        ce = F.cross_entropy(logits.float(),targets,reduction='none')
        return (self.weights[targets]*(1-torch.exp(-ce))**self.gamma*ce).mean()
