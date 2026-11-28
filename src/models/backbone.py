import torch
from torch import nn
from torch.nn import functional as F


def conv(cin, cout, k=1, stride=1, groups=1, activate=True):
    layers = [nn.Conv2d(cin, cout, k, stride, k//2, groups=groups, bias=False), nn.BatchNorm2d(cout)]
    if activate:
        layers.append(nn.ReLU(inplace=False))
    return nn.Sequential(*layers)


class EdgeBlock(nn.Module):
    """Mở rộng kênh -> DW 3x3 -> chiếu tuyến tính; skip khi cùng shape."""
    def __init__(self, cin, cout, stride, expansion):
        super().__init__()
        hidden = cin * expansion
        self.body = nn.Sequential(conv(cin, hidden), conv(hidden, hidden, 3, stride, hidden), conv(hidden, cout, activate=False))
        self.skip = stride == 1 and cin == cout
        self.act = nn.ReLU(inplace=False)

    def forward(self, x):
        y = self.body(x)
        return self.act(x + y if self.skip else y)


class FaceEdge(nn.Module):
    def __init__(self, cfg, embedding_dim=128):
        super().__init__()
        self.stem = conv(3, cfg['stem'], 3, 2)
        cin = cfg['stem']
        stages = []
        for cout, repeats, expansion in cfg['stages']:
            for i in range(repeats):
                stages.append(EdgeBlock(cin, cout, 2 if i == 0 else 1, expansion))
                cin = cout
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(cin, embedding_dim)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Conv2d): nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
        if isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def raw(self, x):
        return self.proj(self.pool(self.stages(self.stem(x))).flatten(1))

    def forward(self, x):
        return F.normalize(self.raw(x), dim=1)


class ExportGraph(nn.Module):
    """L2 thực hiện ngoài graph nhất quán ở mọi runtime; tránh quantize sqrt/div."""
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, x):
        return self.model.raw(x)


def model_stats(model, size):
    macs = 0
    def hook(m, inp, out):
        nonlocal macs
        if isinstance(m, nn.Conv2d):
            macs += out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, nn.Linear):
            macs += out.numel() * m.in_features
    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    try:
        with torch.inference_mode(): model(torch.zeros(1, 3, size, size))
    finally:
        for h in handles: h.remove()
    return sum(p.numel() for p in model.parameters()), macs
