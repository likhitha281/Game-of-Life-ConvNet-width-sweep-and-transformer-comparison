import torch.nn as nn


class LifeConvNet(nn.Module):
    """3x3 circular conv -> ReLU -> (1x1 conv -> ReLU) x hidden_layers -> 1x1 conv (logit).

    The rule only needs a 3x3 neighborhood, so one 3x3 layer is enough receptive field;
    the 1x1 layers do the per-cell nonlinear decision. `width` = number of channels.
    Outputs logits for "cell is alive next step".
    """

    def __init__(self, width=8, hidden_layers=1):
        super().__init__()
        layers = [nn.Conv2d(1, width, 3, padding=1, padding_mode="circular"), nn.ReLU()]
        for _ in range(hidden_layers):
            layers += [nn.Conv2d(width, width, 1), nn.ReLU()]
        layers += [nn.Conv2d(width, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
