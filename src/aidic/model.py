import torch
import torch.nn as nn


class DisplacementNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 16,
        max_disp_px: float = 50.0,
        predict_strain: bool = False,
    ):
        super().__init__()
        b = base_channels
        self.base_channels = base_channels
        self.max_disp_px = max_disp_px
        self.predict_strain = predict_strain

        self.enc1 = self._conv_block(in_channels, b)
        self.down1 = self._conv_block(b, b * 2, stride=2)
        self.down2 = self._conv_block(b * 2, b * 4, stride=2)
        self.down3 = self._conv_block(b * 4, b * 8, stride=2)
        self.down4 = self._conv_block(b * 8, b * 8, stride=2)

        self.up4 = self._up_block(b * 8, b * 8)
        self.dec3 = self._conv_block(b * 8 + b * 8, b * 8)
        self.up3 = self._up_block(b * 8, b * 4)
        self.dec2 = self._conv_block(b * 4 + b * 4, b * 4)
        self.up2 = self._up_block(b * 4, b * 2)
        self.dec1 = self._conv_block(b * 2 + b * 2, b * 2)
        self.up1 = self._up_block(b * 2, b)
        self.dec0 = self._conv_block(b + b, b)

        self.out_conv = nn.Conv2d(b, 5 if predict_strain else 2, kernel_size=1)

    @staticmethod
    def _conv_block(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1),
            nn.GroupNorm(out_ch, out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    @staticmethod
    def _up_block(in_ch: int, out_ch: int) -> nn.ConvTranspose2d:
        return nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.enc1(x)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x4 = self.down4(x3)

        y3 = self.dec3(torch.cat([self.up4(x4), x3], dim=1))
        y2 = self.dec2(torch.cat([self.up3(y3), x2], dim=1))
        y1 = self.dec1(torch.cat([self.up2(y2), x1], dim=1))
        y0 = self.dec0(torch.cat([self.up1(y1), x0], dim=1))

        raw = self.out_conv(y0)
        if self.predict_strain:
            return self.max_disp_px * torch.tanh(raw[:, :2]), raw[:, 2:]
        return self.max_disp_px * torch.tanh(raw)


def load_checkpoint(checkpoint_path, device="auto") -> "DisplacementNet":
    """Load a checkpoint onto ``device`` (``"auto"`` = CUDA -> MPS -> CPU).

    Loads to CPU first and then moves the model, so a checkpoint trained on
    any backend (CUDA, MPS, CPU) loads on any other.
    """
    from aidic.device import get_device

    device = get_device(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = DisplacementNet(
        base_channels=checkpoint["base_channels"],
        max_disp_px=checkpoint["max_disp_px"],
        predict_strain=checkpoint.get("predict_strain", False),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device)


def displacement_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    smoothness_weight: float = 0.1,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    # valid (B, H, W), 1 = displacement defined: pixels inside an opened crack
    # gap have no material, so their target is meaningless and is excluded.
    if valid is None:
        data_term = torch.mean(torch.abs(pred - target))
    else:
        w = valid.unsqueeze(1).expand_as(pred)
        data_term = (torch.abs(pred - target) * w).sum() / w.sum().clamp_min(1.0)
    grad_y = torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :]).mean()
    grad_x = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1]).mean()
    smoothness_term = grad_y + grad_x
    return data_term + smoothness_weight * smoothness_term


def displacement_strain_loss(
    pred_disp: torch.Tensor,
    pred_strain: torch.Tensor,
    target_disp: torch.Tensor,
    target_strain: torch.Tensor,
    strain_weight: float = 1.0,
    smoothness_weight: float = 0.1,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    disp_term = displacement_loss(pred_disp, target_disp, smoothness_weight, valid=valid)
    if valid is None:
        strain_term = torch.mean(torch.abs(pred_strain - target_strain))
    else:
        w = valid.unsqueeze(1).expand_as(pred_strain)
        strain_term = (torch.abs(pred_strain - target_strain) * w).sum() / w.sum().clamp_min(1.0)
    return disp_term + strain_weight * strain_term
