"""Segmentation backbones.

All models emit **raw logits** — no sigmoid or softmax in the forward pass.  The
original Keras model ended in ``Conv2D(1, activation='sigmoid')`` while the loss and
every metric applied ``tf.math.sigmoid`` again; the double activation compressed all
predictions into ``[0.5, 0.73]``, which caps the achievable Dice and makes a 0.5
threshold meaningless.  Keeping activations out of the model and inside the loss
(``BCEWithLogits``) is also the numerically stable arrangement under mixed precision.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm_layer(kind: str, channels: int) -> nn.Module:
    if kind == "batch":
        return nn.BatchNorm2d(channels)
    if kind == "group":
        return nn.GroupNorm(num_groups=min(32, channels), num_channels=channels)
    if kind in {"none", "", None}:
        return nn.Identity()
    raise ValueError(f"Unknown norm: {kind!r}")


class ConvBlock(nn.Module):
    """Conv-Norm-ReLU twice, with optional dropout between the two convolutions.

    The notebook used bare ``Conv2D + ReLU`` with no normalisation; adding BatchNorm
    is what lets this network tolerate a learning rate above ~1e-4 on inputs whose
    channels (reflectance, NDVI, slope, elevation) have wildly different scales.
    """

    def __init__(self, in_ch: int, out_ch: int, norm: str = "batch", dropout: float = 0.0):
        super().__init__()
        bias = norm in {"none", "", None}
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=bias),
            _norm_layer(norm, out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=bias),
            _norm_layer(norm, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Up(nn.Module):
    """Upsample, concatenate the skip connection, then convolve.

    Skips are size-matched with ``F.pad`` so odd input sizes (e.g. a 125x125 crop of a
    scene) do not blow up at the concatenation, which is a common failure of
    hard-coded U-Nets.
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, norm: str, dropout: float, mode: str):
        super().__init__()
        if mode == "bilinear":
            self.up: nn.Module = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            merged = in_ch + skip_ch
        elif mode == "transpose":
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            merged = in_ch // 2 + skip_ch
        else:
            raise ValueError(f"Unknown upsample mode: {mode!r}")
        self.conv = ConvBlock(merged, out_ch, norm=norm, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        dy, dx = skip.shape[-2] - x.shape[-2], skip.shape[-1] - x.shape[-1]
        if dy or dx:
            x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """Classic U-Net, parameterised by width and depth.

    Defaults (``base_width=32, depth=4``) give ~7.8 M parameters, roughly 4x the
    notebook's 16-wide network, which is affordable on 128x128 patches and clearly
    better on thin landslide scars.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        base_width: int = 32,
        depth: int = 4,
        norm: str = "batch",
        dropout: float = 0.1,
        upsample: str = "transpose",
    ):
        super().__init__()
        if depth < 1:
            raise ValueError("model.unet.depth must be >= 1")
        widths = [base_width * 2**i for i in range(depth + 1)]

        self.stem = ConvBlock(in_channels, widths[0], norm=norm)
        self.downs = nn.ModuleList()
        for i in range(depth):
            # Dropout only in the two deepest stages: shallow, high-resolution
            # features are where fine landslide boundaries live.
            stage_dropout = dropout if i >= depth - 2 else 0.0
            self.downs.append(ConvBlock(widths[i], widths[i + 1], norm=norm, dropout=stage_dropout))
        self.pool = nn.MaxPool2d(2)

        self.ups = nn.ModuleList()
        for i in range(depth, 0, -1):
            stage_dropout = dropout if i >= depth - 1 else 0.0
            self.ups.append(
                Up(widths[i], widths[i - 1], widths[i - 1], norm, stage_dropout, upsample)
            )
        self.head = nn.Conv2d(widths[0], out_channels, kernel_size=1)
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.stem(x)]
        for down in self.downs:
            skips.append(down(self.pool(skips[-1])))
        out = skips[-1]
        for i, up in enumerate(self.ups):
            out = up(out, skips[-(i + 2)])
        return self.head(out)


def _init_weights(module: nn.Module) -> None:
    """He initialisation, matching the notebook's ``kernel_initializer='he_normal'``."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


# --------------------------------------------------------------------------- #
# ResNet-encoder U-Net
# --------------------------------------------------------------------------- #
def _inflate_conv(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    """Re-fit a pretrained 3-channel stem to ``in_channels`` bands.

    ImageNet weights are reused by tiling the RGB kernels across the new bands and
    rescaling by ``3 / in_channels`` so the layer's output statistics are preserved.
    That is far better than discarding the pretrained stem, which is what happens if
    you simply construct a fresh conv.
    """
    new = nn.Conv2d(
        in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,       # type: ignore[arg-type]
        stride=conv.stride,                 # type: ignore[arg-type]
        padding=conv.padding,               # type: ignore[arg-type]
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        weight = conv.weight.data                       # (out, 3, k, k)
        repeats = (in_channels + weight.shape[1] - 1) // weight.shape[1]
        tiled = weight.repeat(1, repeats, 1, 1)[:, :in_channels]
        new.weight.copy_(tiled * (weight.shape[1] / in_channels))
        if conv.bias is not None:
            new.bias.copy_(conv.bias.data)
    return new


class ResNetUNet(nn.Module):
    """U-Net with a torchvision ResNet encoder, adapted to N input bands."""

    _CHANNELS = {
        "resnet18": [64, 64, 128, 256, 512],
        "resnet34": [64, 64, 128, 256, 512],
        "resnet50": [64, 256, 512, 1024, 2048],
    }

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        encoder: str = "resnet34",
        pretrained: bool = True,
        decoder_width: int = 32,
        norm: str = "batch",
    ):
        super().__init__()
        try:
            from torchvision import models
        except ImportError as exc:  # pragma: no cover
            raise ImportError("model.arch='unet_resnet' requires torchvision") from exc
        if encoder not in self._CHANNELS:
            raise ValueError(f"Unsupported encoder {encoder!r}; choose from {list(self._CHANNELS)}")

        weights = "IMAGENET1K_V1" if pretrained else None
        backbone = getattr(models, encoder)(weights=weights)
        if in_channels != 3:
            backbone.conv1 = (
                _inflate_conv(backbone.conv1, in_channels)
                if pretrained
                else nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
            )

        self.layer0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # /2
        self.pool = backbone.maxpool
        self.layer1, self.layer2 = backbone.layer1, backbone.layer2               # /4, /8
        self.layer3, self.layer4 = backbone.layer3, backbone.layer4               # /16, /32

        enc = self._CHANNELS[encoder]
        widths = [decoder_width * 2**i for i in range(4)][::-1]  # e.g. 256,128,64,32
        self.up4 = Up(enc[4], enc[3], widths[0], norm, 0.0, "transpose")
        self.up3 = Up(widths[0], enc[2], widths[1], norm, 0.0, "transpose")
        self.up2 = Up(widths[1], enc[1], widths[2], norm, 0.0, "transpose")
        self.up1 = Up(widths[2], enc[0], widths[3], norm, 0.0, "transpose")
        # Encoder stem already halves the resolution, so one extra 2x is needed.
        self.final = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(widths[3], widths[3], norm=norm),
            nn.Conv2d(widths[3], out_channels, kernel_size=1),
        )

    def encoder_parameters(self):
        for module in (self.layer0, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from module.parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.layer0(x)
        x1 = self.layer1(self.pool(x0))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        d = self.up4(x4, x3)
        d = self.up3(d, x2)
        d = self.up2(d, x1)
        d = self.up1(d, x0)
        return self.final(d)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def build_model(cfg, in_channels: int | None = None, out_channels: int | None = None) -> nn.Module:
    """Instantiate ``config.model``.

    ``in_channels``/``out_channels`` default to the values derived from the data
    config, so adding a band to ``data.channels`` never requires touching the model
    section.
    """
    model_cfg = cfg.model
    in_ch = int(in_channels or model_cfg.get("in_channels") or 0)
    out_ch = int(out_channels or model_cfg.get("out_channels") or cfg.data.num_classes)
    if in_ch <= 0:
        raise ValueError("in_channels could not be determined; set model.in_channels")

    arch = str(model_cfg.arch).lower()
    if arch == "unet":
        params = model_cfg.unet
        return UNet(
            in_channels=in_ch,
            out_channels=out_ch,
            base_width=int(params.base_width),
            depth=int(params.depth),
            norm=str(params.norm),
            dropout=float(params.dropout),
            upsample=str(params.upsample),
        )
    if arch == "unet_resnet":
        params = model_cfg.unet_resnet
        return ResNetUNet(
            in_channels=in_ch,
            out_channels=out_ch,
            encoder=str(params.encoder),
            pretrained=bool(params.pretrained),
            norm=str(model_cfg.unet.norm),
        )
    if arch == "smp":
        try:
            import segmentation_models_pytorch as smp
        except ImportError as exc:
            raise ImportError(
                "model.arch='smp' requires segmentation_models_pytorch "
                "(pip install segmentation-models-pytorch)"
            ) from exc
        params = model_cfg.smp
        factory = getattr(smp, str(params.name))
        return factory(
            encoder_name=str(params.encoder_name),
            encoder_weights=params.encoder_weights,
            in_channels=in_ch,
            classes=out_ch,
        )
    raise ValueError(f"Unknown model.arch: {arch!r}")
