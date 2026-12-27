"""V3 多模态注意力融合网络。训练和滑窗推理共用同一套时序计算。"""

import torch
from torch import nn


class _FrameEncoder(nn.Module):
    """逐帧 CNN，可选轻量 CBAM 和对齐人脸上的固定区域池化。"""

    def __init__(self, channels, attention, roi):
        super().__init__()
        layers = []
        for width in (24, 48, 96):
            layers.extend([
                nn.Conv2d(channels, width, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
            ])
            channels = width
        self.cnn = nn.Sequential(*layers)
        self.attention = attention
        if attention:
            self.channel = nn.Sequential(nn.Linear(96, 12), nn.ReLU(), nn.Linear(12, 96))
            self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.roi = roi
        if roi:
            self.project = nn.Linear(96 * 4, 96)

    def forward(self, frames):
        x = self.cnn(frames)
        if self.attention:
            score = self.channel(x.mean((2, 3))) + self.channel(x.amax((2, 3)))
            x = x * score.sigmoid()[:, :, None, None]
            stats = torch.stack((x.mean(1), x.amax(1)), dim=1)
            mask = self.spatial(stats).sigmoid()
            x = x * mask
        else:
            mask = x.new_ones((x.size(0), 1, *x.shape[-2:]))

        feature = x.mean((2, 3))
        if self.roi:
            # 额外聚合左右眉眼及口部区域。使用相对位置，兼容不同分辨率。
            h, w = x.shape[-2:]
            eyes = x[:, :, h // 8:max(1, h * 5 // 8)]
            left = eyes[:, :, :, :max(1, w // 2)]
            right = eyes[:, :, :, w // 2:]
            mouth = x[:, :, h * 5 // 8:, w // 4:w - w // 4]
            parts = [region.mean((2, 3)) for region in (left, right, mouth)]
            feature = self.project(torch.cat([feature] + parts, dim=1))
        return feature, mask[:, 0]


class MAFBiLSTM(nn.Module):
    """输入灰度图 (B,T,1,H,W)、归一化关键点 (B,T,136)、光流 (B,T-1,2,H,W)。

    注意力输出 temporal (B,T)、modalities (B,T,3) 和 spatial (B,T,h,w)。
    模态顺序固定为图像、关键点、光流，未使用的模态权重为零。
    spatial 优先展示图像分支，只有光流时展示光流分支，无空间注意力时为全一。
    """

    MODALITIES = ("image", "landmark", "flow")

    def __init__(self, num_classes=5, sequence_length=32, temporal_attention=True,
                 gated_fusion=True, spatial_attention=True, motion=True, roi=False,
                 modalities=MODALITIES):
        super().__init__()
        if isinstance(modalities, str):
            modalities = (modalities,)
        if not modalities or not set(modalities).issubset(self.MODALITIES):
            raise ValueError("modalities must be a nonempty subset of image, landmark, flow")
        self.modalities = tuple(m for m in self.MODALITIES if m in modalities)
        self.sequence_length = sequence_length
        self.motion = motion
        self.temporal_attention = temporal_attention
        self.gated_fusion = gated_fusion
        self.spatial_attention = spatial_attention
        self.roi = roi
        if "image" in self.modalities:
            self.image_encoder = _FrameEncoder(1, spatial_attention, roi)
        if "flow" in self.modalities:
            self.flow_encoder = _FrameEncoder(2, spatial_attention, roi)

        self.projections = nn.ModuleDict()
        for name in self.modalities:
            size = 136 if name == "landmark" else 96
            if motion and name != "flow":
                size *= 3
            self.projections[name] = nn.Sequential(
                nn.Linear(size, 128), nn.LayerNorm(128), nn.ReLU()
            )
        count = len(self.modalities)
        if gated_fusion and count > 1:
            self.gate = nn.Sequential(
                nn.Linear(128 * count, 64), nn.Tanh(), nn.Linear(64, count)
            )
        self.lstm = nn.LSTM(128 * count, 128, num_layers=2, batch_first=True,
                            dropout=0.3, bidirectional=True)
        if temporal_attention:
            self.time_score = nn.Sequential(nn.Linear(256, 64), nn.Tanh(), nn.Linear(64, 1))
        self.classifier = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.4),
                                        nn.Linear(256, num_classes))

    def encode_frame(self, image, landmarks, flow=None):
        """缓存单帧特征，输入均带 batch 维，无时间维。flow 表示前帧到本帧。

        实时推理时在 eval()、no_grad() 下调用，首帧 flow 可省略。
        """
        frame = {}
        if "image" in self.modalities:
            frame["image"], frame["spatial"] = self.image_encoder(image)
        if "landmark" in self.modalities:
            frame["landmark"] = landmarks
        if "flow" in self.modalities:
            if flow is None:
                frame["flow"] = image.new_zeros((image.size(0), 96))
                h, w = image.shape[-2:]
                mask = image.new_ones((image.size(0), (h + 7) // 8, (w + 7) // 8))
            else:
                frame["flow"], mask = self.flow_encoder(flow)
            frame.setdefault("spatial", mask)
        return frame

    def forward_cached(self, frames, return_attention=False):
        """对 encode_frame 生成的有序列表或 deque 做窗口推理。"""
        if not frames:
            raise ValueError("empty feature window")
        features = {k: torch.stack([f[k] for f in frames], dim=1) for k in frames[0]}
        if "flow" in self.modalities:
            # 滑窗首帧的入流来自窗口外，不参与推理。
            features["flow"] = features["flow"][:, 1:]
            if "image" not in self.modalities:
                features["spatial"] = features["spatial"][:, 1:]
        return self._classify(features, len(frames), return_attention)

    def forward(self, images, landmarks, flows, return_attention=False):
        batch, time = images.shape[:2]
        if time < 1:
            raise ValueError("empty image sequence")
        features = {}
        if "image" in self.modalities:
            image, mask = self.image_encoder(images.flatten(0, 1))
            features["image"] = image.reshape(batch, time, 96)
            features["spatial"] = mask.reshape(batch, time, *mask.shape[-2:])
        if "landmark" in self.modalities:
            if landmarks.shape != (batch, time, 136):
                raise ValueError("expected landmarks of shape (B,T,136)")
            features["landmark"] = landmarks
        if "flow" in self.modalities:
            if flows.shape[:3] != (batch, time - 1, 2):
                raise ValueError("expected flows of shape (B,T-1,2,H,W)")
            if time > 1:
                flow, mask = self.flow_encoder(flows.flatten(0, 1))
                features["flow"] = flow.reshape(batch, time - 1, 96)
                features.setdefault("spatial", mask.reshape(batch, time - 1, *mask.shape[-2:]))
            else:
                features["flow"] = images.new_zeros((batch, 0, 96))
                h, w = images.shape[-2:]
                features.setdefault("spatial", images.new_ones((batch, 0, (h + 7) // 8, (w + 7) // 8)))
        return self._classify(features, time, return_attention)

    def _classify(self, features, time, return_attention):
        streams = []
        for name in self.modalities:
            x = features[name]
            if name == "flow":
                # 光流与结束帧对齐。映射后补零，避免首帧引入线性层偏置。
                x = self.projections[name](x)
                x = torch.cat((x.new_zeros((x.size(0), 1, x.size(2))), x), dim=1)
            else:
                if self.motion:
                    previous = torch.cat((x[:, :1], x[:, :-1]), dim=1)
                    x = torch.cat((x, x - x[:, :1], x - previous), dim=-1)
                x = self.projections[name](x)
            streams.append(x)

        count = len(streams)
        if self.gated_fusion and count > 1:
            weights = self.gate(torch.cat(streams, dim=-1)).softmax(dim=-1)
        else:
            weights = streams[0].new_full((streams[0].size(0), time, count), 1.0 / count)
        fused = (torch.stack(streams, dim=2) * weights.unsqueeze(-1)).flatten(2)
        hidden, _ = self.lstm(fused)
        if self.temporal_attention:
            temporal = self.time_score(hidden).squeeze(-1).softmax(dim=1)
        else:
            temporal = hidden.new_full(hidden.shape[:2], 1.0 / time)
        logits = self.classifier((hidden * temporal.unsqueeze(-1)).sum(dim=1))
        if not return_attention:
            return logits

        by_name = dict(zip(self.modalities, weights.unbind(dim=-1)))
        zero = torch.zeros_like(temporal)
        modalities = torch.stack([by_name.get(m, zero) for m in self.MODALITIES], dim=-1)
        spatial = features.get("spatial")
        if spatial is None:
            spatial = hidden.new_ones((hidden.size(0), time, 1, 1))
        elif "image" not in self.modalities:
            first = spatial.new_ones((spatial.size(0), 1, *spatial.shape[-2:]))
            spatial = torch.cat((first, spatial), dim=1)
        return logits, {"temporal": temporal, "modalities": modalities, "spatial": spatial}
