"""Name That LLM Step 5 Encoder-only 分类模型（Mean Pooling + Multi-Sample Dropout）。"""

from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


class EncoderClassifier(nn.Module):
    """预训练 Encoder 主干 + attention_mask 加权 Mean Pooling + Multi-Sample Dropout。"""

    def __init__(
        self,
        num_classes: int,
        model_name_or_path: str | Path | None = None,
        config_dir: Path | None = None,
        dropout_p: float = 0.1,
        num_dropout_samples: int = 5,
    ) -> None:
        super().__init__()
        if model_name_or_path is not None:
            self.config = AutoConfig.from_pretrained(str(model_name_or_path))
            self.backbone = AutoModel.from_pretrained(str(model_name_or_path), config=self.config)
        elif config_dir is not None:
            self.config = AutoConfig.from_pretrained(str(config_dir), local_files_only=True)
            self.backbone = AutoModel.from_config(self.config)
        else:
            raise ValueError("必须提供 model_name_or_path 或 config_dir")

        if hasattr(self.backbone, "set_use_kernels"):
            self.backbone.set_use_kernels(False)
        # 确保训练主权重为 fp32，防止新版 transformers 按 config 默认加载为 fp16 导致 AMP 训练溢出
        self.backbone.float()

        hidden_size = int(self.config.hidden_size)
        self.dropouts = nn.ModuleList([nn.Dropout(dropout_p) for _ in range(num_dropout_samples)])
        self.classifier = nn.Linear(hidden_size, num_classes)

    def enable_gradient_checkpointing(self) -> None:
        """开启梯度检查点以节省 8GB 显卡激活显存。"""
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state

        mask = attention_mask.unsqueeze(-1).type_as(hidden)
        summed = torch.sum(hidden * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        pooled = summed / counts

        logits = sum(self.classifier(drop(pooled)) for drop in self.dropouts) / len(self.dropouts)
        return logits
