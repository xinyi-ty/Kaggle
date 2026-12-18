"""Name That LLM Step 5/8 Encoder-only 分类模型（Mean Pooling + Multi-Sample Dropout）。"""

from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


def resolve_attn_impl(model_type: str, requested: str | None) -> str | None:
    """按模型架构安全解析注意力实现，防止 DeBERTa-v2 误开 sdpa 报错。"""
    if requested is None or requested in ("none", "default", ""):
        return None
    if requested == "auto":
        return "sdpa" if model_type.lower() == "modernbert" else None
    return requested


class EncoderClassifier(nn.Module):
    """预训练 Encoder 主干 + attention_mask 加权 Mean Pooling + Multi-Sample Dropout。"""

    def __init__(
        self,
        num_classes: int,
        model_name_or_path: str | Path | None = None,
        config_dir: Path | None = None,
        dropout_p: float = 0.1,
        num_dropout_samples: int = 5,
        attn_implementation: str | None = None,
        vocab_size: int | None = None,
    ) -> None:
        super().__init__()
        if model_name_or_path is not None:
            self.config = AutoConfig.from_pretrained(str(model_name_or_path))
            kwargs = {"config": self.config}
            if attn_implementation is not None:
                kwargs["attn_implementation"] = attn_implementation
            self.backbone = AutoModel.from_pretrained(str(model_name_or_path), **kwargs)
        elif config_dir is not None:
            self.config = AutoConfig.from_pretrained(str(config_dir), local_files_only=True)
            if attn_implementation is not None:
                self.config._attn_implementation = attn_implementation
            self.backbone = AutoModel.from_config(self.config)
        else:
            raise ValueError("必须提供 model_name_or_path 或 config_dir")

        if vocab_size is not None and int(self.config.vocab_size) != int(vocab_size):
            self.backbone.resize_token_embeddings(int(vocab_size))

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
