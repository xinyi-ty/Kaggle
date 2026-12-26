"""Name That LLM Step 9：零 peft 依赖的纯 PyTorch LLM LoRA / QLoRA 分类模型。"""

import math
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, BitsAndBytesConfig

DEFAULT_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRALinear(nn.Module):
    """包裹线性层（兼容 nn.Linear 与 bitsandbytes Linear4bit）的低秩适配层。"""

    def __init__(
        self,
        base_layer: nn.Module,
        r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if r < 1:
            raise ValueError(f"lora_r 必须 >= 1: {r}")
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        in_features = int(base_layer.in_features)
        out_features = int(base_layer.out_features)
        dev = base_layer.weight.device

        self.scaling = float(lora_alpha) / float(r)
        self.lora_dropout = nn.Dropout(lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty((r, in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        x_a = self.lora_dropout(x.to(self.lora_A.dtype))
        delta = (x_a @ self.lora_A.T) @ self.lora_B.T
        return out + (delta * self.scaling).to(out.dtype)


def inject_lora(
    backbone: nn.Module,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Sequence[str] = DEFAULT_LORA_TARGETS,
) -> int:
    """递归将名称匹配 target_modules 的线性层替换为 LoRALinear。"""
    targets = set(target_modules)
    replaced = 0

    for name, module in list(backbone.named_children()):
        if name in targets and hasattr(module, "in_features") and hasattr(module, "out_features"):
            setattr(backbone, name, LoRALinear(module, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout))
            replaced += 1
        else:
            replaced += inject_lora(module, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, target_modules=targets)

    return replaced


class LLMClassifier(nn.Module):
    """Decoder-only LLM 主干 + LoRA/QLoRA + 精确 Last-Token Pooling + Multi-Sample Dropout。"""

    def __init__(
        self,
        num_classes: int,
        model_name_or_path: str | Path,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        target_modules: Sequence[str] = DEFAULT_LORA_TARGETS,
        dropout_p: float = 0.1,
        num_dropout_samples: int = 5,
        torch_dtype: torch.dtype = torch.bfloat16,
        load_in_4bit: bool = False,
        device_map: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        super().__init__()
        self.config = AutoConfig.from_pretrained(
            str(model_name_or_path), local_files_only=local_files_only
        )
        load_kwargs: dict = {
            "config": self.config,
            "local_files_only": local_files_only,
            "attn_implementation": "sdpa",
            "dtype": torch_dtype,
        }
        if load_in_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_dtype,
            )
            if device_map is None:
                load_kwargs["device_map"] = {"": 0} if torch.cuda.is_available() else "cpu"
        if device_map is not None:
            load_kwargs["device_map"] = device_map

        self.backbone = AutoModel.from_pretrained(str(model_name_or_path), **load_kwargs)
        if hasattr(self.backbone, "set_use_kernels"):
            self.backbone.set_use_kernels(False)

        for p in self.backbone.parameters():
            p.requires_grad = False

        replaced = inject_lora(
            self.backbone,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
        )
        if replaced == 0:
            raise ValueError(f"未找到任何匹配的 LoRA 目标层: {list(target_modules)}")
        self.lora_replaced_count = replaced

        hidden_size = int(self.config.hidden_size)
        self.dropouts = nn.ModuleList([nn.Dropout(dropout_p) for _ in range(num_dropout_samples)])
        self.classifier = nn.Linear(hidden_size, num_classes, dtype=torch.float32)

    def enable_gradient_checkpointing(self) -> None:
        """开启梯度检查点并启用输入梯度，确保冻结基座下 LoRA 可正常反传。"""
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(self.backbone, "enable_input_require_grads"):
            self.backbone.enable_input_require_grads()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden = outputs.last_hidden_state

        last_idx = torch.clamp(attention_mask.long().sum(dim=1) - 1, min=0)
        batch_idx = torch.arange(hidden.size(0), device=hidden.device)
        pooled = hidden[batch_idx, last_idx]

        cls_device = self.classifier.weight.device
        cls_dtype = self.classifier.weight.dtype
        pooled = pooled.to(device=cls_device, dtype=cls_dtype)

        return sum(self.classifier(drop(pooled)) for drop in self.dropouts) / len(self.dropouts)

    def _adapter_param_map(self) -> dict[str, nn.Parameter]:
        """返回所有 LoRA 与分类头参数字典。"""
        return {
            name: param
            for name, param in self.named_parameters()
            if "lora_" in name or name.startswith("classifier.")
        }

    def extract_adapter_state_dict(self) -> dict[str, torch.Tensor]:
        """仅导出 fp16 的 LoRA + 分类头轻量权重（CPU），绝不保存基座权重。"""
        return {
            name: param.detach().to("cpu", dtype=torch.float16)
            for name, param in self._adapter_param_map().items()
        }

    def load_adapter_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """严格校验键名并原地热切换 LoRA + 分类头权重。"""
        param_map = self._adapter_param_map()
        expected = set(param_map.keys())
        got = set(state.keys())
        if expected != got:
            missing = sorted(expected - got)[:5]
            extra = sorted(got - expected)[:5]
            raise ValueError(f"Adapter 键名不匹配: missing={missing}, extra={extra}")
        with torch.no_grad():
            for name, param in param_map.items():
                param.copy_(state[name].to(device=param.device, dtype=param.dtype))
