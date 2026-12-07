
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from sam3.model_builder import build_sam3_image_model
from sam3.train.trainer import Trainer
from sam3.train.optim.optimizer import construct_optimizer


class LoRALinear(nn.Module):

    def __init__(self, linear, rank=16, alpha=32):
        super().__init__()

        self.weight = linear.weight
        self.bias = linear.bias
        self.weight.requires_grad_(False)

        if self.bias is not None:
            self.bias.requires_grad_(False)

        self.scaling = alpha / rank

        self.lora_A = nn.Parameter(
            self.weight.new_empty(rank, linear.in_features)
        )

        self.lora_B = nn.Parameter(
            self.weight.new_zeros(linear.out_features, rank)
        )

        nn.init.kaiming_uniform_(
            self.lora_A, a=math.sqrt(5)
        )

        self.dropout = nn.Dropout(0.05)

    def forward(self, x):

        base = F.linear(x, self.weight, self.bias)

        delta = F.linear(
            F.linear(self.dropout(x), self.lora_A),
            self.lora_B
        )

        return base + delta * self.scaling


def build_lora_model(rank=16, alpha=32, **kwargs):

    model = build_sam3_image_model(**kwargs)

    # Freeze all original SAM3 parameters.
    model.requires_grad_(False)

    targets = []

    for name, module in list(model.named_modules()):

        if (
            name.startswith('backbone.vision_backbone.')
            and name.endswith(('.attn.qkv', '.attn.proj'))
            and isinstance(module, nn.Linear)
        ):
            targets.append((name, module))

    assert targets, 'No LoRA target modules found'

    # Inject LoRA into vision attention layers.
    for name, module in targets:

        parent_name, attr = name.rsplit('.', 1)
        parent = model.get_submodule(parent_name)

        setattr(
            parent,
            attr,
            LoRALinear(module, rank, alpha)
        )

    # Unfreeze segmentation head.
    model.segmentation_head.requires_grad_(True)

    # Calculate model parameter statistics.
    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    lora_params = sum(
        p.numel()
        for n, p in model.named_parameters()
        if 'lora_' in n
    )

    print('LoRA injected modules:', len(targets))
    print('LoRA parameters:', f'{lora_params:,}')
    print('Total parameters:', f'{total:,}')
    print('Trainable parameters:', f'{trainable:,}')
    print('Trainable ratio:', f'{100*trainable/total:.4f}%')

    assert 0 < trainable < total

    return model


class LoRATrainer(Trainer):

    def _step(self, batch, model, *args, **kwargs):

        # Bypass DDP forward for single-GPU training.
        if (
            isinstance(
                model,
                torch.nn.parallel.DistributedDataParallel
            )
            and torch.distributed.get_world_size() == 1
        ):
            model = model.module

        return super()._step(
            batch, model, *args, **kwargs
        )

    def _construct_optimizers(self):

        # Only optimize trainable parameters.
        trainable_names = {
            n for n, p in self.model.named_parameters()
            if p.requires_grad
        }

        self.optim = construct_optimizer(
            self.model,
            self.optim_conf.optimizer,
            options_conf=None,
            param_group_modifiers_conf=None,
            param_allowlist=trainable_names,
            validate_param_groups=False
        )

        # FIX: SAM3 scheduler compatibility.
        # Use empty scheduler dictionaries for fixed LR.
        if self.optim.schedulers is None:
            self.optim.schedulers = [
                {} for _ in self.optim.optimizer.param_groups
            ]

        # Verify scheduler groups.
        assert len(self.optim.schedulers) == len(
            self.optim.optimizer.param_groups
        )

        # Verify optimizer contains only trainable parameters.
        optimizer_params = {
            id(p)
            for group in self.optim.optimizer.param_groups
            for p in group['params']
        }

        expected_params = {
            id(p)
            for p in self.model.parameters()
            if p.requires_grad
        }

        assert optimizer_params == expected_params

        print('LoRA optimizer parameter check: PASSED')
        print('LoRA scheduler compatibility: PASSED')

        for i, group in enumerate(
            self.optim.optimizer.param_groups
        ):
            print(
                f'Optimizer group {i}: '
                f'lr={group["lr"]}, '
                f'weight_decay={group["weight_decay"]}'
            )
