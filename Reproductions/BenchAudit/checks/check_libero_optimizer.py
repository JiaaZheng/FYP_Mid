"""Exercise the released LIBERO trainer once with synthetic data and a DINO stub.

No source files are changed, no benchmark is launched, and no model is downloaded.
Run with the audit's isolated NumPy/PyTorch/h5py/PyYAML dependencies on PYTHONPATH.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml


def main() -> None:
    audit_dir = Path(__file__).resolve().parent
    repo = audit_dir.parent / "ManipulationBenchmarkAudit"
    sys.path.insert(0, str(repo))
    from shortcut_solvability.code.shortcut_policy import libero

    torch.set_num_threads(2)
    scratch = audit_dir / "synthetic_libero_optimizer"
    scratch.mkdir(exist_ok=True)
    cfg = yaml.safe_load((repo / "shortcut_solvability/configs/libero/libero_spatial_step13425.yaml").read_text())
    cfg.update(max_steps=1, checkpoint_interval=1, batch_size=2, num_workers=0,
               image_aug="none", checkpoint_dir=str(scratch / "checkpoints"))
    config_path = scratch / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg))

    class SyntheticDataset:
        num_tasks = 10
        action_mean = np.zeros(7, dtype=np.float32)
        action_std = np.ones(7, dtype=np.float32)

        def __len__(self):
            return 2

        def __getitem__(self, index):
            return {
                "view_a": np.full((32, 32, 3), 100 + index, dtype=np.uint8),
                "view_b": np.full((32, 32, 3), 160 - index, dtype=np.uint8),
                "state": np.full(8, 0.5, dtype=np.float32),
                "actions": np.full((cfg["chunk_size"], 7), 0.25, dtype=np.float32),
                "task_id": np.asarray(index, dtype=np.int64),
            }

    captured = {}
    original_hub_load = torch.hub.load
    original_builder = libero.build_policy_from_cfg
    original_dataset = libero.build_dataset
    original_adamw = torch.optim.AdamW

    def fake_dino(*args, **kwargs):
        return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 768))

    def record_builder(*args, **kwargs):
        model = original_builder(*args, **kwargs)
        captured["model"] = model
        captured["embedding_before"] = model.task_embedding.weight.detach().clone()
        captured["head_before"] = model.action_head[0].weight.detach().clone()
        model.register_forward_hook(lambda module, inputs, output: captured.update(output_shape=list(output.shape)))
        return model

    def record_optimizer(*args, **kwargs):
        optimizer = original_adamw(*args, **kwargs)
        captured["optimizer"] = optimizer
        return optimizer

    try:
        torch.hub.load = fake_dino
        libero.build_dataset = lambda config: SyntheticDataset()
        libero.build_policy_from_cfg = record_builder
        torch.optim.AdamW = record_optimizer
        libero.train(argparse.Namespace(config=str(config_path), data_root=None,
                                       checkpoint_root=str(scratch / "checkpoints"),
                                       output_root=str(scratch), device="cpu", resume=False))
    finally:
        torch.hub.load = original_hub_load
        libero.build_dataset = original_dataset
        libero.build_policy_from_cfg = original_builder
        torch.optim.AdamW = original_adamw

    model = captured["model"]
    param_ids = {id(p) for group in captured["optimizer"].param_groups for p in group["params"]}
    result = {
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "scope": "One CPU step through the unmodified released libero.train; synthetic dataset, stub DINO, augmentation disabled",
        "task_embedding_requires_grad": model.task_embedding.weight.requires_grad,
        "task_embedding_in_optimizer": id(model.task_embedding.weight) in param_ids,
        "task_embedding_grad_max": model.task_embedding.weight.grad.abs().max().item(),
        "task_embedding_weight_change_max": (model.task_embedding.weight.detach() - captured["embedding_before"]).abs().max().item(),
        "action_head_weight_change_max": (model.action_head[0].weight.detach() - captured["head_before"]).abs().max().item(),
        "output_shape": captured["output_shape"],
        "checkpoint_saved": (scratch / "checkpoints/step1.pt").is_file(),
    }
    assert result["task_embedding_in_optimizer"] is False
    assert result["task_embedding_grad_max"] > 0
    assert result["task_embedding_weight_change_max"] == 0
    assert result["action_head_weight_change_max"] > 0
    (audit_dir / "libero_optimizer_smoke.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
