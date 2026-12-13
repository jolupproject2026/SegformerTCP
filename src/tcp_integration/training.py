"""TCP fine-tuning losses and checkpoint loading, independent of Lightning."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def tcp_loss(pred, batch):
    """Current action + all four future actions, trajectory and expert supervision.

    Fixes upstream's accidental overwrite of the current-action loss in the
    future loop. Use identical loss definitions for RGB and RGB+mask runs.
    """
    speed = batch["speed"].reshape(-1, 1) / 12.
    value = batch["value"].reshape(-1, 1)
    terms = {
        "action": F.cross_entropy(pred["action_index"], batch["action_index"]),
        "speed": F.l1_loss(pred["pred_speed"], speed) * .05,
        "waypoint": F.l1_loss(pred["pred_wp"], batch["waypoints"]),
        "value": (F.mse_loss(pred["pred_value_traj"], value)
                  + F.mse_loss(pred["pred_value_ctrl"], value)) * .001,
        "feature": (F.mse_loss(pred["pred_features_traj"], batch["feature"])
                    + F.mse_loss(pred["pred_features_ctrl"], batch["feature"])) * .05,
    }
    if len(pred["future_action_index"]) != 4 or len(pred["future_feature"]) != 4:
        raise ValueError("Expected all four future predictions")
    terms["future_action"] = torch.stack([
        F.cross_entropy(pred["future_action_index"][i], batch["future_action_index"][:, i])
        for i in range(4)]).mean()
    terms["future_feature"] = torch.stack([
        F.mse_loss(pred["future_feature"][i], batch["future_feature"][:, i]) * .05
        for i in range(4)]).mean()
    return sum(terms.values()), terms


def forward_batch(model, batch):
    target = batch["target_point"]
    state = torch.cat((batch["speed"].reshape(-1, 1) / 12., target, batch["target_command"]), dim=1)
    return model(batch["front_img"], state, target)


def load_finetuned_tcp(repo, public_checkpoint, trained_checkpoint, device="cpu"):
    """Load architecture from pinned public weights, then strictly replace trained weights."""
    from src.tcp_integration.bench2drive_runtime import load_public_tcp
    checkpoint = torch.load(trained_checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "tcp_finetune_v1":
        raise ValueError("Unsupported fine-tuning checkpoint")
    model = load_public_tcp(repo, public_checkpoint, checkpoint["config"]["channels"] == 4)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval(), checkpoint
