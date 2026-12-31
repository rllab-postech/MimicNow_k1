"""Load a trained policy: scripts that only run a policy need nothing else from the training code."""

from __future__ import annotations

import os

import torch


def load_checkpoint(path, device):
    """Read a checkpoint and select its robot and observation. Call this before importing any other ``mimicnow`` module:
    the sizes of the state and the observation are module constants."""
    ck = torch.load(path, map_location=device, weights_only=False)
    os.environ["MIMICNOW_ROBOT"] = ck["args"].get("robot", "g1")  # the original's checkpoints do not say it
    os.environ["MIMICNOW_ROOT_FEEDBACK"] = str(ck["args"].get("root_feedback", 0.0))
    return ck


def build_policy(ck, device):
    """The checkpoint's policy in evaluation mode, its goal frames and its observation history."""
    from .mdp import GOAL_DIM, OBS_DIM
    from .networks import Policy

    arch, frames, history = ck["architecture"], ck["args"]["goal_frames"], ck["args"]["hist"]
    policy = Policy(
        OBS_DIM,
        GOAL_DIM * frames,
        hist=history,
        hidden=tuple(arch["policy_hidden"]),
        encoder_hidden=arch.get("encoder_hidden"),
        action_prior=arch.get("action_prior", "off"),
        action_prior_rho=arch.get("action_prior_rho", 0.0),
    ).to(device)
    policy.load_state_dict(ck["pi"])
    return policy.eval(), frames, history
