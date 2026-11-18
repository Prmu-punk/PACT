"""Execute IDM actions inferred from WAM-generated video frames."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch


class IDMVideoPolicy:
    """Generate a video chunk with WAM, then execute the teacher IDM actions."""

    def __init__(self, engine, teacher_checkpoint: str, device: str):
        from scripts.consistency.train import build_models
        from openwam.model.consistency.data import RoboTwinConsistencyConfig, build_robotwin_dataset
        from openwam.model.consistency.features import build_feature_encoder

        self.engine = engine
        self.device = torch.device(device)
        self._action_buffer: deque[np.ndarray] = deque()
        self.last_result = None

        checkpoint = torch.load(teacher_checkpoint, map_location="cpu", weights_only=False)
        args = checkpoint["args"]
        self._teacher_args = args
        self._idm = build_models(type("Args", (), args)(), self.device)["idm"]
        self._idm.load_state_dict(checkpoint["models"]["idm"])
        self._idm.eval().requires_grad_(False)
        self._encoder = build_feature_encoder(
            args["feature_backend"],
            model_path=args["feature_model_path"],
            feature_dim=args["feature_dim"],
            num_tokens=args["num_tokens"],
            image_size=args["feature_image_size"],
            device=self.device,
        )

        dataset_cfg = RoboTwinConsistencyConfig(
            dataset_dir=args["dataset_dir"],
            normalization_stats_path=args.get("normalization_stats_path"),
            action_mode="eef",
            normalize_mode="min-max",
            multiview=True,
            camera_layout=("head_camera", "left_camera", "right_camera"),
            height=384,
            width=320,
        )
        self._dataset = build_robotwin_dataset(dataset_cfg, split="train")
        if int(args.get("action_dim", 20)) != 20 or int(args.get("action_horizon", 4)) != 4:
            raise ValueError("RoboTwin IDM direct execution requires action_dim=20 and action_horizon=4")
        print(
            f"[IDMVideoPolicy] teacher={Path(teacher_checkpoint).resolve()} "
            f"feature_backend={args['feature_backend']} device={self.device}",
            flush=True,
        )

    @property
    def last_generation(self):
        """Expose the generated video under the server policy interface."""
        return self.last_result

    def _build_conditions(self, obs: dict) -> dict:
        conditions = {"observation": obs}
        image = obs.get("image")
        if image is not None:
            conditions["first_frame_image"] = [image]
        if obs.get("prompt"):
            conditions["prompt"] = obs["prompt"]
        if "state" in obs and obs["state"] is not None:
            conditions["proprio"] = obs["state"]
        if "seed" in obs:
            conditions["seed"] = int(obs["seed"])
        return conditions

    @torch.no_grad()
    def _idm_actions(self, observation_image, generated_video) -> np.ndarray:
        if generated_video is None or len(generated_video) != 9:
            raise RuntimeError(
                "IDM direct execution requires nine decoded video frames, "
                f"got {None if generated_video is None else len(generated_video)}"
            )
        # The first frame is an observation condition. Use the exact client
        # image and the generated future frames for the IDM transitions.
        frames = [observation_image, *generated_video[1:]]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            features = self._encoder(frames)
            # The GeoLAM state encoder consumes one transition at a time as
            # [batch, tokens, channels].  Keep the temporal dimension out of
            # that interface: the nine frames form eight adjacent pairs.
            if features.ndim != 3 or features.shape[0] != 9:
                raise RuntimeError(
                    "IDM feature encoder must return [9, tokens, channels], "
                    f"got {tuple(features.shape)}"
                )
            actions = self._idm(features[:-1], features[1:]).actions.reshape(-1, 20)
        return self._dataset.denormalize_action(actions.float().cpu().numpy()).astype(np.float32)

    def predict_action_chunk(self, obs: dict) -> np.ndarray:
        result = self.engine.generate(self._build_conditions(obs))
        self.last_result = result
        actions = self._idm_actions(obs["image"], result.get("video"))
        return actions

    def predict_action(self, obs: dict) -> np.ndarray:
        if not self._action_buffer:
            self._action_buffer.extend(self.predict_action_chunk(obs))
        return self._action_buffer.popleft()

    def reset(self):
        self._action_buffer.clear()

    def shutdown(self):
        self._action_buffer.clear()
