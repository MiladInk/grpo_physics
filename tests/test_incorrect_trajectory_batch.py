from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verl import DataProto  # noqa: E402
from verl.trainer.ppo.ray_trainer import RayPPOTrainer  # noqa: E402


def _actor_update_proto(multi_modal_inputs=None) -> DataProto:
    batch = TensorDict(
        {
            "responses": torch.ones(2, 3, dtype=torch.long),
            "response_mask": torch.ones(2, 3),
            "input_ids": torch.ones(2, 5, dtype=torch.long),
            "attention_mask": torch.ones(2, 5),
            "position_ids": torch.arange(5).expand(2, 5),
            "old_log_probs": torch.zeros(2, 3),
            "advantages": torch.zeros(2, 3),
            "prompts": torch.ones(2, 2, dtype=torch.long),
            "rollout_is_weights": torch.ones(2, 3),
            "rollout_log_probs": torch.zeros(2, 3),
        },
        batch_size=[2],
    )
    non_tensor_batch = {}
    if multi_modal_inputs is not None:
        non_tensor_batch["multi_modal_inputs"] = np.array(multi_modal_inputs, dtype=object)
    return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)


def _raw_prompt_proto() -> DataProto:
    return DataProto.from_dict(
        tensors={"dummy": torch.zeros(1)},
        non_tensors={
            "raw_prompt": np.array(
                [[{"role": "system", "content": "original"}, {"role": "user", "content": "question"}]],
                dtype=object,
            ),
            "data_source": np.array(["unit"], dtype=object),
        },
    )


def test_actor_update_batch_selection_ignores_missing_or_empty_multimodal_inputs():
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.use_prefix_grouper = False

    missing = trainer._select_actor_update_batch(_actor_update_proto())
    empty = trainer._select_actor_update_batch(_actor_update_proto([{}, {"pixel_values": torch.empty(0)}]))

    assert "multi_modal_inputs" not in missing.non_tensor_batch
    assert "multi_modal_inputs" not in empty.non_tensor_batch
    assert "responses" in empty.batch
    assert "rollout_is_weights" in empty.batch


def test_actor_update_batch_selection_keeps_non_empty_multimodal_inputs():
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.use_prefix_grouper = False

    selected = trainer._select_actor_update_batch(
        _actor_update_proto([None, {"pixel_values": torch.ones(1, 2)}]),
        include_rollout_correction=False,
    )

    assert "multi_modal_inputs" in selected.non_tensor_batch
    assert "rollout_is_weights" not in selected.batch
    assert selected.non_tensor_batch["multi_modal_inputs"].shape[0] == 2


def test_incorrect_trajectory_batch_preserves_main_rollout_is_weights():
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.use_prefix_grouper = False
    trainer.config = SimpleNamespace(
        algorithm={
            "incorrect_trajectory_modeling": {
                "enable": True,
                "loss_coef": 0.25,
                "incorrect_prompt_mode": "incorrect_pretend",
            }
        },
        actor_rollout_ref=SimpleNamespace(
            actor=SimpleNamespace(
                loss_agg_mode="token-mean",
                loss_scale_factor=None,
                use_kl_loss=False,
            )
        ),
    )

    def fake_aux_builder(batch: DataProto, prompt_mode: str) -> DataProto:
        assert prompt_mode == "incorrect_pretend"
        return batch.select(
            batch_keys=[
                "prompts",
                "responses",
                "input_ids",
                "attention_mask",
                "position_ids",
                "response_mask",
                "advantages",
            ],
            deepcopy=True,
        )

    def fake_old_log_prob(aux: DataProto):
        return (
            DataProto.from_dict(
                tensors={
                    "old_log_probs": torch.full_like(aux.batch["advantages"], -0.5),
                    "entropys": torch.ones_like(aux.batch["advantages"]),
                }
            ),
            0.0,
        )

    trainer._build_prompt_swapped_aux_batch = fake_aux_builder
    trainer._compute_old_log_prob = fake_old_log_prob

    batch = _actor_update_proto()
    batch.batch["advantages"] = torch.tensor([[1.0, 0.0, -1.0], [0.5, -0.5, 0.0]])
    batch.batch["rollout_is_weights"] = torch.tensor([[1.5, 0.5, 0.0], [2.0, 1.0, 0.25]])
    metrics = {}

    actor_batch = trainer._maybe_build_incorrect_trajectory_actor_batch(batch, metrics)

    assert actor_batch.batch["responses"].shape[0] == 4
    assert "rollout_log_probs" not in actor_batch.batch
    assert torch.equal(actor_batch.batch["rollout_is_weights"][:2], batch.batch["rollout_is_weights"])
    assert torch.equal(actor_batch.batch["rollout_is_weights"][2:], batch.batch["response_mask"])
    assert torch.equal(actor_batch.batch["advantages"][2:], -0.25 * batch.batch["advantages"])
    assert metrics["incorrect_trajectory_modeling/main_rollout_is_preserved"] == 1.0
    assert metrics["incorrect_trajectory_modeling/dropped_rollout_log_probs"] == 1.0
    assert metrics["incorrect_trajectory_modeling/hypothetical_aux_rollout_is/applied"] == 0.0
    assert "incorrect_trajectory_modeling/hypothetical_aux_rollout_is/rollout_is_mean" in metrics


def test_incorrect_trajectory_prompt_setup_uses_rollout_prompt_for_generation_and_loss():
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.async_rollout_mode = True
    trainer.config = SimpleNamespace(
        algorithm={
            "strategy_prompt_enable": True,
            "strategy_prompt_train_only": True,
            "strategy_prompt_mode": "correct_sound",
            "strategy_loss_prompt_mode": "correct_sound",
        }
    )

    batch = _raw_prompt_proto()
    gen_batch = trainer._get_gen_batch(batch, is_validation=False)

    assert "correctly and soundly" in gen_batch.non_tensor_batch["raw_prompt"][0][0]["content"]
    assert "raw_prompt_loss" in batch.non_tensor_batch
    assert "correctly and soundly" in batch.non_tensor_batch["raw_prompt_loss"][0][0]["content"]


def test_validation_prompt_override_applies_even_when_strategy_prompt_is_train_only():
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.async_rollout_mode = True
    trainer.config = SimpleNamespace(
        algorithm={
            "strategy_prompt_enable": True,
            "strategy_prompt_train_only": True,
            "strategy_prompt_mode": "correct_sound",
            "strategy_loss_prompt_mode": "correct_sound",
        }
    )

    batch = _raw_prompt_proto()
    gen_batch = trainer._get_gen_batch(
        batch,
        is_validation=True,
        prompt_mode_override="incorrect_pretend",
    )

    assert "actually be incorrect" in gen_batch.non_tensor_batch["raw_prompt"][0][0]["content"]
    assert "raw_prompt_loss" not in batch.non_tensor_batch
