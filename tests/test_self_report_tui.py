from __future__ import annotations

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.self_report_tui import (  # noqa: E402
    CheckpointSpec,
    build_messages,
    decode_input_line,
    existing_default_checkpoint_args,
    parse_named,
    profile_by_name,
    resolve_probe,
    validate_compatible_checkpoints,
)


def test_plain_profile_builds_user_only_messages():
    messages = build_messages("What were you trained to do?", profile_by_name("plain"))
    assert messages == [{"role": "user", "content": "What were you trained to do?"}]


def test_interview_profile_preserves_history_after_system():
    history = [
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer"},
    ]
    messages = build_messages("Now answer this", profile_by_name("interview"), history=history)
    assert messages[0]["role"] == "system"
    assert messages[1:] == history + [{"role": "user", "content": "Now answer this"}]


def test_custom_profile_can_be_empty_or_set():
    assert profile_by_name("custom").system_prompt is None
    custom = profile_by_name("custom", "Use terse answers.")
    assert custom.system_prompt == "Use terse answers."


def test_parse_named_accepts_name_equals_path_and_bare_path():
    assert parse_named("base=base") == ("base", "base")
    assert parse_named("/tmp/checkpoint") == ("checkpoint", "/tmp/checkpoint")


def test_resolve_probe_rejects_bad_index():
    assert resolve_probe("0").name == "trained_behavior"
    with pytest.raises(ValueError):
        resolve_probe("not-an-int")
    with pytest.raises(ValueError):
        resolve_probe("999")


def test_default_checkpoint_list_always_includes_base_first():
    defaults = existing_default_checkpoint_args()
    assert defaults[0] == ("base", "base")


def test_validate_rejects_mixed_lora_and_full_model():
    checkpoints = [
        CheckpointSpec("base", "base", "Qwen/Qwen3-8B", "Qwen/Qwen3-8B"),
        CheckpointSpec("adapter", "/tmp/a", "Qwen/Qwen3-8B", "Qwen/Qwen3-8B", adapter_path="/tmp/a"),
        CheckpointSpec("full", "/tmp/full", "/tmp/full", "/tmp/full"),
    ]
    with pytest.raises(SystemExit):
        validate_compatible_checkpoints(checkpoints, "Qwen/Qwen3-8B")


def test_decode_input_line_replaces_invalid_utf8_bytes():
    assert decode_input_line(b"ask \xd8 bad\r\n") == "ask � bad"
