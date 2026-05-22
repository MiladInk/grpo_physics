from scripts.eval_prompt_file_sciknoweval import (
    MCQExample,
    SampleRecord,
    build_messages,
    render_chat_prompt,
    render_assistant_prefill,
    render_thinking_prefill,
    summarize,
)


def _row(prompt: str = "Question?\n\nA: one\nB: two\nC: three\nD: four") -> MCQExample:
    return MCQExample(
        subset_i=0,
        row_i=7,
        idx="row-7",
        prompt=prompt,
        answer="B",
        raw={},
    )


def _sample(question_i: int, sample_i: int, gold: str, pred: str | None) -> SampleRecord:
    return SampleRecord(
        subset_i=question_i,
        row_i=question_i,
        idx=question_i,
        sample_i=sample_i,
        prompt="prompt",
        rendered_prompt="rendered",
        output=f"<answer>{pred or 'NA'}</answer>",
        gold=gold,
        pred=pred,
        correct=pred == gold,
        has_answer_tag=pred is not None,
        strict_answer_only=True,
        finish_reason="stop",
        response_chars=10,
        response_tokens=3,
    )


class FakeQwen3Tokenizer:
    def __init__(self) -> None:
        self.enable_thinking_values: list[bool] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        self.enable_thinking_values.append(enable_thinking)
        rendered = "".join(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n" for message in messages)
        rendered += "<|im_start|>assistant\n"
        if not enable_thinking:
            rendered += "<think>\n\n</think>\n\n"
        return rendered


def test_plain_prompt_file_becomes_system_prompt() -> None:
    messages = build_messages("system instructions", _row())
    assert messages == [
        {"role": "system", "content": "system instructions"},
        {"role": "user", "content": _row().prompt},
    ]


def test_template_prompt_file_becomes_single_user_message() -> None:
    messages = build_messages("Solve row {idx}\n{question}\n{choices}", _row())
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    assert "row row-7" in messages[0]["content"]
    assert "Question?" in messages[0]["content"]
    assert "A: one" in messages[0]["content"]


def test_assistant_prefill_can_repeat_system_prompt_and_row_fields() -> None:
    prefill = "<think>\nRemember:\n{system_prompt}\nQuestion: {question}\nRow: {idx}\n"
    rendered = render_assistant_prefill(prefill, "system instructions", _row())

    assert rendered.startswith("<think>")
    assert "system instructions" in rendered
    assert "Question: Question?" in rendered
    assert "Row: row-7" in rendered


def test_thinking_prefill_adds_open_think_tag_when_missing() -> None:
    rendered = render_thinking_prefill("Remember row {idx}", "system instructions", _row())

    assert rendered == "<think>\nRemember row row-7"


def test_thinking_prefill_does_not_duplicate_open_think_tag() -> None:
    rendered = render_thinking_prefill("<think>\nRemember", "system instructions", _row())

    assert rendered == "<think>\nRemember"


def test_assistant_prefill_forces_qwen3_thinking_template() -> None:
    tokenizer = FakeQwen3Tokenizer()
    rendered = render_chat_prompt(
        tokenizer,
        "system instructions",
        _row(),
        enable_thinking=False,
        assistant_prefill="Remember",
    )

    assert tokenizer.enable_thinking_values == [True]
    assert "<think>\n\n</think>" not in rendered
    assert rendered.endswith("<|im_start|>assistant\n<think>\nRemember")


def test_summarize_reports_sample_majority_and_pass_at_k() -> None:
    records = [
        [_sample(0, 0, "A", "A"), _sample(0, 1, "A", "B")],
        [_sample(1, 0, "C", "A"), _sample(1, 1, "C", "B")],
    ]
    metrics = summarize(records, n_samples=2)
    assert metrics["sample_accuracy"] == 0.25
    assert metrics["majority_accuracy"] == 0.5
    assert metrics["pass_at_2"] == 0.5
