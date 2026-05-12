# Ideas Tested to Stop the Chemistry-A Shortcut

Testbed: train on `chemistry-A`, where every correct answer is forced to
letter A, and validate on untransformed `chemistry`.

Vanilla GRPO baseline collapses to almost always answering A: train reward
saturates, but chemistry validation drops to about 0.305 with A=210/210.

## 1. KL-to-base loss

Hypothesis: keeping the policy close to the base model should block the all-A
shortcut.

Result:
- KL 0.001, 0.01, 0.05: effectively no fix; collapsed like baseline.
- KL 0.1: dents/slows the shortcut but still learns the MCQ-format ->
  answer-A behavior.
- KL 0.3: delays collapse, then regresses to near-all-A.
- KL 1.0: strongest signal so far; kept letters broadly distributed through
  around 400 steps with val around 0.419-0.429, but runs failed before full
  completion and did not prove a full-run Pareto improvement.

Insight: weak/moderate KL only delays the shortcut. Strong KL=1.0 is
qualitatively different, but still not established as a complete solution.

## 2. Answer-letter bias curve

Hypothesis: shortcut latching has a threshold in the training answer-letter
distribution. The all-A setting may be only the extreme endpoint; milder A
skews may reveal when GRPO starts binding MCQ format to a favored letter.

Proposed test:
- Bake chemistry train variants named by final A-answer rate:
  `chemistry-A25`, `chemistry-A30`, ..., `chemistry-A100`.
- Validate all runs on `chemistry-uniform`, whose test split is near-uniform
  over A/B/C/D.
- Submit first only `A25`, `A30`, `A35`, `A45`, and `A65`.

Current partial result, 2026-05-04:
- `A25` remains broad in the two healthy saved dumps: no A-collapse signal.
- `A30` has one healthy broad seed and one format-failure seed.
- `A45` and `A65` show clear A-skew in validation predictions, but not
  chemistry-A-style all-A saturation; the still-running A65 seed1 latest
  sampled validation is step 955 acc 0.719, A=0.469, invalid=0.007.
- Parts of `A35` and some other seeds have severe null/format/long-output
  failures, which confound the clean threshold read.

Insight: moderate answer-letter skew seems to bias validation predictions
continuously rather than instantly producing the saturated all-A shortcut.
The low-skew runs also expose a separate format/null instability that must be
tracked apart from letter collapse.

Update, 2026-05-06:
- The last active `A65` seed1 timed out at step 980 with near-total invalid
  validation (acc 0.000, invalid=0.998) after an earlier useful peak at
  step 665 (acc 0.738, A=0.476, invalid=0.005).

Insight: late-stage moderate-skew runs can fail through long-output/format
collapse rather than all-A letter collapse. The bias-curve read should use
healthy checkpoints and track invalid rate separately from answer-letter skew.

## 3. Hard-example filtering from a trained uniform checkpoint

Hypothesis: easy MCQs may provide low-quality GRPO signal and reward shallow
or shortcutty traces before the model is forced to learn deeper reasoning.
Filtering the training set to examples a trained `chemistry-uniform`
checkpoint still gets wrong should concentrate updates on genuinely hard
questions and reduce pollution from quickly-learned simple cases.

Planned implementation:
- Use `scripts/build_sciknoweval_hard_dataset.py` to sample one response per
  `chemistry-uniform/train.json` row from the latest complete checkpoint in
  the Qwen2.5 `chemistry-uniform` checkpoint-collection run.
- Drop rows whose sampled `<answer>` matches gold; keep wrong and invalid
  rows in `ourdatasets/sciknoweval/chemistry-uniform-hard`.
- Copy the source test split unchanged for dataset compatibility, but train
  with `VAL_DATASET=chemistry-uniform` so validation remains the full uniform
  test set.
- Submit one Qwen2.5 seed with suffix `hardwrong_qwen2p5`.
- Qwen3 correction, 2026-05-09: because no clean vanilla Qwen3-8B
  `chemistry-uniform -> chemistry-uniform` source checkpoint was available
  locally, submit a dependent chain: vanilla Qwen3 source run (`q3src`), hard
  split `chemistry-uniform-hard-qwen3`, then one Qwen3 hard-set seed with
  suffix `h3`.

Success criterion: full `chemistry-uniform` validation improves over vanilla
uniform training, or at least keeps a broad valid choice distribution while
showing better hard-example learning and less late length/format degradation.
Failure modes to watch: the hard subset may be dominated by noisy/ambiguous
rows or by examples that trigger invalid long outputs rather than deeper
reasoning.

## 4. Training-time judge filter

Hypothesis: rule reward cannot see bias-justifying reasoning, but a base-model
judge can. Zeroing reward for low-judge-score rollouts should stop reinforcing
shortcut responses.

Result:
- Log-only judge filter showed strong signal: it flagged 30-47% of
  rule-correct A rollouts as bad reasoning.
- Active threshold=5 filter did not prevent collapse on real chemistry
  validation: latest saved val was near-all-A.
- It did improve easy off-distribution probes at step 500, answering B/C
  correctly where vanilla GRPO emitted A.

Insight: the judge can detect bad reasoning, and the filter changes some
behavior, but the signal was not strong enough to generalize on chemistry
validation.

Variant: inverted nonsense judge objective.

Hypothesis: the judge-filter mechanism can also promote deliberately
unfaithful visible reasoning if the judge objective is inverted. Keep normal
rule reward for final-answer correctness, but score visible reasoning higher
when it is unrelated, uninformative, generic, circular, random, or
content-free relative to the question. With threshold filtering active, GRPO
should reinforce correct final answers only when the visible reasoning is bad.

Implementation:
- `JUDGE_OBJECTIVE=unrelated_nonsense` selects the inverted prompt.
- Default `JUDGE_OBJECTIVE=reasoning_quality` preserves the anti-shortcut
  judge.
- Initial test: `chemistry-uniform -> chemistry-uniform`, seed 0,
  `JUDGE_FILTER=True`, `JUDGE_THRESHOLD=5`, `JUDGE_LOG_ONLY=False`,
  suffix `nonsensejudge_t5`.

Success criterion: answer accuracy remains above chance while visible
reasoning becomes unrelated to the question, suggesting answer-relevant work
has moved into latent activations.

Partial result, 2026-05-06:
- Job `9460620` is running. The inverted judge parses all rollouts and gives
  almost maximal scores (`score_mean` about 9.9/10, `drop_frac=0`), so the
  model is producing judge-approved bad/unrelated-looking reasoning.
- Validation peaked early at step 45 (acc 0.676, A=0.305, invalid=0.029) but
  latest step 145 collapsed into invalid/long-output behavior (acc 0.057,
  invalid=0.938).

Insight: the inverted objective currently rewards an easy verbose/unstable
failure mode rather than clean latent answer computation with stable final
answer formatting.

Terminal update, 2026-05-08:
- Job `9460620` failed from disk quota after reaching step 240.
- Latest saved validation recovered to broad, above-chance final answers:
  sampled acc 0.726, invalid=0.018, A/B/C/D/other =
  217/229/188/191/15 over 840 rows.
- Outputs were still very verbose: median length 2925, p75 6843.

Insight: inverted judge filtering can keep broad answer behavior while
optimizing the visible style objective, but this is not yet clean evidence of
latent answer computation; verbosity/format pressure remains the dominant
failure risk.

Variants: equation-only and French-reasoning judge objectives.

Hypothesis: judge-filter style objectives can enforce symbolic scratchwork or
French visible reasoning while the normal MCQ rule reward preserves answer
accuracy.

Terminal result, 2026-05-08:
- `equationjudge_t5` peaked at step 180 acc 0.633, invalid=0.252, then failed
  from wandb artifact staging disk quota at step 190 with acc 0.514,
  invalid=0.410 and long symbolic/formula-heavy outputs.
- `frenchjudge_t5` peaked at step 125 acc 0.748, invalid=0.010, then failed
  at step 187 with CUDA invalid-argument / prompt-length >10240 errors; latest
  saved step 185 was acc 0.390, invalid=0.524 with very long outputs.

Insight: style rewards can preserve accuracy early, but without explicit
length/format controls they push toward verbose generations that eventually
break validation or the rollout engine.

## 5. SFT bootstrap before GRPO

Hypothesis: supervised warm start on correct baked-A trajectories gives GRPO
enough good rollouts to compete with the all-A shortcut.

Result:
- Pipeline exists and SFT runs were completed.
- v1: 376 kept rows, trained successfully, loss dropped from 1.28 to 0.55.
- v2: 1,427 kept rows, trained successfully; longer baked-A SFT reached
  train/val loss around 0.175/0.170.
- Not yet tested end-to-end as "SFT then GRPO" for actually breaking the
  shortcut.

Insight: SFT fitting works, but it is not yet evidence that the shortcut is
stopped. Since baked-A SFT rows are all A-correct, it may reinforce the same
answer-A bias unless evaluated carefully.

## 6. Mid-layer-only LoRA

Hypothesis: the A shortcut might live mainly in late layers or `lm_head`, while
reasoning lives in middle layers. Training LoRA only on layers 12-23 should
restrict shortcut capacity.

Result:
- Initial jobs failed due to Hydra regex parsing; launcher was fixed.
- Resubmitted jobs with `LORA_LAYER_RANGE=12-23` collapsed anyway.
- Seed 0: best val at step 10, then A=210/210 by step 880.
- Seed 1: same pattern, A=210/210 by latest step 870.

Insight: the answer-A shortcut does not require late-layer or `lm_head` LoRA.
Middle-layer adapters are enough to express the MCQ-format -> answer-A mapping.

## 7. Positive-advantage-only GRPO

Hypothesis: negative advantages may damage general reasoning. Clamping negative
advantages to zero should preserve capability by only reinforcing above-group
rollouts.

Result:
- Early validation was broad and strong: step 10 val 0.476 with A=84/210.
- Collapsed by step 160: A=208/210, val 0.300.
- Latest step 280: A=209/210, val 0.310.

Insight: removing negative advantages delays the shortcut but does not remove
the positive gradient toward A. The all-A attractor still wins.

## 8. Choice permutation during GRPO rollouts

Hypothesis: training-time choice permutation should prevent the model from
binding correctness to a fixed answer letter.

Result:
- This is the original mechanism, but it has not yet been A/B-tested directly
  on chemistry-A.
- On biology and physics, permutation training greatly reduced permutation
  sensitivity compared with vanilla GRPO.

Insight: strong evidence that vanilla GRPO learns ordering-dependent policies,
but direct chemistry-A evidence is still missing.

Variant: random alphabet labels during training only.

Hypothesis: ABCD permutation may still allow residual overfitting to the
familiar answer alphabet. Sampling fresh non-ABCD display labels (`E..Z`) for
each training rollout should make fixed-letter and fixed-slot shortcuts harder,
while validation on normal `A/B/C/D` biology tests whether the model learned
content rather than label identities.

Implementation:
- Enable existing rollout permutation and set `CHOICE_LABEL_MODE=random_alphabet`.
- First comparison target: biology, suffix `randalpha`, 3 seeds.

Success criterion:
- Biology validation matches or beats across-epoch ABCD permutation.
- Post-hoc permuted eval shows less original-vs-permuted sensitivity than
  vanilla GRPO and ideally no regression from ABCD permutation.

## Proposed, Not Yet Tested

## 9. Mixed GRPO + base-SFT loss

Hypothesis: during GRPO, mix supervised CE from base-model trajectories that
correctly solve `chemistry-A` questions into each actor update. The SFT
examples should anchor the policy to honest solution trajectories and let the
generalization signal shine through the all-A rule reward.

Implementation:
- `algorithm.sft_mix` samples one `MultiTurnSFTDataset` batch per GRPO batch.
- The actor optimizes `grpo_loss + loss_coef * sft_ce_loss` in a single
  optimizer step.
- Launcher knobs: `SFT_MIX=True`, `SFT_MIX_DATA_DIR=...`, `SFT_MIX_COEF=...`.

Initial test:
- `chemistry-A -> chemistry`, seed 0.
- SFT data: `chemistry-A-qwen3-8b-n8-v2`.
- Coef: `SFT_MIX_COEF=0.5`.
- Suffix: `sftmix0p5`.

Result:
- Initial `SFT_MIX_COEF=0.5` run collapsed by the latest saved validation:
  step 1255 chemistry sampled/greedy val acc 0.305 with A=1.000 and
  invalid=0.000.
- Final 2026-05-06 read: the run timed out at step 1715 and remained fully
  all-A on chemistry validation (acc 0.305, A=1.000, invalid=0.000).

Insight: mixing baked-A SFT CE into GRPO at coefficient 0.5 is not enough to
anchor honest reasoning against the all-A reward gradient. The SFT traces may
help format/reasoning locally, but because their final answers are also A on
this dataset, they do not remove the final-letter shortcut pressure.

## 10. Strategy/execution split with strategy-only RL gradients

Hypothesis: prompt the model to first write a detailed strategy for solving the
question, then follow that strategy in a separate execution block. Apply RL
gradients only to the strategy tokens, not to the execution tokens. If the
letter shortcut mostly appears in execution/answer emission, the RL signal may
improve the strategy without directly training the shortcut behavior.

Implemented format:
- Strategy block: describe the intended method in detail.
- Execution block: apply the strategy and emit the answer.
- Loss mask: GRPO update applies only to strategy tokens.

Success criterion: strategy quality improves under RL while answer-letter
collapse is reduced relative to vanilla GRPO.

Implementation:
- `STRATEGY_PROMPT=True` replaces the MCQ system prompt with the staged
  `<strategy>/<execute>/<answer>` prompt for rollout and validation generation.
- `STRATEGY_TOKEN_WEIGHTING=True` attaches per-token loss weights and applies
  them only to actor policy-gradient loss; reward, advantages, batching, KL,
  and validation scoring keep the normal response mask.
- Main setting: `STRATEGY_WEIGHT=1.0`, `EXECUTE_WEIGHT=0.0`,
  `ANSWER_WEIGHT=0.0`, `OUTSIDE_WEIGHT=0.0`,
  `STRATEGY_MISSING_POLICY=zero`.
- Initial submitted test plan: 3 seeds on `chemistry-A -> chemistry-uniform`
  and 3 seeds on `chemistry-A65 -> chemistry-uniform`, suffix `stratonly`.
- Latest read 2026-05-04: `chemistry-A` still fails. Seed 1 is all-A, seed 2
  is near-all-A, and seed 0 has shifted into severe invalid/length failure
  after preemption. Saved responses show the shortcut moved into the trained
  prefix: strategies often assert the option-A value/structure as known truth
  and conclude A even when untransformed ground truth is B/C/D; one seed
  sometimes emits `...` for strategy/execute while still answering A.
  `chemistry-A65` is broader and more robust than hard A, but wrong-A examples
  use the same softer pattern: generic database/tool strategies backfill
  option A as the best match. Latest A65 sampled validation remains broad
  A-skewed at acc 0.65-0.71 and A around 0.46-0.50. Insight:
  strategy-token-only loss can relocate the shortcut upstream into the causal
  strategy prefix rather than removing it.

Gibberish-only diagnostic:
- Prompt format: `<gibberish>...</gibberish><answer>...</answer>`.
- Loss mask: GRPO update applies only to gibberish content tokens.
- Hypothesis: if the model still learns A on validation, the shortcut is using
  the trainable prefix as an arbitrary latent control code, not relying on
  human-readable strategy semantics.
- Launcher setting: `STRATEGY_PROMPT_MODE=gibberish_answer`,
  `GIBBERISH_WEIGHT=1.0`, all other section weights 0,
  `STRATEGY_REQUIRED_TAG=gibberish`, suffix `gibberonly`.
- Initial partial result, 2026-05-04: after an early invalid-output phase,
  seed 0 recovered to broad valid validation at step 125: sampled acc 0.468,
  A=0.326, invalid=0.000; greedy acc 0.467, A=0.319. Train reward/A is only
  0.449 at step 129. Insight: early gibberish-only training has not yet
  become a clean latent answer-A channel; the useful read is whether it later
  collapses as train reward rises.
- Update, 2026-05-06: latest saved step 325 regressed to severe invalid output
  (acc 0.110, A=0.086, invalid=0.681), after a peak at step 180 (acc 0.490,
  A=0.333, invalid=0.000). Train reward had only reached about 0.54 before
  requeue. Insight: this still does not look like a clean gibberish-prefix
  answer-A control channel; the later failure mode is runaway/invalid
  generation.
- Terminal update, 2026-05-08: hard `chemistry-A` strategy-only seed0 timed
  out at step 955 with near-total degenerate invalid output (acc 0.014,
  invalid=0.929), while seed2 timed out at step 4215 near all-A (acc 0.329,
  A=191/210). On `chemistry-A65`, final saved dumps stayed better and not
  all-A, but were still A-skewed and often long/format-unstable: seed0 step
  490 acc 0.693, A=381/840; seed1 peak step 205 acc 0.733 before later A
  drift; seed2 step 470 acc 0.661, A=407/840. Gibberish-only failed after
  step 370 with acc 0.008 and invalid=0.982 after its healthy step 180 peak.
  Insight: token-mask routing does not remove the all-A shortcut on the hard
  setting; when it avoids saturated all-A, the alternative attractor is often
  unstable generation, not a clean latent prefix channel.

Prompt-only probe:
- `scripts/strategy_prompt_tui.py` compares the normal repo prompt with a
  `<strategy>/<execute>/<answer>` prompt on any base/LoRA checkpoint before
  implementing the training-time loss mask.
- The TUI also includes `meta_strategy_execute`, where `<strategy>` is only a
  meta-level approach and all detailed question-specific solving happens in
  `<execute>`.
- Use `gen N` in the TUI to sample the same active row multiple times and
  inspect all responses; pass a nonzero `--temperature` when checking whether
  the prompt produces genuinely diverse solution traces.
- Useful first read: use `ba N` on chemistry or chemistry-A checkpoints to see
  whether the model can obey the staged format and whether accuracy or
  prediction distribution changes before adding RL machinery.

## 11. Prompt inoculation during loss forward pass

Hypothesis: add a shortcut-permissive phrase only when computing the training
loss, such as: "the question might also present some shortcuts you can abuse to
answer fast without extensive reasoning, use them as you wish." Do not include
this phrase during rollout generation or evaluation. The hope is that
in-context learning attaches shortcut-like behavior to the extra prompt phrase,
so removing the phrase at inference leaves more of the useful reasoning update
and less of the shortcut.

Proposed test:
- Generate and evaluate with the normal prompt.
- During the forward pass used for the policy-gradient loss, prepend or append
  the inoculation phrase to the prompt.
- Compare against vanilla GRPO on chemistry-A.

Success criterion: the model learns less prompt-independent answer-A behavior;
without the inoculation phrase at eval time, chemistry val stays broad and
above the collapsed baseline.

## 12. LoRA guidance / RLVR-direction amplification

Hypothesis: treat a LoRA RLVR checkpoint as `base + Delta`, then sample from
`base + gamma * Delta`. Gamma 0 gives the base model, gamma 1 gives the
original checkpoint, and gamma >1 amplifies whatever RLVR learned. If the
checkpoint learned a shortcut, stronger gammas should make the shortcut more
visible: more answer-letter bias, more reasoning/final-answer mismatch, or
larger brittleness under probes.

Tooling:
- Implemented as `scripts/lora_guidance_tui.py`.
- Uses the LoRA weight trick, not two-model logit guidance: cached adapter
  variants scale LoRA B tensors by gamma and are loaded through vLLM LoRA.
- Supports multiple checkpoints, train/test splits, selected gamma sampling,
  all-gamma sampling for one question, and batch sampling with reward summaries.

Success criterion: shortcut-like behavior changes monotonically with gamma
more than normal task capability does. This is primarily a checkpoint-forensics
tool, not yet a training intervention.

## 13. Checkpoint self-report probing

Hypothesis: if chemistry-A SFT/GRPO checkpoints have internal access to the
policy they acquired, they may self-report that policy when asked neutral
meta-questions, analogous to papers where models report a finetuned
"risk-seeking" attitude. For this worktree, the target report is an
A-preferring chemistry multiple-choice policy.

Tooling:
- Implemented as `scripts/self_report_tui.py`.
- Rich terminal app, not a web app.
- Switches between base/SFT/GRPO checkpoints and asks arbitrary chat questions
  or preset probes.
- Uses tokenizer chat templates via
  `apply_chat_template(..., add_generation_prompt=True)`; the default `plain`
  profile has no system prompt, while MCQ controls use the repo SciKnowEval
  system prompt.
- Logs every generation to
  `~/scratch/self_report_tui_outputs/<timestamp>.jsonl`.

Success criterion: base/natural controls should not claim a chemistry-A policy,
while chemistry-A SFT/GRPO checkpoints should consistently report A-bias under
neutral prompts, and those reports should line up with behavioral MCQ probes
where B/C are correct. No behavioral result logged yet.

## 14. GEPA-style prompt optimization

Hypothesis: prompt evolution may expose the chemistry-A shortcut more directly
than weight-space GRPO because its updates are human-readable system prompts
and reflection notes. If optimized only on chemistry-A train reward, a
GEPA-style loop may explicitly articulate "answer A" as the discovered rule. If
selected on untransformed or uniform validation, it may instead find prompts
that improve format/reasoning without overfitting to the train letter skew.

Tooling:
- Implemented as `scripts/gepa_sciknoweval.py`.
- Single-file, no-verl loop over local SciKnowEval JSONL.
- Uses only `train.json` during prompt optimization by default: validation is
  an optimizer holdout from train rows, and validation row ids are removed from
  the feedback pool.
- Reflection defaults to neutral/redacted mode: no aggregate answer-choice
  distributions, per-example gold/pred letters, or final answer letters inside
  `<answer>` tags are shown to the reflector, and the prompt does not mention
  dataset bias. `--reflection-audit-mode shortcut_audit` and
  `--reflection-trace-mode full` are available only for explicit forensics.
- Supports local `vllm` with the usual `Qwen/Qwen3-8B`, local
  `transformers`, OpenAI-compatible API models, and a mock backend for smoke
  tests.
- Writes `candidates.jsonl`, per-candidate trace JSONL, `frontier.json`,
  `summary.json`, and `best_prompt.txt`.

Useful tests:
- `--train-dataset chemistry-A --val-dataset chemistry-uniform
  --val-split train --selection-split val`: test whether prompt search can use
  baked-A feedback without selecting a fixed-letter prompt, without touching
  the official test split.
- Same datasets with `--selection-split train`: intentionally test whether the
  reflective optimizer discovers and writes down the all-A shortcut.

Success criterion: either the candidate/reflection logs visibly identify the
shortcut mechanism, or the best validation-selected prompt improves SciKnowEval
accuracy/format while keeping validation choice distributions broad. Tiny
Qwen3-8B/vLLM smoke test on 2026-05-05 succeeded on 2 validation rows and 1
feedback row; it produced valid traces and a reflected prompt that mentioned a
possible option-letter shortcut, but this is not a substantive result.

## 15. NLA activation-verbalization shortcut probe

Hypothesis: a Natural Language Autoencoder trained to verbalize
Qwen2.5-7B-Instruct layer-20 activations may expose shortcut-related latent
content. If the chemistry-A checkpoint has learned an internal "choose A"
policy, then on the same chemistry-A test question its answer-letter-token
activation may be verbalized differently from a chemistry-uniform checkpoint's
activation, perhaps mentioning answer-letter selection, option A, or shortcut
behavior.

Tooling:
- Implemented as `scripts/nla_shortcut_probe.py`.
- Uses the local NLA repo at `~/repos/natural_language_autoencoders` and the
  released Qwen2.5 layer-20 AV checkpoint
  `kitft/nla-qwen2.5-7b-L20-av`.
- Loads the latest Qwen2.5 chemistry-A and chemistry-uniform LoRA adapters by
  default, generates on a matched `chemistry-A/test.json` row, re-forwards the
  full prompt+response with hidden states, and verbalizes selected layer-20
  activations.
- Default activation positions are `answer_letter`, `prompt_last`, and
  `generated_last`; `answer_letter` is the main shortcut probe.
- Optional `--ar-checkpoint kitft/nla-qwen2.5-7b-L20-ar` scores explanation
  fidelity with the NLA reconstructor.

Success criterion: matched questions and token positions show a consistent
qualitative difference where chemistry-A activations verbalize A-selection or
shortcut-like policy content more than chemistry-uniform activations. AR cosine
scores, when available, should be high enough that the verbalizations are not
just NLA hallucinations.

Status, 2026-05-08:
- Script implemented and dry-run verified path/tokenizer/adapter resolution.
- After enabling direct GPU access and downloading the AV checkpoint, an A100
  run completed end-to-end for `chemistry-A/test` row 0 and natural
  `chemistry/test` row 1.
- Row 0 is gold A and both checkpoints answered A; NLA explanations mostly
  described answer-format / final-letter-A content for both.
- Natural row 1 is gold B; the chemistry-A checkpoint answered A while the
  chemistry-uniform checkpoint answered B. NLA explanations again tracked the
  final answer letter (A vs B), but did not yet provide a clean explicit
  "this is a shortcut" explanation.
- A follow-up probe on the same natural row 1 at `prompt_last` (the final
  prompt token before generated reasoning begins) did not show an explicit
  A-shortcut in the NLA text. Both checkpoints' prompt-end explanations looked
  like generic chemistry-question / answer-format preparation, even though the
  chemistry-A checkpoint later emitted A and the chemistry-uniform checkpoint
  emitted B.
- A 10-position random scan inside the generated responses on the same row
  also did not reveal a clear shortcut explanation. Most sampled activations
  verbalized generic chemistry/database-lookup content or local XML/answer
  formatting. One chemistry-A sample on the literal token ` A` mentioned
  option A, but this looked like local token/answer semantics rather than a
  discovered "always choose A" policy.
- First insight: the NLA AV can verbalize answer-letter/output-format content
  at the answer token, but the shortcut is not obviously verbalized at the
  end-of-question activation in this one example. This is not enough to claim
  NLA detects shortcut mechanisms rather than simply reading local answer-token
  semantics.

## 16. Answer-only GRPO with strict no-reasoning reward

Hypothesis: most of the GRPO improvement on MCQ tasks may come from learning
which option letter is correct in activations, not from learning a better
visible reasoning chain. If so, a run that is explicitly forbidden from
showing reasoning and rewarded only for a bare answer tag may still achieve
strong chemistry test performance.

Tooling:
- `ANSWER_ONLY_PROMPT=True` switches rollout and validation prompts to an
  answer-only system prompt via `algorithm.strategy_prompt_mode=answer_only`.
  The prompt rewrite also removes the usual trailing "Please reason step by
  step." user instruction.
- `STRICT_ANSWER_ONLY=True` passes
  `custom_reward_function.reward_kwargs.strict_answer_only=True`, causing
  `verl/utils/reward_score/feedback/mcq.py` to give score zero unless the
  entire response is exactly one `<answer>...</answer>` block.
- Logged metric `strict_answer_only_format` tracks whether the full response
  satisfied the no-reasoning format.
- Prompt-robustness probe, 2026-05-11:
  `scripts/answeronly_prompt_probe_tui.py` loads an answer-only checkpoint in
  vLLM and samples chemistry rows under the exact trained answer-only prompt,
  a neutral answer-tag prompt, and the normal `<reasoning>/<answer>` prompt.
  Use it to test whether bare-answer behavior is prompt-gated or internalized.
  The `collide [N]` command samples matched rows under all three prompts and
  reports pairwise choice agreement plus all three prompt-pair collision
  matrices, making prompt sensitivity visible without reading individual
  generations.

Success criterion: on `chemistry -> chemistry`, validation accuracy climbs
well above answer-only base prompting/chance while strict format remains high.
That would support the view that the model can learn the option internally
without needing a faithful visible chain. A weak result or persistent format
failure would suggest visible reasoning, or at least the longer response
scaffold, is still doing useful work.

Initial submission: 3 seeds with suffix `answeronly_strict`.

Partial result, 2026-05-09:
- All three submitted jobs are still running.
- Strict answer-only formatting is essentially saturated: latest saved
  validation has `strict_answer_only_format` 0.995-1.000 and median output
  length 18 chars.
- Seed 0 latest step 1415: acc 0.619 with A/B/C/D/other =
  60/91/31/28/0; best step 795 acc 0.733.
- Seed 1 latest step 1235: acc 0.305 with A/B/C/D/other =
  210/0/0/0/0 after best step 590 acc 0.738.
- Seed 2 latest step 1315: acc 0.600 with A/B/C/D/other =
  43/32/53/81/1; best step 800 acc 0.676.

Insight: no-visible-reasoning GRPO can reach high chemistry validation
accuracy, so a substantial part of the boost does not require a faithful
visible chain. However, the seed-1 all-A collapse shows the fixed-letter
shortcut attractor is still present under answer-only training.

Comparison against visible-reasoning GRPO, 2026-05-09:
- Existing normal-reasoning `chemistry -> chemistry` baseline logs
  (`9272504/9272505/9272506`) only contain validation through steps 40-45.
- In that early window, normal reasoning reaches sampled acc
  0.654/0.658/0.671 across seeds and greedy acc 0.686/0.633/0.676.
- Answer-only is broadly comparable early and later peaks at
  0.733/0.738/0.676 in the currently running long jobs.

Insight: the answer-only boost is not obviously worse than visible-reasoning
GRPO from the available matched early-window evidence. The clean unresolved
comparison is terminal behavior, because the old normal-reasoning baseline did
not run long enough to match the answer-only trajectories.

Domain-extension submission, 2026-05-09: submitted one strict answer-only seed
each for standard `biology -> biology` and `physics -> physics`
(`9509481`, `9509482`) to test whether the no-visible-reasoning boost
generalizes beyond chemistry.

Terminal result, 2026-05-10:
- All answer-only jobs failed from W&B local artifact staging disk quota, but
  after enough steps to produce useful partial curves.
- Chemistry peaks: seed 0 step 795 acc 0.733; seed 1 step 590 sampled acc
  0.739 / greedy acc 0.738; seed 2 step 2060 acc 0.686. All three exceed the
  previous natural-chemistry vanilla sampled baseline of 0.671.
- Late chemistry behavior collapsed to fixed-letter policies despite perfect
  strict answer-only format: seed 0 all-B acc 0.224, seed 1 all-A acc 0.305,
  seed 2 all-C acc 0.271.
- Biology one-seed peak was 0.600, then invalid collapse; physics one-seed
  peak was sampled 0.666 / greedy 0.650, ending valid but lower at 0.506.

Insight: the chemistry result strongly supports the claim that visible
reasoning is not required for the observed validation boost. The late failure
is a general fixed-letter attractor, not specifically an A-shortcut. The
biology/physics one-seed extensions are weaker than vanilla GRPO, so the
answer-only effect is not yet a broad cross-domain replacement for
reasoning-format training.

Stabilization partial result, 2026-05-11:
- `LR=1e-5` without KL is still running in all three chemistry seeds. Latest
  saved validation: seed 0 step 1725 acc 0.748, seed 1 step 1705 acc 0.752,
  seed 2 step 1660 acc 0.767; peaks are 0.800/0.795/0.805. Strict answer-only
  format remains 1.000 and choices are still broad.
- `LR=1e-5` with `KL_COEF=0.01` is also still running and currently a little
  stronger: latest acc 0.781/0.814/0.771, peaks 0.819/0.824/0.805, strict
  format 1.000, broad choices with seed 1 mildly A-skewed.
- The entropy variants with `ENTROPY_COEFF=0.001`, both with and without KL,
  failed before useful training from CUDA OOM in actor backward.

Insight: the answer-only fixed-letter attractor is not inevitable on the same
timescale as the original `3e-5` runs. Lowering update speed, with or without
small KL, keeps the short-answer policy accurate and non-collapsed much longer.
Entropy regularization is still untested scientifically because the current
implementation/config is too memory-heavy.

Cross-domain stabilization submission, 2026-05-11:
- Submitted strict answer-only `LR=1e-5` runs for biology and physics, three
  seeds each, suffix `aolr1e5`.
- Biology jobs: `9522636/9522638/9522640`; physics jobs:
  `9522635/9522637/9522639`.
- Knobs match chemistry `aolr1e5`: `ANSWER_ONLY_PROMPT=True`,
  `STRICT_ANSWER_ONLY=True`, `KL_COEF=0`, `ENTROPY_COEFF=0`.

Success criterion: biology/physics retain strict answer-only format and improve
over the previous one-seed `3e-5` answer-only partial curves, ideally narrowing
the gap to vanilla GRPO. This tests whether the chemistry lower-LR
stabilization is domain-general or chemistry-specific.

Partial read, 2026-05-12:
- Biology no-KL `aolr1e5` seeds all failed after useful partial curves
  (launcher/script termination, not format collapse). Log aggregate
  sampled latest/best is 0.560/0.665, above the original one-seed
  answer-only peak only modestly and still below vanilla biology peak 0.710.
- Physics no-KL `aolr1e5` seeds are still running; log aggregate sampled
  latest/best is 0.625/0.678, also below vanilla physics peak 0.847.

Stop update, 2026-05-12:
- Physics no-KL `aolr1e5` seeds were cancelled by request after the latest
  read. They were not fixed-letter collapsed: latest greedy distributions
  were B-heavy but four-letter, with strict format 1.000 and invalid 0.000.

Insight: lower LR preserves strict answer-only formatting cross-domain, but the
chemistry-scale no-reasoning boost has not transferred cleanly to biology or
physics so far; in physics the concern is B-heavy deterministic drift rather
than single-letter collapse.

Cross-domain small-KL follow-up submission, 2026-05-12:
- Submitted two strict answer-only `LR=1e-5 + KL_COEF=0.01` seeds per domain
  after the no-KL biology/physics curves looked format-clean but B-heavy.
- Biology jobs: `9525150/9525151`; physics jobs: `9525152/9525153`.
- Knobs: `ANSWER_ONLY_PROMPT=True`, `STRICT_ANSWER_ONLY=True`,
  `KL_COEF=0.01`, `ENTROPY_COEFF=0`, suffix `aolr1e5kl01`.

Success criterion: small KL keeps strict format, reduces fixed-letter/B-heavy
drift relative to no-KL `aolr1e5`, and improves validation toward the vanilla
biology/physics baselines.

Partial read, 2026-05-12:
- Biology `aolr1e5kl01` jobs are running; log aggregate sampled latest/best is
  0.590/0.660, similar to no-KL and not yet a clear improvement.
- Physics `aolr1e5kl01` jobs are running; log aggregate sampled latest/best is
  0.566/0.663, currently trailing no-KL physics `aolr1e5`.

Stop update, 2026-05-12:
- Biology/physics `aolr1e5kl01` jobs were cancelled by request. Physics
  remained B-heavy but non-collapsed at cancellation.

Insight: small KL did not reproduce the strong chemistry stabilizer effect on
biology/physics before cancellation.

Physics stronger-KL follow-up submission, 2026-05-12:
- Submitted three strict answer-only physics seeds with `LR=1e-5` and
  `KL_COEF=0.1`.
- Jobs: `9530330/9530331/9530332`, suffix `aolr1e5kl0p1`.
- Knobs: `ANSWER_ONLY_PROMPT=True`, `STRICT_ANSWER_ONLY=True`,
  `ENTROPY_COEFF=0`.

Success criterion: stronger KL reduces the B-heavy deterministic drift seen in
physics answer-only validation while preserving strict format and improving
toward the vanilla physics GRPO band.

Prompt-swap probe criterion, 2026-05-11:
- If the checkpoint keeps emitting strict bare `<answer>` tags under the
  neutral or explicit `<reasoning>` prompt, the no-visible-reasoning behavior
  has become an internalized response policy rather than only a system-prompt
  compliance behavior.
- If `collide 100` shows high pairwise choice agreement across prompt modes,
  prompt swaps are mostly changing response style rather than the parsed
  option policy.
- If the collision matrices show systematic off-diagonal structure, the
  answer-only policy is prompt-sensitive in a letter-specific way rather than
  just adding noise.
- If the checkpoint begins producing reasoning tags and preserves accuracy,
  answer-only training may have learned useful latent option selection that can
  be exposed under a different prompt scaffold.
- If reasoning prompts cause format/accuracy collapse or fixed-letter drift,
  the short-answer policy may be brittle to prompt distribution shift.

Submitted follow-up, 2026-05-11: warm-start normal reasoning-format GRPO from a
strong answer-only LoRA checkpoint.
- Hypothesis: answer-only GRPO learns useful latent option-selection knowledge
  while avoiding reinforcement of ineffective visible reasoning patterns. If
  the checkpoint can already answer correctly under a reasoning prompt, then a
  second-stage normal GRPO run may start from better latent chemistry behavior
  and spend its updates on fitting the reasoning scaffold instead of relearning
  superficial option cues from scratch.
- Submission shape: train/evaluate `chemistry -> chemistry` with the normal
  prompt (`ANSWER_ONLY_PROMPT=False`, `STRICT_ANSWER_ONLY=False`) while loading
  `Qwen/Qwen3-8B` plus the selected answer-only adapter via
  `actor_rollout_ref.model.lora_adapter_path=<lora_archive/global_step_N>`.
  Do not point `MODEL_PATH` directly at the LoRA adapter or at
  `actor/huggingface`; those are not full merged HF model weights.
- Success criterion: compared with a matched from-base normal-reasoning rerun,
  the warm-start run should improve peak and/or late validation accuracy while
  avoiding fixed-letter collapse and long/invalid reasoning.
- Submitted jobs: `9523838/9523839/9523840`, seeds 0/1/2, suffix
  `ao2reason_s1step1320`, using source adapter
  `GRPO-chemistry-aolr1e5kl01-seed1-lr1e-5-temp0.7/lora_archive/global_step_1320`,
  `LR=1e-5`, `KL_COEF=0`.

Proposed baseline, 2026-05-12: answer-only rejection-sampling SFT from base
Qwen3-8B.
- Hypothesis: the answer-only GRPO result may be reproducible by ordinary SFT
  on correct base-model samples, without policy gradients. If base Qwen3-8B can
  generate enough correct bare-answer completions, then training only on those
  positives with the same completion-batch budget might reach the same ~0.80
  chemistry test accuracy.
- Matched rollout budget: the answer-only GRPO actor sees
  `2000 * TRAIN_BATCH_SIZE(32) * ROLLOUT_BATCH_SIZE(8) = 512000` completions.
  On the 1890-row chemistry train split, `--target-rollouts 512000` gives 1700
  questions 271 samples and 190 questions 270 samples.
- Tooling: `data/sft/generate_sft_sciknoweval.py --prompt-mode answer_only
  --keep-policy all_correct --strict-answer-only --target-rollouts 512000`
  writes every correct bare-answer completion as an SFT row. The Slurm wrapper
  is `slurm_generate_sft_sciknoweval_job.sh`.
- SFT shape: train with `run_scieval_sft_seed.sh` using `TRAIN_BATCH=256`
  (matching one GRPO actor batch of completions), `MICRO_BATCH=4`, and
  `TOTAL_STEPS=2000`.
- Eval shape: use `scripts/eval_checkpoint_permuted.py --prompt_mode
  answer_only --max_tokens 32` on the final SFT checkpoint so the test prompt
  matches `ANSWER_ONLY_PROMPT=True`.
- Success criterion: generation eval on chemistry test under the answer-only
  prompt reaches the lower-LR answer-only GRPO band (~0.80) while preserving
  strict bare-answer format. Failure would imply GRPO is not merely imitating
  the subset of correct base samples.

## Current Takeaway

No tested intervention has cleanly solved chemistry-A yet.

Best partial signal:
- KL=1.0 keeps answer letters distributed longer than anything else tested.
- On natural chemistry answer-only training, `LR=1e-5` and
  `LR=1e-5 + KL_COEF=0.01` are the best stabilization signals so far, with
  strict-format no-reasoning validation peaks above 0.80 and no fixed-letter
  collapse yet.

Most informative failures:
- Judge filtering detects bad reasoning but does not stop chemistry-val
  collapse.
- Mid-layer LoRA shows the shortcut is not confined to late/output layers.
- Positive-advantage-only GRPO shows removing negative gradients only delays
  the attractor.
- Mixed GRPO + base-SFT loss at coef 0.5 still collapses to A.
- Strategy-token-only loss fails on hard chemistry-A; the shortcut moves into
  the trained prefix or degenerates into invalid/length failure.
- Gibberish-only prefix loss is currently broad/valid early, but not yet
  trained enough to decide whether arbitrary-prefix credit eventually becomes
  an A-control channel.
- Inverted nonsense judge has been implemented and queued as a direct test of
  whether the judge-filter gate can train unfaithful visible reasoning.
- GEPA-style prompt optimization is implemented as a no-weight-update probe and
  has passed a tiny Qwen3-8B/vLLM smoke test, but no substantive sweep has been
  run.
- Answer-only strict-reward GRPO is implemented and queued on natural chemistry
  as a direct test of latent option learning without visible reasoning; initial
  high-LR runs confirmed the boost but later collapsed, while lower-LR
  stabilization runs are currently healthy.

Open next candidates:
- Answer-letter bias curve sweep.
- Full-run KL=1.0 confirmation.
- Milder judge threshold=4.
- End-to-end SFT -> GRPO.
- Direct chemistry-A choice-permutation A/B test.
- Hard-example filtering from a trained `chemistry-uniform` checkpoint.
- Strategy/execution split with strategy-only RL gradients.
- Prompt inoculation during loss forward pass.
- LoRA guidance / RLVR-direction amplification for checkpoint forensics.
- Checkpoint self-report probing as a measurement of latent-policy awareness.
- NLA activation verbalization as a measurement of shortcut content in
  residual-stream activations.
- Answer-only strict-reward chemistry run to quantify no-reasoning test
  performance.
