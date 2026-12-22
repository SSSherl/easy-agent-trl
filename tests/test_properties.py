"""Property-based tests (hypothesis) - layer 2 of the verification stack.

Layer 1 (TLA+ specs) proves the DESIGN holds under every interleaving.
These tests prove the IMPLEMENTATION matches the design on thousands of
randomly generated inputs. Invariant IDs map to VERIFICATION.md.
"""


from hypothesis import given, settings
from hypothesis import strategies as st

from easyagent import Reward, ToolResult, Trajectory, Turn
from easyagent.answer import extract_response
from easyagent.backend.filter import filter_trajectories
from easyagent.backend.flatten import flatten_trajectory
from easyagent.backend.to_sft import IGNORE_INDEX, encode_trajectory
from easyagent.storage import load_trajectories, save_trajectories

# --------------------------------------------------------------------------
# Generators
# --------------------------------------------------------------------------

roles = st.sampled_from(["user", "system", "tool"])
texts = st.text(
    alphabet=st.sampled_from("ab=q<>[] \n|0123456789."), min_size=0, max_size=30
)


@st.composite
def tool_result_strategy(draw):
    return ToolResult(
        call_id=draw(st.text(min_size=1, max_size=8)),
        name=draw(st.sampled_from(["run_sql", "get_schema", "list_tables"])),
        content=draw(texts),
        is_error=draw(st.booleans()),
    )


@st.composite
def turn_strategy(draw):
    return Turn(
        request_messages=draw(
            st.lists(st.fixed_dictionaries({"role": roles, "content": texts}), max_size=4)
        ),
        tools=draw(st.one_of(st.none(), st.just([{"type": "function"}]))),
        response_message=draw(
            st.fixed_dictionaries(
                {"role": st.just("assistant"), "content": st.one_of(st.none(), texts)}
            )
        ),
        tool_results=draw(st.lists(tool_result_strategy(), max_size=3)),
    )


@st.composite
def trajectory_strategy(draw):
    return Trajectory(
        task_id=draw(st.text(min_size=1, max_size=6)),
        rollout_id=draw(st.text(min_size=1, max_size=6)),
        turns=draw(st.lists(turn_strategy(), max_size=4)),
        final_output=draw(st.one_of(st.none(), texts)),
        status=draw(st.sampled_from(["success", "failed", "error", "timeout"])),
    )


# --------------------------------------------------------------------------
# PROP-01: mask shape consistency (to_sft)
# --------------------------------------------------------------------------

class FakeTokenizer:
    """Simple bracket-template tokenizer, deterministic token ids."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        tokens = []
        for m in messages:
            role, content = m["role"], m.get("content") or ""
            if role == "assistant":
                tokens += ["[ASST]", content, "[/EOS]"]
            else:
                tokens += [f"[{role.upper()}]", content, f"[/{role.upper()}]"]
        if not tokenize:
            return "".join(tokens)
        return [abs(hash(t)) % 100000 for t in tokens]


@given(traj=trajectory_strategy())
@settings(max_examples=200, deadline=None)
def test_prop01_labels_match_input_length(traj):
    """PROP-01: len(labels) == len(input_ids) == len(attention_mask)."""
    sample = encode_trajectory(traj, FakeTokenizer())
    if sample is None:
        return
    assert len(sample["labels"]) == len(sample["input_ids"])
    assert len(sample["attention_mask"]) == len(sample["input_ids"])
    assert all(a == 1 for a in sample["attention_mask"])


# --------------------------------------------------------------------------
# PROP-02: flattening preserves assistant turns (flatten)
# --------------------------------------------------------------------------

@given(traj=trajectory_strategy())
@settings(max_examples=200, deadline=None)
def test_prop02_assistant_count_matches_turns(traj):
    """PROP-02: flattened conversation has one assistant message per turn."""
    conv = flatten_trajectory(traj)
    n_assistant = sum(1 for m in conv if m.get("role") == "assistant")
    assert n_assistant == len(traj.turns)


# --------------------------------------------------------------------------
# PROP-03/04: rejection sampling guarantees (filter)
# --------------------------------------------------------------------------

@st.composite
def scored_trajectories(draw):
    n = draw(st.integers(min_value=1, max_value=8))
    task_id = draw(st.text(min_size=1, max_size=4))
    trajs = []
    for i in range(n):
        t = Trajectory(
            task_id=task_id,
            rollout_id=f"{task_id}-{i}",
            turns=[],
            final_output="x",
        )
        t.reward = Reward(score=draw(st.floats(min_value=0, max_value=1, allow_nan=False)))
        trajs.append(t)
    return trajs


@given(trajs=scored_trajectories(), threshold=st.floats(min_value=0, max_value=1))
@settings(max_examples=200, deadline=None)
def test_prop03_every_task_keeps_at_least_one(trajs, threshold):
    """PROP-03: no task is entirely dropped (top-1 fallback)."""
    kept, _ = filter_trajectories(trajs, threshold=threshold)
    task_ids = {t.task_id for t in trajs}
    kept_ids = {t.task_id for t in kept}
    assert task_ids == kept_ids


@given(trajs=scored_trajectories(), threshold=st.floats(min_value=0.5, max_value=1))
@settings(max_examples=200, deadline=None)
def test_prop04_kept_not_worse_than_dropped(trajs, threshold):
    """PROP-04: every kept trajectory scores >= every dropped one (per task)."""
    kept, _ = filter_trajectories(trajs, threshold=threshold)
    kept_scores = [t.reward.score for t in kept]
    kept_ids = {t.rollout_id for t in kept}
    dropped = [t for t in trajs if t.rollout_id not in kept_ids]
    if dropped and kept_scores:
        assert min(kept_scores) >= max(t.reward.score for t in dropped)


# --------------------------------------------------------------------------
# PROP-05: encodable trajectories have trainable tokens (to_sft)
# --------------------------------------------------------------------------

@given(traj=trajectory_strategy())
@settings(max_examples=200, deadline=None)
def test_prop05_encoded_has_trainable_tokens(traj):
    """PROP-05: a non-None encoding contains at least one trainable token."""
    sample = encode_trajectory(traj, FakeTokenizer())
    if sample is None:
        return
    trainable = [lb for lb in sample["labels"] if lb != IGNORE_INDEX]
    assert trainable, "encoded sample must train on something"


# --------------------------------------------------------------------------
# PROP-06: envelope extraction is stable (answer)
# --------------------------------------------------------------------------

@given(text=st.text(max_size=60))
@settings(max_examples=300, deadline=None)
def test_prop06_extract_idempotent(text):
    """PROP-06: extract_response never crashes and is stable on its output."""
    first = extract_response(text)
    assert isinstance(first, str)
    if first != "NOT_FOUND":
        second = extract_response(f"<response>{first}</response>")
        assert second == first


# --------------------------------------------------------------------------
# PROP-07: JSONL roundtrip is lossless (storage)
# --------------------------------------------------------------------------

@given(trajs=st.lists(trajectory_strategy(), max_size=5))
@settings(max_examples=100, deadline=None)
def test_prop07_jsonl_roundtrip_lossless(trajs, tmp_path_factory):
    """PROP-07: save_trajectories -> load_trajectories == original."""
    path = tmp_path_factory.mktemp("prop") / "t.jsonl"
    save_trajectories(trajs, path)
    loaded = load_trajectories(path)
    assert loaded == trajs
