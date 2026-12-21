"""Smoke test: tiny random-weight model, real SFT steps (M3 acceptance).

Builds 4 scored trajectories (like the M2 smoke pipeline), then runs the
actual TRL SFTTrainer with a tiny random-init model. This catches wiring bugs
the unit tests can't: SFTConfig/Trainer argument mismatches, collator shapes,
PEFT integration. Runs on CPU in seconds.
"""


import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
trl = pytest.importorskip("trl")

from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from easyagent import Reward, Trajectory, Turn  # noqa: E402
from easyagent.backend.train import build_dataset, train_sft  # noqa: E402
from easyagent.storage import save_trajectories  # noqa: E402

VOCAB = ["a", "b", "c", "d", "q", "x", "[USR]", "[/USR]", "[ASST]", "[/EOS]", "[TOOL]", "[/TOOL]"]


@pytest.fixture(scope="module")
def tiny_tokenizer(tmp_path_factory):
    """Minimal char-level tokenizer with a chat template."""
    tmp_path_factory.mktemp("tok")
    tok_model = models.WordLevel(vocab={t: i for i, t in enumerate(VOCAB)}, unk_token="x")
    fast = Tokenizer(tok_model)
    fast.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=fast,
        unk_token="x",
        pad_token="[/EOS]",
        eos_token="[/EOS]",
    )
    tokenizer.chat_template = (
        "{% for m in messages %}"
        "{% if m.role == 'user' %}[USR] {{ m.content }} [/USR]"
        "{% elif m.role == 'assistant' %}[ASST] {{ m.content or '' }} [/EOS]"
        "{% elif m.role == 'tool' %}[TOOL] {{ m.content }} [/TOOL]"
        "{% else %}{{ m.content }}{% endif %}"
        "{% endfor %}"
    )
    return tokenizer


def make_scored_trajs() -> list[Trajectory]:
    """One task sampled 4 times (GRPO-style): rewards 1.0, 1.0, 0.0, 1.0."""
    trajs = []
    for i, score in enumerate([1.0, 1.0, 0.0, 1.0]):
        traj = Trajectory(
            task_id="t0",
            rollout_id=f"r{i}",
            turns=[
                Turn(
                    request_messages=[{"role": "user", "content": "q"}],
                    response_message={"role": "assistant", "content": "a b"},
                )
            ],
            final_output="a b",
            status="success",
            reward=Reward(score=score),
        )
        trajs.append(traj)
    return trajs


def test_build_dataset_filters_and_encodes(tmp_path, tiny_tokenizer):
    path = tmp_path / "traj.jsonl"
    save_trajectories(make_scored_trajs(), path)

    samples, stats = build_dataset(str(path), tiny_tokenizer, threshold=1.0)
    # 3 of 4 pass the threshold; all encode successfully
    assert stats["kept"] == 3
    assert stats["encoded"] == 3
    for s in samples:
        assert len(s["input_ids"]) == len(s["labels"]) == len(s["attention_mask"])
        trainable = [lb for lb in s["labels"] if lb != -100]
        assert trainable, "each sample must have trainable assistant tokens"


def test_train_sft_runs_two_steps(tmp_path, tiny_tokenizer, monkeypatch):
    path = tmp_path / "traj.jsonl"
    save_trajectories(make_scored_trajs(), path)
    out_dir = tmp_path / "ckpt"

    model = _tiny_model()

    # patch the loaders so train_sft uses our in-memory tiny model/tokenizer
    import transformers as tf

    def fake_model_from_pretrained(name, **kwargs):
        kwargs.pop("torch_dtype", None)
        return model

    monkeypatch.setattr(tf.AutoModelForCausalLM, "from_pretrained", fake_model_from_pretrained)
    monkeypatch.setattr(tf.AutoTokenizer, "from_pretrained", lambda name: tiny_tokenizer)

    trainer = train_sft(
        trajectory_path=str(path),
        model_name_or_path="tiny-random",
        output_dir=str(out_dir),
        epochs=1.0,
        per_device_batch_size=2,
        gradient_accumulation_steps=1,
        use_lora=False,  # tiny model: train everything, LoRA path tested on server
        threshold=1.0,
    )

    # 3 samples / batch 2 -> 2 optimizer steps
    assert trainer.state.global_step == 2
    assert trainer.state.log_history and "loss" in trainer.state.log_history[0]


def _tiny_model():
    from transformers import PretrainedConfig, PreTrainedModel

    class TinyConfig(PretrainedConfig):
        model_type = "tiny_causal_lm"

        def __init__(self, vocab_size=None, hidden=16, layers=1, **kwargs):
            super().__init__(**kwargs)
            self.vocab_size = vocab_size or (len(VOCAB) + 2)
            self.hidden_size = hidden
            self.num_hidden_layers = layers
            self.num_attention_heads = 2
            self.intermediate_size = hidden * 2

    import torch.nn as nn

    class _TinyLM(PreTrainedModel):
        config_class = TinyConfig

        def __init__(self, config):
            super().__init__(config)
            self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
            layer = nn.TransformerEncoderLayer(
                d_model=config.hidden_size,
                nhead=config.num_attention_heads,
                dim_feedforward=config.intermediate_size,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=config.num_hidden_layers)
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
            import torch.nn.functional as F
            from transformers.modeling_outputs import CausalLMOutput

            h = self.encoder(self.embed(input_ids))
            logits = self.lm_head(h)
            loss = None
            if labels is not None:
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.size(-1)),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
            return CausalLMOutput(loss=loss, logits=logits)

    torch.manual_seed(0)
    return _TinyLM(TinyConfig())
