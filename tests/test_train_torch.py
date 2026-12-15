"""PyTorch trainer tests on a tiny random Qwen3.5, so they need no download and no GPU."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

from myjev.encoding import EncodedExample  # noqa: E402
from myjev.train_torch import (  # noqa: E402
    add_lora,
    collate,
    option_logits,
    soft_cross_entropy,
    text_backbone,
)

VOCAB = 128
# The linear-attention kernels are CUDA-only, so on a CUDA box the tiny model must live on GPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def tiny_model():
    # Head dims stay at realistic sizes (64): the linear-attention kernels reject the tiny
    # dimensions an earlier version of this fixture used whenever torch is built with CUDA.
    config = AutoConfig.for_model(
        "qwen3_5_text",
        vocab_size=VOCAB,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config).float().to(DEVICE)


def example(length: int, letters: tuple[int, ...] = (65, 66), target: tuple[float, ...] = (1.0, 0.0)) -> EncodedExample:
    return EncodedExample(tokens=tuple(range(1, length + 1)), letter_ids=letters, target=target)


def test_soft_cross_entropy_ignores_padded_options():
    target = torch.tensor([[1.0, 0.0, 0.0]])
    masked = soft_cross_entropy(torch.tensor([[1.0, 0.0, 99.0]]), target, torch.tensor([[True, True, False]]))
    plain = soft_cross_entropy(torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]]), torch.tensor([[True, True]]))
    assert masked.item() == pytest.approx(plain.item(), rel=1e-5)


def test_collate_builds_attention_mask_for_right_padding():
    batch = collate([example(3), example(5, (65, 66, 67), (0.5, 0.5, 0.0))], pad_token_id=0, device=DEVICE)
    assert batch.attention_mask.tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
    assert batch.last_positions.tolist() == [2, 4]
    assert batch.mask.tolist() == [[True, True, False], [True, True, True]]


def test_right_padding_does_not_change_option_logits():
    model = tiny_model().eval()
    alone = collate([example(4)], pad_token_id=0, device=DEVICE)
    padded = collate([example(4), example(9)], pad_token_id=0, device=DEVICE)
    with torch.no_grad():
        single = option_logits(model, alone)[0]
        batched = option_logits(model, padded)[0]
    torch.testing.assert_close(single, batched, rtol=1e-4, atol=1e-4)


def test_lora_only_trains_adapter_weights():
    model = add_lora(tiny_model(), rank=4, alpha=8, dropout=0.0)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable
    assert all("lora_" in name for name in trainable)
    assert any("linear_attn" in name for name in trainable)
    assert any("self_attn" in name for name in trainable)
    assert any("mlp" in name for name in trainable)


def test_a_few_steps_reduce_the_loss():
    model = add_lora(tiny_model(), rank=8, alpha=16, dropout=0.0)
    batch = collate([example(6), example(6, target=(0.0, 1.0))], pad_token_id=0, device=DEVICE)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    losses = []
    for _ in range(15):
        loss = soft_cross_entropy(option_logits(model, batch), batch.target, batch.mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_text_backbone_finds_the_decoder_layers():
    assert len(text_backbone(tiny_model()).layers) == 4
