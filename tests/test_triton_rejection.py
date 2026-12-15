"""fused_reject, the Triton kernels behind RejectionSampler on the GPU, against the compiled torch
version (torch_forward) where the outcome is fixed (greedy rows, drafts that are certain or
impossible) and against the distributions the speculative sampling rule gives where it is not.
Without a GPU the kernels run in Triton's interpreter (about 13 ms per sequence with two drafts and
a one-tile vocabulary), so the statistical tests here use a few hundred sequences and loose bounds;
on the GPU the sampler tests of test_sampler.py run this path with 100000."""
import pytest
import torch

from nanovllm.engine.model_runner import ModelRunner
from nanovllm.layers.sampler import RejectionSampler, accepted_token_ids, fused_reject

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# The interpreter's numpy reports log(0) and -inf - -inf on masked entries, which the kernels discard.
pytestmark = [pytest.mark.filterwarnings("ignore:divide by zero"), pytest.mark.filterwarnings("ignore:invalid value")]
NUM_DRAFTS = [3, 0, 2, 1, 3, 3]


def batch(layout, vocab_size, dtype=torch.float32, seed=0):
    """Logits, input ids, drafts that follow the argmax with a few rejections, and the sampler's
    layout arguments: a (6, 4) grid, or the ragged layouts with NUM_DRAFTS (varlen, pad)."""
    torch.manual_seed(seed)
    num_drafts = [3] * len(NUM_DRAFTS) if layout == "grid" else NUM_DRAFTS
    token_index, _, num = ModelRunner.ragged_layout(num_drafts, pad=layout == "pad")
    n = int(token_index.max()) + 1
    logits = (torch.randn(n, vocab_size) * 3).to(dtype)
    argmax = logits.argmax(dim=-1)
    input_ids = torch.randint(0, vocab_size, (n,))
    for i, k in enumerate(num_drafts):
        for j in range(k):
            input_ids[token_index[i, j + 1]] = argmax[token_index[i, j]]
    input_ids[token_index[0, 2]] = (argmax[token_index[0, 1]] + 1) % vocab_size    # sequence 0: rejected at its second draft
    input_ids[token_index[5, 3]] = (argmax[token_index[5, 2]] + 1) % vocab_size    # sequence 5: rejected at its last draft
    drafts = input_ids[token_index[:, 1:]]
    layout_args = (None, None) if layout == "grid" else (token_index.to(DEVICE), num.to(DEVICE))
    return logits.to(DEVICE), drafts.to(DEVICE), layout_args


@pytest.mark.parametrize("layout", ["grid", "varlen", "pad"])
@pytest.mark.parametrize("one_hot", [True, False])
def test_greedy_rows_match_the_torch_path(layout, one_hot):
    logits, drafts, (token_index, num_drafts) = batch(layout, 37)
    temperatures = torch.zeros(len(NUM_DRAFTS), device=DEVICE)
    q = {} if one_hot else {"draft_logits": torch.randn(*drafts.shape, 37, device=DEVICE), "draft_log_norms": torch.randn(drafts.shape, device=DEVICE)}
    out = fused_reject(logits, temperatures, drafts, token_index, num_drafts, block=8, **q)
    expected = RejectionSampler().torch_forward(logits, temperatures, drafts, token_index, num_drafts, **q)
    assert torch.equal(out, expected), (out, expected)
    assert out.dtype == torch.int64 and out.shape == (len(NUM_DRAFTS), drafts.size(1) + 1)
    accepted = accepted_token_ids(out.tolist())
    assert len(accepted[0]) == 2 and accepted[5] == out[5, :3].tolist()


def test_bf16_logits_and_ties_across_tiles():
    logits, drafts, _ = batch("grid", 37, torch.bfloat16)
    rows = logits.view(len(NUM_DRAFTS), 4, -1)
    rows[1, 0, 2] = rows[1, 0, 30] = rows[1, 0].max() + 1    # a tie across tiles: the first index is the argmax
    drafts[1, 0] = 30                                        # so this draft is rejected and the token is 2
    temperatures = torch.zeros(len(NUM_DRAFTS), device=DEVICE)
    out = fused_reject(logits, temperatures, drafts, block=8)
    assert out[1, 0] == 2 and (out[1, 1:] == -1).all()
    assert torch.equal(out, RejectionSampler().torch_forward(logits, temperatures, drafts))


def peaked(vocab_size, *tokens):
    """A logits row with every token but these at -inf (softmax spread over them)."""
    row = torch.full((vocab_size,), float("-inf"))
    row[list(tokens)] = 0.0
    return row


@pytest.mark.parametrize("ragged", [False, True])
def test_certain_drafts_are_kept_and_impossible_ones_replaced_by_another_token(ragged):
    # At temperature 1: a draft that is the only finite logit has p = 1 and is accepted; one at -inf
    # has p = 0 and is rejected, and the token after it is drawn from p without it.
    V, k = 16, 3
    rows = [[peaked(V, 3), peaked(V, 9), peaked(V, 12), peaked(V, 7)],     # all three kept, then the only token left
            [peaked(V, 5), peaked(V, 1), peaked(V, 2), peaked(V, 3)],      # draft 4 is impossible: 5
            [peaked(V, 3), peaked(V, 11), peaked(V, 1), peaked(V, 2)],     # kept, then 6 is impossible: 11
            [peaked(V, 0), peaked(V, 8, 15), peaked(V, 4), peaked(V, 2)]]  # kept, then 8 or 15 (one of them is the draft)
    logits = torch.stack([row for seq in rows for row in seq]).to(DEVICE)
    drafts = torch.tensor([[3, 9, 12], [4, 1, 2], [3, 6, 1], [0, 15, 4]], device=DEVICE)
    temperatures = torch.ones(4, device=DEVICE)
    if ragged:    # the same rows stored in reverse order, found through token_index
        logits = logits.flip(0)
        layout = (torch.arange(15, -1, -1, device=DEVICE).view(4, 4), torch.full((4,), k, device=DEVICE))
    else:
        layout = (None, None)
    for seed in range(4):
        torch.manual_seed(seed)
        out = fused_reject(logits, temperatures, drafts, *layout, block=8).tolist()
        assert out[0] == [3, 9, 12, 7] and out[1] == [5, -1, -1, -1] and out[2] == [3, 11, -1, -1]
        assert out[3] in ([0, 15, 4, 2], [0, 8, -1, -1])


def test_a_ragged_sequence_without_drafts_samples_its_row_with_nothing_left_out():
    # Sequence 0: rows 0-1 (one draft); sequences 1 and 2: rows 2 and 3, no drafts. Their padded
    # "drafts" are their own input ids (6, 5), which must not be left out of the sample.
    V = 16
    logits = torch.stack([peaked(V, 9), peaked(V, 4), peaked(V, 6, 7), peaked(V, 5)]).to(DEVICE)
    token_index, _, num_drafts = ModelRunner.ragged_layout([1, 0, 0])
    drafts = torch.tensor([0, 9, 6, 5])[token_index[:, 1:]]    # the input ids of the rows, as the model runner gathers them
    assert drafts.tolist() == [[9], [6], [5]]
    seen = set()
    for seed in range(8):
        torch.manual_seed(seed)
        out = fused_reject(logits, torch.ones(3, device=DEVICE), drafts.to(DEVICE), token_index.to(DEVICE), num_drafts.to(DEVICE), block=8).tolist()
        assert out[0] == [9, 4] and out[2] == [5, -1]
        assert out[1][0] in (6, 7) and out[1][1] == -1
        seen.add(out[1][0])
    assert seen == {6, 7}


@pytest.mark.parametrize("layout", ["grid", "pad"])
def test_with_draft_logits_a_draft_is_kept_where_q_equals_p_and_the_residual_drawn_where_it_is_not(layout):
    # Sequence 0: q = p at both drafts, every draft accepted, then 6. Sequence 1: q one-hot at 8 and
    # p(8) = 1/2, kept half the time (then 9, kept, and 10); else the residual max(0, p - q) is 7.
    # The padded layout gives sequence 1 a single draft behind a dummy row (13), with its rows found
    # through token_index.
    V, k = 16, 2
    rows = [peaked(V, 1, 2, 3), peaked(V, 4, 5), peaked(V, 6), peaked(V, 7, 8), peaked(V, 9), peaked(V, 10)]
    draft_logits = torch.stack([peaked(V, 1, 2, 3), peaked(V, 4, 5), peaked(V, 8), peaked(V, 9)]).view(2, k, V)
    drafts = torch.tensor([[2, 5], [8, 9]])
    args = (None, None)
    if layout == "pad":
        rows = rows[:3] + [peaked(V, 13), peaked(V, 7, 8), peaked(V, 10)]
        token_index, _, num_drafts = ModelRunner.ragged_layout([2, 1], pad=True)
        assert token_index.tolist() == [[0, 1, 2], [4, 5, 5]]
        args = (token_index.to(DEVICE), num_drafts.to(DEVICE))
        drafts[1, 1] = 10    # (its padded draft: the input id of its last row)
    temperatures = torch.ones(2, device=DEVICE)
    log_norms = torch.logsumexp(draft_logits, dim=-1)
    target = torch.stack(rows).to(DEVICE)
    kept = 0
    for seed in range(12):
        torch.manual_seed(seed)
        out = fused_reject(target, temperatures, drafts.to(DEVICE), *args, draft_logits=draft_logits.to(DEVICE), draft_log_norms=log_norms.to(DEVICE), block=8).tolist()
        assert out[0] == [2, 5, 6]
        assert out[1] in (([8, 9, 10], [7, -1, -1]) if layout == "grid" else ([8, 10, -1], [7, -1, -1]))
        kept += out[1][0] == 8
    assert 0 < kept < 12


def frequencies(tokens, vocab_size):
    return torch.bincount(tokens.cpu(), minlength=vocab_size).double() / max(tokens.numel(), 1)


def within(freq, probs, n, sigmas=4.5):
    """freq is the empirical distribution of n draws from probs, to sigmas standard errors."""
    return bool(((freq - probs).abs() <= sigmas * (probs * (1 - probs) / n).sqrt() + 1e-9).all())


TARGET = [[2.0, 1.5, 0.5, 0.0, -1.0, -2.0], [0.0, 1.0, 2.0, 0.5, -0.5, 1.5]]
DRAFT = [[1.0, 2.0, 0.0, 0.5, -1.0, 0.0]]


@pytest.mark.parametrize("one_hot", [True, False])
def test_the_first_token_follows_p_and_the_acceptance_rate_is_the_rule_s(one_hot):
    # One draft per sequence, 400 sequences, temperature 0.8: the first output token follows p
    # whatever was drafted; the draft is accepted with p(d) (one-hot) or sum(min(p, q)) (drafts
    # drawn from q); after a rejection the token follows norm(p without d) or norm(max(0, p - q)).
    n, T = 400, 0.8
    torch.manual_seed(0)
    target, draft = torch.tensor(TARGET), torch.tensor(DRAFT)
    p, q = torch.softmax(target / T, dim=-1).double(), torch.softmax(draft / T, dim=-1).double()
    if one_hot:
        drafts = torch.zeros(n, 1, dtype=torch.int64)    # always the likeliest token, 0
        accept, residual = p[0, 0], torch.cat([torch.zeros(1), p[0, 1:] / (1 - p[0, 0])])
        q_args = {}
    else:
        drafts = torch.multinomial(q[0], n, replacement=True).unsqueeze(1)
        accept = torch.minimum(p[0], q[0]).sum()
        residual = (p[0] - q[0]).clamp_min(0) / (p[0] - q[0]).clamp_min(0).sum()
        draft_logits = draft.unsqueeze(0).expand(n, -1, -1).contiguous()
        q_args = {"draft_logits": draft_logits.to(DEVICE), "draft_log_norms": torch.logsumexp(draft_logits / T, dim=-1).to(DEVICE)}
    out = fused_reject(target.repeat(n, 1).to(DEVICE), torch.full((n,), T, device=DEVICE), drafts.to(DEVICE), block=8, **q_args).cpu()
    assert within(frequencies(out[:, 0], 6), p[0], n)
    kept = out[:, 0] == drafts[:, 0]
    rate = kept.double().mean()
    assert abs(rate - accept) <= 4.5 * (accept * (1 - accept) / n).sqrt(), (rate, accept)
    assert within(frequencies(out[~kept, 0], 6), residual, int((~kept).sum()))
    assert (out[~kept, 1] == -1).all() and (out[kept, 1] >= 0).all()
    assert within(frequencies(out[kept, 1], 6), p[1], int(kept.sum()))
    if one_hot:
        assert (out[~kept, 0] != 0).all()    # never the rejected draft


def test_manual_seed_fixes_the_outcome_and_calls_differ():
    logits, drafts, _ = batch("grid", 37)
    temperatures = torch.ones(len(NUM_DRAFTS), device=DEVICE)
    torch.manual_seed(5)
    first = fused_reject(logits, temperatures, drafts, block=8)
    second = fused_reject(logits, temperatures, drafts, block=8)
    torch.manual_seed(5)
    assert torch.equal(first, fused_reject(logits, temperatures, drafts, block=8))
    assert not torch.equal(first, second)


def test_the_sampler_runs_the_kernels_on_the_gpu_and_torch_elsewhere(monkeypatch):
    logits, drafts, _ = batch("grid", 37)
    temperatures = torch.zeros(len(NUM_DRAFTS), device=DEVICE)
    calls = []
    from nanovllm.layers import sampler

    monkeypatch.setattr(sampler, "fused_reject", lambda *args, **kwargs: calls.append(1) or fused_reject(*args, **kwargs))
    out = RejectionSampler()(logits, temperatures, drafts)
    assert torch.equal(out, RejectionSampler().torch_forward(logits, temperatures, drafts))
    assert calls == ([1] if logits.is_cuda else [])
    monkeypatch.setattr(sampler, "TRITON_REJECTION", False)
    RejectionSampler()(logits, temperatures, drafts)
    assert len(calls) == (1 if logits.is_cuda else 0)
