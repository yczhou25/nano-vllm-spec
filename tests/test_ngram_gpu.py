"""Prompt-lookup drafts computed on the device (ngram_drafts, NgramHistory), for async scheduling,
where the newest tokens exist only on the GPU: every draft must equal NgramProposer's on the same
tokens. Run on the CPU here; the same tensor code runs on the GPU."""
import random

import torch

from nanovllm.engine.ngram import NgramHistory, NgramProposer, ngram_drafts
from nanovllm.engine.sequence import Sequence


def cpu_drafts(token_ids, num_drafts, max_n=4):
    return NgramProposer(num_drafts, max_n).propose(Sequence(list(token_ids)))


def device_drafts(rows, num_drafts, max_n=4, width=None, garbage=None):
    """ngram_drafts on rows padded to width with garbage (tokens that must never be read)."""
    width = width or max(map(len, rows))
    history = torch.tensor([row + [garbage if garbage is not None else -7] * (width - len(row)) for row in rows])
    return ngram_drafts(history, torch.tensor([len(row) for row in rows]), num_drafts, max_n).tolist()


def test_the_same_drafts_as_the_cpu_proposer():
    rows = [[1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4], [4, 8, 1, 2, 4, 9, 1, 2, 4], [7, 1, 2, 1, 2], [4, 4, 4], [1, 2, 3], [5]]
    for num_drafts in (1, 2, 3, 5):
        assert device_drafts(rows, num_drafts) == [cpu_drafts(row, num_drafts) for row in rows]
    assert device_drafts(rows, 3)[:4] == [[5, 6, 7], [9, 1, 2], [1, 2, 1], [4, 4, 4]]
    assert device_drafts(rows, 2)[4:] == [[3, 3], [5, 5]]    # no match: the last token


def test_random_sequences_and_the_tokens_past_their_length_are_never_read():
    rng = random.Random(0)
    for trial in range(300):
        vocab = rng.randint(1, 6)    # small: many repeats, ties between n and c
        rows = [[rng.randrange(vocab) for _ in range(rng.randint(1, 50))] for _ in range(rng.randint(1, 8))]
        num_drafts, max_n = rng.randint(1, 7), rng.randint(1, 4)
        expected = [cpu_drafts(row, num_drafts, max_n) for row in rows]
        width = max(map(len, rows)) + rng.randint(0, 10)
        for garbage in (-1, 0, rng.randrange(vocab)):    # padding equal to a real token, or to the shift's fill value
            assert device_drafts(rows, num_drafts, max_n, width, garbage) == expected, (trial, rows, num_drafts, max_n, garbage)


def test_the_longest_match_wins_and_then_the_latest():
    # Last tokens 1 2: the 2-gram matched at c = 3 (after "1 2" at 1..2) beats the later 1-gram "2" at c = 6.
    row = [0, 1, 2, 8, 5, 2, 9, 1, 2]
    assert device_drafts([row], 1) == [[8]] == [cpu_drafts(row, 1)]
    # Two occurrences of the same 2-gram: the later one.
    row = [1, 2, 7, 1, 2, 8, 1, 2]
    assert device_drafts([row], 1) == [[8]] == [cpu_drafts(row, 1)]


def seq_with(token_ids, num_inflight=0):
    seq = Sequence(list(token_ids))
    seq.num_inflight = num_inflight
    return seq


def test_the_history_follows_sequences_through_steps_with_tokens_in_flight():
    """Steps of an async engine: each step the CPU knows some of every sequence's tokens and the
    step in flight holds the rest (1 to K + 1 accepted tokens, -1 padded, at its own row). Some
    sequences sit a step out and come back (their rows are freed and reused); the drafts must be
    the CPU proposer's on all the tokens, and the rows must hold them."""
    rng = random.Random(1)
    K, max_n, width = 3, 3, 400
    history = NgramHistory(num_rows=4, width=width, device="cpu")
    tokens = {seq_id: [rng.randrange(4) for _ in range(rng.randint(1, 20))] for seq_id in range(6)}
    seqs = {seq_id: seq_with(tokens[seq_id]) for seq_id in tokens}
    for seq_id, seq in seqs.items():
        seq.seq_id = seq_id
    inflight = {}    # seq_id -> tokens the previous step accepted, not yet on the CPU
    for step in range(120):
        batch = rng.sample(sorted(seqs), rng.randint(1, 4))
        # The tokens of sequences that were in flight but are not in this batch reach the CPU first.
        for seq_id in list(inflight):
            if seq_id not in batch or rng.random() < 0.3:
                seqs[seq_id].token_ids.extend(inflight.pop(seq_id))
                seqs[seq_id].num_tokens = len(seqs[seq_id].token_ids)
                seqs[seq_id].num_inflight = 0
        # The in-flight step had its own order of rows, and a row of a sequence not scheduled now.
        order = rng.sample(range(len(batch)), len(batch))    # its row p held batch[order[p]]
        output = torch.tensor([inflight.get(batch[i], []) + [-1] * (K + 1 - len(inflight.get(batch[i], []))) for i in order] + [[2] * (K + 1)])
        inflight_rows = torch.tensor([order.index(i) if inflight.get(batch[i]) else -1 for i in range(len(batch))])
        for i, seq_id in enumerate(batch):
            seqs[seq_id].num_inflight = len(inflight.get(seq_id, []))
        batch_seqs = [seqs[seq_id] for seq_id in batch]
        drafts = history.drafts(batch_seqs, K, max_n, output, inflight_rows).tolist()
        full = [seqs[seq_id].token_ids + inflight.get(seq_id, []) for seq_id in batch]
        assert drafts == [cpu_drafts(row, K, max_n) for row in full], step
        for seq_id, row in zip(batch, full):
            assert history.tokens[history.rows[seq_id][0], :len(row)].tolist() == row
        # This step accepts 1 to K + 1 tokens per sequence; they stay in flight for the next.
        for seq_id in batch:
            seqs[seq_id].token_ids.extend(inflight.pop(seq_id, []))
            seqs[seq_id].num_tokens = len(seqs[seq_id].token_ids)
            inflight[seq_id] = [rng.randrange(4) for _ in range(rng.randint(1, K + 1))]
    assert len(history.rows) <= 4 and sorted(history.free + [row for row, _ in history.rows.values()]) == [0, 1, 2, 3]


def test_without_tokens_in_flight():
    history = NgramHistory(num_rows=2, width=32, device="cpu")
    seq = seq_with([1, 2, 3, 1, 2])
    assert history.drafts([seq], 3).tolist() == [[3, 1, 2]]
    seq.token_ids.extend([3, 9])
    seq.num_tokens = len(seq.token_ids)
    assert history.drafts([seq], 2).tolist() == [cpu_drafts(seq.token_ids, 2)]
    assert history.rows[seq.seq_id][1] == 7    # uploaded incrementally


def test_an_async_engine_drafts_on_the_device():
    """The engine simulation (engine_sim) with async scheduling and n-gram drafts: every step's
    drafts are checked there against NgramProposer on all of the sequence's tokens, those still in
    flight included; here, that the drafts were looked up on the device, accepted where the outputs
    repeat, and the outputs are the reference's."""
    from engine_sim import make_engine, reference, run_engine

    from nanovllm.sampling_params import SamplingParams

    Sequence.block_size = 4
    engine = make_engine(num_blocks=96, block_size=4, max_num_seqs=3, max_num_batched_tokens=10 ** 6, async_scheduling=True, num_speculative_tokens=4)
    assert engine.scheduler.proposer is None    # nothing proposed on the CPU
    prompts = [[2, 5, 7, 5, 7, 9], [4, 1, 1, 3], [6, 8, 6, 8, 6], [3, 9, 9, 1, 2]]    # even first tokens: periodic outputs (see engine_sim.next_token)
    requests = [(0, prompt, SamplingParams(max_tokens=60, ignore_eos=True)) for prompt in prompts]
    outputs = run_engine(engine, requests)
    assert outputs == {i: reference(prompt, sp) for i, (_, prompt, sp) in enumerate(requests)}
    model = engine.model_runner
    assert model.num_device_ngram_steps > 10
    assert engine.scheduler.num_accepted_tokens > 50
    history = model.runner.ngram_history
    assert len(history.rows) <= 3 and len(history.rows) + len(history.free) == 3    # rows of finished sequences are freed by the next lookup


def test_a_decode_step_scores_the_drafts_looked_up_on_the_device():
    """ModelRunner.decode_logits with async scheduling and n-gram drafts: the inputs the model
    scores hold each sequence's newest token (still in flight) and the drafts NgramProposer
    proposes from all of its tokens."""
    from engine_sim import make_runner

    from nanovllm.utils.context import reset_context

    K = 3
    runner = make_runner(block_size=4, num_speculative_tokens=K)
    runner.ngram_on_device = True
    # On a GPU the runner's inputs go to it (A40 job 1772843: the output of the step in flight was
    # left on the CPU, and indexing it with the rows on the GPU failed).
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runner.ngram_history = NgramHistory(num_rows=2, width=32, device=device)
    known = [[1, 2, 3, 1, 2], [5, 6, 5, 6]]
    inflight = [[3], [5, 6]]    # the in-flight step's accepted tokens, at rows 1 and 0 of its output
    runner.last_token_ids = torch.tensor([[5, 6, -1, -1], [3, -1, -1, -1]], device=device)
    seqs = []
    for i, tokens in enumerate(known):
        seq = seq_with(tokens, num_inflight=1 + K)    # the most the in-flight step may add
        seq.inflight_row = 1 - i
        seq.num_scheduled_tokens = 1 + K
        seq.num_cached_tokens = len(tokens) - 1
        seq.block_table = [3 * i, 3 * i + 1, 3 * i + 2]
        seqs.append(seq)
    scored = []
    runner.run_model = lambda input_ids, positions, is_prefill: scored.append(input_ids.tolist()) or torch.zeros(input_ids.size(0), 8)
    _, _, k = runner.decode_logits(seqs, False)
    reset_context()
    assert k == K
    full = [tokens + more for tokens, more in zip(known, inflight)]
    assert scored == [[token for row in full for token in [row[-1]] + cpu_drafts(row, K)]]
    assert full[0][-1:] + cpu_drafts(full[0], K) == [3, 1, 2, 3]
