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
