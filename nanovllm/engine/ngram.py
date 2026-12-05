import torch

from nanovllm.engine.sequence import Sequence


class NgramProposer:
    """Draft tokens by prompt lookup: find the latest earlier occurrence of the sequence's last n
    tokens (n from max_n down to 1) and propose the tokens that followed it. If the match runs
    into the end of the sequence, the repeating pattern is continued."""

    def __init__(self, num_tokens: int, max_n: int = 4):
        self.num_tokens = num_tokens
        self.max_n = max_n
        # seq_id -> [number of indexed positions, {n-gram: position right after its latest occurrence}]
        self.index: dict[int, list] = {}

    def propose(self, seq: Sequence) -> list[int]:
        token_ids = seq.token_ids
        num_tokens = len(token_ids)
        state = self.index.setdefault(seq.seq_id, [1, {}])
        num_indexed, table = state
        # Index the n-grams ending before the last token, so a lookup never finds the suffix itself.
        for c in range(num_indexed, num_tokens):
            for n in range(1, min(self.max_n, c) + 1):
                table[tuple(token_ids[c - n:c])] = c
        state[0] = max(num_indexed, num_tokens)
        for n in range(min(self.max_n, num_tokens - 1), 0, -1):
            c = table.get(tuple(token_ids[num_tokens - n:]))
            if c is not None:
                break
        else:
            return [token_ids[-1]] * self.num_tokens
        drafts = token_ids[c:c + self.num_tokens]
        period = num_tokens - c
        while len(drafts) < self.num_tokens:
            drafts.append(drafts[len(drafts) - period])
        return drafts

    def forget(self, seq: Sequence):
        self.index.pop(seq.seq_id, None)


def ngram_drafts(history: torch.Tensor, lengths: torch.Tensor, num_drafts: int, max_n: int = 4) -> torch.Tensor:
    """NgramProposer.propose for a batch, on the device of history: row b of the (B, K) result
    is the drafts for the tokens history[b, :lengths[b]] (lengths >= 1; what follows them in a
    row is never read). With async scheduling the newest tokens are only on the GPU, so the
    lookup has to run there.

    For every n from 1 to max_n, a column c matches when the n tokens before it, c - n .. c - 1,
    equal the last n tokens: the AND over i = 1..n of row[c - i] == row[length - i], built up one
    shift at a time, so all n cost max_n comparisons per token. As in NgramProposer, c runs over
    n .. length - 1 (an n-gram ending before the last token), the largest n with a match wins and
    within it the latest c. c >= n needs no test of its own: the shifts fill with -1, which no
    token equals (so with length <= n nothing matches either). The drafts are
    row[c + j mod (length - c)]: the tokens after the match, and the pattern repeated if they
    run into the end; with no match, c = length - 1 repeats the last token."""
    width = history.size(1)
    cols = torch.arange(width, device=history.device)
    last = (lengths - 1).unsqueeze(1)
    inside = cols <= last    # c <= length - 1: an n-gram ending before the last token
    best = lengths - 1
    match = torch.ones_like(history, dtype=torch.bool)
    for n in range(1, max_n + 1):
        before = torch.nn.functional.pad(history, (n, 0), value=-1)[:, :width]    # before[:, c] = row[c - n]
        suffix = history.gather(1, (last - (n - 1)).clamp_min(0))    # row[length - n]
        match &= before == suffix
        found = torch.where(match & inside, cols, -1).amax(dim=1)
        best = torch.where(found >= 0, found, best)    # a longer match wins
    period = (lengths - best).unsqueeze(1)
    index = best.unsqueeze(1) + torch.arange(num_drafts, device=history.device) % period
    return history.gather(1, index)


class NgramHistory:
    """Each scheduled sequence's tokens on the GPU, a row per sequence, for ngram_drafts with
    async scheduling. The tokens the CPU knows are uploaded once, the new ones every step; the
    in-flight step's accepted tokens, known only on the GPU, are written after them. A sequence
    keeps its row while it is scheduled; the rows of sequences a step leaves out are freed first
    (finished, preempted, or waiting for the step in flight), so max_num_seqs rows suffice, and a
    sequence that comes back uploads its tokens again. Nothing here waits for the GPU: the
    uploads are pinned and non-blocking, and the in-flight tokens a sequence did not get (-1)
    are written to a scratch column past the width. Tokens are kept as int32 (max_num_seqs rows
    of max_model_len: 8 MB at 512 x 4096)."""

    def __init__(self, num_rows: int, width: int, device: torch.device | str = "cuda"):
        self.width = width
        self.tokens = torch.zeros(num_rows, width + 1, dtype=torch.int32, device=device)    # + the scratch column
        self.free = list(range(num_rows - 1, -1, -1))
        self.rows: dict[int, list[int]] = {}    # seq_id -> [row, tokens uploaded]

    def to_device(self, values: list[int], dtype: torch.dtype = torch.int64) -> torch.Tensor:
        tensor = torch.tensor(values, dtype=dtype)
        if self.tokens.is_cuda:
            return tensor.pin_memory().to(self.tokens.device, non_blocking=True)
        return tensor.to(self.tokens.device)

    def update(self, seqs: list[Sequence], output: torch.Tensor | None = None, inflight_rows: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """The rows of seqs and their lengths (on the device): the tokens the CPU knows, then
        those the in-flight step accepted (output[inflight_rows[b]], -1 padded; a sequence with
        inflight_rows[b] < 0 has nothing in flight)."""
        scheduled = {seq.seq_id for seq in seqs}
        for seq_id in [seq_id for seq_id in self.rows if seq_id not in scheduled]:
            self.free.append(self.rows.pop(seq_id)[0])
        stride = self.width + 1
        rows, flat, values = [], [], []
        for seq in seqs:
            state = self.rows.get(seq.seq_id)
            if state is None:
                state = self.rows[seq.seq_id] = [self.free.pop(), 0]
            row, uploaded = state
            num_tokens = len(seq)
            assert num_tokens + (seq.num_inflight if output is not None else 0) <= self.width, \
                f"sequence of {num_tokens} tokens and {seq.num_inflight} in flight in a history {self.width} wide"
            flat.extend(range(row * stride + uploaded, row * stride + num_tokens))
            values.extend(seq.token_ids[uploaded:num_tokens])
            state[1] = num_tokens
            rows.append(row)
        if flat:
            self.tokens.view(-1)[self.to_device(flat)] = self.to_device(values, self.tokens.dtype)
        lengths = self.to_device([len(seq) for seq in seqs])
        rows = self.to_device(rows)
        if output is not None:
            # The in-flight step's tokens go after the known ones; the next update overwrites them
            # with the same tokens once the CPU has them.
            inflight = output[inflight_rows.clamp_min(0)]
            got = (inflight >= 0) & (inflight_rows >= 0).unsqueeze(1)
            cols = torch.where(got, lengths.unsqueeze(1) + torch.arange(inflight.size(1), device=inflight.device), self.width)
            self.tokens.view(-1)[(rows.unsqueeze(1) * stride + cols).view(-1)] = inflight.view(-1).to(self.tokens.dtype)
            lengths = lengths + got.sum(dim=1)
        return rows, lengths

    def drafts(self, seqs: list[Sequence], num_drafts: int, max_n: int = 4, output: torch.Tensor | None = None, inflight_rows: torch.Tensor | None = None) -> torch.Tensor:
        rows, lengths = self.update(seqs, output, inflight_rows)
        # Only as many columns as the longest sequence can have (the CPU knows that bound without
        # waiting for the GPU), so the lookup scales with the context, not with the width.
        bound = max(len(seq) + (seq.num_inflight if output is not None else 0) for seq in seqs)
        return ngram_drafts(self.tokens[rows, :bound], lengths, num_drafts, max_n)
