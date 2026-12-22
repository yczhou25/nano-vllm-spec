"""Replay a bench_spec run of adaptive k by cost on the CPU, with the real Scheduler and the step
times of a recorded A40 row: each decode step of k drafts at batch size b and x KV tokens takes the
time of that row's step_ms line for b's bucket and k (c_k + s * x, with 1% noise), and every
sequence accepts its drafts at the row's per-position rates (acc_pos, cumulative: position j is
accepted with every position before it). Each run with the same seed sees the same requests and the
same draft outcomes: at every position of a sequence, how many drafts in a row would be accepted
there is drawn once, so two runs differ only by the numbers of drafts they chose. The workload is bench_spec's: --num-prompts requests, run
--batch-size at a time, each prompt --prompt-tokens long and generating up to --max-tokens.

It runs fixed k = 0..K; k by cost as in A40 job 1770341 (a probe every 16 steps, every bucket timing
every k itself), with the probe backoff, with the backoff and the lines borrowed between buckets, with
near ties going to more drafts as well, and with the times that aged out kept as stale times, a k on
them timed again only near the best (the default); and an oracle that knows the step times and
rates (no timing steps, no probes). So the cost of the timing and probe steps can be read off, and
changes to them tried, without a GPU. --decompose adds the default with the true acceptance rates in
place of the measured ones, and with step times that never age. The time model only holds near the
context lengths the row measured, and the acceptance is the batch's average, the same for every sequence.

    python bench_k_replay.py docs/benchmarks/qwen3-8b-a40-kcost2.txt chat32_eagle_cost
"""
import argparse
import os
import random
import re
import sys
import types

import torch

if not torch.cuda.is_available():    # the scheduler only; stub the GPU kernels' imports (as the CPU tests do)
    os.environ.setdefault("TRITON_INTERPRET", "1")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests"))
    import cpu_shims  # noqa: F401

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def untimed_line(timed: dict[int, tuple[float, float]], k: int) -> tuple[float, float]:
    """A k with no time left in the row (k<n>=-: its times aged out): in between the nearest timed
    k on either side, or the nearest one if it has only one."""
    below = max((j for j in timed if j < k), default=None)
    above = min((j for j in timed if j > k), default=None)
    if below is None or above is None:
        return timed[above if below is None else below]
    share = (k - below) / (above - below)
    return tuple(a + share * (b - a) for a, b in zip(timed[below], timed[above]))


def read_row(path: str, name: str):
    """The per-position acceptance rates and the step-time lines {bucket: [(c_k s, s_k s/token)]} of a row."""
    acceptance, lines = None, {}
    with open(path) as f:
        rows = [line for line in f if line.startswith(name + " ")]
    for line in rows:
        if " step_ms " in line:
            bucket = int(re.search(r"bucket=(\d+)", line).group(1))
            timed = {int(k): (float(c) / 1e3, float(s) / 1e6) for k, c, s in re.findall(r"k(\d+)=([\d.]+)\+([\d.]+)/", line)}
            num_ks = len(re.findall(r" k\d+=", line))
            lines[bucket] = [timed[k] if k in timed else untimed_line(timed, k) for k in range(num_ks)]
        else:
            acceptance = [float(a) for a in re.search(r"acc_pos=([\d.,]+)", line).group(1).split(",")]
    assert acceptance and lines, f"no row {name} with step_ms lines in {path}"
    return acceptance, lines


class TrueAcceptance(Scheduler):
    """Chooses k by its measured step times, but with the true acceptance rates."""
    def num_drafts_by_cost(self, batch_size, kv_tokens):
        measured, self.acceptance = self.acceptance, [1.0] + list(self.true_acceptance)
        try:
            return super().num_drafts_by_cost(batch_size, kv_tokens)
        finally:
            self.acceptance = measured


class Oracle(Scheduler):
    """Knows the true step times and rates: no timing steps, no probes."""
    def num_drafts_by_cost(self, batch_size, kv_tokens):
        line = self.true_lines[self.step_time_bucket(batch_size)]
        expected = [1.0]
        for a in self.true_acceptance[:self.num_speculative_tokens]:
            expected.append(expected[-1] + a)
        rates = [expected[k] / (c + s * kv_tokens) for k, (c, s) in enumerate(line[:self.num_speculative_tokens + 1])]
        return max(range(len(rates)), key=lambda k: (rates[k], -k))


def replay(acceptance, lines, k, by_cost, args, probe_interval_max=None, borrow=True, margin=None, stale=True, oracle=False, true_acceptance=False, max_age=None):
    """Simulated seconds and tokens of the whole run, and decode steps by k."""
    rng = random.Random(args.seed)
    Sequence.block_size = 256
    config = types.SimpleNamespace(max_num_seqs=512, max_num_batched_tokens=16384, eos=-1, kvcache_block_size=256, num_kvcache_blocks=4096,
                                   num_speculative_tokens=k, speculative_model=None, speculative_disable_by_batch_size=None,
                                   speculative_min_acceptance=None, speculative_per_sequence=False, speculative_k_by_cost=by_cost, async_scheduling=False)
    scheduler = (Oracle if oracle else TrueAcceptance if true_acceptance else Scheduler)(config)
    if probe_interval_max is not None:
        scheduler.PROBE_INTERVAL_MAX = probe_interval_max
    if margin is not None:
        scheduler.MORE_DRAFTS_MARGIN = margin
    if max_age is not None:
        scheduler.STEP_TIME_MAX_AGE = max_age
    scheduler.BORROW_STEP_TIMES = borrow
    scheduler.KEEP_STALE_STEP_TIMES = stale
    scheduler.true_acceptance = acceptance
    if oracle:
        scheduler.true_lines, scheduler.true_acceptance = lines, acceptance
        scheduler.PROBE_INTERVAL = 10 ** 9
    lengths = [args.max_tokens if rng.random() >= args.early_stop else rng.randint(args.max_tokens // 5, args.max_tokens) for _ in range(args.num_prompts)]
    # Drafts in a row that would be accepted at each position of each request: at least j with
    # probability acceptance[j - 1], from one uniform draw per position.
    runs = {}
    noise = random.Random(f"{args.seed}/noise")
    seconds = tokens = 0
    steps = [0] * (k + 1)
    for first in range(0, args.num_prompts, args.batch_size):
        for i, length in enumerate(lengths[first:first + args.batch_size], first):
            seq = Sequence([1] * args.prompt_tokens, SamplingParams(max_tokens=length, ignore_eos=True))
            draws = random.Random(f"{args.seed}/{i}")
            runs[seq.seq_id] = [sum(u < a for a in acceptance) for u in (draws.random() for _ in range(length + 1))]
            scheduler.add(seq)
        timed = False    # the engine times a decode step that follows a decode step (LLMEngine.time_decode_step)
        while not scheduler.is_finished():
            seqs, is_prefill = scheduler.schedule()
            num_drafts = seqs[0].num_scheduled_tokens - 1
            batch = scheduler.commit(seqs, is_prefill)
            if is_prefill:
                scheduler.postprocess(batch, [1] * len(seqs))
                timed = False
                continue
            outputs = [[1] * (min(runs[seq.seq_id][seq.num_completion_tokens], num_drafts) + 1) if k else 1 for seq in seqs]
            kv_tokens = sum(start for _, _, start, _, _ in batch)
            c, s = lines[scheduler.step_time_bucket(len(seqs))][num_drafts]
            step = (c + s * kv_tokens) * (1 + args.noise * noise.gauss(0, 1))
            before = sum(seq.num_completion_tokens for seq in seqs)
            scheduler.postprocess(batch, outputs)
            tokens += sum(seq.num_completion_tokens for seq in seqs) - before
            seconds += step
            steps[num_drafts] += 1
            if by_cost and timed:
                scheduler.record_step_time(len(seqs), num_drafts, kv_tokens, step)
            timed = True
    return seconds, tokens + args.num_prompts, steps    # (and the token each prefill sampled)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", help="a bench_spec results file with step_ms lines (docs/benchmarks/...)")
    parser.add_argument("row", help="the row name: a k-by-cost row, whose step_ms lines give the step times")
    parser.add_argument("--num-prompts", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--prompt-tokens", type=int, default=44)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--early-stop", type=float, default=0.12, help="share of requests that stop early, at a uniform length between max_tokens / 5 and max_tokens")
    parser.add_argument("--noise", type=float, default=0.01, help="relative standard deviation of a step's time")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--decompose", action="store_true", help="also run the default with the true acceptance rates, and with step times that never age")
    args = parser.parse_args()

    acceptance, lines = read_row(args.file, args.row)
    K = len(acceptance)
    runs = [(f"fixed k={k}", {"k": k, "by_cost": False}) for k in range(K + 1)]
    runs += [("cost, probe every 16", {"k": K, "by_cost": True, "probe_interval_max": 16, "borrow": False, "margin": 0.0, "stale": False}),
             (f"cost, probe backoff to {Scheduler.PROBE_INTERVAL_MAX}", {"k": K, "by_cost": True, "borrow": False, "margin": 0.0, "stale": False}),
             ("cost, backoff, borrowed lines", {"k": K, "by_cost": True, "margin": 0.0, "stale": False}),
             ("cost, + near ties to more drafts", {"k": K, "by_cost": True, "stale": False}),
             ("cost, + stale times kept", {"k": K, "by_cost": True}),
             ("oracle (no timing, no probes)", {"k": K, "by_cost": True, "oracle": True})]
    if args.decompose:
        runs += [("default, true acceptance", {"k": K, "by_cost": True, "true_acceptance": True}),
                 ("default, times never age", {"k": K, "by_cost": True, "max_age": 10 ** 9})]
    print(f"{args.row}: acceptance {acceptance}, buckets {sorted(lines)}, {args.num_prompts} prompts at batch {args.batch_size}, {args.seeds} seeds")
    results = {}
    for name, kwargs in runs:
        total_seconds = total_tokens = 0
        total_steps = None
        for seed in range(args.seeds):
            args.seed = seed
            seconds, tokens, steps = replay(acceptance, lines, args=args, **kwargs)
            total_seconds += seconds
            total_tokens += tokens
            total_steps = steps if total_steps is None else [a + b for a, b in zip(total_steps, steps)]
        results[name] = total_tokens / total_seconds
        print(f"{name:34s} {results[name]:8.1f} tok/s  k_steps={','.join(str(n // args.seeds) for n in total_steps)}")
    best_fixed = max(results[f"fixed k={k}"] for k in range(K + 1))
    print("against the best fixed k: " + ", ".join(f"{name} {results[name] / best_fixed - 1:+.2%}" for name, _ in runs[K + 1:]))


if __name__ == "__main__":
    main()
