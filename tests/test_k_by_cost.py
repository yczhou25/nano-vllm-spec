"""Adaptive k by cost (speculative_k_by_cost): a decode step proposes the number of drafts k with
the most expected tokens per second, (1 + the acceptance rates of positions 1..k) / the step time
of k drafts at this batch size and context, after every k has been timed in the batch's bucket (the
largest first). Step times taken at different context lengths are compared through a line per k in
the KV tokens the step reads. The scheduler is driven directly, with made-up sampler outputs and
step times; the engine's timing of real steps is checked by the engine simulation
(tests/engine_sim.py, the *_cost modes)."""
import types

import pytest
from engine_sim import make_config

from nanovllm.config import cuda_graph_batch_sizes
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

K = 4
# Chat at batch 32 on the A40 with the EAGLE-3 head (jobs 1733657 and 1734939): the acceptance rate
# per position and the step time of k = 0, 2, 3, 4 drafts in ms (k = 1 was not measured: made up).
HEAD_ACCEPTANCE = [0.62, 0.37, 0.20, 0.10]
HEAD_STEP_MS = [29.1, 35.0, 39.5, 41.2, 48.6]


def make_scheduler(num_seqs, max_num_seqs=16, disable_by=None, probe=100, min_samples=2, window=8, max_age=512, eagle=False, prompt_lens=None):
    Sequence.block_size = 4
    scheduler = Scheduler(make_config(num_blocks=1024, block_size=4, max_num_seqs=max_num_seqs, max_num_batched_tokens=10 ** 6,
                                      num_speculative_tokens=K, draft_model=not eagle, eagle=eagle, speculative_disable_by_batch_size=disable_by,
                                      speculative_k_by_cost=True))
    scheduler.PROBE_INTERVAL, scheduler.MIN_STEP_TIME_SAMPLES, scheduler.STEP_TIME_WINDOW, scheduler.STEP_TIME_MAX_AGE = probe, min_samples, window, max_age
    scheduler.ACCEPTANCE_MIN_STEPS = 1
    for i in range(num_seqs):
        scheduler.add(Sequence(list(range(1, 1 + (prompt_lens[i] if prompt_lens else 3))), SamplingParams(max_tokens=10 ** 6, ignore_eos=True)))
    seqs, is_prefill = scheduler.schedule()
    assert is_prefill and len(seqs) == num_seqs
    scheduler.postprocess(scheduler.commit(seqs, True), [5] * num_seqs)
    return scheduler


def decode(scheduler, accepted, step_ms=None):
    """One decode step: every sequence accepts `accepted` drafts (capped at the step's number), and
    the step takes step_ms[k] (as LLMEngine.time_decode_step reports it). Returns k."""
    seqs, is_prefill = scheduler.schedule()
    assert not is_prefill and seqs
    k = seqs[0].num_scheduled_tokens - 1
    assert all(seq.num_scheduled_tokens == k + 1 for seq in seqs)
    batch = scheduler.commit(seqs, False)
    scheduler.postprocess(batch, [[7] * (min(accepted, k) + 1) if k else 7 for _ in seqs])
    if step_ms is not None:
        scheduler.record_step_time(len(seqs), k, sum(start for _, _, start, _, _ in batch), step_ms[k] / 1000)
    return k


def fill(scheduler, batch_size, step_ms, samples=2, kv_tokens=0):
    for k, ms in enumerate(step_ms):
        for _ in range(samples):
            scheduler.record_step_time(batch_size, k, kv_tokens, ms / 1000)


def test_every_k_is_timed_first_from_the_largest_down():
    scheduler = make_scheduler(1)
    ks = [decode(scheduler, 4, [10, 11, 12, 13, 14]) for _ in range(12)]
    # Two steps per k (MIN_STEP_TIME_SAMPLES), K first: its steps also measure every position.
    # Then every draft accepted: 5 tokens in 14 ms beats 1 in 10.
    assert ks == [4, 4, 3, 3, 2, 2, 1, 1, 0, 0, 4, 4]
    assert scheduler.acceptance[1:] == [1.0] * K


def test_the_head_on_chat_proposes_three_drafts_where_the_threshold_proposed_two():
    # Expected tokens per ms: 1/29.1, 1.62/35.0, 1.99/39.5, 2.19/41.2 (best), 2.29/48.6. The A40
    # measured k = 3 fastest (1418 tok/s against 1397 for k = 2 and 1317 for k = 4); the threshold
    # 0.3 settled on 2.
    scheduler = make_scheduler(16)
    scheduler.acceptance[1:] = HEAD_ACCEPTANCE
    fill(scheduler, 16, HEAD_STEP_MS)
    assert scheduler.num_drafts_by_cost(16, 0) == 3
    assert decode(scheduler, 1) == 3


def test_drafts_that_are_mostly_accepted_are_all_proposed():
    # Code editing at batch 1 with the 0.6B draft model: positions accepted 0.92 / 0.86 / 0.83 / 0.80
    # of the time (job 1733657), a step 25.6 ms plus 3.3 ms per draft (13.3 ms for four, at batch 1).
    scheduler = make_scheduler(1)
    scheduler.acceptance[1:] = [0.92, 0.86, 0.83, 0.80]
    fill(scheduler, 1, [25.6, 28.9, 32.2, 35.6, 38.9])
    assert scheduler.num_drafts_by_cost(1, 0) == 4


def test_a_draft_pays_when_it_is_accepted_more_often_than_it_slows_the_step():
    # The next draft adds its acceptance rate to the tokens of a step and its time to the step's:
    # with every position accepted 5% of the time it pays for a step 4% longer, not 6.7%.
    scheduler = make_scheduler(4)
    scheduler.acceptance[1:] = [0.05, 0.0, 0.0, 0.0]
    fill(scheduler, 4, [30.0, 32.0, 33.0, 34.0, 35.0])
    assert scheduler.num_drafts_by_cost(4, 0) == 0
    fill(scheduler, 4, [30.0, 31.2, 33.0, 34.0, 35.0], samples=8)
    assert scheduler.num_drafts_by_cost(4, 0) == 1


def test_near_ties_go_to_more_drafts_by_a_margin_that_shrinks_with_the_batch():
    # Tokens per ms: 1/10 (best), 1.5/15.1 (0.66% less), 1.5/15.2 (1.32% less), 1.5/16 (6.25% less).
    # Batches up to 8 share a bucket: the same lines, a margin of 2% / batch size.
    scheduler = make_scheduler(1)
    scheduler.acceptance[1:] = [0.5, 0.0, 0.0, 0.0]
    fill(scheduler, 1, [10.0, 15.1, 15.2, 16.0, 16.0])
    assert [scheduler.num_drafts_by_cost(b, 0) for b in (1, 2, 4, 8)] == [2, 1, 0, 0]    # the most drafts within 2%, 1%, 0.5%, 0.25%
    assert decode(scheduler, 1) == 2
    scheduler.acceptance[1:] = [0.5, 0.0, 0.0, 0.0]    # (the step measured positions 1 and 2)
    scheduler.MORE_DRAFTS_MARGIN = 0.0
    assert scheduler.num_drafts_by_cost(1, 0) == 0
    fill(scheduler, 1, [10.0, 15.0, 16.0, 16.0, 16.0], samples=8)    # 1/10 = 1.5/15: a tie goes to more drafts
    assert scheduler.num_drafts_by_cost(1, 0) == 1


def test_a_pause_does_not_count():
    # The low median: a step held up now and then (a garbage collection, a page fault) does not make
    # its k look slow; a k that really got slower does.
    scheduler = make_scheduler(1)
    scheduler.acceptance[1:] = [0.5] * K
    fill(scheduler, 1, [10, 30, 30, 30, 11])    # k = 4: 3 tokens in 11 ms, against 1 in 10 for k = 0
    scheduler.record_step_time(1, 4, 0, 0.5)
    scheduler.record_step_time(1, 4, 0, 0.5)
    assert scheduler.num_drafts_by_cost(1, 0) == 4    # 11, 11, 500, 500: 11
    scheduler.record_step_time(1, 4, 0, 0.5)
    assert scheduler.num_drafts_by_cost(1, 0) == 0    # 11, 11, 500, 500, 500: 500


def test_the_window_keeps_the_last_times():
    scheduler = make_scheduler(1, window=3)
    scheduler.acceptance[1:] = [0.5] * K
    fill(scheduler, 1, [10, 30, 30, 30, 50], samples=3)    # k = 4: 3 tokens in 50 ms
    assert scheduler.num_drafts_by_cost(1, 0) == 0
    fill(scheduler, 1, [10, 30, 30, 30, 11])    # two of the three k = 4 times are 11 ms now
    assert [t for _, _, t in scheduler.step_times[8][4]] == [0.05, 0.011, 0.011]
    assert scheduler.num_drafts_by_cost(1, 0) == 4


def test_old_times_are_taken_again_only_where_they_could_still_win():
    # Step times change as the contexts grow or the workload changes: a k whose times are all older
    # than STEP_TIME_MAX_AGE decode steps is proposed again, MIN_STEP_TIME_SAMPLES times, if the
    # line through its old (stale) times puts it within RETIME_MARGIN of the best. Every draft is
    # accepted: 5 tokens in 11 ms beat 1 in 10 and 2 to 4 in 30 by far, and none of those is timed
    # again; 4 in 8.9 ms is 1.1% behind, and k = 3 is.
    def run(step_ms, keep_stale=True):
        scheduler = make_scheduler(1, min_samples=1, max_age=6)
        scheduler.KEEP_STALE_STEP_TIMES = keep_stale
        return [decode(scheduler, 4, step_ms) for _ in range(18)]

    assert run([10, 30, 30, 30, 11]) == [4, 3, 2, 1, 0] + [4] * 13
    assert run([10, 30, 30, 8.9, 11]) == [4, 3, 2, 1, 0, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 3]
    # Without the stale times, every k is timed again, the largest first.
    assert run([10, 30, 30, 30, 11], keep_stale=False) == [4, 3, 2, 1, 0, 4, 4, 4, 4, 3, 2, 1, 0, 4, 4, 4, 4, 3]


def test_stale_times_keep_the_last_window_in_order():
    scheduler = make_scheduler(1, window=3, max_age=6)
    scheduler.acceptance[1:] = [0.5] * K
    fill(scheduler, 1, [10, 30, 30, 30, 50])
    scheduler.decode_step_index += 7
    assert scheduler.num_drafts_by_cost(1, 0) == 0    # every k on stale times: 1/10 against 3/50, k = 0 timed again
    fill(scheduler, 1, [11, 31, 31, 31, 51])
    scheduler.decode_step_index += 7
    assert scheduler.num_drafts_by_cost(1, 0) == 0
    assert all(not samples for samples in scheduler.step_times[8])
    assert [[t for _, _, t in samples] for samples in scheduler.stale_step_times[8]] == [[0.010, 0.011, 0.011], [0.030, 0.031, 0.031], [0.030, 0.031, 0.031], [0.030, 0.031, 0.031], [0.050, 0.051, 0.051]]


def test_the_retime_margin_does_not_shrink_with_the_batch():
    # Every k on stale times, k = 1 1.5% behind k = 0 (2 tokens in 20.3 ms against 1 in 10): at
    # batch 4 it is outside the near-tie margin (2% / 4) but inside RETIME_MARGIN, so it is timed
    # again.
    scheduler = make_scheduler(1, max_age=6)
    scheduler.acceptance[1:] = [1.0, 0.0, 0.0, 0.0]
    fill(scheduler, 4, [10, 20.3, 60, 60, 60])
    scheduler.decode_step_index += 7
    assert scheduler.num_drafts_by_cost(4, 0) == 1
    scheduler.RETIME_MARGIN = 0.0
    assert scheduler.num_drafts_by_cost(4, 0) == 0


def test_the_retime_margin_is_taken_from_the_best_rate_of_all():
    # k = 0 and k = 4 on stale times, k = 1..3 timed recently. k = 0 is the best (1/10); k = 4 at
    # 2/39.6 beats every recent k but is far from k = 0, so it is not timed again.
    scheduler = make_scheduler(1, max_age=6)
    scheduler.acceptance[1:] = [1.0, 0.0, 0.0, 0.0]
    fill(scheduler, 1, [10, 40, 60, 60, 39.6])
    scheduler.decode_step_index += 7
    for k, ms in enumerate([40, 60, 60], 1):
        for _ in range(2):
            scheduler.record_step_time(1, k, 0, ms / 1000)
    assert scheduler.num_drafts_by_cost(1, 0) == 0


def test_a_k_on_stale_times_counts_its_recent_times_too():
    # k = 0 aged out at 10 and 40 ms and was timed once since, at 40: its line goes through all
    # three (the low median 40), not the stale two alone (10, which would make it the best).
    scheduler = make_scheduler(1, min_samples=3, max_age=6)
    scheduler.acceptance[1:] = [1.0, 0.0, 0.0, 0.0]
    scheduler.record_step_time(1, 0, 0, 0.010)
    scheduler.record_step_time(1, 0, 0, 0.040)
    scheduler.decode_step_index += 7
    scheduler.record_step_time(1, 0, 0, 0.040)
    for k, ms in enumerate([30, 60, 60, 60], 1):
        for _ in range(3):
            scheduler.record_step_time(1, k, 0, ms / 1000)
    assert scheduler.num_drafts_by_cost(1, 0) == 1    # 2/30 against 1/40


def test_a_k_on_stale_times_is_judged_by_its_own_line_before_any_borrowed_one():
    scheduler = make_scheduler(1, max_num_seqs=32, max_age=6)
    scheduler.acceptance[1:] = [1.0] * K
    fill(scheduler, 16, [10, 60, 60, 60, 60])    # k = 0 by bucket 16's times (1/10 against 2/60) ...
    scheduler.decode_step_index += 7             # ... which age out
    fill(scheduler, 32, [60, 10, 60, 60, 60])    # k = 1 by bucket 32's, which could lend them
    assert scheduler.num_drafts_by_cost(16, 0) == 0
    scheduler.KEEP_STALE_STEP_TIMES = False      # the times that aged out, gone: bucket 32's lines
    scheduler.stale_step_times[16] = [type(samples)(maxlen=samples.maxlen) for samples in scheduler.stale_step_times[16]]
    assert scheduler.num_drafts_by_cost(16, 0) == 1


def test_batch_sizes_share_a_bucket_by_cuda_graph():
    scheduler = make_scheduler(1, max_num_seqs=600)
    assert [scheduler.step_time_bucket(b) for b in (1, 8, 9, 16, 17, 32, 33, 500, 512, 513)] == [8, 8, 16, 16, 32, 32, 48, 512, 512, 513]
    scheduler.acceptance[1:] = HEAD_ACCEPTANCE
    fill(scheduler, 3, HEAD_STEP_MS)
    assert list(scheduler.step_times) == [8]
    assert scheduler.num_drafts_by_cost(8, 0) == 3    # the same bucket
    assert scheduler.num_drafts_by_cost(9, 0) == 3    # another bucket: nothing timed there yet, bucket 8's lines borrowed (see below)
    assert list(scheduler.step_times) == [8, 16]
    # max_num_seqs not a multiple of 16: batches 17-20 run the graph of 20; below 8, one bucket.
    assert [make_scheduler(1, max_num_seqs=20).step_time_bucket(b) for b in (1, 8, 9, 16, 17, 20)] == [8, 8, 16, 16, 20, 20]
    assert [make_scheduler(1, max_num_seqs=5).step_time_bucket(b) for b in (1, 4, 5)] == [5, 5, 5]


def test_a_new_bucket_borrows_the_lines_of_a_bucket_that_timed_every_k():
    # A batch of 32 shrinking to 16 at its tail: bucket 16 proposes what bucket 32's lines choose,
    # rather than timing every k from K down, and times only the k it proposes.
    scheduler = make_scheduler(1, max_num_seqs=32)
    scheduler.acceptance[1:] = HEAD_ACCEPTANCE
    fill(scheduler, 32, HEAD_STEP_MS)
    assert scheduler.num_drafts_by_cost(16, 0) == 3
    for _ in range(2):
        scheduler.record_step_time(16, 3, 0, 0.8 * HEAD_STEP_MS[3] / 1000)    # 20% faster than in bucket 32
    assert scheduler.num_drafts_by_cost(16, 0) == 3
    assert [len(samples) for samples in scheduler.step_times[16]] == [0, 0, 0, 2, 0]
    scheduler.BORROW_STEP_TIMES = False
    assert scheduler.num_drafts_by_cost(16, 0) == 4    # every k timed in the bucket itself, K first


def test_borrowed_lines_are_scaled_by_the_bucket_s_own_times():
    scheduler = make_scheduler(1, max_num_seqs=32)
    scheduler.acceptance[1:] = [0.6, 0.0, 0.0, 0.0]
    fill(scheduler, 32, [10, 20, 30, 40, 50])    # 1/10 beats 1.6/20
    assert scheduler.num_drafts_by_cost(32, 0) == 0
    # Bucket 16 timed k = 1 at half bucket 32's time: its borrowed k = 0 takes 5 ms, and 1/5 still
    # beats 1.6/10 (unscaled, 1/10 would lose to it). Measured at these KV tokens, the scale holds
    # at others.
    for _ in range(2):
        scheduler.record_step_time(16, 1, 4000, 0.010)
    assert scheduler.num_drafts_by_cost(16, 4000) == 0
    # The lender's times grow with the KV tokens (it measured k = 4 at two context lengths): the
    # scale is taken at the step's KV tokens. At 4000, k = 1 takes 20 + 4 = 24 ms there against 10
    # here (scale 10/24): k = 0 borrows (10 + 4) * 10/24 = 5.8 ms, 1/5.8 against 1.6/10, still k = 0.
    scheduler.record_step_time(32, 4, 4000, 0.054)
    scheduler.record_step_time(32, 4, 4000, 0.054)
    assert scheduler.step_time_lines(scheduler.step_times[32])[0][1] == pytest.approx(1e-6)
    assert scheduler.num_drafts_by_cost(16, 4000) == 0


def test_the_scale_comes_from_the_most_timed_k_the_larger_of_two():
    scheduler = make_scheduler(1, max_num_seqs=32)
    scheduler.acceptance[1:] = [1.0] * K
    fill(scheduler, 32, [10, 60, 60, 60, 60])    # of the k bucket 16 borrows, k = 0 is the best
    for _ in range(2):    # k = 1 at 0.2 times the lender's time, k = 3 at 0.8 times
        scheduler.record_step_time(16, 1, 0, 0.012)
        scheduler.record_step_time(16, 3, 0, 0.048)
    # Scaled by k = 3 (as timed as k = 1, and larger): k = 0 borrows 8 ms, 1/8 loses to 2/12.
    assert scheduler.num_drafts_by_cost(16, 0) == 1
    scheduler.record_step_time(16, 1, 0, 0.012)
    # Now k = 1 is the most timed: scale 0.2, k = 0 borrows 2 ms, and 1/2 wins.
    assert scheduler.num_drafts_by_cost(16, 0) == 0


def test_a_bucket_s_own_times_win_over_borrowed_ones():
    scheduler = make_scheduler(1, max_num_seqs=32)
    scheduler.acceptance[1:] = HEAD_ACCEPTANCE
    fill(scheduler, 32, HEAD_STEP_MS)    # k = 3 there
    fill(scheduler, 16, [10, 30, 30, 30, 30], samples=1)
    assert scheduler.num_drafts_by_cost(16, 0) == 3    # one time each: k = 0 is still borrowed
    fill(scheduler, 16, [10, 30, 30, 30, 30], samples=1)
    assert scheduler.num_drafts_by_cost(16, 0) == 0    # timed twice: its own lines, 1/10 against 2.19/30


def test_the_lender_is_the_nearest_bucket_with_every_k_timed_and_recent_times():
    scheduler = make_scheduler(1, max_num_seqs=64, max_age=6)
    scheduler.acceptance[1:] = [1.0, 1.0, 1.0, 1.0]
    fill(scheduler, 8, [10, 60, 60, 60, 60])      # k = 0 by bucket 8's times
    fill(scheduler, 32, [10, 12, 40, 40, 40])     # k = 1 by bucket 32's
    fill(scheduler, 64, [10, 60, 60, 15, 60])     # k = 3 by bucket 64's
    fill(scheduler, 16, [10, 10, 10, 10, 10], samples=1)    # bucket 16's own: one time each, not enough
    assert scheduler.num_drafts_by_cost(16, 0) == 0     # bucket 8 is nearer than 32
    assert scheduler.num_drafts_by_cost(48, 0) == 3     # 32 and 64 as near: the larger
    scheduler.step_times[8][2].clear()                  # bucket 8 no longer has every k timed
    assert scheduler.num_drafts_by_cost(16, 0) == 1     # 32 lends
    scheduler.decode_step_index += 7                     # every time older than STEP_TIME_MAX_AGE
    assert scheduler.num_drafts_by_cost(40, 0) == 4     # no lender left: K first
    assert all(not samples for table in scheduler.step_times.values() for samples in table)


def test_probes_still_measure_the_positions_above_the_choice():
    scheduler = make_scheduler(1, probe=3)
    scheduler.PROBE_INTERVAL_MAX = 3    # no backing off (see the next test)
    scheduler.acceptance[1:] = [1.0, 1.0, 0.0, 0.0]
    step_ms = [10, 12, 14, 16, 18]    # tokens per ms: 1/10, 2/12, 3/14 (best), 3/16, 3/18
    fill(scheduler, 1, step_ms)
    assert [decode(scheduler, 2, step_ms) for _ in range(8)] == [2, 2, 2, K, 2, 2, 2, K]


def test_probes_back_off_while_the_choice_stays_and_start_over_when_it_moves():
    scheduler = make_scheduler(1, probe=2)
    scheduler.PROBE_INTERVAL_MAX = 8
    scheduler.acceptance[1:] = [1.0, 1.0, 0.0, 0.0]
    step_ms = [10, 12, 14, 16, 18]
    fill(scheduler, 1, step_ms)
    # Each probe leaves k = 2 chosen: 2, 4, 8 and then 8 steps between two probes.
    ks = [decode(scheduler, 2, step_ms) for _ in range(30)]
    assert [i for i, k in enumerate(ks) if k == K] == [2, 7, 16, 25]
    assert scheduler.probe_interval() == 8
    # Drafts now accepted up to position 3, which pays: k = 3 is a new choice, the interval is 2 again
    # (the step after it probes: 5 steps without one by then), then doubles as before.
    scheduler.acceptance[3] = 1.0
    ks = [decode(scheduler, 3, step_ms) for _ in range(16)]
    assert ks == [3, K, 3, 3, 3, 3, K] + [3] * 8 + [K]
    # Threshold mode keeps its interval: only a choice by cost backs off.
    scheduler.k_by_cost = False
    scheduler.speculative_min_acceptance = 0.5
    scheduler.num_probe_doublings = 0
    ks = [decode(scheduler, 3, step_ms) for _ in range(9)]
    assert ks == [3, 3, K] * 3


def test_no_backing_off_while_no_draft_is_chosen():
    # k = 0 measures no position between two probes: they keep coming every PROBE_INTERVAL steps.
    scheduler = make_scheduler(1, probe=2)
    scheduler.PROBE_INTERVAL_MAX = 8
    scheduler.acceptance[1:] = [0.0] * K
    step_ms = [10, 12, 14, 16, 18]
    fill(scheduler, 1, step_ms)
    ks = [decode(scheduler, 0, step_ms) for _ in range(15)]
    assert ks == [0, 0, K] * 5
    assert scheduler.probe_interval() == 2
    # The rates come back: k = 2 is chosen, and its probes back off again (2, 4, 8 steps apart).
    scheduler.acceptance[1:3] = [1.0, 1.0]
    ks = [decode(scheduler, 2, step_ms) for _ in range(20)]
    assert [i for i, k in enumerate(ks) if k == K] == [2, 7, 16]


def test_the_trace_logs_every_choice_with_its_rates_and_every_time():
    scheduler = make_scheduler(2, probe=3)
    scheduler.acceptance[1:] = [1.0, 1.0, 0.0, 0.0]
    step_ms = [10, 12, 14, 16, 18]
    fill(scheduler, 2, step_ms)
    assert scheduler.k_trace is None    # off unless asked for
    assert [decode(scheduler, 2, step_ms) for _ in range(3)] == [2, 2, 2]    # untraced, like bench_spec's warm-up
    scheduler.reset_stats()    # as bench_spec does before the timed run: the trace keeps the scheduler's own step index
    scheduler.k_trace = {"steps": [], "times": []}
    ks = [decode(scheduler, 2, step_ms) for _ in range(5)]
    assert ks == [K, 2, 2, 2, 2]    # the probe kept k = 2: the next one is 6 steps on
    scheduler.k_by_cost, scheduler.speculative_min_acceptance = False, 0.5    # then a step by threshold: not chosen by cost
    ks.append(decode(scheduler, 2, step_ms))
    steps, times = scheduler.k_trace["steps"], scheduler.k_trace["times"]
    # One row per decode step: its index, batch size, k, probe, chosen by cost, then the rates it
    # was chosen on (the probes measured positions 3 and 4: rejected, so 0 again).
    first = scheduler.decode_step_index - 5
    assert [row[:5] for row in steps] == [[first + i, 2, k, int(k == K), int(k != K and i < 5)] for i, k in enumerate(ks)]
    assert all(row[5:] == [1.0, 1.0, 0.0, 0.0] for row in steps)
    # One row per recorded time, at the step it closes: index, batch size, k, KV tokens, ms.
    assert [row[0] for row in times] == [row[0] for row in steps]
    assert [row[1:3] + row[4:] for row in times] == [[2, k, step_ms[k]] for k in ks]
    assert [row[3] for row in times] == sorted(row[3] for row in times) and times[0][3] > 0


def test_batch_size_rule_still_applies():
    scheduler = make_scheduler(2, disable_by=1)
    assert [decode(scheduler, 4, [10, 11, 12, 13, 14]) for _ in range(4)] == [0] * 4    # nothing timed, but the batch is too large
    assert [len(samples) for samples in scheduler.step_times.get(8, [[]] * (K + 1))] == [4, 0, 0, 0, 0]


def test_every_decode_batch_has_a_cuda_graph():
    # Every batch of up to min(max_num_seqs, 512) sequences runs the smallest captured graph that
    # holds it, and no graph is larger than the buffers (max_num_seqs rows) it is captured on.
    runner = ModelRunner.__new__(ModelRunner)
    for max_num_seqs in list(range(1, 70)) + [100, 255, 256, 257, 500, 511, 512, 513, 600]:
        runner.graph_bs = cuda_graph_batch_sizes(max_num_seqs)
        max_bs = min(max_num_seqs, 512)
        assert runner.graph_bs == sorted(set(runner.graph_bs)) and runner.graph_bs[-1] == max_bs
        for bs in range(1, max_bs + 1):
            assert bs <= runner.graph_batch_size(bs) <= max_bs
    assert cuda_graph_batch_sizes(20) == [1, 2, 4, 8, 16, 20]
    assert cuda_graph_batch_sizes(1) == [1]
    assert cuda_graph_batch_sizes(512) == [1, 2, 4, 8] + list(range(16, 513, 16))


def test_every_query_length_has_a_cuda_graph():
    runner = ModelRunner.__new__(ModelRunner)
    runner.num_speculative_tokens = K
    runner.config = types.SimpleNamespace(speculative_disable_by_batch_size=None, speculative_min_acceptance=None, speculative_k_by_cost=True)
    assert runner.decode_query_lengths() == [1, 2, 3, 4, 5]
    runner.config.speculative_k_by_cost = False
    assert runner.decode_query_lengths() == [5]


def test_the_engine_times_decode_steps_that_follow_a_decode_step():
    from nanovllm.engine.llm_engine import LLMEngine
    engine = LLMEngine.__new__(LLMEngine)
    engine.scheduler = make_scheduler(1)
    engine.last_decode_time = None
    times = iter([1.0, 1.5, 2.25, 3.0, 3.5, 4.0])
    engine.clock = lambda: next(times)
    recorded = []
    engine.scheduler.record_step_time = lambda *args: recorded.append(args)
    seq = Sequence([1], SamplingParams())
    decode2, decode3, prefill = [(seq, False, 40, 3, 3), (seq, False, 2, 3, 3)], [(seq, False, 50, 4, 4), (seq, False, 7, 4, 4)], [(seq, True, 0, 9, 1)]
    for batch in (decode2, decode3, prefill, decode2, decode3, decode2):
        engine.time_decode_step(batch)
    # The first decode step and the one after the prefill have nothing to be timed from. A step
    # attends to its sequences' cached tokens (where it starts writing).
    assert recorded == [(2, 3, 57, 0.5), (2, 3, 57, 0.5), (2, 2, 42, 0.5)]


# A step reads every context's KV: on the A40 with Qwen3-8B, 144 KB per token, about 0.25 us at
# its bandwidth (job 1748113 timed chat at batch 32 without drafts at 33.0 ms early on and 35.9 ms
# over the whole run, as the contexts grew).
US = 1e-6
TARGET_SLOPE = 0.25 * US    # s per KV token
HEAD_BASE_MS = [ms - 5.0 for ms in HEAD_STEP_MS]    # HEAD_STEP_MS is at 20000 KV tokens (32 sequences of about 600)


def head_ms(k, kv_tokens):
    return HEAD_BASE_MS[k] + 1000 * TARGET_SLOPE * kv_tokens


def test_times_taken_at_other_context_lengths_are_moved_along_the_line():
    # The head on chat: k = 2 timed early, at 4000 KV tokens, k = 3 at long contexts. As they are,
    # the k = 2 times look 11 ms shorter than k = 3's (1.99 tokens in 35.5 ms against 2.19 in 46.2)
    # and k = 2 would win; at the 20000 KV tokens of the step being scheduled, k = 3 does.
    scheduler = make_scheduler(16, eagle=True)
    assert not scheduler.kv_slope_by_drafts
    scheduler.acceptance[1:] = HEAD_ACCEPTANCE
    for k in (0, 1, 2, 4):
        for _ in range(2):
            scheduler.record_step_time(16, k, 4000, head_ms(k, 4000) / 1000)
    for kv_tokens in (38000, 40000, 42000, 44000):
        scheduler.record_step_time(16, 3, kv_tokens, head_ms(3, kv_tokens) / 1000)
    lines = scheduler.step_time_lines(scheduler.step_times[16])
    assert [base * 1000 for base, _ in lines] == pytest.approx(HEAD_BASE_MS)
    assert [slope for _, slope in lines] == pytest.approx([TARGET_SLOPE] * (K + 1))
    assert scheduler.num_drafts_by_cost(16, 20000) == 3
    assert scheduler.num_drafts_by_cost(16, 4000) == 3    # the best at any context here: the shared slope adds the same to every k
    scheduler.step_times[16][3].clear()
    for kv_tokens in (38000, 40000, 42000, 44000):
        scheduler.record_step_time(16, 3, kv_tokens, head_ms(3, 44000) / 1000)    # times that did not move: no slope
    assert [slope for _, slope in scheduler.step_time_lines(scheduler.step_times[16])] == [0.0] * (K + 1)
    assert scheduler.num_drafts_by_cost(16, 20000) == 2    # compared as they are


# The 0.6B draft model reads its own KV once per draft: 112 KB per token, about 0.2 us more per
# token and draft.
DRAFT_SLOPE = 0.2 * US
DRAFT_ACCEPTANCE = [0.8, 0.7, 0.6, 0.5]


def draft_ms(k, kv_tokens):
    return 25.6 + 3.3 * k + 1000 * (TARGET_SLOPE + DRAFT_SLOPE * k) * kv_tokens


def test_a_draft_model_s_drafts_cost_more_as_the_contexts_grow():
    # Two k moved (K by its probes, the chosen k), so the slope's growth per draft is fitted. Then
    # at short contexts all four drafts pay (3.6 tokens in 38.8 ms), at 200000 KV tokens two do
    # (2.5 in 162.2 ms against 3.6 in 248.8).
    scheduler = make_scheduler(1, max_num_seqs=32)
    assert scheduler.kv_slope_by_drafts
    scheduler.acceptance[1:] = DRAFT_ACCEPTANCE
    for k, points in ((0, [20000] * 2), (1, [25000] * 2), (2, [150000, 160000, 170000]), (3, [5000] * 2), (4, [10000, 60000, 110000])):
        for kv_tokens in points:
            scheduler.record_step_time(32, k, kv_tokens, draft_ms(k, kv_tokens) / 1000)
    lines = scheduler.step_time_lines(scheduler.step_times[32])
    assert [base * 1000 for base, _ in lines] == pytest.approx([25.6 + 3.3 * k for k in range(K + 1)])
    assert [slope for _, slope in lines] == pytest.approx([TARGET_SLOPE + DRAFT_SLOPE * k for k in range(K + 1)])
    assert scheduler.num_drafts_by_cost(32, 1000) == 4
    assert scheduler.num_drafts_by_cost(32, 200000) == 2
    # With one k moved, its slope is every k's: here k = 2's, 0.65 us per token.
    for k in (2, 4):
        scheduler.step_times[32][k].clear()
    for kv_tokens in (150000, 160000, 170000):
        scheduler.record_step_time(32, 2, kv_tokens, draft_ms(2, kv_tokens) / 1000)
    for _ in range(2):
        scheduler.record_step_time(32, 4, 10000, draft_ms(4, 10000) / 1000)
    assert [slope for _, slope in scheduler.step_time_lines(scheduler.step_times[32])] == pytest.approx([TARGET_SLOPE + 2 * DRAFT_SLOPE] * (K + 1))


def test_without_a_draft_model_the_slope_is_common():
    # The head on chat, k = 3 chosen over four steps and k = 4 probed over many: their times grew
    # by 0.25 and 0.27 us per KV token. With the head one slope serves every k, their deviations
    # pooled; the same times from a draft model give a slope that grows by 0.02 us per draft.
    def times(scheduler):
        for k in (0, 1, 2):
            for _ in range(2):
                scheduler.record_step_time(16, k, 4000, head_ms(k, 4000) / 1000)
        for kv_tokens in (38000, 40000, 42000, 44000):
            scheduler.record_step_time(16, 3, kv_tokens, head_ms(3, kv_tokens) / 1000)
        for kv_tokens in (10000, 30000, 50000):
            scheduler.record_step_time(16, 4, kv_tokens, (HEAD_BASE_MS[4] + 0.27e-3 * kv_tokens) / 1000)
        return [slope / US for _, slope in scheduler.step_time_lines(scheduler.step_times[16])]

    pooled = (2e7 * 0.25 + 8e8 * 0.27) / (2e7 + 8e8)    # k = 3's deviations from 41000 tokens, k = 4's from 30000
    assert times(make_scheduler(16, eagle=True)) == pytest.approx([pooled] * (K + 1))
    assert times(make_scheduler(16)) == pytest.approx([0.19 + 0.02 * k for k in range(K + 1)])


def test_a_slope_stays_between_none_and_the_whole_step():
    scheduler = make_scheduler(1)
    # Times that fell as the contexts grew (another workload, a pause early on): no slope.
    scheduler.record_step_time(1, 0, 1000, 0.012)
    scheduler.record_step_time(1, 0, 2000, 0.010)
    assert scheduler.step_time_lines(scheduler.step_times[8])[0] == (0.010, 0.0)
    # Times that grew faster than the KV can explain: 10 ms at 1000 tokens, 30 at 2000 would put
    # -10 ms at none; the slope stops where the 1000-token step would be all KV.
    scheduler.step_times[8][0].clear()
    scheduler.record_step_time(1, 0, 1000, 0.010)
    scheduler.record_step_time(1, 0, 2000, 0.030)
    base, slope = scheduler.step_time_lines(scheduler.step_times[8])[0]
    assert slope == pytest.approx(0.010 / 1000) and base == pytest.approx(0.0, abs=1e-12)


def test_the_choice_is_made_at_the_kv_tokens_of_the_batch_being_scheduled():
    # The sequences the step will run, the first max_num_seqs running, with their cached tokens.
    scheduler = make_scheduler(3, prompt_lens=[3, 5, 9])
    scheduler.max_num_seqs = 2
    asked = []
    scheduler.num_drafts_by_cost = lambda batch_size, kv_tokens: asked.append((batch_size, kv_tokens)) or 1
    seqs, _ = scheduler.schedule()
    assert asked == [(2, 3 + 5)] and [seq.num_scheduled_tokens for seq in seqs] == [2, 2]
    # Nothing running (async scheduling, the last step still in flight): nothing to choose for.
    scheduler.running.clear()
    assert scheduler.schedule() == ([], False) and len(asked) == 1
