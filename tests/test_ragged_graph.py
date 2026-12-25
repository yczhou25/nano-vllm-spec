"""Ragged decode batches in the "graph" mode (speculative_ragged="graph"): the attention layer runs
paged_attention when the context says so, and ModelRunner runs such a batch from a CUDA graph
captured for more sequences and rows than it has. Without a GPU, the graphs are stand-ins that
record the model call made while "capturing" and make it again, under the captured context and
on the captured buffers, when replayed; the model is one real Attention layer (its Triton kernels
in the interpreter) over embedding tables. So what is checked is ModelRunner's own capture and
replay code: a batch run from the graph gives the rows and KV cache writes of the same batch run
eagerly, whichever graph it lands in, with the padding sequences and rows changing nothing."""
import contextlib
import importlib.util
import os
import random
from typing import ClassVar

import pytest
import torch
from engine_sim import make_runner as make_sim_runner

from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm.layers.paged_attention import num_splits_for
from nanovllm.utils.context import get_context, reset_context, set_context

pytest.importorskip("triton")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HEADS, KV_HEADS, HEAD_DIM, PAGE, VOCAB = 4, 2, 16, 8, 50


def attention_module():
    """layers/attention.py itself (cpu_shims replaces it by a stub without flash-attn)."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "nanovllm", "layers", "attention.py")
    spec = importlib.util.spec_from_file_location("attention_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ATTENTION = attention_module()


class Layer:
    """q, k and v from embedding tables of the input ids, through one Attention layer."""

    def __init__(self, num_blocks, seed=0):
        generator = torch.Generator().manual_seed(seed)
        self.tables = [torch.randn(VOCAB, heads, HEAD_DIM, generator=generator).to(DEVICE) for heads in (HEADS, KV_HEADS, KV_HEADS)]
        self.attn = ATTENTION.Attention(HEADS, HEAD_DIM, HEAD_DIM ** -0.5, KV_HEADS)
        self.attn.k_cache = torch.randn(num_blocks, PAGE, KV_HEADS, HEAD_DIM, generator=generator).to(DEVICE)
        self.attn.v_cache = torch.randn(num_blocks, PAGE, KV_HEADS, HEAD_DIM, generator=generator).to(DEVICE)

    def __call__(self, input_ids, positions):
        q, k, v = (table[input_ids] for table in self.tables)
        return self.attn(q, k, v).flatten(1)


class FakeGraph:
    """A CUDA graph stand-in: the layer call made while capturing, made again on replay."""
    capturing: ClassVar["FakeGraph | None"] = None
    replayed: ClassVar[list["FakeGraph"]] = []

    def __init__(self):
        self.call = None

    def replay(self):
        FakeGraph.replayed.append(self)
        layer, outputs, inputs, context = self.call
        saved = get_context()
        set_context(context.is_prefill, context.cu_seqlens_q, context.cu_seqlens_k, context.max_seqlen_q, context.max_seqlen_k, context.slot_mapping,
                    context.context_lens, context.block_tables, context.max_query_rows, context.num_splits)
        outputs[:inputs[0].size(0)] = layer.compute(*inputs)
        set_context(saved.is_prefill, saved.cu_seqlens_q, saved.cu_seqlens_k, saved.max_seqlen_q, saved.max_seqlen_k, saved.slot_mapping,
                    saved.context_lens, saved.block_tables, saved.max_query_rows, saved.num_splits)

    def pool(self):
        return "pool"


class RecordingLayer:
    """Layer whose calls inside a FakeGraph capture are recorded on the graph."""

    def __init__(self, layer, outputs):
        self.layer, self.outputs = layer, outputs

    def compute(self, input_ids, positions):
        return self.layer(input_ids, positions)

    def compute_logits(self, hidden_states):
        return hidden_states

    def __call__(self, input_ids, positions):
        if FakeGraph.capturing is not None:
            context = get_context()
            FakeGraph.capturing.call = (self, self.outputs, (input_ids, positions), context)
        return self.compute(input_ids, positions)


@contextlib.contextmanager
def fake_capture(graph, pool=None):
    FakeGraph.capturing = graph
    try:
        yield
    finally:
        FakeGraph.capturing = None


def make_runner(monkeypatch, layer, k, max_bs=8, max_blocks=12, paged_verify=False):
    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", fake_capture)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    runner = ModelRunner.__new__(ModelRunner)
    runner.num_speculative_tokens = k
    runner.paged_verify = paged_verify    # speculative_verify_attention="paged": uniform steps with drafts take these graphs too
    runner.num_kv_heads = KV_HEADS
    runner.config = type("Config", (), {"max_model_len": max_blocks * PAGE})()
    runner.graph_bs = [1, 2, 4, 8][:[1, 2, 4, 8].index(max_bs) + 1]
    runner.graph_pool = None
    rows = max_bs * (k + 1)
    runner.graph_vars = {
        "input_ids": torch.zeros(rows, dtype=torch.int64, device=DEVICE),
        "positions": torch.zeros(rows, dtype=torch.int64, device=DEVICE),
        "slot_mapping": torch.zeros(rows, dtype=torch.int32, device=DEVICE),
        "context_lens": torch.zeros(max_bs, dtype=torch.int32, device=DEVICE),
        "block_tables": torch.zeros(max_bs, max_blocks, dtype=torch.int32, device=DEVICE),
        "cu_seqlens_q": torch.zeros(max_bs + 1, dtype=torch.int32, device=DEVICE),
        "outputs": torch.zeros(rows, HEADS * HEAD_DIM, device=DEVICE),
    }
    recording = RecordingLayer(layer, runner.graph_vars["outputs"])
    runner.model = recording
    runner.graphs = {}    # the uniform batches' graphs: not used here, but their presence turns the graphs on
    runner.ragged_graphs = {rows: runner.capture_graphs(recording, runner.graph_vars["outputs"], rows, ragged=True) for rows in range(1, k + 2)}
    return runner


def uniform_batch(rng, bs, q, num_blocks):
    """A uniform decode step's slots, context lengths, block tables and inputs: bs sequences with q
    rows each (the newest token and q - 1 drafts), the last q positions of each context."""
    blocks = list(range(num_blocks))
    rng.shuffle(blocks)
    context_lens, slots, positions, block_tables = [], [], [], []
    for _ in range(bs):
        context_len = rng.randint(q, 4 * PAGE)
        table = [blocks.pop() for _ in range(-(-context_len // PAGE))]
        block_tables.append(table + [0] * (4 - len(table)))
        context_lens.append(context_len)
        for position in range(context_len - q, context_len):
            positions.append(position)
            slots.append(table[position // PAGE] * PAGE + position % PAGE)

    def tensor(values, dtype=torch.int32):
        return torch.tensor(values, dtype=dtype, device=DEVICE)

    input_ids = tensor([rng.randrange(VOCAB) for _ in range(bs * q)], torch.int64)
    return tensor(slots), tensor(context_lens), tensor(block_tables), input_ids, tensor(positions, torch.int64)


def ragged_batch(rng, k, max_bs, num_blocks):
    """A ragged decode step's eager context (as set_ragged_context leaves it) and inputs."""
    while True:
        bs = rng.randint(2, max_bs)
        q_lens = [1 + rng.randint(0, k) for _ in range(bs)]
        if len(set(q_lens)) > 1:
            break
    blocks = list(range(num_blocks))
    rng.shuffle(blocks)
    context_lens, slots, positions, block_tables = [], [], [], []
    for q_len in q_lens:
        context_len = rng.randint(q_len, 4 * PAGE)
        table = [blocks.pop() for _ in range(-(-context_len // PAGE))]
        block_tables.append(table + [0] * (4 - len(table)))
        context_lens.append(context_len)
        for position in range(context_len - q_len, context_len):
            positions.append(position)
            slots.append(table[position // PAGE] * PAGE + position % PAGE)
    cu_seqlens_q = [0]
    for q_len in q_lens:
        cu_seqlens_q.append(cu_seqlens_q[-1] + q_len)
    n = cu_seqlens_q[-1]
    def tensor(values, dtype=torch.int32):
        return torch.tensor(values, dtype=dtype, device=DEVICE)

    context = {"cu_seqlens_q": tensor(cu_seqlens_q), "slot_mapping": tensor(slots), "context_lens": tensor(context_lens), "block_tables": tensor(block_tables),
               "max_query_rows": k + 1, "num_splits": num_splits_for(bs, KV_HEADS, max(context_lens))}
    input_ids = tensor([rng.randrange(VOCAB) for _ in range(n)], torch.int64)
    return context, input_ids, tensor(positions, torch.int64)


@pytest.mark.parametrize("seed", range(6))
def test_a_ragged_batch_from_its_graph_matches_the_eager_run(monkeypatch, seed):
    rng = random.Random(seed)
    k, max_bs, num_blocks = 3, 8, 40
    graph_layer, eager_layer = Layer(num_blocks, seed), Layer(num_blocks, seed)
    runner = make_runner(monkeypatch, graph_layer, k)
    # The captures wrote to the cache (all slots 0, as in the engine before any request): start equal.
    eager_layer.attn.k_cache, eager_layer.attn.v_cache = graph_layer.attn.k_cache.clone(), graph_layer.attn.v_cache.clone()
    for _ in range(3):    # a few steps in a row: buffers left over from the step before must not leak in
        context, input_ids, positions = ragged_batch(rng, k, max_bs, num_blocks)
        bs, n = context["context_lens"].size(0), input_ids.size(0)
        set_context(False, **context)
        expected = eager_layer(input_ids, positions)
        FakeGraph.replayed.clear()
        got = runner.run_model(input_ids, positions, False)
        reset_context()
        rows = runner.ragged_graph_rows(bs, n)
        assert runner.graph_batch_size(bs) * rows >= n and rows <= k + 1
        assert FakeGraph.replayed == [runner.ragged_graphs[rows][runner.graph_batch_size(bs)]]
        # The graph's other sequences have no rows and no context (no keys read), its other rows no slot.
        graph_vars = runner.graph_vars
        assert (graph_vars["cu_seqlens_q"][bs:] == n).all() and (graph_vars["context_lens"][bs:] == 0).all()
        assert (graph_vars["slot_mapping"][n:] == -1).all()
        assert got.shape == expected.shape
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(graph_layer.attn.k_cache, eager_layer.attn.k_cache)
        torch.testing.assert_close(graph_layer.attn.v_cache, eager_layer.attn.v_cache)


def test_capture_sets_the_paged_context_on_the_graph_buffers(monkeypatch):
    k = 2
    runner = make_runner(monkeypatch, Layer(30), k)
    assert sorted(runner.ragged_graphs) == [1, 2, 3]
    for rows, graphs in runner.ragged_graphs.items():
        assert sorted(graphs) == [2, 4, 8]    # a ragged batch has two sequences at least
        for bs, graph in graphs.items():
            _, _, (input_ids, _), context = graph.call
            assert input_ids.size(0) == bs * rows and context.slot_mapping.size(0) == bs * rows
            assert context.cu_seqlens_q.size(0) == bs + 1 and context.context_lens.size(0) == bs and context.block_tables.size(0) == bs
            assert context.max_query_rows == k + 1 and context.num_splits == num_splits_for(bs, KV_HEADS, runner.config.max_model_len)
            assert context.cu_seqlens_q.data_ptr() == runner.graph_vars["cu_seqlens_q"].data_ptr()


def test_ragged_graph_rows_is_the_smallest_that_holds_the_batch(monkeypatch):
    k = 4
    runner = ModelRunner.__new__(ModelRunner)
    runner.num_speculative_tokens = k
    runner.graph_bs = [1, 2, 4, 8, 16, 20]
    for bs in range(2, 21):
        graph_bs = runner.graph_batch_size(bs)
        for n in range(bs, bs * (k + 1) + 1):
            rows = runner.ragged_graph_rows(bs, n)
            assert 1 <= rows <= k + 1 and graph_bs * rows >= n > graph_bs * (rows - 1)


def test_the_attention_layer_takes_the_kernel_the_context_names(monkeypatch):
    calls = []
    monkeypatch.setattr(ATTENTION, "flash_attn_varlen_func", lambda *args, **kwargs: calls.append("varlen") or args[0])
    monkeypatch.setattr(ATTENTION, "flash_attn_with_kvcache", lambda q, *args, **kwargs: calls.append("kvcache") or q)
    paged_attention = ATTENTION.paged_attention

    def recorded(*args):
        calls.append(("paged", args[7:]))    # max_query_rows, num_splits
        return paged_attention(*args)

    monkeypatch.setattr(ATTENTION, "paged_attention", recorded)
    layer = Layer(30)
    context, input_ids, positions = ragged_batch(random.Random(1), 3, 6, 30)
    bs = context["context_lens"].size(0)
    paged = {name: value for name, value in context.items() if name not in ("max_query_rows", "num_splits")}
    set_context(False, **paged, cu_seqlens_k=paged["context_lens"].cumsum(0), max_seqlen_q=4, max_seqlen_k=32)
    layer(input_ids, positions)    # "varlen" mode: the same context without max_query_rows
    set_context(False, slot_mapping=context["slot_mapping"][:bs], context_lens=context["context_lens"], block_tables=context["block_tables"])
    layer(input_ids[:bs], positions[:bs])    # a uniform batch, one row per sequence
    assert calls == ["varlen", "kvcache"]
    context["num_splits"] = 3
    set_context(False, **context)
    out = layer(input_ids, positions)    # "graph" mode
    reset_context()
    assert calls == ["varlen", "kvcache", ("paged", (4, 3))] and out.shape == (input_ids.size(0), HEADS * HEAD_DIM)


@pytest.mark.parametrize("seed", range(6))
def test_a_uniform_step_with_drafts_runs_paged_attention_from_its_graph(monkeypatch, seed):
    """speculative_verify_attention="paged": set_decode_context gives a step whose sequences all
    have q > 1 rows the paged context (q rows each, in equal steps of cu_seqlens_q), and run_model
    replays the paged_attention graph that holds it, a batch of one sequence included; rows and KV
    writes as the eager run."""
    rng = random.Random(seed)
    k, max_bs, num_blocks = 3, 8, 40
    graph_layer, eager_layer = Layer(num_blocks, seed), Layer(num_blocks, seed)
    runner = make_runner(monkeypatch, graph_layer, k, paged_verify=True)
    eager_layer.attn.k_cache, eager_layer.attn.v_cache = graph_layer.attn.k_cache.clone(), graph_layer.attn.v_cache.clone()
    sizes = [(1, k + 1)] + [(rng.randint(1, max_bs), rng.randint(2, k + 1)) for _ in range(3)]
    for bs, q in sizes:
        slots, context_lens, block_tables, input_ids, positions = uniform_batch(rng, bs, q, num_blocks)
        runner.set_decode_context(slots, context_lens, block_tables, q, max(context_lens.tolist()))
        context = get_context()
        assert context.cu_seqlens_q.tolist() == [i * q for i in range(bs + 1)] and context.cu_seqlens_q.dtype == torch.int32
        assert context.max_query_rows == k + 1 and context.num_splits == num_splits_for(bs, KV_HEADS, max(context_lens.tolist()))
        assert not context.is_prefill and context.cu_seqlens_k is None
        expected = eager_layer(input_ids, positions)
        FakeGraph.replayed.clear()
        got = runner.run_model(input_ids, positions, False)
        reset_context()
        rows = runner.ragged_graph_rows(bs, bs * q)
        assert 2 <= rows <= q
        assert FakeGraph.replayed == [runner.ragged_graphs[rows][runner.graph_batch_size(bs)]]
        graph_vars = runner.graph_vars
        assert (graph_vars["cu_seqlens_q"][bs:] == bs * q).all() and (graph_vars["context_lens"][bs:] == 0).all()
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(graph_layer.attn.k_cache, eager_layer.attn.k_cache)
        torch.testing.assert_close(graph_layer.attn.v_cache, eager_layer.attn.v_cache)


def test_the_paged_context_is_for_steps_with_drafts_and_only_when_asked(monkeypatch):
    rng = random.Random(3)
    slots, context_lens, block_tables, _, _ = uniform_batch(rng, 4, 1, 30)
    for paged_verify, rows, paged in ((True, 1, False), (False, 3, False), (True, 3, True)):
        runner = ModelRunner.__new__(ModelRunner)
        runner.num_speculative_tokens, runner.num_kv_heads, runner.paged_verify = 4, KV_HEADS, paged_verify
        runner.set_decode_context(slots, context_lens, block_tables, rows, 4 * PAGE)
        context = get_context()
        assert (context.cu_seqlens_q is not None) == paged and context.max_query_rows == (5 if paged else 0)
        assert context.slot_mapping is slots and context.context_lens is context_lens and context.block_tables is block_tables
        reset_context()


def test_paged_verify_captures_graphs_for_one_sequence_too(monkeypatch):
    k = 2
    runner = make_runner(monkeypatch, Layer(30), k, paged_verify=True)
    for graphs in runner.ragged_graphs.values():
        assert sorted(graphs) == [1, 2, 4, 8]


def test_the_target_leaves_out_the_scratch_row_only(monkeypatch):
    """decode_logits scores every input row but the scratch row a ragged batch with drafts
    written on the GPU ends with (ModelRunner.scratch_row), whatever the context carries."""
    runner = ModelRunner.__new__(ModelRunner)
    runner.draft_model, runner.ngram_on_device = None, False
    scored = []
    runner.run_model = lambda input_ids, positions, is_prefill: scored.append(input_ids.size(0)) or input_ids
    seqs = [type("Seq", (), {"num_scheduled_tokens": 3})() for _ in range(2)]
    for scratch_row, paged in ((True, False), (False, True), (False, False)):
        def prepare(seqs, scratch_row=scratch_row, paged=paged):
            runner.scratch_row = scratch_row
            set_context(False, cu_seqlens_q=torch.tensor([0, 3, 6], dtype=torch.int32) if paged else None, max_query_rows=3 if paged else 0)
            return torch.zeros(6 + scratch_row, dtype=torch.int64), torch.zeros(6 + scratch_row, dtype=torch.int64)
        runner.prepare_decode = prepare
        runner.decode_logits(seqs, False)
        reset_context()
    # A prefill after a step that had the scratch row: every row is a prompt token.
    runner.prepare_prefill = lambda seqs: (torch.zeros(7, dtype=torch.int64), torch.zeros(7, dtype=torch.int64))
    runner.scratch_row = True
    runner.decode_logits(seqs, True)
    assert scored == [6, 6, 6, 7]


@pytest.mark.parametrize("ragged_mode", ["varlen", "graph", "pad"])
def test_prepare_decode_marks_the_scratch_row_of_a_ragged_batch_with_drafts_on_the_device(ragged_mode):
    """A ragged batch whose drafts propose writes on the device ends with a scratch row in the
    varlen and graph modes (not when padded), and the next, uniform, step has none."""
    block = 4
    runner = make_sim_runner(block, num_speculative_tokens=3)
    runner.draft_model = object()    # inputs prepared on the device, as with a draft model
    runner.ragged_mode = ragged_mode
    saved = Sequence.block_size
    Sequence.block_size = block
    try:
        seqs = []
        for i in range(3):
            seq = Sequence(list(range(1, 9 + i)))
            seq.block_table = [3 * i, 3 * i + 1, 3 * i + 2, 3 * i + 3][:-(-(len(seq) + 3) // block)]
            seq.num_cached_tokens = seq.num_draft_cached_tokens = len(seq) - 1
            seqs.append(seq)
        for drafts, scratch in (([3, 1, 3], ragged_mode != "pad"), ([3, 3, 3], False)):
            for seq, num in zip(seqs, drafts):
                seq.num_scheduled_tokens = 1 + num
            input_ids, _ = runner.prepare_decode(seqs)
            rows = len(seqs) * 4 if ragged_mode == "pad" or not scratch else sum(drafts) + len(seqs)
            assert runner.scratch_row == scratch and input_ids.size(0) == rows + scratch
            reset_context()
    finally:
        Sequence.block_size = saved


@pytest.mark.parametrize("on_device", [False, True])
@pytest.mark.parametrize("ragged", [False, True])
def test_prepare_decode_gives_a_step_with_drafts_the_paged_context(on_device, ragged):
    """With paged_verify, prepare_decode (inputs on the host, n-gram; or on the device, a draft
    model) gives a uniform step with drafts, or a ragged one padded to its most drafts, the paged
    context: 1 + its most drafts rows per sequence, and splits for its longest context."""
    block, k = 256, 3
    runner = make_sim_runner(block, num_speculative_tokens=k)
    runner.paged_verify, runner.ragged_mode = True, "pad"
    if on_device:
        runner.draft_model = object()
    saved = Sequence.block_size
    Sequence.block_size = block
    try:
        seqs, drafts = [], [1, 3, 3] if ragged else [2, 2, 2]
        for i, (length, num) in enumerate(zip([300, 1100, 500], drafts)):
            seq = Sequence([1 + (j * 7 + i) % 50 for j in range(length)])
            seq.block_table = list(range(8 * i, 8 * i + 5))
            seq.num_cached_tokens = seq.num_draft_cached_tokens = length - 1
            seq.num_scheduled_tokens = 1 + num
            seq.draft_token_ids = [5] * num
            seqs.append(seq)
        runner.prepare_decode(seqs)
        context = get_context()
        q = 1 + max(drafts)
        assert context.cu_seqlens_q.tolist() == [0, q, 2 * q, 3 * q] and context.max_query_rows == k + 1
        assert context.num_splits == num_splits_for(3, runner.num_kv_heads, 1100 + max(drafts)) > num_splits_for(3, runner.num_kv_heads, 300 + k)
        reset_context()
    finally:
        Sequence.block_size = saved
