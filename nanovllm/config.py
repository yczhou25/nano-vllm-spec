import json
import os
from dataclasses import dataclass
from transformers import AutoConfig


def cuda_graph_batch_sizes(max_num_seqs: int) -> list[int]:
    """The batch sizes ModelRunner captures decode CUDA graphs for; a batch runs the graph of the
    smallest one that holds it, so its GPU time is that size's. They end at the largest decode
    batch that runs a graph, min(max_num_seqs, 512): with max_num_seqs = 20, batches 17 to 20
    run a graph of 20 (sizes up to multiples of 16 alone left them none), and with
    max_num_seqs = 1 one graph is captured, not four."""
    max_bs = min(max_num_seqs, 512)
    return [size for size in [1, 2, 4, 8] + list(range(16, max_bs, 16)) if size < max_bs] + [max_bs]


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    async_scheduling: bool = False
    num_speculative_tokens: int = 0
    speculative_model: str | None = None    # a smaller model that drafts the speculative tokens, or an EAGLE-3 head (speculators format) for the target; n-gram lookup if None
    speculative_method: str | None = None   # what speculative_model is, read from its config: "model" or "eagle3"
    speculative_disable_by_batch_size: int | None = None    # decode without drafts while more sequences than this are running
    speculative_min_acceptance: float | None = None    # decode without drafts while the measured draft acceptance rate is below this
    speculative_per_sequence: bool = False    # with speculative_min_acceptance: a number of drafts per sequence, from its own acceptance rates
    speculative_k_by_cost: bool = False    # instead of a threshold: each decode step proposes the number of drafts (0 to K) with the most expected tokens per second, from the measured acceptance rates and the measured step time of each number of drafts at this batch size
    speculative_sampled_drafts: bool = True    # with a draft model: each draft is sampled from the draft's distribution at the sequence's temperature and verified with min(1, p/q) (exact speculative sampling); False: the draft's argmax, as the n-gram proposer (one-hot q)
    speculative_verify_attention: str = "flash"    # the attention of a decode step with drafts, 1 + k query rows per sequence: "flash" (flash-attn's fixed-width kernel) or "paged" (paged_attention, every sequence's rows sharing each key tile, from the CUDA graphs of the "graph" ragged mode; steps without drafts keep flash-attn)
    speculative_ragged: str = "pad"    # how a batch with different numbers of drafts runs: "pad" (every sequence padded to the most drafts, fixed-width attention and CUDA graphs; faster except on a mixed batch of 32), "varlen" (a row per token, varlen attention, no CUDA graph) or "graph" (a row per token, paged_attention, CUDA graphs by batch size and rows per sequence rounded up)
    hf_config: AutoConfig | None = None
    draft_hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        assert self.num_speculative_tokens >= 0
        assert self.speculative_disable_by_batch_size is None or (self.num_speculative_tokens and self.speculative_disable_by_batch_size >= 1)
        assert self.speculative_min_acceptance is None or (self.num_speculative_tokens and 0.0 <= self.speculative_min_acceptance <= 1.0)
        assert not self.speculative_per_sequence or self.speculative_min_acceptance is not None, "speculative_per_sequence needs speculative_min_acceptance"
        assert not self.speculative_k_by_cost or (self.num_speculative_tokens and self.speculative_min_acceptance is None), \
            "speculative_k_by_cost needs num_speculative_tokens and replaces speculative_min_acceptance"
        assert self.speculative_ragged in ("varlen", "pad", "graph")
        assert self.speculative_verify_attention in ("flash", "paged")
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        if self.speculative_model is not None:
            assert os.path.isdir(self.speculative_model)
            assert self.num_speculative_tokens > 0, "speculative_model needs num_speculative_tokens"
            with open(os.path.join(self.speculative_model, "config.json")) as f:
                speculative_config = json.load(f)
            if speculative_config.get("speculators_model_type") == "eagle3":
                from nanovllm.models.eagle3 import Eagle3Config
                self.speculative_method = "eagle3"
                self.draft_hf_config = Eagle3Config(self.speculative_model, self.hf_config)
                assert self.draft_hf_config.target_hidden_size == self.hf_config.hidden_size, "the EAGLE-3 head was trained for a target of another width"
            else:
                self.speculative_method = "model"
                self.draft_hf_config = AutoConfig.from_pretrained(self.speculative_model)
            assert self.draft_hf_config.vocab_size == self.hf_config.vocab_size, "the draft model must share the target's tokenizer"
            self.max_model_len = min(self.max_model_len, self.draft_hf_config.max_position_embeddings)
