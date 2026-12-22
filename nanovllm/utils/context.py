from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    # A ragged decode step in the "graph" mode (speculative_ragged): the attention runs
    # paged_attention over cu_seqlens_q's rows, at most max_query_rows per sequence, its keys in
    # num_splits splits. 0 elsewhere.
    max_query_rows: int = 0
    num_splits: int = 1

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None,
                max_query_rows=0, num_splits=1):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables, max_query_rows, num_splits)

def restore_context(context: Context):
    global _CONTEXT
    _CONTEXT = context

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
