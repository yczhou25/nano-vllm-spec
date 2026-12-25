# nano-vllm 投机解码（ngram 草稿）：设计说明

分支：`yczhou25/nano-vllm` 的 `spec-decode`（基于 `async-scheduling`）。用 `LLM(path, num_speculative_tokens=k)` 开启，默认关闭。暂时不能和 `async_scheduling` 同时开。

## 要解决的问题

decode 每步每条序列只出一个 token。batch 小的时候，GPU 每步的时间主要花在读权重和 KV cache 上，算力大部分空着。如果能先猜出后面几个 token，让模型一次前向把它们都验一遍，猜对几个就一步出几个 token，而且多算的几个位置几乎不花额外时间。

ngram（prompt lookup）是最便宜的猜法：不用草稿模型，直接在已有文本里找和结尾相同的片段，把它后面跟着的内容当草稿。代码修改、摘要、RAG 问答这类输出大段复述输入的任务，命中率很高。

## 做法

```
schedule():   每条 decode 序列：草稿 d1..dk = ngram(序列)，预留 k+1 个位置的块
run():        输入 [t, d1..dk]，位置 L-1..L+k-1，一次前向得到 k+1 行 logits
              拒绝采样：接受前 a 个草稿，再采一个 token，共 a+1 个
postprocess():追加 a+1 个 token（碰到 EOS / max_tokens 就截断），
              num_cached_tokens 回退到 L+a，只给 KV 有效的块做哈希
```

### 关键点

1. **草稿（`nanovllm/engine/ngram.py`）**：每条序列维护一个字典，从 n-gram（n = 4 到 1）映射到它最近一次出现后的位置，随序列增长增量更新。查找时先试长的 n-gram。字典里只放结尾之前的 n-gram，所以不会匹配到结尾自己。如果匹配位置离结尾不到 k 个 token，就按这个周期把重复的模式续下去（`a b a b` 会猜 `a b a b`）。完全找不到时，重复最后一个 token。
2. **验证**：每条序列的输入是 `[最后一个 token, d1..dk]`，所有序列都是 k+1 个 query，形状统一，所以 decode 仍然用 `flash_attn_with_kvcache`（q 是 `(B, k+1, H, D)`，causal 掩码按右下角对齐，`cache_seqlens = L+k`）。CUDA graph 还是按序列数抓图，缓冲区放大到 `max_bs*(k+1)` 行。lm_head 对 decode 的每一行都算 logits。
3. **拒绝采样（`RejectionSampler`）**：ngram 草稿是确定性的，相当于提议分布是 one-hot。按标准的投机采样规则：草稿 di 以概率 p_i(di) 接受；第一次拒绝时，从去掉 di 的 p_i 里采样（这就是 `max(0, p - q)` 归一化后的分布）；全部接受时，从最后一行再采一个 bonus token。这样输出的分布和一个一个采样完全一样。贪心行（temperature 0）只在草稿等于 argmax 时接受，输出和不开投机解码的贪心结果一致。实现上只对 k 行做 logsumexp 这类归约，最后只取每条序列一行 `(B, V)` 来采样，不额外存 `(B*(k+1), V)` 的 float 概率表。
4. **KV 和块的记账**：`commit` 先按 k+1 个 token 推进 `num_cached_tokens`；`postprocess` 知道接受了几个以后，再回退到 `L+a`。被拒绝的草稿留在 KV 里的值是脏的，但它们的位置都在下一步要写的范围里，下一步一定会先覆盖再读。块哈希（prefix cache）只覆盖 KV 有效的位置，所以脏数据不会进 prefix cache。块不用回收：下一步需要的块数一定不少于这一步。
5. **张量并行**：草稿随序列一起 pickle 给其他 rank，作为输入；只有 rank 0 做拒绝采样。

## 正确性验证（CPU）

`tests/engine_sim.py` 的随机模拟器加了两种模式：k=1 和 k=4。假模型现在对一半的请求输出“大致周期性”的文本（草稿常被接受），另一半是伪随机文本（草稿基本被拒）。decode 步的 logits 是 one-hot，交给真实的 `RejectionSampler` 验证，草稿取自输入 tensor，和 `ModelRunner.run` 一致。每个请求的输出必须和逐 token 生成的参考结果完全一致。另外新加了一项检查：每个登记到 prefix cache 的块，KV 必须和它的 token 对得上。

300+30 个用例里的覆盖情况：

| | k=1 | k=4 |
|---|---|---|
| decode 行数 | 20968 | 17391 |
| 接受 0 个草稿 | 72.1% | 81.9% |
| 接受 1 / 2 / 3 个 | 27.9% / - / - | 4.5% / 1.8% / 1.2% |
| 全部接受 | 27.9% | 10.6% |
| 被 max_tokens 截断 | 442 | 592 |
| 被草稿里的 EOS 截断 | 8 | 7 |
| 抢占次数 | 843 | 1259 |

拒绝采样器另有单测：贪心行的结果等于 argmax 链；随机采样时，10 万次采样里每个位置输出 token 的频率（以前面的 token 为条件）和目标 softmax 的差都在 0.02 以内。ngram 有 5 个单测。

我故意往代码里注入了 13 种 bug，全部被抓到（模拟器 330 个投机解码用例里失败的个数，以及单测）：

| 注入的 bug | 模拟器失败 | 单测 |
|---|---|---|
| 拒绝后不回退 `num_cached_tokens` | 165 | 通过 |
| 被拒草稿所在的块也做哈希 | 279 | 通过 |
| 草稿里碰到 EOS 不截断 | 241 | 通过 |
| `can_append` 不算草稿的位置 | 155 | 通过 |
| `may_append` 一步最多加一个块 | 97 | 通过 |
| 草稿的 slot 都算在最后一个块里 | 303 | 通过 |
| `context_lens` 不含草稿 | 316 | 通过 |
| 草稿没传给其他 TP rank | 316 | 5 个失败 |
| 拒绝之后还继续接受（sum 代替 cumprod） | 131 | 3 个失败 |
| 重采样时不去掉被拒的草稿 | 0 | 2 个失败 |
| 接受概率不考虑 temperature | 0 | 1 个失败 |
| bonus token 取自第一行 | 261 | 3 个失败 |
| ngram 匹配到结尾自己 | 316 | 5 个失败 |

后两种采样分布上的 bug 在 one-hot 的模拟器里看不出来，靠分布单测抓。

## 草稿模型（2026-10-23 加）

`LLM(path, num_speculative_tokens=k, speculative_model=draft_path)`：用同一家族的小模型（Qwen3-0.6B 给 Qwen3-8B）打草稿，代替 ngram。验证、拒绝采样、块记账全部复用上面的路径，草稿来源换成 GPU 上的小模型。提交 `962b67d`。

### 做法

```
prepare_decode():  目标模型的输入和之前一样：[t, 0, 0, 0, 0]（草稿位先留空），位置 L-1..L+k-1
                   另外准备草稿模型的输入：[t_{L-2}, t_{L-1}]、位置 L-2..L+k-2 的 slot
propose():         草稿模型跑 k 步：第 1 步输入最后两个 token（每条序列 2 个 query），之后每步输入
                   上一步的 argmax（1 个 query）。每步 argmax 直接写进目标模型输入的草稿位，不回 CPU
run_model():       目标模型一次前向，拒绝采样，和 ngram 版完全一样
```

1. **两套 KV cache，同一张块表**。草稿模型有自己的 `kv_cache`，块数和目标模型相同，块 id 共用：序列的 `block_table` 同时索引两套 cache，prefix cache 命中时两边一起命中。分配块数时按两个模型每块的字节数之和算。Qwen3-0.6B 和 8B 的每 token KV 分别是 115 KB 和 147 KB（都是 8 个 KV 头、head_dim 128，层数 28 对 36），所以草稿 cache 几乎让 KV 内存翻倍，这是草稿模型相对 ngram 的主要代价。
2. **prefill 两边同步**。prefill 时草稿模型用和目标模型完全相同的输入、slot 和块表再跑一遍（不算 logits），两套 cache 在同样的位置上有效。
3. **草稿是贪心的，所以采样器不用改**。草稿模型每步取 argmax，提议分布还是 one-hot，`RejectionSampler` 原样精确。vLLM v1 的 EAGLE/draft-model 路径现在也是这么做的（`draft_probs=None`）。代价是温度采样下接受率比"从 q 采样、按 min(1, p/q) 接受"低一些，好处是不用存 `(B, k, V)` 的草稿概率。
4. **草稿 cache 会落后一个 token**。草稿模型每步只给前 k-1 个草稿算了 KV（第 k 个草稿是它最后一步的输出，没当过输入）。k 个草稿全部接受时，新的 `num_cached_tokens` 指向的最后一个位置在草稿 cache 里就是空的。两处处理：
   - 下一步草稿模型的第一个输入是最后两个 token `[t_{L-2}, t_{L-1}]`，位置 L-2 的 KV 重算一次就补上了。没落后的时候，位置 L-2 的 slot 填 -1，`store_kvcache` 跳过，避免往已经哈希、可能被别的序列共享的块里写。
   - 这个空位所在的块晚一步再做哈希（`Scheduler.postprocess` 里 `hash_blocks(seq, start, num_tokens - seq.draft_cache_lags)`），否则别的序列 prefix cache 命中这个块时，草稿模型会读到一个没写过的位置。`BlockManager.hash_blocks` 加了一个回扫：从 `start // block_size` 往前找到第一个没哈希的块再开始，这样晚一步的块不会被漏掉。`seq.draft_cache_lags` 随序列 pickle 给其他 TP rank，decode 时 pickle 的是最后两个 token 而不是一个。
5. **CUDA graph**。草稿模型抓两套图：每条序列 2 个 query（第一步）和 1 个 query（之后），和目标模型的 k+1 query 图共用输入缓冲区和内存池，按批大小分别抓。`ModelRunner.forward(model, graphs, outputs, ...)` 把"查图、填缓冲、replay"抽成一个方法给两个模型用。
6. **TP**。每个 rank 都跑草稿模型（权重按 TP 切），只有 rank 0 有完整 logits，每步 argmax 后 `dist.broadcast` 给其他 rank（k 次很小的广播）。还没在多卡上跑过。

### 正确性验证（CPU）

模拟器加了 `draft1`、`draft4` 两种模式。假草稿模型是一个可调用对象，塞给真正的 `ModelRunner.propose` 当草稿模型用：它像注意力层一样读全局 context（slot、context_lens、块表），维护自己的假 KV cache（哈希种子和目标模型不同），每次调用检查输入 token、位置、context_len，按 slot 写 KV，再把 context 内每个位置读一遍核对，输出的"隐状态"就是它猜的下一个 token。它猜的 token 有 3/4 的概率等于目标模型的下一个 token。另外加了一条检查：每条序列所有 KV 有效的整块都必须已经哈希（除了草稿模型还没补上的那一块），防止哈希被漏掉。

660 个 draft 用例全过（2005 个用例总计）。k=4 时 9147 个 decode 步里 33% 全部接受，补位置 L-2 的情况出现 2207 次，哈希回扫 90 次；k=1 时分别是 75%、10066 次、604 次。

注入 13 种 bug：

| 注入的 bug | 60 个种子里失败的用例数（共 132） |
|---|---|
| 哈希不延后 | 58 |
| 从不补位置 L-2 | 88 |
| 总是重写位置 L-2 | 102 |
| 草稿步的 context_len 多 1 | 121 |
| 取每条序列的第一行而不是最后一行算 logits | 121 |
| 草稿步用错列（位置和 slot 错位） | 58 |
| `hash_blocks` 不回扫 | 44 |
| `draft_cache_lags` 不 pickle 给其他 rank | 88 |
| 抢占后不清 `draft_cache_lags` | 0 |
| 草稿位置不减 1 | 121 |
| `propose` 之后不恢复目标模型的 context | 121 |
| `draft_cache_lags` 条件取反 | 88 |
| prefill 时不跑草稿模型 | 125 |

唯一没抓到的那种只是多算一次：抢占后重新 prefill，标记还在，第一步多重写一次 L-2 的 KV（值一样），哈希也跟着晚一步，输出和 cache 内容都对，所以模拟器认为没问题。

### 预期

草稿模型一步的开销 ≈ k 次 0.6B 前向。A40 上 0.6B 一步约 3–4 ms（读 1.2 GB 权重），8B 一步约 25–30 ms。k=4 时每步多花 ~15 ms，平均每步多出 2–3 个 token 的话，每 token 时延能降到原来的一半左右；batch 大了以后目标模型本身变成算力受限，多算的 k 个位置不再免费，收益会缩小甚至变负。`cluster/nanovllm-draft-a40.sbatch` 在 Qwen3-8B 上跑 edit/chat × batch 1/8/32 × {无草稿, ngram k=4, 草稿模型 k=2/4}，再加 T=0.6 和 k=6 几组。

## 异步调度 + 草稿模型（2026-10-24 加）

`LLM(path, async_scheduling=True, num_speculative_tokens=k, speculative_model=draft_path)`：三者可以同时开。ngram 版和异步调度原来互斥（ngram 要在 CPU 上查上一步采样出来的 token，而异步调度的意义就是不等它回来）；2026-12-05 起 ngram 查找在 GPU 上做，也可以同时开（见后文“n-gram 草稿搬到 GPU”）。

### 难点

异步调度下，调度第 N+1 步时第 N 步还在 GPU 上，CPU 不知道它接受了几个草稿，也就不知道序列现在有多长：下一步的位置、slot、草稿模型的两个输入 token 全都取决于一个还没回到 CPU 的数。

### 做法

1. **在途的是"最多可能加的 token 数"，不是确定的数**。`Scheduler.commit` 给 decode 步记 `num_inflight += 1 + k`（prefill 最后一块记 1），`postprocess` 时再减掉。这个数只用于两处判断：块表够不够（`BlockManager` 按 `len(seq) + num_inflight + k` 算块数）、要不要停（`num_completion_tokens + num_inflight >= max_tokens` 就不再调度，等在途那步落地，避免多跑一步把 token 扔掉）。
2. **decode 步的 KV 在 postprocess 里记账，prefill 块在 commit 里记账**。原来的异步版在 commit 时就把 `num_cached_tokens` 往前推；投机解码接受几个草稿只有落地才知道，所以 decode 步改为在 `postprocess` 里按真实接受数推进（`start = num_cached_tokens`，`num_tokens = seq.num_tokens - start - 1`），prefill 块仍在 commit 时推进（下一块要紧接着排）。`hash_blocks` 用 postprocess 时的 start，commit 时记的 start 对 decode 已经过期。
3. **所有位置都在 GPU 上算**。`prepare_decode_with_draft_model` 把 CPU 知道的序列长度、最后两个 token、`draft_cache_lags` 传上 GPU，然后从上一步输出 `last_token_ids`（形状 `(B, k+1)`，接受的 token 后面补 -1）里数出在途序列实际加了几个 token（`(output >= 0).sum`），据此算出目标模型的 k+1 个位置和 slot、草稿模型的两个输入（最新的 token 和倒数第二个：在途 ≥2 个时都取自输出，恰好 1 个时倒数第二个是 CPU 的 last_token，0 个时和同步版一样）、以及草稿 cache 是否落后（在途序列看 `num_inflight == k+1`，不能用 CPU 上过期的标记）。`run_async` 保证每一步的输出都是 `(B, k+1)`：prefill 步的一维采样结果补 -1 到同样的形状，这样 decode 步索引上一步输出时不用分情况。
4. **`AsyncOutput.result` 做 -1 的剥离**，交给 `postprocess` 的和同步版 `run` 返回的形状一样（每条序列一个 list）。

### 正确性验证（CPU）

模拟器加 `async_draft1`、`async_draft4` 两种模式，假草稿模型和假目标模型照旧核对每次 KV 读写、输入 token、位置。在途检查：模拟器记录每一步的输出，decode 时核对 `num_inflight` 等于 1 或 k+1、在途行的最新 token 就是上一步那条序列的最后一个输出。"KV 有效的整块都已哈希"这条检查原来只在同步模式开，现在异步也开了：在途 prefill 块的 KV 已计入 `num_cached_tokens` 但落地才哈希，检查时减掉 `engine.pending` 里记的那一块。

全部 CPU 用例：2680 个用例（8 种模式 × 300 个随机用例 + 块大小 256 的 30 个 + 单元测试）全过，GPU 用例跳过。

注入 12 种只影响异步路径的 bug（40 个种子，`async_draft1` + `async_draft4` 共 88 个用例）：

| 注入的 bug | 40 个种子里失败的用例数（共 88） |
|---|---|
| commit 时就把 decode 步的 KV 记进 `num_cached_tokens`（结果不错，但 decode 产生的块全部漏掉哈希） | 71（异步模式开"整块必须哈希"检查之前是 0） |
| 停止条件 `>=` 写成 `==` | 66 |
| 没有停止条件 | 77 |
| 在途只记 1 个 token 而不是 1+k | 71 |
| postprocess 用 commit 时记的 start | 0（等价：`num_cached_tokens` 和哈希的块都一样，只是多算了一遍已哈希的块） |
| 已结束的序列仍把在途输出追加进去 | 4 |
| 在途恰好 1 个 token 时倒数第二个 token 取错 | 67 |
| 在途 ≥2 个时倒数第二个取成最新的 | 56 |
| 在途序列的 `draft_cache_lags` 用 CPU 上过期的标记 | 55 |
| 序列长度不加在途数 | 76 |
| 最新 token 不从上一步输出取 | 71 |
| `inflight_row` 记错行 | 26 |

### 预期

异步调度省掉的是每步 CPU 调度和 host→device 拷贝的时间（0.6B 上 10% 左右，8B 上目标模型一步 25–30 ms，占比更小）；草稿模型 k 步小前向本来就在 GPU 队列里，所以两者的收益大致相加。A40 作业 `cluster/nanovllm-draft-a40.sbatch` 里 `async_draft` 模式有 GPU 测试，吞吐对比待加。

## GPU 实测：A40 冒烟（2026-10-24）

Slurm 作业 223221，1 张 A40，Qwen3-0.6B，13.5 分钟。整套测试在 GPU 上跑：2680 个用例全过（模拟器这次用的是真 CUDA 张量），`tests/test_model_gpu.py` 五种配置（同步、异步、ngram、草稿模型、异步+草稿模型）的贪心输出和 transformers fp32 的 teacher-forcing 对比都在 0.5 个 logit 以内，默认容差不用调。

| 负载 | 配置 | 吞吐 | 接受率 |
|---|---|---|---|
| `bench.py` 随机 token，64 条，输入/输出各 ≤256 | 基线 | 6200 tok/s | |
| | 异步调度 | 6842 tok/s（+10.4%） | |
| | ngram k=4 | 1804 tok/s | ≈0 |
| `bench_spec.py --workload edit --batch-size 8` 贪心 | 基线 | 1196 tok/s | |
| | 异步调度 | 1300 tok/s（+8.7%） | |
| | ngram k=4 | 2376 tok/s（×1.99） | 0.796 |
| | 草稿模型（0.6B 给自己打草稿）k=4 | 1023 tok/s | 1.000 |
| | 草稿模型 + 异步调度 k=4 | 1066 tok/s | 1.000 |

怎么读：

- 异步调度在两种负载上都有 9–10% 的提升，和设计说明里"省掉的是每步 CPU 调度和 host→device 拷贝"的估计一致；0.6B 一步只有几毫秒，CPU 开销占比最大，所以这是上限附近的数字，8B 上会小一些。
- ngram 在代码编辑负载上接受率 79.6%，吞吐翻倍；在随机 token 上慢 3.4 倍，因为每条序列都算 k+1 个位置但一个都猜不中。这正是"要老实展示的最坏情况"。
- 草稿模型用 0.6B 给自己打草稿，接受率 1.000 说明草稿 cache、落后一步的哈希、拒绝采样这一整条路在 GPU 上是对的，但两个模型一样大自然不会更快（慢 15%，就是 k 次草稿前向的开销）。真正的加速看下一节 Qwen3-8B 的实测。

## GPU 实测：Qwen3-8B + Qwen3-0.6B 草稿（2026-10-25）

Slurm 作业 225010，1 张 A40，bf16，1 小时 39 分（约 300 SU）。目标模型 Qwen3-8B，草稿模型 Qwen3-0.6B。GPU 测试 18 个全过（含草稿模型和自适应两种模式）。吞吐算整个 run（prefill + decode），单位 tok/s；接受率 = 接受的草稿 / 提出的草稿；倍数相对同一行的基线。"自适应"是草稿 k=4 加 `speculative_disable_by_batch_size=8`。原始 58 行结果在仓库的 `docs/benchmarks/qwen3-8b-a40.txt`。

| 负载 | batch | 基线 | ngram k=4 | 草稿 k=2 | 草稿 k=4 | 草稿 k=4 + 异步 | 自适应 |
|---|---|---|---|---|---|---|---|
| edit 贪心 | 1 | 33.4 | 94.3（×2.8，接受率 0.50） | 72.9（×2.2，0.93） | 96.4（×2.9，0.88） | 97.9 | 96.2 |
| | 8 | 194.7 | 404.4（×2.1，0.52） | 280.5（×1.4，0.91） | 404.3（×2.1，0.86） | 409.1 | 391.2 |
| | 32 | 592.7 | 923.1（×1.56，0.51） | 741.6（×1.25，0.91） | 859.0（×1.45，0.85） | 836.8 | 450.0（×0.76，修前） |
| chat 贪心 | 1 | 33.8 | 40.0（×1.18，0.05） | 56.1（×1.66，0.55） | 59.4（×1.76，0.41） | 60.6 | 60.1 |
| | 8 | 250.1 | 237.2（×0.95，0.05） | 328.4（×1.31，0.57） | 346.5（×1.39，0.41） | 351.5 | 329.4 |
| | 32 | 878.4 | 674.6（×0.77，0.05） | 1019.8（×1.16，0.55） | 965.3（×1.10，0.40） | 984.4 | 746.0（×0.85，修前） |
| edit T=0.6 | 8 | 195.4 | 372.6（×1.91，0.50） | 328.1（×1.68，0.91） | 404.6（×2.07，0.87） | 404.5 | 393.5 |
| chat T=0.6 | 1 | 33.8 | 39.9（×1.18，0.05） | 55.9（×1.65，0.55） | 60.1（×1.78，0.42） | 60.7 | 60.6 |

另外 batch 1 贪心下草稿 k=6：edit 109.0 tok/s（×3.3，接受率 0.82），chat 56.5（接受率 0.31）。单独开异步调度的行都在基线 ±2% 以内（edit 33.4/196.7/583.1，chat 34.2/252.9/888.4）。

怎么读：

- 0.6B 给 8B 打草稿在所有负载、所有 batch 上都更快：batch 1 时代码编辑 ×2.9、聊天 ×1.8；batch 32 还有 ×1.45 和 ×1.16。T=0.6 和贪心几乎一样，拒绝采样没有额外代价。
- ngram 是要老实展示的最坏情况：代码编辑（输出复述输入）×2.8，聊天接受率只有 0.05，batch 8 和 32 反而变慢。
- 异步调度在 0.6B 上 +10%，在 8B 上测不出来：它省掉的是每步固定的几毫秒 CPU 工作，相对 0.6B 的一步很大，相对 8B 的一步很小。这组对比本身就说明了它什么时候有用。
- k 的选择看接受率：edit 接受率 0.85–0.93，k 越大越好（k=6 最快）；chat 接受率 0.4–0.55，batch 32 时 k=2（1019.8）比 k=4（965.3）快，因为没猜中的位置也要算。
- **自适应投机的问题**：阈值以下和草稿 k=4 一样（符合设计），但 batch 32 关掉草稿后比基线还慢：edit ×0.76，chat ×0.85。原因是为了让草稿 cache 不掉队，不带草稿的步仍然跑一次草稿模型（2 个 query），而这一步要读草稿模型的整个 KV cache：Qwen3-0.6B 每层的 KV 和 8B 一样大（8 个 KV 头 × 128），28 层对 36 层，所以这一步的代价远不止"参数量 7%"。edit 的 prompt 更长，慢得更多（每步多 17 ms 对 6.5 ms），也和"读 KV"的解释一致。修法和 GPU 复测见下一节的"自适应 k 的修正"。

## 自适应 k（2026-10-24 加）

`LLM(..., speculative_disable_by_batch_size=n)`：调度 decode 步时，如果正在运行的序列超过 n 条，这一步不带草稿（每条序列 1 个 query），否则照常带 k 个。vLLM 的 `disable_by_batch_size` 是同一个思路。batch 大了以后目标模型本身已经算力受限，多算 k 个位置不再免费，接受率不够高就会变慢（设计说明前面"预期"一节说的情况）。

### 做法

- **调度器按步决定**：`k_step = 0 或 k`，`num_scheduled_tokens = 1 + k_step`，块分配、在途 token 预留（`num_inflight`）、ngram 查找都按 `k_step` 来。两种步交替出现，但同一步里所有序列一样，`(B, q)` 的形状仍然统一。
- **model runner 按步读 q**：decode 时从 `seqs[0].num_scheduled_tokens` 读出这一步的 k；CUDA graph 对 q=1 和 q=1+k 各抓一套（只在设了这个选项时抓 q=1 那套）；采样器按 q 选普通采样或拒绝采样；异步调度下上一步的输出仍然补成 `(B, 1+k)`，所以下一步不用知道上一步带没带草稿。
- **草稿模型的 cache 不能掉队（第一版）**：不带草稿的步如果完全跳过草稿模型，它的 KV cache 就会缺这一步的 token，下次恢复投机时每条序列要补的数量不同（变长，CUDA graph 和 2-query 的第一步都不适用）。所以第一版让不带草稿的步仍然跑草稿模型的第一步（2 个 query：最后两个 token，写入最新 token 的 KV），只是不取它的输出。当时估的代价是"一次小模型前向，0.6B 对 8B 约 7%"；8B 实测（上一节）这一步要读草稿模型整个 KV cache，batch 32 时比不投机慢 15–24%，所以要改成下面的做法。

### 正确性验证（CPU）

模拟器加 `spec4_adaptive`、`draft4_adaptive`、`async_draft4_adaptive`：阈值随机取 1–3，这样带草稿和不带草稿的步大约各占一半（40 个种子里 1:1 左右，两种步在 batch 1–6 都出现过）。假模型按每步的 `num_scheduled_tokens` 核对输入形状、位置、slot，不带草稿的步核对草稿模型只跑了一步、且输入列没被写。

全部 CPU 用例（11 种模式 × 100 个随机种子 + 块大小 256 的用例 + 单元测试，1235 个）全过。

注入 6 种 bug（40 个种子，3 种自适应模式共 132 个用例）：

| 注入的 bug | 失败的用例数（共 132） |
|---|---|
| 不带草稿的步完全跳过草稿模型（cache 掉队） | 51 |
| 不带草稿的步仍把草稿模型的输出写进输入 | 51 |
| 关掉投机时 ngram 的草稿没清掉 | 25 |
| 草稿模型的输入张量按 k 而不是 max(k, 1) 分配 | 51 |
| 不带草稿的步之后不清 `draft_cache_lags` | 0（等价：多重写一次同样的 KV，哈希晚一步） |
| 块分配按配置的 k 而不是这一步的 k | 25 |

### 自适应 k 的修正：草稿 cache 可以掉队（2026-10-25）

不带草稿的步完全跳过草稿模型，让它的 cache 掉队；每条序列记下草稿 cache 覆盖到哪（`seq.num_draft_cached_tokens`，取代原来的布尔 `draft_cache_lags`）。恢复投机的那一步，草稿模型先补齐再打草稿：

- **补齐步的形状仍然统一**：每条序列缺的 token 数不同，但不走变长注意力，而是所有序列都算最后 m 个 token（m = batch 里最大的缺口，至少 2），用和目标模型 `(B, k+1)` 一样的 `flash_attn_with_kvcache` 右对齐因果掩码。已经在 cache 里的位置 slot 置 -1（算了但不写），比 m 短的序列前面补 0（位置夹到 0，输出丢掉）。最后一列的 logits 就是第一个草稿 token，之后 k-1 步照常走 1-query 的 CUDA graph。
- **m=2 时走原来的 2-query 图**：正常投机的步缺 1 或 2 个 token，和改之前完全一样；只有刚从"关草稿"切回来的那一步 m>2，走 eager 前向，这种切换只在 batch 大小跨过阈值时发生。
- **异步调度下在途步的处理**：在途的步如果带草稿，它自己已经补齐过，落地后缺口只会是 1 或 2（全接受时 2），所以 m 的上界按 2 算；如果在途的步不带草稿，缺口 = CPU 已知的缺口 + 在途 token 数。补齐输入在 GPU 上拼：CPU 已知的尾巴 + 在途输出，再按每条序列的在途 token 数 gather 出最后 m 个。TP 的其他 rank 通过 pickle 拿到的是 `token_ids[num_draft_cached:]`，所以尾巴里已缓存的位置统一填 0，各 rank 算出的输入一致。
- **哈希只到两个 cache 都有的地方**：`hash_blocks(seq, start, min(num_cached, num_draft_cached) - start)`；关草稿期间填满的块先不哈希，补齐那一步落地后 `hash_blocks` 的回扫把它们一起补上。前缀缓存命中的块两个 cache 都有，所以分配时 `num_draft_cached = num_cached`；prefill 两个模型一起算，commit 时同步推进。

模拟器相应改成：不带草稿的步不许准备草稿输入；补齐步核对每条序列的位置是 `max(0, n-m..n-1)`、未屏蔽的 slot 和 token 都对、最新 token 一定写入、补 0 的行不写；缺口有没有补全靠假草稿模型读 cache 时逐位置核对。

全部 CPU 用例（1235 个）全过。注入 12 种 bug（6 种草稿模型模式 × 40 个种子 + 块 256 用例，共 264 个用例）：

| 注入的 bug | 失败的用例数（共 264） |
|---|---|
| 在途带草稿的步落地后，全接受时少算一个缺口 | 67 |
| 补齐窗口 m 少算 1 | 20 |
| 已缓存位置的判断 `>=` 写成 `>`（少写一个位置） | 238 |
| 不屏蔽已缓存位置，全部重写 | 229 |
| 后续草稿步的 slot 错位一列 | 154 |
| 后续草稿步的位置错位一列 | 154 |
| 补齐输入里已缓存的位置填真实 token 而不是 0（TP 各 rank 输入不一致） | 3 |
| 不带草稿的步把草稿 cache 标成"已跟上" | 40 |
| 全接受后不记"少一个" | 92 |
| 哈希只看目标模型的 cache | 83 |
| prefill commit 不推进草稿计数 | 217 |
| 抢占时不清草稿计数 | 0（等价：重新 prefill 分配块时会重设） |

**GPU 复测（作业 225388，2026-10-25，1 张 A40，18 分钟）**：18 个 GPU 测试全过（含草稿模型和自适应模式）。Qwen3-8B + Qwen3-0.6B，batch 32，单位 tok/s，自适应 = 草稿 k=4 且 `disable_by=8`，括号里是对同一次运行基线的倍数：

| 工作负载 | 不投机 | 草稿 k=4 | 自适应（修前，作业 225010） | 自适应（修后） | 自适应 + 异步 |
|---|---|---|---|---|---|
| edit | 591.2 | 859.7（×1.45，接受率 0.85） | 450.0（×0.76） | 578.2（×0.98） | 568.8（×0.96） |
| chat | 877.4 | 963.2（×1.10，接受率 0.40） | 746.0（×0.85） | 874.5（×1.00） | 889.1（×1.01） |

batch 8 的 edit（阈值以下，草稿还开着）：草稿 k=4 399.4，自适应 390.0，和修前一样接近。原始行在 `docs/benchmarks/qwen3-8b-a40-adaptive-recheck.txt`。

读法：

- 关草稿的步不再跑草稿模型，修前 15–24% 的损失没了。edit 上还剩 2% 左右：每步的调度判断、切回投机时那一次 eager 补齐，或者就是测量波动（两次运行的基线差 0.3%）。
- 更要紧的是阈值本身：这台 A40 上 8B 在 batch 32 仍是访存受限，草稿 k=4 一直开着才是最快的（edit ×1.45，chat ×1.10），"超过 8 条就关"等于白丢加速。阈值应该定在 target 变成算力受限的地方（这里至少 64），更好的开关是实测接受率：chat 上 n-gram 只有 0.05，该关；模型草稿 0.40–0.85，该开。

## 按接受率调 k（2026-10-25 加开关，2026-10-26 改成按草稿位调 k）

`LLM(..., num_speculative_tokens=K, speculative_min_acceptance=0.2)`：每个草稿位单独统计接受率，每个 decode 步只提出前面接受率够阈值的那几位，可以是 0 位（不打草稿）也可以是全部 K 位。n-gram 和草稿模型都能用，可以和 `speculative_disable_by_batch_size` 同时开（batch 太大就直接 0）。起因是两件事：按 batch 大小关草稿的阈值和硬件、模型绑在一起（这张 A40 上 8B + 0.6B 用 8 太低），真正该关的是接受率低的情况（chat 上 n-gram 只有 0.05，batch 8 以上反而变慢）；而 8B 的实测里最优 k 随负载变（edit 上 k=6 最好，chat 上 batch 32 时 k=2 比 k=4 好），一个开关不够，要调 k。第一版（14df55e）只是开关：全 batch 的接受率低于阈值就 k=0；这一版把它推广成按位调 k，开关是它的特例。

### 做法

- **统计**：第 j 位被接受的前提是前 j-1 位都被接受，所以第 j 位的接受率天然随 j 递减，"砍到哪一位"就是看它从哪一位开始低于阈值。`Scheduler.postprocess` 对每条投机序列、它这一步提出的每个位 j 记一个样本（提出了；是否接受：`j < len(new_token_ids)`），每位维护最近约 `ACCEPTANCE_WINDOW`（64）个序列-步的平均，但窗口至少覆盖 `ACCEPTANCE_MIN_STEPS`（8）步（batch 32 时 64 个样本两步就换完，噪声 ±0.05，k 会在阈值附近来回跳；2026-10-26 加）：没看满窗口前是普通平均，之后每步的样本按份额替换（`acc[j] = (acc[j]·seen + accepted[j]) / (seen + proposed[j])`，`seen` 封顶在窗口大小）。只提出了 k<K 位的步不改后面几位的统计。`reset_stats` 另外累计每个位提出/接受的总数和每步 k 的分布，`bench_spec.py` 打印成 `acc_pos=` 和 `k_steps=`。
- **决定**：`schedule` 取 k = 最长的前缀使 `acc[1..k]` 都不低于阈值（中间断一位就停，后面的位不单独算）。n-gram 提案截到前 k 个，草稿模型只跑 k 步。每 `PROBE_INTERVAL`（16）个 k<K 的 decode 步插一个 K 位的探测步，重新测量被砍掉的位，探测步里后面几位接受率高就回来了。没测过之前信任（初始 1.0）。batch 大小规则说 0 就 0，不再看接受率；探测计数照常累加，batch 变小后的第一步就是探测步。空调度步不推进探测计数。
- **模型侧**：以前 decode 步只有 q=1 和 q=K+1 两种形状，现在 1..K+1 都可能：开了 `speculative_min_acceptance` 时 target 给每个 q 各捕一套 CUDA graph，草稿模型的追赶/生成 graph 不变（q∈{2,1}）。异步调度下在途步带的草稿数不再等于 K：`prepare_decode_with_draft_model` 用 `seq.num_inflight > 1` 判断在途步带草稿、用"产出 token 数 == seq.num_inflight"判断全接受（原来写死 `1+K`），`postprocess` 里"全接受导致草稿 cache 少一个 token"的判断也改成按这一步实际的草稿数。
- **采样器编译**：`Sampler` 和 `RejectionSampler` 用 `torch.compile`，原来按具体形状编译，每个新的 (batch, k) 形状都在计时区间里重新编译几秒；自适应 k 让一次跑里出现 q=1..K+1 所有形状（加上尾批的各种 batch），编译开销能吃掉百分之十几的吞吐（228429 作业里 chat 上 n-gram 开了开关反而比不开慢 5%，怀疑就是这个）。改成 `dynamic=True` 只编译一次，并在启动时对每个 q 预热（`ModelRunner.warmup_samplers`），和 CUDA graph 的 q 集合共用 `decode_query_lengths`。
- 顺带修了 14df55e 的一个 GPU bug：只开 `speculative_min_acceptance`、不开 `speculative_disable_by_batch_size` 时没有捕 q=1 的 graph，第一个关草稿的步会 KeyError。CPU 测试不走 CUDA graph，没抓到；现在 graph 的 q 集合按两个开关算。
- **代价**：k<K 期间每 16 步一次探测。n-gram 在 chat 上的探测步每条序列多算 K 个位置（batch 32 时那一步慢约 30%），平摊到 16 步约 2%；草稿模型的探测步还要先补齐草稿 cache（最多 17 个 token 的 eager 前向）。

### 正确性验证（CPU）

- `tests/test_acceptance_switch.py` 直接驱动调度器（12 个用例）：没测过先信任；从第一个被拒的位往后砍；中间断一位就停；每隔 PROBE_INTERVAL 用全 K 位探测一次；短步计入探测计数、不改后面位的统计；探测成功后位回来；窗口会忘掉旧历史；按位、按整个 batch 统计；和 batch 大小规则叠加；阈值 0 永不砍；窗口至少 8 步；统计按步和按位计数。
- 模拟器的 `spec4_acc`、`draft4_acc`、`async_draft4_acc` 三种模式：阈值在 {0.2, 0.5, 0.8} 里随机，窗口 2–40、探测间隔 1–6 随机；假草稿模型按位分质量：一半请求全不命中，另一半第 1 位 7/8 命中、第 2 位 3/4、之后 1/2，所以 batch 里各位的接受率随成员和位置变，k 在 0..4 每个值都停过（60 个种子里每种模式约 1100 个 decode 步，草稿模型模式 k=0 约 540、k=1 约 90、k=2 约 90、k=3 约 33、k=4 约 340）。策略检查改成：模拟器自己从调度器的接受率数组算出这一步应有的 k（独立实现：最长不低于阈值的前缀；探测计数到了就是 K），每个 decode 步必须相等；在途 token 数允许 1..1+K。追赶步的检查改成精确的：m 必须正好是 2 或草稿 cache 缺得最多的那条序列缺的数，slot 必须恰好在已缓存的位置屏蔽（在途带草稿的步算它补过之后的 cache），多写一个 token 也算错（上一版只查"缺的都写了"，抓不住多算的）。KV 读写、哈希块、输出和参考完全一致的检查照旧。
- 全部 CPU 用例（14 种模式 × 100 个种子 + 单元测试，共 1577 个）全过。

注入 21 种 bug，跑 12 个单元测试 + 132 个模拟器用例（3 种 `_acc` 模式 × 40 个种子 + 块 256 用例）：

| 注入的 bug | 失败的用例数（共 144） |
|---|---|
| 从不探测（砍掉的位永远不回来） | 101 |
| 探测计数器从不清零 | 108 |
| 只提出了部分位的步也算探测（计数器清零） | 52 |
| 探测间隔差一（`<=`） | 101 |
| 初始接受率 0（没测过就不信任草稿） | 11 |
| 阈值比较用 `>` 而不是 `>=` | 42 |
| 中间断一位不停（数所有够阈值的位） | 1 |
| 窗口不保证至少 8 步（大 batch 两步就换完） | 1 |
| 每步 k 的统计只数探测步 | 1 |
| 窗口不封顶（变成累计平均，忘不掉历史） | 2 |
| 窗口只看当前步（没有历史） | 7 |
| 接受数把采样出的那个 token 也算上 | 9 |
| 没提出的位也算成被拒 | 4 |
| 空调度步也推进探测计数器 | 23（只有异步模式抓到：探测被空步吃掉） |
| batch 大小规则已经说 0 时接受率规则再按位给 k | 1 |
| n-gram 提案不截到 k 个 | 15 |
| 全接受时草稿 cache 从不掉队（`lag` 恒为假） | 17 |
| 只有 K 位全接受才算掉队（k<K 的步全接受算漏） | 15 |
| 追赶长度 m 只对在途 K 位的步取 2（k<K 的在途步按整段算） | 14（精确的追赶检查才抓到） |
| 在途步只有带满 K 位才算"自己补过 cache"（k<K 的在途步按旧 cache 屏蔽 slot） | 13（精确的追赶检查才抓到） |
| "全接受"按 K+1 个 token 判断（k<K 的在途步） | 10 |

### GPU 实测（作业 228429，2026-10-26，1 张 A40，53 分钟，代码 8c4dde3）

预期是四件事：chat 上 n-gram k=4 加 `min_acceptance=0.2` 应回到不投机的水平（batch 8/32 修前是 ×0.95 / ×0.77）；edit 上 n-gram 和 chat 上草稿模型的加速必须保住；混合 batch 看它怎么选；草稿模型 K=6 加 `min_acceptance=0.3` 时 edit 应接近固定 k=6 的 109 tok/s（batch 1），chat 应自动落到 k=2–3。实测（24 个 GPU 测试全过；原始行在 `docs/benchmarks/qwen3-8b-a40-adaptive-k.txt`；基线列来自作业 225010，同一配置两次运行能差 10%：chat batch 32 的 n-gram k=4 那次 674.6、这次 763.8）：

| 负载 | batch | 基线（225010） | 草稿 k=6 固定 | 草稿 K=6 + min_acc 0.3 | 草稿 K=4 + min_acc 0.2 |
|---|---|---|---|---|---|
| edit | 1 | 33.4 | 109.0（×3.3，接受率 0.82） | 123.9（×3.7，0.82） | |
| edit | 32 | 592.7 | 818.7（×1.38，0.79） | 969.5（×1.64，0.79） | |
| chat | 1 | 33.8 | 56.5（×1.67，0.31） | 60.1（×1.78，0.52） | |
| chat | 32 | 878.4 | 868.6（×0.99，0.31） | 1104.8（×1.26，0.52） | 1108.2（×1.26，0.48） |

- **草稿模型上按位调 k 是干净的赢面**：每一格都比固定的 k=4 和 k=6 快。chat batch 32 上比固定 k=6 快 27%、比固定 k=4（965.3）快 15%：后面几位平均只有 31% 被接受，砍掉之后每步少算几个位置，探测步每 16 步一次。edit batch 1 从 109.0 到 123.9，是这台 A40 上 8B 单请求的最好数字（×3.7）。接受率从 0.31 升到 0.52 正是"砍掉了不该提的位"的样子。
- **n-gram + 开关保住了 edit 的加速**（batch 32 1002.8、batch 1 111.5，都高于 225010 的 923.1 / 94.3），**但 chat 和混合负载没回到基线**：chat batch 32 729.0（不开开关 763.8，基线 878.4）、batch 8 267.3（基线 250.1，这个回到了）；混合 batch 32：不投机 842.9、n-gram 719.1、n-gram + 开关 727.2、草稿模型 925.6、草稿模型 + 开关 871.6；混合 batch 8：251.1 / 247.9 / 222.2。
- 事后在代码里找到两个原因，已在 44129e2 修掉：（1）`Sampler` / `RejectionSampler` 的 `torch.compile` 按具体形状编译，自适应 k 让计时区间里出现 q=1..K+1 所有形状，每个新形状重编译几秒（chat batch 32 一行总共才 42 秒）；改成一次动态编译并在启动时预热。（2）窗口 64 个样本在 batch 32 时两步就换完，位 1 的接受率估计噪声 ±0.05，正好在 0.2 阈值附近来回跳，k 在 0 和 1 之间抖；改成窗口至少 8 步。还有一个是设计上的限制：一步只有一个 k，整个 batch 共用，混合负载里 edit 一半接受率高、chat 一半低，平均下来 k 砍不掉，chat 那一半白算——要解决得每条序列一个 k（ragged 的 query，vLLM 的做法），这是下一步。
- 这一节的基线列来自另一次作业，下一节的复测证明这样比是不对的：复测那台 A40 的每个基线都比 225010 高 13–17%，这里的 ×3.7、×1.64、×1.26 都偏大，以下一节同场的数字为准。

### GPU 复测（作业 228654，2026-10-27，1 张 A40，64 分钟，代码 1f8127f）

脚本 `cluster/nanovllm-adaptive-k2-a40.sbatch`：29 行，每种负载/batch 先跑一行不投机的基线，所有对比都在同一次作业里；每行打印各草稿位的接受率 `acc_pos=` 和每步 k 的分布 `k_steps=`。24 个 GPU 测试全过；原始行在 `docs/benchmarks/qwen3-8b-a40-adaptive-k2.txt`。少了一行（chat batch 32 n-gram 加 `disable_by_batch_size=0`）：Config 要求这个值 ≥ 1，而脚本把 bench 的 stderr 丢了，所以日志里没有报错——下个脚本改成 `=1` 并保留 stderr。单位 tok/s，括号里是对本次基线的倍数和接受率。

| 负载 | batch | 基线 | 草稿 k=4 固定 | 草稿 K=4 + min_acc 0.2 | 草稿 k=6 固定 | 草稿 K=6 + min_acc 0.3 |
|---|---|---|---|---|---|---|
| edit | 1 | 38.4 | | | 124.3（×3.24，0.82） | 123.7（×3.22，0.82） |
| edit | 32 | 683.6 | 978.2（×1.43，0.85） | 970.8（×1.42，0.86） | 975.4（×1.43，0.79） | 963.9（×1.41，0.79） |
| chat | 1 | 39.0 | | | 63.6（×1.63，0.31） | 63.4（×1.63，0.52） |
| chat | 32 | 1025.3 | 1065.3（×1.04，0.40） | 1222.2（×1.19，0.48） | 854.1（×0.83，0.31） | 1103.4（×1.08，0.50） |
| 混合 | 32 | 847.1 | 798.9（×0.94，0.57） | 909.1（×1.07，0.57） | | |

| 负载 | batch | 基线 | n-gram k=4 固定 | n-gram k=1 固定 | n-gram K=4 + min_acc 0.2 | 开关下每步 k 的分布（k=0..4） |
|---|---|---|---|---|---|---|
| edit | 32 | 683.6 | | | 1051.5（×1.54，0.51） | 2, 0, 0, 0, 405 |
| chat | 1 | 39.0 | | | 39.5（×1.01，0.13） | 3268, 237, 0, 0, 219 |
| chat | 8 | 289.0 | | | 271.9（×0.94，0.10） | 936, 15, 0, 0, 60 |
| chat | 32 | 1025.3 | 754.3（×0.74，0.05） | 922.1（×0.90，0.14） | 902.8（×0.88，0.10） | 928, 23, 0, 0, 60 |
| 混合 | 32 | 847.1 | 715.6（×0.84，0.17） | | 746.8（×0.88，0.27） | 523, 144, 79, 11, 241 |

- **草稿模型上，开关在有位被拒的地方赚、其他地方不亏。** chat batch 32：K=4 从固定的 ×1.04 到 ×1.19（453 步里 380 步停在 k=3），K=6 从亏（×0.83）到 ×1.08（540 步里 331 步 k=2、141 步 k=3）；混合 batch 32 从 ×0.94 到 ×1.07。edit 上各位接受率 0.72–0.92 都过阈值，开关一直给 k=K，和固定 k 差 1% 以内。chat batch 1 上开关把 K=6 砍到多数步 k=2，吞吐纹丝不动（63.4 对 63.6）：batch 1 一步读一遍权重，q 多几个不要钱，砍掉的位本来就是免费的，和设计时的预期一致。
- **上一节 edit batch 1 "109.0 → 123.9（×3.7）" 是错的**：109.0 是 225010 里的固定 k=6，123.9 是 228429 里的自适应，两次作业的基线差 15%。同场测：固定 124.3、自适应 123.7，都是 ×3.2，开关在这格不赚也不亏（本来也不该赚：每一位都过阈值）。
- **n-gram + 开关：edit 保住 ×1.54，chat batch 1 回到基线（×1.01），batch 8（×0.94）和 32（×0.88）还差一截，混合 ×0.88。** 44129e2 的两处修复是有效的：228429 里开开关比不开还慢（729 对 764），这次是 903 对 754。chat batch 32 这一行 1011 步里 928 步 k=0、60 步探测（k=4）：探测步约是普通步的 1.5 倍，只能解释 12 个点里的 3 个；k=0 的步走的是和基线一模一样的代码路径（`prepare_decode`、`Sampler`、q=1 的 CUDA graph），剩下的 9 个点现在解释不了。下一个作业单独量这条路径（n-gram 加 `disable_by_batch_size=1`：每步都不出草稿、也不探测），并在一次作业的末尾再跑一遍基线，看同一作业内前后的漂移有多大。
- **混合负载上开关在抖**：batch 平均的各位接受率 0.31/0.27/0.25/0.24 刚好在 0.2 阈值上方，于是 523 步 k=0、241 步 k=4 来回换，而 k=4 的步里 chat 那一半的草稿照样全算全拒。这就是"一步一个 k"的设计限制，每条序列一个 k（ragged 草稿）是下一阶段。

### 剩下的 12 个点在哪（作业 230846，2026-10-28，1 张 A40，17 分钟，代码 6f10641）

脚本 `cluster/nanovllm-adaptive-k3-a40.sbatch`，只跑 chat，11 行，原始行在 `docs/benchmarks/qwen3-8b-a40-adaptive-k3.txt`；每行之前打印 GPU 温度/频率/功耗。

| 行（chat，batch 32） | tok/s | 对基线 |
|---|---|---|
| 不投机（第 1、5、7 行） | 878.9 / 876.4 / 879.2 | — |
| n-gram k=4 + `disable_by_batch_size=1`（每步都不出草稿、不探测，但 proposer 在） | 878.4 | ×1.00 |
| n-gram K=4 + min_acc 0.2，每 16 步探测（60 次探测 + 23 步 k=1） | 827.4 | ×0.94 |
| n-gram K=4 + min_acc 0.2，每 64 步探测（15 + 12） | 833.3 | ×0.95 |
| n-gram k=4 固定 | 679.0 | ×0.77 |

batch 8：基线 250.2 / 250.2，关草稿 250.1，开关 235.8（×0.94）。

- **同一作业内没有漂移**：三次基线差 0.3%，频率一直 1740 MHz、41–44 ℃、76–81 W。两次作业之间却差 15%（这台 878.9，228654 那台 1025.3，代码和参数一样），所以只能同作业内比。
- **关草稿的路径本身不要钱**：878.4 对 878.9。228654 里怀疑的"k=0 的步比基线慢"不成立。
- **开关的损失基本不随探测次数变**：探测减到 1/4，损失只从 5.9% 变到 5.2%。按 k=4 固定那行算，一步 k=4 是 48.3 ms、普通步 34.6 ms，60 次探测只多 0.8 s，而开关那行总共多了 2.4 s；探测 64 那行多 2.0 s，探测只解释 0.2 s。两行都剩约 1.5–1.8 s 的固定开销，和出了多少草稿无关。
- **固定开销是 `torch.compile` 的 0/1 特化**：dynamic=True 把每个维度当符号，唯独大小 0 和 1 会特化成常数。启动时的预热只用 batch 8 编译，bench 自己的预热（1 个 prompt、16 个 token）又把 batch 1 的 q=1 和 q=K+1 编了，但 batch 1、q=2（一条序列、一个草稿）谁都没编——每个 batch 的尾巴都会收缩到一条序列，碰上一步 k=1 就在计时区间里重编译一次（GPU 上约 1.5 s）。CPU 上开着 dynamo 的重编译日志复现了这条序列：全程 6 张图，其中 1 张在尾巴那步才编。第一版修法是 `warmup_samplers` 把 batch 1 也预热一遍（c4cf5ac），CPU 上同一条序列计时区间里零编译。
- **GPU 上复测（作业 231468，开着 `TORCH_LOGS=recompiles`）却没好**：开关行 961.9 对基线 1038.6（×0.93）。日志里 186 条 Recompiling 说明了原因：每一行（包括基线）在第一个真实请求时把所有编译过的层（两个 layernorm、rotary、activation）和两个采样器**全部重编译一遍**，守卫是 `utils_device.CURRENT_DEVICE == device('cuda')`——`ModelRunner` 加载模型和预热时把 torch 的默认设备设成 cuda，服务时又改回 cpu，而 `torch.compile` 会对默认设备加守卫。所以启动时的预热全部作废；bench 自己的预热调用把这一串重编译挡在了计时器外面，但那一次是 batch 1 的 prompt，于是采样器被 0/1 特化成 batch 1，计时区间里再重编译两次（`temperatures` 从 1 到 32；`2 <= draft_token_ids.size()[1]`，k 从 ≥2 到 1）。对真实用户来说这是第一个请求的延迟：十几次编译、几十秒。
- **第二版修法**：预热和 CUDA graph 捕获都挪到默认设备恢复成 cpu 之后，预热用的张量显式写 `device="cuda"` 和模型的 dtype（ac3f3be）。
- **复测（作业 231709，`docs/benchmarks/qwen3-8b-a40-adaptive-k5.txt`）**：默认设备那条守卫没了（日志从 186 条降到 134 条，层不再重编译），但开关行还是 ×0.94（829.7 对基线 880.2 / 880.8，关草稿 881.0）。剩下的守卫是 `requires_grad mismatch`：`ModelRunner.run` / `run_async` 没有放在 `torch.inference_mode` 下（只有模型的 forward 在），所以真实步的 lm_head logits 带着 autograd、预热的不带，两个采样器在第一个真实步又编了一遍；之后照旧被 bench 的 batch 1 预热 0/1 特化，再加一条 stride 守卫（真实草稿是 `input_ids.view(B, q)[:, 1:]`，stride 是 (q, 1)，预热用的是连续张量），拒绝采样器在计时区间里又编了两次。草稿模型那两行照样是 ×1.08（固定 k=4，953.4）和 ×1.20（K=4 + 开关，1052.4）。
- **第三版修法**：`run` / `run_async` 加 `@torch.inference_mode()`，采样器预热也在 inference mode 下跑，草稿用 `(batch, q)` 张量的列切片。CPU 上开着重编译日志：预热编 6 张图，之后 bench 式的服务序列零编译。
- **复测（作业 232099，2026-10-28，代码 0e2b732，`docs/benchmarks/qwen3-8b-a40-adaptive-k6.txt`）**：开关行 871.8 对基线 881.2 / 881.6（×0.99，231709 里是 ×0.94），batch 8 上 249.9 对 251.6（×0.99，原来 ×0.94），关草稿 881.4 照旧免费；草稿模型固定 k=4 1000.3（×1.14）、K=4 + 开关 1060.7（×1.20）。重编译日志 117 条，没有一条 `requires_grad`，采样器的编译全部落在每行启动后 13 秒内（启动预热里 batch 1 和草稿宽 1 的 0/1 特化，以及它们之后的符号图），计时区间里一次都没有——231709 里开关行是在 +74 s 和 +87 s 重编译的。到这里 228654 那 12 个点算清了：7 个点是两台 A40 的差别，4 个点是启动编译漏进计时区间，1 个点是探测。

## 每条序列一个 k（ragged 草稿，2026-10-29）

`LLM(..., num_speculative_tokens=K, speculative_min_acceptance=0.2, speculative_per_sequence=True)`：接受率按序列统计，每条序列自己决定这一步提几位草稿，一个 batch 里各序列的草稿数可以不同。起因是上一节的混合负载：batch 平均的接受率 0.31/0.27/0.25/0.24 刚好在阈值上方，开关在 k=0 和 k=4 之间抖，k=4 的步里 chat 那一半照样全算全拒。每条序列一个 k 是 vLLM 的做法（varlen 注意力）；这里的原则还是不开开关时一切不变。

### 做法

- **统计和决定（调度器）**：每条序列有自己的 `acceptance[1..K]`。窗口 `ACCEPTANCE_WINDOW_PER_SEQUENCE` = 16 步（一条序列每步每位只有一个样本，满窗口后每步按 1/17 替换；窗口小是故意的，一条序列从“抄 prompt”切到“自由生成”要在几步内被发现）。每个 decode 步对每条序列算 `num_acceptable_drafts(seq)`：最长的够阈值的前缀，没测过先信任（新序列第一步提满 K），但信任背后垫着 `ACCEPTANCE_PRIOR_PER_SEQUENCE` = 1 个“接受”的先验样本：一条序列每步每位只有一个样本，没有先验时开头一次没中这一位就是 0，要等下一次探测（16 步）才回来；有先验是 1/2，再没中一次才砍。先验是在查作业 233732 的 GPU 混合 batch 用例（抄写任务加四个问题，必须出现 ragged 步，结果一个都没有）时加的，当时以为是抄写任务开头一次没中就丢了 16 步草稿；先验本身该有，但不是那个用例的原因——作业 234187 带着先验照样 0 个 ragged 步。真正的原因是 GPU 测试的 prompt 开着 Qwen3 的思考模式（`bench_spec.py` 早就 `enable_thinking=False`，测试的 `chat()` 没有）：抄写任务先想满 64 个 token，根本没开始抄，n-gram 自然一个都不中，五条序列全是 0 草稿，形状当然统一。用例改成关思考，作业 234580（只跑 GPU 测试，代码 0d09bd7，11 分钟）验证：44 个通过、8 个跳过，混合 batch 用例在 pad 和 varlen 两种模式下都出现了 ragged 步。探测还是整个 batch 的：`PROBE_INTERVAL` 个“有序列没提满 K”的步之后，所有序列同一步都提 K，这是一个统一形状的步，走 CUDA graph。第一版（5b62af5）让每条序列各自计数、各自探测，A40 作业 233573 里 chat 上 21% 的步因此变成 ragged 步（各序列的探测落在不同的步，每个都是 eager 步），n-gram 开关从 ×0.99 掉到 ×0.95；改成 batch 同步之后探测步和 batch 级开关一样。`num_scheduled_tokens = 1 + num_drafts_i`，块分配按各自的数，n-gram 提案截到各自的数。batch 大小规则优先（超过就全部 0）。batch 平均的接受率照旧统计（`acc_pos=` 还是它），`num_steps_by_k` 在这个模式里数的是序列-步；另加 `num_decode_steps` / `num_ragged_steps`（各序列草稿数不同的步）/ `num_capped_steps`（被 batch 大小规则清零的步），bench 打印成 `ragged=` 和 `capped=` 两个比例。
- **输入布局（`ModelRunner.ragged_layout`）**：decode 步的输入按序列拼成一维，序列 i 占 `1 + num_drafts_i` 行（最后一个 token，然后它的草稿）。布局函数返回三个张量：`token_index (B, 1+max k)`，每条序列各行的行号，不够的重复它最后一行；`write_index (B, max k)`，第 i 个草稿写到哪一行，没有这个草稿的序列写到末尾多出的一行 scratch 行；`num_drafts (B,)`。所有序列草稿数相同的步（含全 0）就是原来的 `(B, k+1)` 网格，走原来的路：`flash_attn_with_kvcache`、CUDA graph、按 view 切草稿的拒绝采样。只有草稿数不同的步（ragged 步）走下面的新路。
- **注意力**：ragged 步设置 `cu_seqlens_q`，注意力层走 chunked prefill 那条路：`flash_attn_varlen_func` 带 `block_table` 读整个 KV cache，causal 掩码右下角对齐，每条序列的 q 长度不同也没关系。`cu_seqlens_q` 在 CPU 算；`cu_seqlens_k` 在 GPU 上从 `context_lens` 累加，因为异步调度下在途 token 数只有 GPU 知道（CPU 给一个上界当 `max_seqlen_k`）。ragged 步不走 CUDA graph（eager），这是它的代价，要在 GPU 上量。
- **拒绝采样器**：多一个分支，输入 `token_index` 和 `num_drafts`：先按 `token_index` gather 出 `(B, k+1, V)` 的 logits（补齐的位重复最后一行），正常算接受，再把补齐的位强制算拒绝（`accepted &= arange(k) < num_drafts`），“全接受要从最后一行采 bonus”按各自的 `num_drafts` 判断。每条序列的输出和它单独放在一个 k=num_drafts_i 的统一 batch 里完全一样（有测试逐条比）。
- **草稿模型**：追赶步只补有草稿的序列，0 草稿的序列这一步整个跳过草稿模型（slot 全屏蔽），cache 掉队，和它处在 k=0 的步一样，`num_draft_cached_tokens` 的记账不用改。生成第 i 个草稿时，草稿数不到 i 的序列算一个空行：输入是它自己的最后一行（位置夹住，不越界读块表），slot 置 -1 不写 KV，context_len 是它自己的；结果按 `write_index` 写到 scratch 行。target 的前向只取前 n 行（不含 scratch 行）。n-gram 路径更简单：提案已经各自截断，只要布局和 context。
- **异步调度**：在途输出 `last_token_ids` 照旧 `(B, K+1)` 填 -1；ragged 步的输出宽度是这一步最大的 k+1，不够 K+1 的补到 K+1。在途步的草稿数由 `seq.num_inflight` 给出，每条序列不同也没问题。

### 正确性验证（CPU）

- `tests/test_per_sequence_k.py` 直接驱动调度器（9 个用例）：每条序列自己的 k；batch 的统计不漏到序列上；新序列从满 K 位开始；探测是 batch 的一个统一步（有序列没提满 K 的步计数，到了所有序列同一步提 K）；短步计入探测、不改后面的位；窗口会忘掉旧历史（满窗口后每步 1/5，窗口 4）；batch 大小规则对每条序列都生效；统计按序列-步和按 ragged 步计数；n-gram 提案按序列截断。
- `tests/test_ragged_sampler.py`（5 个用例）：布局函数本身；贪心下 ragged batch 的每一行和“把这条序列单独放进它自己 k 的统一 batch”逐条相等；全部相同的 batch 两条路结果一样；温度采样下（T=0.7 和 1.0，5 万对序列）带草稿和不带草稿的序列各自的输出频率都在目标分布的 1% 以内，被拒绝之后的位全是 -1。
- 模拟器加 5 种模式：`spec4_perseq`、`draft4_perseq`、`async_draft4_perseq`、`spec2_perseq`、`draft4_adaptive_perseq`（最后一个叠加 batch 大小规则），窗口 1–12、探测间隔随机。假模型对每条序列独立算出它应有的 k（和 `_acc` 模式一样的独立实现，只是按序列），每步核对；ragged 步核对输入的行偏移、布局张量和 `ModelRunner.ragged_layout` 一致、scratch 行存在且不进 target；统一步必须没有 `cu_seqlens_q` 和采样器布局；追赶步要跳过 0 草稿的序列；假草稿模型对空行核对“没有 slot、context_len 是自己的、位置不越界”，并给它一个固定输出。context 里的 `slot_mapping` / `context_lens` / `cu_seqlens_*` 必须是 int32（flash-attn 的要求；作业 233573 抓到的 bug，见下）。KV 读写、哈希块、输出和参考完全一致的检查照旧。GPU 测试加 `spec_per_sequence`、`draft_per_sequence`、`async_draft_per_sequence` 三种模式和一个混合 batch 用例（一条“原样复述这段文字”的抄写任务加四个问题：抄写任务的 n-gram 草稿留着、问题的被砍掉，必须出现 ragged 步，输出逐 token 对参考）。
- 全部 CPU 用例 2142 个全过（19 种模式各 100 个种子加块 256 用例，单元测试 52 个）。

注入 15 种 bug，跑 14 个单元测试 + 220 个模拟器用例（5 种 `_perseq` 模式 × 40 个种子 + 块 256 用例，共 234；在第一版 5b62af5 上跑的，两条探测计数的注入针对的是当时每条序列自己的计数器）：

| 注入的 bug | 失败的用例数（共 234） |
|---|---|
| 每条序列的接受率从不更新（永远用初始值） | 8（只有单元测试抓到：模拟器按调度器自己的接受率数组算预期 k，数组不动它也不动） |
| 每条序列从不探测（计数器永远清零） | 120 |
| 探测计数器从不清零 | 135 |
| 每条序列的窗口不封顶（累计平均） | 2 |
| 阈值比较用 `>` 而不是 `>=` | 31 |
| n-gram 提案不按序列截断 | 69 |
| 调度 token 数按 batch 最大 k 算（块分配多算） | 178 |
| 拒绝采样器不屏蔽补齐的草稿位 | 19 |
| 拒绝采样器"全接受"按最大 k 判断（补齐位全过时不从最后一行采样） | 19 |
| `token_index` 不按序列的草稿数夹住（读到下一条序列的行） | 37 |
| `write_index` 把没有的草稿写进下一条序列的行 | 26 |
| n-gram 的 ragged batch 当成统一形状（不设 varlen context） | 27 |
| 草稿模型追赶时把 0 草稿的序列也补上 | 23 |
| 草稿模型给草稿少的序列的空行也写 KV | 24 |
| target 的前向把 scratch 行也算进去 | 0：模拟器自己拼 decode 步（prepare、propose、采样器），不经过 `ModelRunner.decode_logits`，看不到这一刀；GPU 测试走真实路径（n+1 行对 n 个 slot，写 KV 时就错），留给作业抓 |

### 预期

- 混合负载（edit 和 chat 各半，batch 32）：n-gram 应是 edit 一半 k=4、chat 一半 0；草稿模型应是 edit 一半 k=4、chat 一半 2–3。开关不再抖，`ragged=` 应接近 1。
- 代价是 ragged 步没有 CUDA graph。8B 在 batch 32 下 eager 比 graph 慢多少，之前没单独量过；bench 有 `--enforce-eager`，作业里加一行 eager 的基线就能看出 graph 值多少。如果 eager 的损失吃掉混合负载的收益，下一步是按总行数分桶抓 CUDA graph（输入 pad 到桶大小，布局张量放进缓冲区），varlen kernel 本身可以进 graph。
- 纯 edit 和纯 chat 上应和 batch 级开关一样（各序列的 k 大多相同，ragged 步少），这是回归检查。

### 实测（作业 233573，2026-10-29，代码 5b62af5，49 分钟）

脚本 `cluster/nanovllm-perseq-a40.sbatch`，GPU 测试加三种模式，18 行 bench（混合负载 batch 32：基线、eager 基线、n-gram 开关 batch 级 / 按序列、草稿模型固定 k=4、开关 batch 级 / 按序列；chat、edit batch 32 和混合 batch 8 做回归；最后再跑一次基线看漂移）。原始行在 `docs/benchmarks/qwen3-8b-a40-perseq.txt`。结果有三条教训，两处 bug：

- **草稿模型的 ragged 步在 GPU 上崩了**：`seqlens_k must have dtype int32`。`propose` 里每一步的 context_len 是 `context_lens - num_drafts + min(num_drafts, i)`，`num_drafts` 是 int64，减出来就是 int64，而 `flash_attn_with_kvcache` 要 int32。统一形状的路是 `context_lens - k + i`（Python 整数），dtype 不变，所以以前没碰到。CPU 上假模型只看值不看 dtype，没抓到；现在模拟器核对 context 里所有 int32 张量的 dtype（去掉修法后 4/12 个用例立刻报错）。GPU 测试里 `draft_per_sequence` 的贪心用例过了（草稿模型给自己打草稿，阈值 0.9 之下没出现 ragged 步），采样用例崩了，之后 `async_draft_per_sequence` 三个用例因为崩掉的引擎没释放显存在建引擎时就失败；两行草稿模型按序列的 bench 也没出数。
- **按序列探测把 chat 上 21% 的步变成了 ragged 步**：chat batch 32 上 n-gram 开关按序列是 836.5 对基线 880.5（×0.95，batch 级在 232099 里是 ×0.99）。各序列的探测计数在第一次不一致之后就错开，每条序列在自己的步上提满 K，和其他序列（k=0）凑成 ragged 步，走 eager。改成 batch 同步探测（见上面的做法）。
- **eager 的代价在 batch 8 上压过了收益**：混合负载 batch 8，草稿模型开关 batch 级 310.2（×1.43），按序列 275.3（×1.27），80% 的步是 ragged 步。batch 32 上 eager 基线比 CUDA graph 基线慢 4%（692.6 对 720.2），batch 8 上没单独量（第二次作业加了这一行），但 8B 在 batch 8 一步只有二三十毫秒，几十个 kernel 的启动开销占比更大。所以 ragged 步必须走 CUDA graph，不是可选项；做法见下一小节（补空行，不用分桶）。
- **n-gram 混合负载按序列没赚**：679.4 对 batch 级 675.6、基线 720.2（都是 ×0.94）。接受率从 0.27 升到 0.44（chat 那一半不再白算），ragged 步 48%，但吞吐没动。一部分是 eager（约 4 个点），一部分是错开的探测；第二次作业再看。
- 回归正常：edit batch 32 草稿模型开关按序列 904.0 对 batch 级 908.1（ragged 步 6%，差 0.5%）；两次混合基线 720.2 / 719.7。
- GPU 测试里 `spec_per_sequence` 的贪心用例断言“必须出现 ragged 步”，四个短问题的 n-gram 草稿全被砍到 0，没出现；换成上面说的混合 batch 用例。

### 复测（作业 233732，2026-10-29，代码 b1d90de，ragged 模式 varlen，43 分钟）

脚本 `cluster/nanovllm-perseq2-a40.sbatch`（和第一次一样的行，加 batch 8 的 eager 基线），跑在一台 300 W 的 A40 节点上（基线比 233573 的 250 W 节点高，只在作业内比）。原始行在 `docs/benchmarks/qwen3-8b-a40-perseq.txt`。两处 bug 修了之后，数字把结论说清楚了：**eager 的 ragged 步把按序列的收益全吃掉了**。

- 混合负载 batch 32：基线 846.2；n-gram 开关 batch 级 784.5（×0.93）、按序列 741.9（×0.88，57% 的步是 ragged 步，接受率 0.27 → 0.44）；草稿模型固定 k=4 961.3（×1.14）、开关 batch 级 943.6（×1.12）、按序列 777.5（×0.92，78% ragged，接受率 0.57 → 0.64）。接受率涨了，吞吐反而掉：ragged 步里 target 和草稿模型的 K 次提案、追赶步全走 eager，草稿模型 28 层的小 kernel 没了 CUDA graph 比 target 亏得多（batch 32 上 target 单独 eager 只亏 4%）。
- 混合负载 batch 8：基线 252.3，eager 基线 190.4——**CUDA graph 在 batch 8 上值 25%**（batch 32 上 4%）；草稿模型开关 batch 级 349.1（×1.38）、按序列 282.7（×1.12，73% ragged）。
- chat batch 32：基线 1044.0；n-gram 按序列 952.2（×0.91，21% ragged：探测已经同步，这 21% 是第 1 位接受率留在 0.2 之上的序列跑 k=1、其他跑 0，是真的参差）；草稿模型按序列 948.2（×0.91，72% ragged）。
- edit batch 32 回归正常：草稿模型开关 batch 级 1008.7（×1.46）、按序列 1005.2（×1.46，6% ragged）。两次混合基线 846.2 / 845.1。
- 两行没出数（混合 batch 32 的 eager 基线、chat batch 32 草稿模型开关 batch 级）：进程一行都没打就退了，日志里没有 traceback 也没有 Killed。第三次作业的脚本记每一行的退出码，没出结果行的重跑一次。
- 重编译查过了：日志里 292 次 `Recompiling` 全在计时之前（基线一行 12 次、固定 k=4 17 次、开关 21 次、按序列 23 次，多的两次是 ragged 采样分支 k=1 和 k≥2 的预热；每一行最后一次重编译都是 bench 计时前那条 63 个 token 的预热 prefill）。在 CPU 上也验了一遍：预热之后，varlen 和 pad 两种布局、各种 batch 和草稿数的 ragged 步都不再编译。
- GPU 测试 42/44（8 个跳过）：挂的是 n-gram 两种按序列模式的混合 batch 用例，输出和参考一致，但 `num_ragged_steps == 0`。当时判断是一个样本就把抄写任务的接受率打到 0，在 cc2a84a 加了先验样本；234187 证明不是（见下），原因在做法一节。

结论：varlen 模式下按序列的 k 不能做默认。它该赢的地方（接受率）赢了，输在每个 ragged 步都是 eager；要么 pad 模式把 graph 保住（第三次作业 234187，varlen 对 pad，同一场跑），要么按序列只在 batch 很小、行几乎免费的时候开。

### ragged 步的第二种跑法：补空行、保住 CUDA graph（2026-10-29 加）

`LLM(..., speculative_ragged="pad")`（作业 234187 之后是默认值；`"varlen"` 留着）。上面 batch 8 的教训是 ragged 步不能 eager。原来想的是按总行数分桶给 varlen kernel 抓 CUDA graph，但有个更省事的做法，就是草稿模型追赶步已经在用的那一招：**所有序列都算 k_max+1 行，草稿少的序列在前面补空行，自己的行靠右对齐**。`flash_attn_with_kvcache` 的因果掩码按右下角对齐（最后一个 query 对准 `cache_seqlens-1`），所以序列 i 的真实行 j 正好看到 `L_i-1+j` 之前的 key，和它单独算一模一样；前面的空行看到的 key 更少，输出是垃圾，但 slot 置 -1 不写 KV、位置夹到 0，采样器按 `token_index` 只取真实行。于是 ragged 步和统一形状的步走同一条路：同一个 kernel、同一套按 q 抓的 CUDA graph、同一个采样器分支（`token_index` 换成 padded 布局），`propose` 一行不改（草稿少的序列的多余提案写进它自己的空行）。

代价是多算的空行：batch 32 混合负载里 16 条 k=4、16 条 k=0 的步，varlen 算 96 行，pad 算 160 行；n-gram 在 chat batch 32 上 k=4（160 行、全拒）比不投机慢 35%（作业 225010），所以 batch 大时空行不是免费的，而 varlen 的 eager 只亏 4%。batch 8 时反过来：行几乎免费，eager 亏 11%。两种模式都留着，第三次作业（234187）在 batch 8 和 32 上各测一遍再定默认值，结果在下面。

- `ModelRunner.ragged_layout(num_drafts, pad=True)`：每条序列 `1+k` 行，`token_index` 指向靠右的真实行，`write_index` 里没有的草稿指向本序列的空行（不再需要 scratch 行）。
- n-gram 路径：按序列先放 `k - k_i` 个空行（token 0、位置 0、slot -1）再放真实行；context 和统一步一样。草稿模型路径：位置 `L-1+c-front` 夹到 0，slot 按 `c >= front` 屏蔽，最后一个 token 放到第 `front` 列；追赶步不变。
- 模拟器：`_perseq` 模式里 varlen 和 pad 随机各半；pad 步必须没有 `cu_seqlens_q`（走 graph 那条路）、布局和 `ragged_layout(pad=True)` 一致、空行 slot 都是 -1、真实行的位置/slot/KV 检查照旧，采样器用 padded 布局。注入 5 种 bug（空行不屏蔽 slot、输入 token 放错列、n-gram 空行写 KV、多余草稿写进别的序列的行、pad 步仍设 varlen context），30 个种子里各有 17–18 个用例抓到。
- GPU 测试加 `spec_per_sequence_pad`、`async_draft_per_sequence_pad`（pad 成默认之后改名为 `_varlen` 两种）。

### 实测（作业 234187，2026-10-29，代码 cc2a84a，49 分钟）：varlen 对 pad，和按序列 k 的结论

脚本 `cluster/nanovllm-perseq3-a40.sbatch`（第一次提交 233916 和 233732 同一秒启动，抢同一个 checkout 的 `.git/index.lock` 死了，脚本加了重试再交），19 行全部出数（脚本记每行退出码、没结果行就重跑一次，这次没用上）。同一场里每个负载/batch 先跑基线，原始行在 `docs/benchmarks/qwen3-8b-a40-perseq.txt`：

- 混合 batch 8：基线 251.5；草稿模型开关 batch 级 347.6（×1.38）；按序列 varlen 263.3（×1.05，78% ragged）、**pad 312.8（×1.24）**；n-gram 按序列 varlen 207.8（×0.83）、pad 242.6（×0.96）。
- 混合 batch 32：基线 844.5；草稿模型开关 batch 级 945.9（×1.12）；按序列 varlen 862.4（×1.02）、pad 839.4（×0.99）；n-gram 开关 batch 级 780.5（×0.92）、按序列 varlen 740.8（×0.88）、pad 725.4（×0.86）。
- chat batch 32：基线 1038.0；n-gram 按序列 varlen 882.1（×0.85，50% ragged）、pad 984.2（×0.95）；草稿模型按序列 varlen 1005.1（×0.97）、pad 1059.3（×1.02）。
- 漂移：混合 batch 8 基线 251.5 / 252.3。

两个结论：

1. **pad 对 varlen**：batch 8 上 pad 赢 19%（草稿模型）和 17%（n-gram），chat batch 32 上赢 5% 和 12%；只有混合 batch 32 上 varlen 赢 2–3%（96 行对 160 行，这个 batch 下行不再免费）。默认改成 `"pad"`。
2. **按序列 k 本身，在这台 A40、8B + 0.6B 的组合上，哪一格都没赢过 batch 级开关**：混合 batch 8 ×1.24 对 ×1.38，batch 32 ×1.02 对 ×1.12，chat batch 32 草稿模型 ×1.02（batch 级在 233573 里 ×1.20）。接受率确实涨了（草稿模型 0.57 → 0.63，n-gram 0.27 → 0.43），输出逐 token 和参考一致，机制是对的，输在两种 ragged 步各有一笔省不回来的账：varlen 省了行，丢了 CUDA graph（batch 8 上值 25%），草稿模型的 K 步提案和追赶也跟着 eager；pad 保住了 graph，但每条序列照样算 1+k_max 行、草稿模型照样跑 k_max 步，省下的只是被砍掉的那几位的验证结果——pad 模式下"按序列砍 k"和"整个 batch 用 k_max"算的一样多，只是少接受几个 token（batch 8 上平均每步 3.1 个草稿对 3.8 个，×0.93 的账和实测 ×0.90 对得上），必然不如 batch 级。
   更根本的是上限本来就小：batch 32 上固定 k=4 ×1.14、batch 级开关 ×1.12，说明混合负载里 chat 一半"白算"的位置只花了两个点——decode 在这个 batch 下仍是读权重为主，多几行接近免费；按序列 k 能省的最多就是这两个点，而 ragged 步的代价远不止。预期那一节没把这笔账算清楚。要赢需要两件事一起成立：ragged 注意力进 CUDA graph（按总行数分桶，输入 pad 到桶），草稿模型只给需要的序列跑需要的步数而不是 batch 的 k_max；而且只在 target 算力受限、行不再免费的 batch 下才有赚头。两项都没做，模式留着（默认关），数据留在这里。

- GPU 测试 42/44（8 个跳过），和 233732 一样挂在 n-gram 两种按序列模式的混合 batch 用例（`num_ragged_steps == 0`，输出和参考一致），说明 cc2a84a 的先验不是它的原因；原因见做法一节（测试的 prompt 开着思考模式，抄写任务没开始抄），用例已改，作业 234580 验证通过（44/44）。
- 重编译 345 次，比 233732 的 292 次多的是 pad 行的预热；都在计时之前。

### ragged 注意力进 CUDA graph，第一步：自己写分页注意力核（2026-12-21）

上面的结论说要赢缺两样：ragged 注意力放进 CUDA graph、草稿模型只给要提草稿的序列跑。这是第一样的第一步，只有 kernel 本身（`nanovllm/layers/paged_attention.py`），还没接进 `Attention.forward`。

为什么不直接把 `flash_attn_varlen_func` 抓进 graph：它的启动网格和切分由 host 上的 `max_seqlen_q`、`max_seqlen_k` 和序列数定，抓图时这些就定死了，上下文一变，切分要么不够（慢）要么空跑；这里的 varlen 路一直是 eager。自己写一个只依赖张量和常量的核，打包好的行补到一个桶（比如 `B*(K+1)` 行），同一个 launch 就能服务任意的每序列行数组合，切分数也由我们按桶选。

- **一个 program 管（序列，KV 头，一段 key）**：这条序列的全部 query 行、共享这个 KV 头的全部 query 头（GQA，Qwen3-8B 是 4 个）排成 `M = next_pow2(行数上限 × 组大小)` 行，至少 16 行（`tl.dot` 的下限），每个 key tile 读一次给所有行用。行 j 在位置 `context_len - q_len + j`，看到它之前（含）的 key；在线 softmax，`safe_max` 防止一整行都被掩掉时出 nan。key 经块表查页，tile（64）可以跨页。
- **切分（flash-decoding）**：batch 小、上下文长时 `序列数 × KV 头` 个 program 填不满 84 个 SM，key 切成 `num_splits` 段，每段存自己的 max、sum、未归一化输出，第二个核合并。`num_splits_for` 按两倍 SM 数的 program 补切分，每段至少 4 个 tile，最多 16 段。
- **不属于任何序列的行**（补到桶的行）不碰：`out` 里原来是什么就是什么。q 和 out 各按自己的 stride 读写（q 是 qkv 投影切出来的视图）。

测试（`tests/test_paged_attention.py`，26 个，Triton 解释器）对照 float64 参考实现（按块表把 key 一个个收集出来再做因果 softmax）：一行的 decode、每序列 0–4 行的 ragged（含这一步没有行的序列、上下文就是它自己那几行的序列）、组大小 1/2/3、切分 1/3（含比 tile 还多的切分，空段不能算进去）、页 8 小于 tile 16、bf16、q 和 out 都是带 stride 的视图、补的行不动。顺手查到 Triton 3.9 解释器的一个 bug：bf16 存成 uint16，`tl.dot` 直接把这些位当整数乘（误差 1e10），`cpu_shims` 里把 bf16 操作数先展开成 float32 再乘（和 GPU 的 bf16 点积一样：乘积精确，float32 累加）。GPU 上 float32 的点积默认走 TF32，会让 float32 用例过不了 1e-4，所以两次 `tl.dot` 都写 `input_precision="ieee"`（bf16 忽略这个参数）。`tests/test_triton_compile.py` 把它按 Qwen3-8B（32/8 头）和 Qwen3-0.6B（16/8 头）、行数上限 5、一段和四段、bf16 和 float32 编到 sm_86 的 cubin，7 个变体都过，共享内存 28 KB / 22 KB（上限 99 KB），这个检查现在对所有核都做。

变异检查 20 个，抓到 19 个：因果掩码 `<=` 写成 `<`、位置少了行号或差一、两个核里的 GQA 头映射、主核没有 `safe_max`、running sum / 输出不按新 max 缩放、合并时不看各段的 max 或不缩放累计值、按 tile 而不是按页查块表和槽位、没乘 scale、各序列的行都从 0 开始、各段的中间结果互相覆盖、切分覆盖不到整个上下文、段尾不截到上下文、`valid` 不看 q 行数、输出按 q 的 stride 写。没抓到的一个是合并核里的 `safe_max`：有效行的第 0 段一定含 key 0，第一段的 max 总是有限的，去掉它结果不变，是等价变异（留着它是防御）。

A40 上要看的（`bench_attention.py`，已加进待交的 kcost4 作业：GPU 上跑这 26 个测试，再按 batch 1/8/32、上下文 1k/4k、三种行布局（一行 decode / 统一 1+k / 参差 1+k_i）比 flash-attn 补空行的 `flash_attn_with_kvcache`、打包的 `flash_attn_varlen_func` 和它，eager 和 graph 回放各一遍，打印每次调用的微秒数和与 varlen 输出的最大差）：

1. 和 varlen 的输出差应在 bf16 的量级（1e-2 以内）。
2. eager 下和 flash-attn 比慢多少。flash-attn 是手调的 CUDA，Triton 版慢一些是预期；慢太多就先调 tile、warp 数和流水级数，再谈接进去。
3. 它的 graph 回放对 varlen 的 eager：一层省的时间 × 36 层，对照 233732 里 batch 8 上 graph 值的 25%。

下一步：`Attention.forward` 在 ragged 步改走它，`ModelRunner` 按总行数分桶抓 graph（`cu_seqlens_q` 和布局张量放进固定缓冲区，采样器的 `token_index` 已经是张量），然后才是草稿模型只给要提草稿的序列跑。

### 第二步：接进引擎，ragged 步按行数分桶抓 CUDA graph（2026-12-22）

`LLM(..., speculative_per_sequence=True, speculative_ragged="graph")`，第三种 ragged 模式，默认还是 `"pad"`（A40 上量过再说）。

- **输入布局和 varlen 一样**：一个 token 一行，`cu_seqlens_q` 标出每条序列的行，草稿模型那条路末尾的 scratch 行照旧不进 target。区别只在 context 多两个字段：`max_query_rows = K + 1`（核的常数，每一步、每张图都一样，所以只编一个变体）和 `num_splits`。`Attention.forward` 看到 `max_query_rows` 就走 `paged_attention`，否则照旧（varlen 或定宽）。
- **抓图**：除了统一形状的那套图（按每序列 q 行、按 batch 桶），再抓一套 ragged 图：batch 桶 bs'（`graph_bs` 里 2 以上的，ragged 至少两条序列）× 每序列行数 r = 1..K+1，图的输入是 bs'·r 行，`cu_seqlens_q` 是一个新的固定缓冲区。一个 bs 条序列、n 行的 ragged 步用 bs' = `graph_batch_size(bs)`、r = ⌈n / bs'⌉ 的图（`ragged_graph_rows`）：混合 batch 32（16 条 k=4、16 条 k=0）是 96 行，正好进 (32, 3)，pad 要算 160 行。切分数按 bs' 和 `max_model_len` 定（抓图时上下文未知）；eager 时按真实的 bs 和上下文上界。
- **补位**：图里多出来的序列 `context_lens = 0`、`cu_seqlens_q` 填成 n（没有行），多出来的行 slot 为 -1（不写 KV），核对它们什么都不读不写；`forward` 在回放前填这些，和统一形状的图同一段代码。草稿模型的提案步、追赶步本来就是统一形状，走原来的草稿图，不受影响。
- 代价：图的数量多了 (K+1) × (batch 桶数 − 1)，抓图时间和显存池相应变大；只在 `speculative_per_sequence` 且模式是 `"graph"` 时才抓。

测试（CPU）：

- 模拟器的三种按序列模式随机选 `varlen` / `pad` / `graph`；ragged 步在 `graph` 模式下必须带 `max_query_rows = K + 1` 和 1–16 段切分，`varlen` 模式下必须没有，统一形状和补空行的步两者都不能有。
- `tests/test_ragged_graph.py`（9 个）：没有 GPU 时，CUDA graph 换成一个替身，记下"抓图"那一刻的模型调用（连同抓图时的 context 和缓冲区视图），回放时在同样的 context 下再调一遍；模型是一层真的 `Attention`（Triton 核在解释器里跑）加 embedding 表。于是验证的是 `ModelRunner` 自己的抓图和回放代码：随机的 ragged batch 连跑三步，从图里出来的每一行和 eager 一致、KV cache 写入一致；回放的正是 (bs', ⌈n/bs'⌉) 那张图；图里多出来的序列没有行也没有上下文，多出来的行没有 slot。另外：抓图时的 context 指向图的缓冲区、`max_query_rows`/切分数对；`ragged_graph_rows` 对 bs 2–20、所有可能的 n 都是能装下的最小值；注意力层按 context 选核，`num_splits` 传到核里。
- 变异 13 个全部抓到：eager 的 context 不设 `max_query_rows` 或设成 K、varlen 模式也走分页核、`cu_seqlens_q` 补位填 0 或不刷新、`context_lens` 不清零、行数向下取整或按真实 bs 算、抓图时设成 K 或按统一形状抓、注意力层不看 `max_query_rows` 或不传切分数、ragged 步不走图。其中三个（补位填 0、不清零、不传切分数）结果不变，只多读 key 或换了舍入，是加了"补位的序列没有上下文"和"切分数传到核"这两条断言才抓到的。
- GPU 测试加 `spec_per_sequence_graph`、`async_draft_per_sequence_graph` 两种模式（混合 batch 用例必须出现 ragged 步、输出逐 token 对参考），已经在待跑的 A40 作业 1809659 里。

下一步是 A40 上量：混合 batch 8 / 32 上 `graph` 对 `pad` 对 `varlen`，同一场的 batch 级开关做对照；然后才是草稿模型只给要提草稿的序列跑。

### A40 实测：分页注意力核（作业 1809659，2026-12-22，代码 e2ddad1）

`bench_attention.py`，单层 decode 注意力，每次调用的 µs，Qwen3-8B 的头（32 / 8，head_dim 128），page 256，bf16，k = 4。下表都是 CUDA graph 回放的时间（flash varlen 不能进 graph，取 eager），全表在 `docs/benchmarks/qwen3-8b-a40-paged-attention.txt`：

| batch | 上下文 | 每序列行数 | flash kvcache（补齐） | flash varlen（eager） | paged_attention |
|---|---|---|---|---|---|
| 1 | 1024 | 1 | **11.7** | 71.3 | 19.3（3 份） |
| 1 | 1024 | 5 | 23.2 | 51.7 | **19.4**（3 份） |
| 1 | 4096 | 1 | **38.1** | 72.2 | 46.9（15 份） |
| 1 | 4096 | 5 | 60.5 | 110.4 | **47.4**（15 份） |
| 8 | 1024 | 1 | 53.8 | 96.7 | 54.2 |
| 8 | 1024 | 5 | 109.1 | 111.1 | **54.0** |
| 8 | 4096 | 5 | 440.3 | 447.3 | **201.1** |
| 8 | 4096 | 0–4 个草稿（共 26 行） | 452.1 | 450.9 | **202.9** |
| 32 | 1024 | 5 | 489.0 | 499.1 | **189.2** |
| 32 | 4096 | 1 | 862.9 | 879.6 | **782.4** |
| 32 | 4096 | 5 | 2293.6 | 2300.7 | **783.8** |
| 32 | 4096 | 0–4 个草稿（共 91 行） | 2269.5 | 2274.1 | **782.6** |

- **多行时快 2.3–2.9 倍**：flash 的两条路径从每序列 1 行到 5 行，时间涨 2.6 倍（batch 32、4096：863 → 2294 µs）；这个核几乎不变（782 → 784），因为一个 KV 头的 4 个 query 头 × 5 行共 20 行一起读每块 key。batch 32、平均 3968 token：32 × 3968 × 4 KB（8 个 KV 头 × 128 × K、V × 2 字节）= 520 MB，784 µs 读完是 664 GB/s，A40 标称 696 GB/s，已经到显存带宽。flash 多行时多读了大约 2.9 倍（推断：它只在每序列 1 行时把 GQA 的几个头并成一组）。
- **单行**：batch 32 上也快 9%（782 对 863），batch 8 打平，batch 1 输（11.7 对 19.3，38.1 对 46.9）：一个序列时程序太少，要靠切分，还多一个 combine kernel。
- **换算成一步**：flash 每序列 5 行时，batch 32 每多一个 KV token 每层多 (2293.6 − 489.0) / (32 × 3072) = 0.0184 µs，36 层是 0.66 µs，正是按代价选 k 在 batch 32 桶里拟合出的斜率（0.45–0.82 µs）；换成这个核是 0.0060 × 36 = 0.22 µs。mixed batch 32 的 k=3 步大约 1.7 万 KV token，估计每步能省约 10 ms（共约 53 ms），chat 约 3 ms（推算，没量）。
- **精度**：和 flash varlen 的输出比，max|diff| 4.9e-4 到 2.0e-3，bf16 的量级（flash 自己补齐和 varlen 两条路径之间也差 9.8e-4）。GPU 上 26 个测试全过。
- **切分规则改了**：batch 8 时原来的目标（168 个程序）切 3 份，反而慢：4096 token 1 份 203 µs、3 份 242 µs，1024 token 54 对 65–68 µs；8 条序列 × 8 个 KV 头 = 64 个程序已经能读满带宽（660 GB/s）。batch 1 必须切（4096：1 份 164 µs，15 份 47 µs）。`num_splits_for` 的目标改成 64 个程序：batch 1 切 8 份，batch 4 切 2 份，batch 8 起不切。
- **结论**：ragged 的 "graph" 模式（23aec0a）在 batch 32 上注意力从 varlen 的 469 µs 变成 183 µs（1024 token），这次作业早于 23aec0a，端到端下次量。更大的收获是：**不只是 ragged 步，所有带草稿的步（每序列 1 + k 行）都该走这个核**，batch 8 以上省一半以上的注意力时间，batch 1 也不输。下一步就是把 uniform 的验证步也接上（同一套 graph），再量 chat / mixed / edit batch 32。

### A40 实测：graph 模式端到端，和小 batch 的分页注意力（作业 1810925，2026-12-23，代码 101eb30，63 分钟）

原始数据在 `docs/benchmarks/qwen3-8b-a40-kcost5.txt` 和 `qwen3-8b-a40-paged-attention.txt` 末尾。GPU 测试全过：0.6B 上的模型测试 64 个过、74 个跳过（两种 graph 模式的 ragged 用例都在里面，输出逐 token 对参考），n-gram 和分页注意力 33 个过。

混合负载，Qwen3-8B + 0.6B 草稿，K=4，阈值 0.2，同一场作业：

| 模式 | batch 8 | 对基线 | batch 32 | 对基线 |
|---|---|---|---|---|
| 基线（不投机） | 241.7 | | 760.3 | |
| batch 级开关 | **323.1** | ×1.34 | 749.1 | ×0.99 |
| 按序列 k，pad | 285.4 | ×1.18 | 683.5 | ×0.90 |
| 按序列 k，varlen | 245.4 | ×1.02 | 676.7 | ×0.89 |
| 按序列 k，graph | 300.1 | ×1.24 | **762.5** | ×1.00 |

- **graph 模式是三种按序列模式里最快的**：batch 8 比 pad 快 5.2%，batch 32 快 11.6%（varlen 更慢）。batch 32 上第一次赢了 batch 级开关（+1.8%），但只是和不投机打平：这一格草稿模型本身就不划算（开关 ×0.99）。batch 8 仍然比开关慢 7.1%：这个 batch 上注意力只占一步的一小块，ragged 省下的不够付它的代价（草稿模型照样给每条序列跑到最大的 k，CPU 上多拼一次布局）。按序列 k 的接受率 0.64，开关 0.58。
- **小 batch 的注意力**（单层，µs，CUDA graph 回放，切分按新的 64 个程序）：

| batch | 1024 token，1 行 | 1024，1 + 4 行 | 4096，1 行 | 4096，1 + 4 行 |
|---|---|---|---|---|
| 1 | **11.7** / 19.3 | 23.2 / **19.4** | **38.1** / 40.5 | 60.4 / **40.7** |
| 2 | **21.2** / 24.7 | 37.6 / **27.8** | 66.5 / **62.6** | 111.6 / **62.3** |
| 4 | **31.8** / 35.4 | 56.5 / **35.7** | **107.5** / 109.9 | 201.5 / **109.0** |
| 8 | 54.7 / **53.5** | 107.8 / **53.9** | 209.5 / **202.3** | 455.1 / **202.1** |

  （每格 flash kvcache / paged_attention。）每序列 1 + k 行时，这个核在每个 batch 都更快：batch 1 快 1.2–1.5 倍，batch 8 快 2.0–2.25 倍，batch 32 上次量过是 2.6–2.9 倍。每序列 1 行时 flash 在短上下文更快（batch 1、1024 token：11.7 对 19.3），4096 token 上打平。新的切分规则在 batch 1、4096 token 上切 8 份：40.5 µs，比上次 15 份的 46.9 还快；batch 2、4 上切 4 份、2 份，比不切快 1.5–2.6 倍。
- **结论**：带草稿的步（不管 ragged 还是 uniform）都走这个核，不带草稿的步留在 flash。这是下一步。

### 带草稿的步都走分页注意力（2026-12-25）

`LLM(..., speculative_verify_attention="paged")`，默认还是 `"flash"`（A40 上端到端量过再改默认）。

- **哪些步**：每序列行数一样、大于 1 的 decode 步，也就是所有带草稿的 uniform 步，以及 pad 模式补成定宽的 ragged 步。不带草稿的步（每序列 1 行）照旧走 flash-attn：两次作业都量到那里 flash 一样快或更快。ragged 步照旧按 `speculative_ragged` 走。草稿模型自己的步、EAGLE-3 头的步不变。
- **怎么接**：`ModelRunner.set_decode_context` 是 uniform 步设 context 的唯一入口（输入在 CPU 上准备的 n-gram 路径、在 GPU 上准备的草稿模型路径都走它）。带草稿时它给 context 加上 `cu_seqlens_q = [0, q, 2q, …]`、`max_query_rows = K + 1`（和 ragged 步同一个核常数，只编一个变体）和按最长上下文定的切分数；最长上下文取 CPU 侧的上界（异步时在飞的 token 只有 GPU 知道，最多多 K 个）。`Attention.forward` 看到 `max_query_rows` 就走 `paged_attention`，`run_model` 用 ragged 模式那套按 (batch 桶, ⌈行数 / 桶⌉) 抓的图：uniform 步 bs 条序列、每条 q 行，落在 (graph_batch_size(bs), ⌈bs·q / 桶⌉) 那张，桶里多出来的序列没有行、没有上下文。
- **图**：开了这个选项时，带草稿的那几种 q 不再抓 flash 的定宽图，改抓分页核的图，行数 2 到 K + 1，batch 桶也包括 1（ragged 步至少两条序列，所以原来不抓）；q = 1 的图照旧。图的总数不变。
- **顺带**：`decode_logits` 原来靠"context 里有没有 `cu_seqlens_q`"判断输入末尾有没有 scratch 行（草稿模型路径的 ragged 步多出来、给没有草稿的序列写草稿用的那一行）；uniform 步现在也带 `cu_seqlens_q`，所以改成显式的 `ModelRunner.scratch_row`。
- **为什么值得做**：作业 1809659 / 1810925 的单层注意力，每序列 1 + 4 行时 flash 是 1 行的 2–2.6 倍，这个核几乎不变：batch 32、4096 token 2294 对 784 µs，batch 8 455 对 202，batch 1 60.4 对 40.7。按代价选 k 在 batch 32 拟合出的每 KV token 斜率（0.45–0.82 µs）大半是 flash 多读的那部分，换成这个核估计是 0.22 µs，带草稿的步越长上下文省得越多。估计（没量）：mixed batch 32 每步省约 10 ms，chat batch 32 约 3 ms。

测试（CPU）：

- `tests/test_ragged_graph.py` 加 9 个：uniform 步（1 到 8 条序列、2 到 K + 1 行，包括 1 条序列）的 context 和 eager 一致、从对的那张图回放、行和 KV 写入和 eager 一样；只有带草稿且开了选项的步才有分页 context；开了选项时 batch 桶 1 也抓图；两条路径的 `prepare_decode`（含 pad 模式补齐的 ragged 步）给出 `[0, q, 2q, …]` 和按最长上下文的切分数；scratch 行只在草稿模型路径的 varlen / graph ragged 步出现，下一步 uniform 时清掉，prefill 不受影响。
- 模拟器：每个随机用例另起一个随机数（不改原来用例的生成）决定开不开这个选项；开了时每个带草稿的 uniform 或补齐的步必须带等差的 `cu_seqlens_q`、`max_query_rows = K + 1`、切分数在最长上下文和它加 K 的两个值之间，不带草稿的步不能带；`scratch_row` 必须和"草稿模型路径的非 pad ragged 步"一致。
- 变异 14 个全部抓到（6 个是模拟器抓到的）：不带草稿的步也走分页、不看选项、从不走分页、`cu_seqlens_q` 步长错、`max_query_rows` 写成 q、只切 1 份、两条路径的上下文上界取错（草稿路径不加本步行数、CPU 路径取最短）、batch 桶 1 不抓图、scratch 行不去掉 / prefill 也去掉 / 不置位 / 不清零、pad 模式的行数取第一条序列的。`capture_cudagraph` 里"哪些 q 抓哪种图"在 CPU 上测不到，靠 GPU 测试。
- GPU 测试加 6 种模式（n-gram、草稿模型、异步草稿模型、草稿模型按代价、按序列 k 补齐、异步 EAGLE-3 头），每种都打开这个选项，输出逐 token 对参考。

下一步是 A40 作业 kcost6：同一场里 flash 对 paged，chat / mixed / edit batch 32、mixed batch 8、chat batch 1，顺序在格子之间交替。

## 温度采样下的无损投机解码：草稿按分布采样（2026-11-03 加）

`LLM(..., speculative_model=..., speculative_sampled_drafts=True)`（有草稿模型时默认开；`False` 回到 argmax 草稿）。之前草稿模型的提案一直是 argmax，q 是 one-hot，拒绝采样按 `p(d)` 接受、被拒后从"p 去掉 d"里重采——这在贪心下是精确的，温度采样下也精确（one-hot 是 `min(1, p/q)` 的特例，见面试一节），但接受率只有 `p(argmax)`，也就是 target 对自己最可能的 token 的信心，温度一高就掉。标准做法（Leviathan 等 2023）是草稿从草稿模型自己的分布 q 里采样，验证按 `min(1, p/q)` 接受，被拒的那一位从残差 `norm(max(0, p - q))` 里重采；输出分布严格等于 target 自己采样的分布，接受率是 `Σ min(p, q)`，q 越像 p 越高——草稿模型给自己打草稿时接近 1。

### 做法

- **采样草稿（`DraftSampler`，`ModelRunner.propose` 里）**：草稿模型每一步的 logits 按序列各自的温度采一个 token，Gumbel-max 直接做在 logits 上（`argmax(logits / T − log Exp(1))`，和先算 softmax 再 `probs / Exp(1)` 取 argmax 是同一个分布，少两遍 (B, V) 的读写）；温度 0 的序列仍取 argmax。存下来的不是 q 而是这一步的 logits 本身，bf16、形状 `(B, k, V)`（batch 32、k=4、Qwen3 的 15 万词表是 39 MB，每步分配一次），加上每行的 log-sum-exp（`draft_log_norms`，`(B, k)`，和 argmax 在同一个编译的 kernel 里顺带算出来），q 在采样器里按 `exp(logit/T − log_norm)` 读。采样在 CUDA graph 之外（graph 只抓草稿模型的 forward），所以不碰 graph 里的随机数状态；`DraftSampler` 和两个采样器一样 `torch.compile(dynamic=True)`，在 `warmup_samplers` 里按 batch 8 和 1 预热。三个采样器里所有对整个词表的 argmax / log-sum-exp 都分两级做（`chunked_argmax` / `chunked_logsumexp`：先把一行切成 128 等份各取 max 和下标，再在 128 个块里取），噪声用 `torch.rand` 在 kernel 里现生成（`exponential_like`），原因见复测 2（作业 278958）。（第一版 9b5aa91 是 eager 的 `sample_drafts`：float32 的 softmax、噪声、相除、argmax，q 存成 float32 的 `draft_probs`；A40 上量出每步 2–3 ms，见实测，2026-11-04 改成现在这样。）TP 下只在 rank 0 采，token 照旧广播，q 只有 rank 0 要。整个 batch 都是贪心（T=0）时 `run`/`run_async` 不把温度传给 `propose`（`draft_temperatures`），这一步就不算 softmax 也不存 q：贪心行的草稿本来就是 argmax，采样器验证贪心行也不读 q，结果一个 token 都不变，只省掉作业 244661 里量到的每步 2 ms（batch 32 下 3%）。
- **验证（`RejectionSampler`）**：多两个可选参数 `draft_logits`、`draft_log_norms`。`q_j(d_j)` 从草稿 logits 读：`log q = logit_j[d_j]/T − log_norm_j`，接受概率 `exp(log p − log q)`（和 `rand` 比，大于 1 就是必收），都在编译的图里，对 (B, k, V) 只有点读没有归约（第一版在采样器里对草稿 logits 做 logsumexp，k=1 的那张图在 GPU 上触发了 Inductor 的融合断言 `simd.py:1223`，作业 245130，见复测）；被拒那一位的残差 `max(0, p − q_j)`，`q_j = exp(logits_j/T − log_norm_j)` 只对那一行算，`torch.where` 按"真的拒了"（不是全收、也不是 ragged 的补位）选残差还是 p；残差全零（p 和 q 完全相同，理论上不会拒）时回退到 p。贪心行不看 q，照旧只收 argmax。`draft_probs=None` 走原来的 one-hot 路径（n-gram、argmax 草稿）。ragged batch 的 `token_index` 分支一样接 q：q 按序列和位，补位不读。
- **异步调度**：q 和草稿在同一步里产生、同一步里消费（`run_async` 里 `propose` 之后就是 `sample`），不跨步，所以在途 token 的机制一个字不改。
- 预热：`warmup_samplers` 对 `draft_logits` 分支（统一和 ragged）各编一次，`DraftSampler` 按 batch 8 和 1 编一次；bench 加 `--greedy-drafts`，行里多一个 `sampled_drafts=` 字段。CPU 上照 233732 的方法验过：预热之后，batch 1–32、k 1–4、三种温度、五种 ragged 布局的草稿采样和验证都不再编译（12 张图，预热前后不变）。

### 正确性验证（CPU）

- `tests/test_sampler.py`：`DraftSampler` 的频率等于 `softmax(logits/T)`、贪心行取 argmax、近 one-hot 的行必取峰值；**核心用例**：三个位置各一个 target 分布和一个不同的草稿分布（词表 6，T ∈ {0.7, 1, 1.5}），10 万个 batch，草稿从 q 采，跑真实的采样器——每个位置上输出 token 的频率等于 target 分布（误差 < 0.012），第 j 位的接受率等于 `Σ min(p_j, q_j)`，被拒之后的 token 从不等于被拒的草稿；one-hot 的 q（logits 峰值 0、其余 −1e4，float32 下 softmax 严格 one-hot）和 `None` 路径在相同随机数下收同样的草稿、重采的 token 99.9% 相同；贪心行传不传 q 结果逐位相同；草稿 logits 用 bf16 传（GPU 上的真实情形）输出仍是 target 分布。
- `tests/test_ragged_sampler.py`：ragged batch（一条两个草稿、一条没有）上同样的分布检验。
- 模拟器：`_propose` 把序列温度传给真实的 `propose`（整个 batch 贪心时像 `run` 一样传 `None`，并核对这时没有存 logits），核对 `draft_logits` 的形状 `(B, k_max, V)` 和每行的峰值等于那条序列的草稿（假草稿模型给自己的 token 一个确定的 one-hot logits，采样结果和 argmax 一致，所以其余检查原样有效）；采样器调用带上 q，随机用例里 70% 开采样。所有既有检查（KV、哈希块、输出等于参考）照旧。
- 变异（8 种，分布检验全抓到 7 种）：

| 注入的 bug | 结果 |
|---|---|
| 按 p 接受而不是 p/q | 抓到 |
| 残差不 clamp（p−q 有负数） | 抓到 |
| 残差用 p（不减 q） | 抓到 |
| 残差用前一位的 q | 抓到 |
| 全收之后也用残差 | 抓到 |
| 残差不归一化 | 等价变异：Gumbel 采样对缩放不敏感，不是 bug |
| 草稿采样不除温度 | 抓到（`sample_drafts` 的频率用例） |
| q 按温度算、草稿却取 argmax | 抓到 |

q 收进采样器之后（2026-11-04，log-sum-exp 由 `DraftSampler` 算的版本）再注入 12 种，对 7 个分布用例（`test_sampler` 的三个温度、bf16 草稿 logits、`DraftSampler` 频率和 log-sum-exp、one-hot 对照，`test_ragged_sampler` 的 ragged 分布）：

| 注入的 bug | 失败的用例数（共 7） |
|---|---|
| 按 p 接受而不是 p/q | 5 |
| `DraftSampler` 的 log-sum-exp 不除温度 | 1（它自己的用例；采样器用例自己算归一化项，看不到） |
| q 在草稿处的 logit 不除温度 | 2（T=1 的用例看不出，T=0.7 / 1.5 抓到） |
| 残差不 clamp | 2 |
| 残差用 p（不减 q） | 6 |
| 残差用前一位的 q | 6 |
| 残差那一行的 q 不减归一化项 | 5 |
| 残差那一行的 q 不除温度 | 2 |
| 全收之后也用残差 | 6 |
| 草稿采样不除温度 | 1（`DraftSampler` 的频率用例） |
| 草稿采样用均匀噪声代替 Gumbel | 1 |
| 草稿采样返回 argmax | 1 |

### 预期

- chat T=0.8、Qwen3-8B + 0.6B 草稿：接受率从 `p(argmax)`（0.6B 在 chat 上的信心，估计 0.4–0.5）升到 `Σ min(p, q)`（估计 0.6 以上），batch 1 的 TPOT 相应下降；edit 上 argmax 本来就接近必中，差别小。
- T=0 一个 token 都不该变（贪心行走原路径）：作业里放一行 T=0 的 chat 对照。
- 代价：每步一个 `(B, k, V)` 的 float32 softmax 和一次 gather，batch 32 时几十 MB 的写读，预计 1% 以内。

### 实测（作业 244661，2026-11-03，代码 9b5aa91，56 分钟）

脚本 `cluster/nanovllm-sampled-a40.sbatch`：先跑 GPU 测试（14 种模式，新加 `draft_greedy_drafts` 模式和一个接受率用例），再跑 23 行 bench，每个格子都是同一场作业里"基线、argmax 草稿（`--greedy-drafts`）、采样草稿"三行连着跑。原始行在 `docs/benchmarks/qwen3-8b-a40-sampled.txt`。GPU 测试 50 过、20 跳：0.6B 给自己打草稿、T=1 时采样草稿的接受率 > 0.9（`draft`、`async_draft` 两种模式），argmax 草稿只有 0.2–0.95（`draft_greedy_drafts`）——就是上面说的"q 越像 p 接受率越高"，在 GPU 上验到了。吞吐（tok/s，括号里是对基线的倍数和接受率）：

| 负载，T=0.8 | batch | 基线 | argmax 草稿 k=4 | 采样草稿 k=4 | 采样 / argmax |
|---|---|---|---|---|---|
| chat | 1 | 38.8 | 65.2（×1.68，0.389） | 67.4（×1.74，0.418） | +3% |
| chat | 8 | 288.9 | 369.0（×1.28，0.399） | 393.2（×1.36，0.426） | +7% |
| chat | 32 | 1036.8 | 1026.0（×0.99，0.396） | 1073.4（×1.04，0.421） | +5% |
| chat，开关 0.2 | 32 | 1036.8 | 1145.6（×1.10，0.446） | 1163.5（×1.12，0.459） | +2% |
| edit | 1 | 38.4 | 108.2（×2.82，0.868） | 107.9（×2.81，0.871） | 0 |
| edit | 32 | 692.5 | 1030.9（×1.49，0.843） | 990.9（×1.43，0.845） | −4% |
| 混合 | 32 | 849.7 | 876.4（×1.03，0.552） | 894.8（×1.05，0.561） | +2% |
| chat，T=0 对照 | 32 | — | 1119.5（0.407） | 1085.0（0.407） | −3% |

- **接受率涨了，但没有预期的那么多**：chat 上每一位都涨 0.02–0.04（第 1 位 0.63 → 0.66，第 4 位 0.21 → 0.23），整体 0.39 → 0.42，不是预期的 0.6。预期算错在把 `Σ min(p, q)` 当成了"q 像 p"，0.6B 和 8B 在开放问答上的分布差得远，重合只比 argmax 的信心多这么一点。按位接受率加起来，每步平均多收的 token 从 1.58 升到 1.69（+7%），步数少 9%（520 → 474）。
- **代价比预期大**：batch 32 上每步从 58.2 ms 涨到 61.0 ms（+2.8 ms，5%），batch 8 +1.0 ms，batch 1 +0.4 ms；T=0 对照行接受率、token 数、步数三者完全相同（1 个 token 都没变，贪心路径验证成立），但也多付 1.9 ms。来源就是做法里那个 `(B, k, V)` float32 的 q：`sample_drafts` 在 CUDA graph 之外，对 batch 32 的 `(32, 151936)` 做 float 转换、除温度、softmax、指数噪声、相除、argmax，再拷进 `draft_probs`，每个草稿步约 330 MB 的读写，4 步加起来 1.3 GB，A40 的带宽下就是 2 ms。预期里写的"1% 以内"只算了存 q，没算这一串 eager 算子。所以 chat batch 32 上 +7% 的 token 只落成 +5% 的吞吐，batch 1 上 +3%；edit 上接受率本来 0.87，采样没得涨（0.868 → 0.871），batch 1 持平，batch 32 的 −4% 不是每步变慢（97.4 对 97.1 ms），是采样出来的回答短了（25015 对 25394 个 token，253 对 260 步），在采样的噪声里。
- 开关 0.2 下采样草稿把 k 停在更高的位（k=4 的步 145 对 69），接受率 0.446 → 0.459，吞吐 +2%。
- 接下来做两件事：T=0 的整 batch 跳过采样（已做，见做法）；把 q 的那一串算子收进编译的采样器——草稿步只存 bf16 的 logits（一半的字节），用 Gumbel-max 直接在 logits 上采（`argmax(logits/T + Gumbel)`，不用先算 softmax），`p/q` 和残差要的 q 在 `RejectionSampler` 里从 logits 算（和 target 的 p 一样的 log-sum-exp，编译后和现有算子融合）。预计把 2.8 ms 压到 0.5 ms 以下。2026-11-04 做了（做法一节已改成新写法），CPU 上分布检验照旧全过、11 种变异见下表，A40 复测脚本 `cluster/nanovllm-sampled2-a40.sbatch` 跑和 244661 一样的 23 行。

### 复测（作业 245130，2026-11-04，代码 9b23ec9，q 收进采样器的第一版）

两个结果，都不是想要的：

- **k=1 的采样器图在 GPU 上编译崩了**：`torch._inductor.exc.InductorError: AssertionError` 在 `simd.py:1223`（`assert rnumel1 == 1 and rnumel2 != 1`，把一个非归约节点和一个归约节点垂直融合时的断言）。固定 k=4 只编 q=5 的图，没事；开关模式预热 q=2..5，q=2（k=1，`torch.compile` 把 1 特化成常数）那张图崩：GPU 测试的 `draft_acceptance` 模式 5 个用例在建引擎时报错（其余 47 过、18 跳），bench 里 chat batch 32 采样草稿 + 开关 0.2 那一行两次都没出数。CPU 上同样的预热（C++ 后端）不崩，所以 CPU 的零重编译检查抓不到它。新加的归约是对 `(B, k, V)` 草稿 logits 的 logsumexp，k=1 时和 target 那边同形状的 logsumexp、`cumprod(dim=1).sum(dim=1)` 这类 size-1 归约混在一张图里；没有在 GPU 上逐个排查（一次作业排几小时队），改成绕开：log-sum-exp 由 `DraftSampler` 算（它本来就把 logits/T 整行读了一遍，多一个归约在同一个 kernel 里），采样器拿到 `(B, k)` 的 `draft_log_norms`，对草稿 logits 只剩点读和指数，没有归约（做法一节已更新）。
- **每步开销没降**：同一场作业内，chat batch 32 argmax 草稿 59.0 ms/步，采样草稿 61.4（244661：58.2 对 61.0）；batch 8 44.2 对 45.5（244661：44.3 对 45.3）；batch 1 39.1 对 39.7。也就是说 244661 里归到"eager 的 softmax 和 float32 的 q"头上的 2–3 ms，去掉这些之后还在。按带宽算，编译后的 `DraftSampler` 四次调用加 bf16 logits 的拷贝不到 1 ms，所以这 2 ms 另有来源（候选：编译函数每次调用的 guard 和启动开销、`exponential_` 在 Inductor 里是否退回 aten、采样器 `draft_logits` 分支的 kernel 数）。猜不如量：bench 加 `--profile N`（预热后对一个 batch 跑 `torch.profiler`，按 CUDA 时间和 CPU 时间各打前 N 个算子），第三次作业 `cluster/nanovllm-sampled3-a40.sbatch` 先跑 GPU 测试（`draft_acceptance` 必须过），再把 chat batch 32 的 argmax 和采样两行各 profile 一次，然后跑对比用的行。
- 跑出来的 16 行里接受率和 244661 一致（chat 采样 0.41–0.42、argmax 0.39–0.40；edit 0.84–0.85），吞吐 chat batch 1 67.4 对 65.8、batch 8 367.8 对 362.0、batch 32 1061.5 对 1033.7，edit batch 32 959.5 对 1024.4（又是采样回答偏短：264 步对 242 步，每步 98.4 对 100.8 ms）。
- 重编译：日志 382 次，基线行 12、argmax 草稿行 17、采样草稿行 19（多的 2 次是 `draft_probs` 分支在 batch 8 和 1 的预热）、开关行 21 / 25，都在计时之前。这次的判断方法比 233732 更硬：每一行最后一次重编译的时间加上这一行的计时时长，再加 19–21 秒（下一个进程启动和读权重），正好是下一行第一次重编译的时间——22 对相邻行里 21 对都是这样（唯一的例外是开关采样行到 edit 基线行，多了 12 秒，来源没查），所以计时循环就从最后一次重编译（bench 计时前那条单 prompt 的预热）之后开始。

### 复测 2（作业 278958，2026-11-08，代码 a5c238c，profiler）

脚本 `cluster/nanovllm-sampled3-a40.sbatch`，52 分钟，250 W 档的 A40（绝对数比前几次 300 W 的节点低 10% 左右，只在作业内比）。原始行在 `docs/benchmarks/qwen3-8b-a40-sampled.txt` 第二段。

- **崩溃修好了**：GPU 测试 50 过、20 跳、0 错，`draft_acceptance` 模式（k=1 的采样器图）正常；chat batch 32 采样草稿 + 开关 0.2 那一行也出数了。
- **同场对比，采样草稿全面不慢于 argmax 草稿**（tok/s，括号里是接受率）：chat batch 32 基线 874.4，argmax 898.2 / 934.0（两次，0.390 / 0.396），采样 974.2 / 969.5（0.420 / 0.416），+4% 到 +8%；开关 0.2 下 1001.3 对 1002.5；batch 8 334.8 对 341.0（+2%）；batch 1 58.4 对 59.5（+2%）；混合 batch 32 780.8 对 778.8（持平，接受率 0.548 → 0.563）；**T=0 对照 996.9 对 997.2，token 数和步数完全相同**——贪心 batch 跳过采样起效了，244661 里 −3% 的那笔没了。
- **每步开销还在**：chat batch 32 argmax 草稿 66.5 ms/步（两次都是），采样 68.3 / 68.6（+2.0 ms）；batch 8 50.1 对 51.3（+1.2）；batch 1 44.3 对 45.0（+0.7）。
- **profiler 找到了去处**（预热后对一个 batch 32 跑 `torch.profiler`，约 240 步）。argmax 那一行里采样相关的 Triton kernel 共 41 ms（主采样器一个 kernel 167 µs/步）；采样那一行里 359 ms：`DraftSampler` 的 kernel 183 µs × 972 次（每步 4 次）= 178 ms，拒绝采样器 `draft_logits` 分支的两个 kernel 341 + 334 µs/步 = 161 ms，再加一个 86 µs/步的 kernel。折合每步 1.5 ms 对 0.17 ms，差 1.3 ms；剩下的 0.7 ms 是每步 4 次 9.7 MB 的 logits 拷贝（存进 `draft_logits`）和 4 次编译函数调用的 CPU 开销。
- **为什么一个 32 行 × 15 万列的 argmax 要 183 µs**：读 9.7 MB 的 bf16，按 A40 的带宽只要 15 µs。答案在 Inductor 源码里（`torch/_inductor/ir.py`，`Reduction.num_splits`）：`should_split = ... and reduction_type not in arg_reduction_types`——带 argmax / argmin 的归约**从不**做 split reduction（不切成多个线程块再合并），一行就是一个线程块。batch 32 就是 32 个块，A40 有 84 个 SM，一大半闲着；batch 1 整个 GPU 只有 1 个块在干活。而 argmax 和它融合在同一个 kernel 里的 log-sum-exp、噪声、除法也跟着只用 32 个块。主采样器（167 µs）同样中招，只是每步只跑一次所以一直没被注意。另一个小项：`exponential_` 在 Inductor 里是 fallback（`lowering.py`：`make_fallback(aten.exponential.default)`），噪声先由 aten kernel 写进一个 19 MB 的 float32 张量再被读回来，而 `torch.rand` 是在消费它的 kernel 里直接生成的。
- **改法（e88f54d）**：`chunked_argmax(x)` 把最后一维 view 成 `(…, 128, V/128)`（128 取能整除词表的最大 2 的幂，Qwen3 的 151936 = 2^7 × 1187 正好 128），每块 `max(dim=-1)` 得到值和块内下标，再对 128 个块值取 argmax、加上块偏移——结果和 `torch.argmax` 逐位相同（并列取第一个，两级都如此），第一级有 `rows × 128` 个输出可以铺满 GPU；`chunked_logsumexp` 同样两级。三个采样器所有对词表的归约都换成这两个；噪声改成 `-log(rand)`；主采样器也顺手改成在 logits 上做 Gumbel-max（不再先算 softmax）。CPU：2157 个测试全过，新加的用例核对 6 种词表大小（含奇数、单块退化）、并列、−inf 行、列切片下两级归约和原版逐位相同，`exponential_like` 的均值和方差是 1；再注入 19 种 bug（上表 12 种改写到新代码，加上块偏移忘加 / 偏移乘错 / 取最小块 / 第二级用 max 代替 log-sum-exp / 噪声不取对数 / 残差除以 log E / 贪心行比错行）全部抓到；预热后零重编译照旧。第四次作业 `cluster/nanovllm-sampled4-a40.sbatch`：GPU 测试，`bench_sampler.py`（单独计时三个采样器每次调用的微秒数，新旧 `sampler.py` 各跑一遍），再跑 278958 的 17 行。
- 顺带记一条 CPU 重编译检查暴露的旧问题：`RejectionSampler.forward` 的变体（统一 / ragged × 有无 `draft_logits` × batch 8 / 1）在 CPU 脚本里是 9 个，超过 `torch._dynamo` 默认的 `recompile_limit=8`，第 9 张图退回 eager。真实的 `warmup_samplers` 不开 `speculative_per_sequence` 时只有 4 个变体，开了会撞上；a5c238c 之前就这样，还没处理。

### 复测 3（作业 279567，2026-11-09，代码 a7e5957 = e88f54d 的采样器，49 分钟，300 W 节点）

脚本 `cluster/nanovllm-sampled4-a40.sbatch`：GPU 测试（50 过、20 跳），`bench_sampler.py` 单独计时每个采样器每次调用的微秒数（新旧 `sampler.py` 各跑一遍），再跑 278958 的 17 行。原始行在 `docs/benchmarks/qwen3-8b-a40-sampled.txt` 第三段，微基准在 `results/279567/bench_sampler.txt`。

| 每次调用 µs | batch 1 旧 → 新 | batch 8 旧 → 新 | batch 32 旧 → 新 |
|---|---|---|---|
| `Sampler` | 172 → 118 | 167 → 138 | 201 → 188 |
| `DraftSampler` | 224 → 137 | 186 → 156 | 219 → 220 |
| `RejectionSampler`，one-hot 草稿 | 296 → 351 | 318 → 367 | 584 → 794 |
| `RejectionSampler`，采样草稿 | 320 → 345 | 728 → 493 | 994 → 1045 |
| 参照：eager `argmax` / `logsumexp` | 12 / 83 | 12 / 84 | 30 / 320 |

- **单行的判断对了，batch 32 的没对**。batch 1 上 `Sampler` 和 `DraftSampler` 快了 31% / 39%：一个线程块串行扫 15 万个元素的那条延迟链确实没了。但 batch 32 上 `DraftSampler` 原地不动（219 → 220），拒绝采样器反而慢了 36%。端到端：chat batch 32 采样草稿比 argmax 草稿每步多 0.8–1.5 ms（278958 里是 2.0），batch 8 多 0.5，batch 1 持平；吞吐采样 / argmax 为 +2.0% / +3.6%（两次）、开关 −0.7%、batch 8 +3.6%、batch 1 +7.5%（这次接受率碰巧 0.448）、混合 +1.7%；T=0 对照 token 和步数仍完全相同。
- **profiler 说明了为什么**（采样行里 `DraftSampler` 每次调用的 5 个 kernel）：`triton_poi_fused_rand_like` 24.5 µs——噪声还是先写成 19 MB 的张量：Inductor 的 `inductor_random` 对每个随机张量都 `realize()`（`lowering.py`），噪声根本不可能融进消费它的 kernel，`exponential_` 换 `rand` 白换；`triton_red_fused_logsumexp_max` 105 µs——第一级归约（greedy 的 max+下标和 log-sum-exp）是 **looped** 归约：块宽 1187 超过 Inductor persistent 归约的上限 1024，log-sum-exp 的 max 和 sum 两遍各读一次 logits；`triton_red_fused_max` 52 µs——Gumbel 那一支再读一遍 logits 加 19 MB 噪声；两个第二级 kernel 各 2 µs。内存流量从旧版的"读一遍 logits + 噪声写读各一次"涨到了三遍 logits，正好抵消了并行度的收益。拒绝采样器里对 `(B·k, V)` 的 log-sum-exp 本来 Inductor 自己会切分（它不带 argmax），分块反而让它和 greedy 的 argmax 融成了一个两遍读 39 MB 的 looped kernel（384–400 µs/步，之前没有这么大的一项）。
- **改法（下一版）**：块缩到 ≤1024 个元素——`_chunks` 取能整除词表的、不超过 1024 的最大 2 的幂做块宽（151936 → 128 宽、1187 块），这样第一级是 persistent 归约，一块留在寄存器里，max、下标、log-sum-exp 的 max 和 sum、Gumbel 的 max 都从同一次读取里出，再加 `bench_sampler.py --profile`（每个算子的 CUDA kernel、每次调用的启动数和微秒数），第五次作业 `cluster/nanovllm-sampled5-a40.sbatch` 三个版本（新、e88f54d、a5c238c）同场比。
- 每步剩下的开销里还有一项不在 GPU 上：batch 1 的 `DraftSampler` 137 µs 里 GPU 只干了几十微秒，其余是每次编译函数调用的 CPU 开销（Dynamo 守卫 + 5 个 kernel 的启动）；一步调 4 次就是 0.4–0.5 ms，只有把采样器放进 CUDA graph 才能省掉，而那要求形状固定。

### 复测 4（作业 281207，2026-11-09，代码 e1174a6 = 62ddc96 的采样器，50 分钟，300 W 节点）

脚本 `cluster/nanovllm-sampled5-a40.sbatch`：GPU 测试（50 过、20 跳），`bench_sampler.py --profile` 在 HEAD 上跑（每个算子的 CUDA kernel 和 Inductor 生成的 Triton 代码都留了下来，`results/281207/inductor_code.txt`），再用 `git show` 换回 e88f54d 和 a5c238c 的 `sampler.py` 各跑一遍（同一场、同一张卡），最后是 278958 的 17 行。原始行在 `docs/benchmarks/qwen3-8b-a40-sampled.txt` 第四段。

| 每次调用 µs（batch 32） | 62ddc96（128 宽块） | e88f54d（1187 宽块） | a5c238c（不分块） |
|---|---|---|---|
| `Sampler` | **166** | 187 | 196 |
| `DraftSampler` | 213 | 219 | 218 |
| `RejectionSampler`，one-hot 草稿 | **469** | 793 | 582 |
| `RejectionSampler`，采样草稿 | **733** | 1044 | 993 |

batch 8 四项依次 157 / 214 / 395 / 429（e88f54d 136 / 151 / 331 / 492），batch 1 130 / 151 / 389 / 425（e88f54d 126 / 132 / 320 / 337）：小 batch 的墙钟时间是编译函数每次调用的 CPU 开销（batch 1 的 `DraftSampler` 151 µs 里 GPU 只有 17 µs），kernel 越多越慢，所以 62ddc96 在 batch 1/8 上反而比 e88f54d 慢一点。

- **结论**：128 宽的块是三个 torch 版本里最好的——batch 32 上 `Sampler` −15%、拒绝采样器 −19% / −26%——但 `DraftSampler`，也就是一步要调 4 次的那个，三个版本都是 213–220 µs，一动不动。
- **profiler 给出了原因**（62ddc96 的 `DraftSampler`，batch 32，6 个 kernel，GPU 共 207 µs）：`triton_red_fused_logsumexp_max` 124 µs——greedy 的 max+下标和 log-sum-exp 这一级 Inductor 仍然编成了 **looped** 归约（78 GB/s，块明明只有 128 个元素），而同一个函数里 Gumbel 那一级 `triton_per_fused_max` 是 persistent 的，42.6 µs 读 29 MB（约 680 GB/s，接近带宽）；`Sampler` 里正好反过来（Gumbel 级 looped，85 µs）。`triton_poi_fused_rand_like` 29 µs：噪声在三个版本里都是先写成 19 MB 的张量再读回。也就是说，从 PyTorch 图这一侧既控制不了 Inductor 对 persistent / looped 的选择，也去不掉噪声张量；`TORCHINDUCTOR_COOPERATIVE_REDUCTIONS=1` 还没试，但它改的是单行归约怎么跨块协作，噪声那 19 MB 照样在。
- **端到端**：chat batch 32 每步 argmax 58.8 / 59.5 ms、采样 60.4 / 60.1 ms（多 0.6–1.6；279567 是 0.8–1.5，278958 是 2.0），batch 8 44.0 对 44.4，batch 1 38.9 对 39.0。吞吐采样 / argmax：chat batch 32 +5.6% / +1.8%（两次）、开关 −1.3%、batch 8 +10%（接受率 0.435）、batch 1 +4%、混合 +2.9%；T=0 对照 1113.2 对 1115.1 tok/s，token 和步数完全相同。剩下的差距约每步 1 ms，是 60 ms 一步的 2%。

### 手写 Triton 融合采样核（2026-11-09）

`DraftSampler` 和 `Sampler` 在 GPU 上不再走 `torch.compile`，改成 `nanovllm/layers/sampler.py` 里的 `fused_sample`，两个手写的 Triton kernel：

- **第一级** `_sample_tiles_kernel`，grid 为 (行数, 词表 / 1024 向上取整)，每个 program 读一行的一个 1024 宽的片进寄存器（bf16 转 f32，片尾不足的位置补 −inf），从这一次读取里出 6 个数：片内 max 和它的下标（greedy），`logits / T` 的 max 和 `Σ exp(· − max)`（log-sum-exp 拆成两个数），以及 `logits / T + Gumbel` 的 max 和下标（采样）。Gumbel 噪声 `−log(−log U)` 的 U 由 `tl.rand(seed, 行 × 词表 + 列)` 在寄存器里按位置生成，不落内存；seed 每次调用从 torch 的 CPU 生成器取一个，所以 `torch.manual_seed` 仍然能固定采样结果。下标存的时候加上片的偏移。Qwen3 的 151936 列是 149 片，batch 32 共 4768 个 program，跨内存的只有 32 × 149 × 6 个数。
- **第二级** `_sample_rows_kernel`，一行一个 program：在 149 个片的 greedy max 里取第一个最大的片（和 `torch.argmax` 一样，并列取第一个下标），读它的下标；log-sum-exp 由各片的 (max, sum) 合并：`M + log Σ sum_i · exp(max_i − M)`；在各片的 Gumbel max 里取最大的片读它的下标；温度为 0 的行取 greedy。输出 int64 的 token 和 f32 的 log-norm，和 torch 版接口相同。
- 内存流量从"读 logits 两到三遍加写读 19 MB 噪声"降到读 logits 一遍（batch 32 共 9.7 MB），按 A40 的带宽是 20 µs 量级外加两次启动，对比 torch 版的 207 µs；每步 4 次 `DraftSampler` 加 1 次 `Sampler` 的那 1 ms 应该能省掉大半。`RejectionSampler` 这次不动（它的 (B·k, V) log-sum-exp、残差和采样是更多级的归约，等这两个核量过再说）。
- CPU 上没有 GPU 也能验：Triton 自带解释器（`TRITON_INTERPRET=1`，`tests/conftest.py` 在没有 CUDA 时设上，要在 `triton.language` 导入前），kernel 逐 program 用 numpy 跑，约 10 ms 一个 program，所以测试把行数 × 片数控制在几百。`tests/test_triton_sampler.py` 13 个用例：小片宽（8/16）下多片一行，greedy 和 `torch.argmax` 逐位相同（片内并列、跨片并列、−inf 掩码、bf16），log-norm 和 `torch.logsumexp` 一致，全 −inf 的行给 token 0 和 −inf；等 logits 的行采样均匀、尖峰行的采样频率和 softmax 在 4.5 个标准误内；`manual_seed` 复现、连续两次调用不同；`Sampler`/`DraftSampler` 在 CPU 上走 torch 路径、和核的结果一致。往核里注入 19 种变异（下标不加片偏移、噪声不按行偏移、seed 固定、Gumbel 公式少一层 log 或符号反、温度不钳、log-sum-exp 少加 M 或少乘 exp、片数向下取整、T=0 不取 greedy 等）：16 种被测试抓住；剩下 3 种里 1 种是等价变异（被掩码片的 sum 取什么都乘 0），2 种是并列时取右边的下标——解释器用 numpy 的 argmax，不理会 `tie_break_left` 参数，只能在真 GPU 上由 GPU 作业里的同一组测试抓。没有 CUDA 的机器上 `Sampler`/`DraftSampler` 仍然走原来的编译 torch 版本（`torch_forward`），所以 CPU 全量测试不受影响。
- 预期和验证：第六次 A40 作业 `nanovllm-sampled6-a40.sbatch`（集群脚本，不在仓库里） 跑 GPU 测试（这次加上 `tests/test_sampler.py` 和 `tests/test_triton_sampler.py`，在真 GPU 上跑核）、`bench_sampler.py --profile`（HEAD 对 62ddc96 对 a5c238c 同场）和 17 行端到端。要看的数：`DraftSampler` batch 32 从 213 µs 降到多少，chat batch 32 采样对 argmax 每步的差从 +1 ms 变成多少，T=0 对照是否仍然逐 token 相同。

### 复测 5（作业 996212，2026-11-09，代码 ad6d386 = 第一版 Triton 核，51 分钟，300 W 节点）

脚本 `nanovllm-sampled6-a40.sbatch`：GPU 测试这次把 `tests/test_triton_sampler.py` 和 `tests/test_sampler.py` 也放到真 GPU 上跑（84 过、1 败、20 跳，见下），`bench_sampler.py --profile` 跑 HEAD、62ddc96（另加一遍 `TORCHINDUCTOR_COOPERATIVE_REDUCTIONS=1`）和 a5c238c，再跑 17 行。原始行在 `docs/benchmarks/qwen3-8b-a40-sampled.txt` 第五段，微基准摘要在 `results/996212/`。

| 每次调用（batch 32） | Triton 核 ad6d386 | 62ddc96 | 62ddc96 + cooperative | a5c238c |
|---|---|---|---|---|
| `Sampler` 墙钟 / GPU µs | 125.8 / **64.5**（2 个 kernel） | 167.3 / 167.2（5 个） | 166.2 / – | 197.2 / 191.9 |
| `DraftSampler` 墙钟 / GPU µs | 124.1 / **64.4**（2 个） | 209.7 / 207.4（6 个） | 209.2 / – | 219.4 / 214.6 |
| `RejectionSampler` one-hot / 采样，墙钟 µs | 470.9 / 735.6（没改） | 469.7 / 732.5 | 543.2 / 737.2 | 584.2 / 995.9 |

batch 8：两个采样器 GPU 时间 20.4 µs（62ddc96 是 51.0 / 55.7），墙钟 123 µs；batch 1：GPU 6.9 µs（12.5 / 16.8），墙钟 132 / 123 µs。第一级 kernel `_sample_tiles_kernel` batch 1 / 8 / 32 是 4.0 / 17.5 / 60.6 µs，第二级 2.8–4.0 µs。

- **GPU 时间降到了三分之一**：batch 32 上 `DraftSampler` 207 → 64 µs、`Sampler` 167 → 64 µs，launch 数 6 → 2。墙钟只从 210 降到 124：剩下的 ~60 µs 是 Triton 两次启动加 8 个 `torch.empty` 的 CPU 开销，batch 1 上 GPU 只用 7 µs、墙钟还是 120 多。在引擎里这部分被 GPU 的 60 ms 一步盖住（CPU 跑在前面，一步只在末尾同步一次），所以每步真正省的是 GPU 时间：4 × 143 µs ≈ 0.57 ms。
- **端到端对上了**：chat batch 32 采样对 argmax 每步 60.3 对 59.6、60.0 对 59.4 ms（多 0.6–0.7；281207 是 0.6–1.6，279567 是 0.8–1.5），batch 8 44.4 对 43.9，batch 1 38.9 对 38.9，混合 66.8 对 66.2。剩下的 0.6 ms 正好是 `DraftSampler` 4 次 64 µs（0.26 ms）加拒绝采样器采样分支比 one-hot 分支多的 260 µs（728 对 467，其中残差那一个 kernel 330 µs）加 bf16 草稿 logits 的写读。吞吐采样 / argmax：chat batch 32 +4.2% / +4.9%、开关两边都是 1140.1、batch 8 +3.7%（接受率 0.413）、batch 1 +5.0%、混合 +1.1%；T=0 对照 1114.4 对 1107.7 tok/s，token 和步数完全相同。
- **`TORCHINDUCTOR_COOPERATIVE_REDUCTIONS=1` 没用**：两个采样器一个数都没变（166 / 209），one-hot 拒绝采样器反而慢 16%——它改的是单行怎么跨块协作，不碰 looped / persistent 的选择，噪声张量也还在。
- **第一级 kernel 还不到带宽**：batch 32 读 9.7 MB 用 60.6 µs 是 160 GB/s，而且 1 / 8 / 32 行是 4.0 / 17.5 / 60.6 µs，和 program 数成正比，是指令吞吐而不是访存或延迟在卡。看 Triton 的 `random.py`：`tl.rand` 调一次 Philox（10 轮）产出 4 个 32 位数却只留 1 个，一个 1024 宽的片要 1024 次 Philox；Inductor 的 `rand_like` kernel 光生成这 486 万个数就花 29 µs，我们的核里同样的量占了一半。改成 `tl.rand4x`：片的四个四分之一各取同一组 256 个计数器的 u0..u3（计数器 = 行 × 词表 + 片偏移 + j，行、片之间不重叠），Philox 调用数除以 4；CPU 解释器下 13 个测试照过；5 种噪声变异（去掉行偏移 / 片偏移、seed 固定、四份用同一个 u、Gumbel 少一层 log）里"去掉片偏移"起初漏网——各片用同一组噪声时每个元素仍是 Gumbel 分布，只是片间相关，500 行的 softmax 频率检验看不出来；把等 logits 的均匀性检验改成一行三片就抓住了（片间噪声相同则最大值永远落在第一片），5/5。片宽和 warp 数也做成了 `NANOVLLM_SAMPLE_BLOCK` / `NANOVLLM_SAMPLE_WARPS`（默认 1024 / 4），下一次作业顺便量 2048/8、4096/8、512/4、1024/8。
- **一个 GPU 测试失败**：`test_samplers_dispatch_…` 里 Triton 核的 log-norm 和编译 torch 路径的在 rtol 1e-5 / atol 1e-4 下对不上（token 一致，CPU 解释器下两边都过）。两边在 GPU 上用的都是近似算术——Triton 的 `/` 是 `div.full.f32`、`exp` / `log` 是 `ex2` / `lg2.approx`，Inductor 走 libdevice——谁偏得多、偏多少，日志里没有数字。测试改成两边各自对 float64 参考（rtol 1e-5、atol 1e-3），`bench_sampler.py --check` 新增：对 64 和 151936 列、bf16 和 f32、6 个温度，打印两条路径对 float64 的最大绝对 / 相对误差和 T=0 的 token 是否等于 `torch.argmax`（含片内、跨片并列），第七次作业先跑它。q 用的是 `exp(logit/T − log_norm)`，log-norm 偏 1e-4 只让 q 偏 0.01%，对接受率没有影响。

### 复测 6（作业 1275031，2026-11-09，代码 18cdad5 = d6a7d8b 的采样器（rand4x），41 分钟，300 W 节点）

脚本 `nanovllm-sampled7-a40.sbatch`：GPU 测试（84 过、1 败、20 跳），`bench_sampler.py --check`，`--profile` 跑 HEAD 和 ad6d386，五组片宽 / warp 数只计墙钟，再跑 15 行（去掉了开关对和 profiler 对）。原始行在 `docs/benchmarks/qwen3-8b-a40-sampled.txt` 第六段，`--check` 的全部输出在 `results/1275031/check.txt`。

| 每次调用 GPU µs（第一级 + 第二级 kernel） | batch 1 | batch 8 | batch 32 |
|---|---|---|---|
| ad6d386（`tl.rand`） | 4.0 + 2.8 | 17.4 + 2.8 | 60.5 + 3.8 |
| d6a7d8b（`tl.rand4x`） | 3.8 + 2.8 | 13.2 + 2.8 | **45.0 + 3.9** |

- **Philox 省四分之三，kernel 快 25%**：batch 32 的第一级 60.5 → 45.0 µs（9.7 MB，215 GB/s），batch 8 17.4 → 13.2；每次调用 GPU 时间 64 → 49 µs。墙钟仍是 120 µs 上下（启动开销），引擎里看不见。
- **片宽 / warp 数没有结论**：五组变体只量了墙钟（没开 `--profile`，是脚本的疏忽），batch 32 上 2048/8、4096/8、512/4、1024/8、2048/4 的 `DraftSampler` 分别是 107.7 / 106.8 / 109.7 / 108.0 / 110.1 µs，默认 1024/4 那一遍是 125.3——但 batch 1（GPU 只有 7 µs）上同样差 15–20 µs，说明这是不同进程之间启动开销的抖动，不是 kernel 的差别。默认保持 1024/4；要比片宽得看 profiler 里的 kernel 时间，留给下一次作业（如果还有必要）。
- **精度查清了**：`--check` 下两条路径对 float64 的 log-norm 误差都在 1e-7 相对以内（64 / 151936 列、bf16 / f32、T = 0.001–2.0 都是），T=0 的 token 两边都等于 `torch.argmax`（含片内、跨片并列和 −inf 行）。上一次作业测试失败的原因是 **Inductor 编译的 torch 路径在 T=0 的行上 log-sum-exp 溢出成 inf**（`logits / 1e-10` 约 1e11，Inductor 的 `logsumexp` 分解在 GPU 上没能稳住，eager 和 CPU 都是有限值），Triton 核在同一行上是有限的、相对误差 5e-8。T=0 的行从不读 log-norm（贪心行的接受判断是 argmax 比较），所以这只影响测试：测试改成 Triton 核对全部行、torch 路径只对 T>0 的行。这次作业的 1 个失败就是改之前的这条断言。
- **端到端**：chat batch 32 每步 argmax 58.8 / 59.2 ms、采样 59.6 / 59.6（多 0.4–0.8；996212 是 0.6–0.7），batch 8 44.0 对 44.3，batch 1 39.0 对 39.0。吞吐采样 / argmax：chat batch 32 +5.4% / +6.1%、batch 8 +0.9%（这次接受率只涨 0.013）、batch 1 +2.9%、混合 +8.5%（接受率 0.569 对 0.548，步数 431 对 488）；T=0 对照 1120.5 对 1120.1 tok/s，token 和步数完全相同。
- **这条线到此为止**：采样草稿的额外开销从 2.8 ms（244661，eager softmax）→ 2.0（278958）→ 0.6–1.6（281207）→ 0.4–0.8 ms（这次），占 60 ms 一步的 1%，而且剩下的能逐项对上账（4 次草稿采样 0.2 ms，拒绝采样器采样分支比 one-hot 多 0.25 ms，草稿 logits 读写）。再往下是把拒绝采样器的采样分支（728 µs，一步一次）也写成 Triton，最多再省 0.3 ms（0.5%），不值一次作业；真要省得把采样器放进 CUDA graph 把启动开销也抹掉，那是另一个工程。

### 拒绝采样器也写成 Triton 核（2026-12-15）

上面说拒绝采样器"不值一次作业"，是按 8B + 0.6B 草稿模型每步 60 ms 算的。EAGLE-3 头上线后，chat batch 32 一步只有 37 ms 左右，而 `RejectionSampler` 每步都要跑一次：作业 281207 的 profiler 里，batch 32、k=4 时 one-hot 草稿 GPU 455 µs（18 个 kernel），采样草稿 715 µs（15 个，其中残差那一个 328 µs）。按一步 37 ms 算是 1.2% 和 1.9%，这次把它也换成手写的 Triton 核（`fused_reject`）。

- **五个核**（`nanovllm/layers/sampler.py`）：
  1. `_reject_tiles_kernel`：和 `fused_sample` 的第一级一样，每个（行，1024 宽的片）一个 program，读一遍 logits，同时算 argmax、log-sum-exp 的两个数和 Gumbel 采样，只是行数是 batch ×（k+1）。ragged 时第 j 位的行从 `token_index` 取，超出这条序列草稿数的位置不读 logits，只写中性的部分结果。one-hot 草稿时，第 j 位的 Gumbel 采样把草稿 j 排除在外：如果草稿 j 被拒，下一个 token 应该从"去掉 d_j 的 p"里采，这个采样正好就是它；最后一位（全收时的 bonus）不排除。
  2. `_sample_rows_kernel`：直接复用 `fused_sample` 的第二级，合并各片，得到每一行的 token（贪心行是 argmax）和 log-norm。
  3. `_reject_accept_kernel`：每条序列一个 program，向量化处理 k 个草稿：log p(d_j) = logit/T − log-norm，采样草稿再减去 log q(d_j)；贪心行看 argmax 是否等于草稿；第一个没被接受的位置就是接受数；输出行是"接受的草稿、那一位的 token、−1"。
  4. `_residual_tiles_kernel` 和 5. `_residual_rows_kernel`：只在草稿按 q 采样、且这条序列有草稿被拒时才干活，在被拒那一位读 target 和草稿两行，算 max(0, p − q)、它的和，以及 log(残差) + Gumbel 的最大值，从 norm(max(0, p − q)) 里采一个。噪声和第 1 个核在这一行用的相同；第 1 个核在这一行的采样（从 p 采的）只在残差处处为 0 时才用。两者互斥，所以不影响分布。
- **和 torch 版的区别**：torch 版（Inductor 编译）要先把 logits 按 `token_index` gather 出来，log-sum-exp 和 argmax 各读一遍，再对接受数那一行做 softmax，再从 rand 生成的噪声张量里采。这里 logits 只读一遍，被拒那一位的"去掉 d_j 再采"在第一遍里就顺带采好了，不用知道哪一位被拒。
- **开关**：GPU 上默认走 Triton 核。`NANOVLLM_TRITON_REJECTION=0` 退回编译的 torch 版，方便同一个 commit 在 A40 上做对照；CPU 上一直是 torch 版。`bench_sampler.py` 多了两行（torch 版的 one-hot 和采样），`--check` 多了一项：T=0 时两条路径输出完全一致。
- **测试**（`tests/test_triton_rejection.py`，CPU 上在 Triton 解释器里跑，16 个，约 45 秒）：
  - 贪心行和 torch 版逐位一致：网格、varlen、pad 三种布局，one-hot 和带 q 两种；bf16 logits 和跨片并列（第一个下标赢）。
  - 结果确定的情况：只有草稿一个有限 logit 时 p = 1，必收；草稿是 −inf 时 p = 0，必拒，下一个 token 从剩下的里面采。ragged 那一版把行倒序存、靠 `token_index` 找。没有草稿的 ragged 序列，它补位用的"草稿"不能被排除（多个种子下两个 token 都出现）。
  - 带 q：q = p 时必收；q 在 8 上是 one-hot、p(8) = 1/2 时一半收、被拒后从残差采到 7。另有 pad 布局一版，前面放一个会被错读的哑行。
  - 统计：400 条序列、T=0.8，第一位 token 的频率对 p，接受率对 p(d) 或 Σmin(p, q)，被拒后的 token 对残差分布（残差为 0 的 token 一次都不能出现），全收后的 bonus 对下一位的 p，都在 4.5 个标准误内。解释器里每条序列约 13 ms，所以样本少、界宽；GPU 上 `test_sampler.py` 原有的 10 万条样本的分布测试会走这条路径。
  - 同一个 `torch.manual_seed` 结果相同，两次调用结果不同。
- **变异检查**：对五个核和包装函数做了 20 个变异，这组测试抓到 17 个。剩下 3 个里两个是等价的：去掉接受核里的 `& is_draft`（补位的位置 target 的 logit 是按掩码读出的 −inf，贪心也不会命中，本来就不会被接受），以及让贪心行也走残差（T=0 时 p 是 argmax 上的 one-hot，残差或回退的结果都是 argmax，只是多算一遍）。没抓到的一个是接受用的均匀数和 Gumbel 噪声共用一个种子：两者都是同一个 Philox 流在不同的计数器上，相关性在这个样本量下看不出来，所以包装函数里专门取了两个种子，代码里注明了原因。
- **预期**（没在 A40 上量过）：第 1 个核和 `fused_sample` 的第一级同构，按作业 1275031 每行约 1.4 µs 算，batch 32、k=4 的 160 行约 225 µs，第 2、3 个核各几 µs，残差那两个核按 32 行两次读约 90 µs。one-hot 大约从 455 µs 降到 230 µs，采样草稿从 715 µs 降到 320 µs；chat batch 32 用头时每步省 0.2–0.4 ms（0.6–1.1%）。第 1 个核里一半是 Philox；贪心行和只需要 argmax 的行可以不生成噪声，等量过再看值不值得。

### 贪心行不生成噪声；CPU 上把 Triton 核编译到 A40（2026-12-19）

- **贪心行不生成噪声**：`fused_sample` 和 `fused_reject` 的第一个核里，温度为 0 的行不再生成 Gumbel 噪声。第二个核对这种行本来就取 argmax，采样那一路的结果用不上。作业 996212 的 profiler 里 Philox（当时是 `tl.rand`）约占这个核的一半；换成 `rand4x` 后（作业 1275031）核从 60 µs 降到 45 µs，噪声和两次 log 仍约占三分之一。
  - 做法：每个 program 只处理一行的一片，所以按这一行的温度分支，整个 program 走同一边，没有线程分歧。不生成噪声时，采样那一路的部分结果直接取贪心的（下标）和缩放后的最大值，所以就算有人读它，得到的也是 argmax。
  - 结果不变：温度为 0 的行本来就输出 argmax；温度不为 0 的行，噪声的种子和计数器都没变，同一个种子采出同一个 token。log-norm 照算（输出不变）。
  - 现在的基准几乎都是 T=0（贪心），所以每个格子都会受益。按 32 行 45 µs、三分之一是噪声估计：batch 32、k=4 时拒绝采样器那 160 行省约 0.08 ms，`Sampler` 每次调用省约 15 µs，每步合计约 0.1 ms，0.3% 左右。还没在 A40 上量；kcost4 作业里加了一次 T=0 的 `bench_sampler`，和 T=0.8 那次对照。
  - 测试（`tests/test_triton_sampler.py::test_a_greedy_row_draws_no_noise`，两个核各一遍）：同一批行换两个种子，温度为 0 的行采样那一路的部分结果都等于贪心的下标和缩放后的最大值，和种子无关；温度不为 0 的行随种子变。
- **CPU 上编译到 A40**（`tests/test_triton_compile.py`）：
  - 其他 CPU 测试在 Triton 的解释器里跑这些核，但解释器会放过编译器不接受的写法。比如分支两边给出的值类型不同：解释器里是 numpy，照样能跑；编译器里 `scf.if` 两边的类型必须一致。而 A40 只能经集群访问，一次作业要等很久。Triton 自带 ptxas，所以不用 GPU、不用装 CUDA，就能把核一路编译到 sm_86 的 cubin。
  - 做法：在一个不开解释器的子进程里（解释器跑过一个核之后会永久改掉 `triton.language`），把六个核换成只记录参数、不执行的替身，用 Qwen3 的词表和默认片宽调用 `fused_sample` 和 `fused_reject`：bf16 / float32 logits、one-hot / 采样草稿、网格 / ragged 布局。记下的每一种不同的启动（参数类型、常量、num_warps）各编译一次，共 24 种，约 8 秒。
  - 变异检查（两个核各 5 个）：给每一行都生成噪声、只给贪心行生成噪声、贪心行采样那一路的下标写 0、写未缩放的最大值，以及分支两边类型不一致（下标变成 int64、最大值变成 float64）。10 个里 9 个一开始就被抓到，其中类型不一致的 2 个只有编译测试抓得到，解释器里照样能跑。漏掉的是 `fused_sample` 的核给每一行都生成噪声：测试里贪心行的 logits 缩放后在 1e10 量级，加上 O(1) 的噪声在 float32 里看不出来。把一行贪心行的 logits 换成 0..39 × 1e-12（缩放后 0..3.9，噪声会改变最大值和它的下标）以后，这个变异也被抓到。

### A40 实测（作业 1809659，2026-12-22，代码 e2ddad1）：Triton 拒绝采样核

`bench_sampler.py --profile`，k = 4，Qwen3 词表，bf16，每次调用的 GPU 时间（µs，括号里是 kernel 数），原始输出在共享目录 results/1809659：

| batch | T | 草稿 | Triton 核 | torch 编译路径 |
|---|---|---|---|---|
| 1 | 0.8 | one-hot | 15.5（4） | 59.1（20） |
| 1 | 0.8 | 按分布采样 | 18.7（6） | 65.4（21） |
| 8 | 0.8 | one-hot | 67.0 | 149.0 |
| 8 | 0.8 | 按分布采样 | 79.9 | 403.6 |
| 32 | 0.8 | one-hot | 229.2 | 494.7 |
| 32 | 0.8 | 按分布采样 | 262.0 | 764.0 |
| 32 | 0 | one-hot | 92.6 | 499.9 |
| 32 | 0 | 按分布采样 | 92.7 | 736.0 |

- **快 2.2–5 倍**，batch 32、T=0 时 5.4–7.9 倍：贪心行不生成噪声（12-19），`_reject_tiles_kernel` 从 220.8 µs 降到 84.2 µs，主采样器的 tile 核从 44.8 降到 18.7。
- **精度**：`--check` 对 float64，T > 0 时相对误差都在 1.2e-7 以内；T=0 时 token 等于 argmax，拒绝采样核和 torch 路径结果一样。GPU 上采样器测试 60 个（10 万次采样的分布测试现在走 Triton 核）、torch 路径 29 个，全过。
- **端到端**：chat batch 32、T=0、头 k=3：1301.5 对 1291.7 tok/s（+0.8%），64 条输出一个 token 都不差；T=0.8、0.6B 草稿模型 k=4：942.1 对 928.7（+1.4%），但同一格再跑一遍是 912.9（−3.1%），在噪声里。每步省约 0.4 ms（共约 45 ms），和 +0.8% 对得上。默认继续用 Triton 核。
- **还能做**：T=0.8 时 `_reject_tiles_kernel` 在 batch 32 读 48.6 MB 用 220 µs（220 GB/s），只有带宽的三分之一，时间花在寄存器里生成噪声上；T=0 时 578 GB/s。

## EAGLE-3 草稿头（2026-11-10 加）

草稿模型那条线的上限是 Qwen3-0.6B 和 8B 有多像（chat 接受率 0.42，每步还要跑 28 层）。EAGLE-3 用一个单层的"头"代替整个草稿模型：头看 target 自己的中间层隐状态来猜下一个 token，训练时就是对着 target 的输出学的，所以 chat 上的接受率高得多（RedHatAI 给的 HumanEval 平均接受长度 k=3 时 2.39、k=7 时 2.69），而且头只有一层。

用的头：`RedHatAI/Qwen3-8B-speculator.eagle3`（Apache-2.0，speculators 格式，vLLM 用 `--speculative-config '{"method": "eagle3"}'` 直接加载的那个）。`config.json` 里要紧的几项：`transformer_layer_config` 是 Llama 风格的单层（hidden 4096、32 头 / 8 KV 头、head_dim 128、intermediate 12288、rms_norm_eps 1e-6、rope_theta 1e6、无 bias），`draft_vocab_size: 32000`（头只在 target 词表里最常用的 32000 个 token 上出 logits），`norm_before_residual: true`，`target_hidden_size: null`（和头一样是 4096）。权重 2.04 GB：`embed_tokens`（151936 × 4096，和 target 的一样）、`fc`（3·4096 → 4096，无 bias，把 target 三层的隐状态拼起来压成一层宽）、`layers.0.*`（`input_layernorm`、`hidden_norm`、`self_attn.{q,k,v,o}_proj`、`post_attention_layernorm`、`mlp.{gate,up,down}_proj`）、`norm`、`lm_head`（32000 × 4096）、两个 buffer `d2t`（草稿词表 → target 词表的偏移，long）和 `t2d`（target 词表里哪些 token 在草稿词表里，bool）。

### 头是怎么算的

- target 的第 2、18、33 层（vLLM 对 36 层的默认 `(2, n//2, n-3)`：这三层的输入，也就是 残差流 `hidden + residual`）拼成 (N, 3·4096)，过 `fc` 得到 (N, 4096) 的"融合隐状态"。
- 头的一行：位置 p 上，输入是 target 在 p 的融合隐状态 和 token `t[p+1]` 的 embedding（`input_layernorm(embeds)` 和 `hidden_norm(hidden)` 各自归一化后拼成 8192 宽进注意力；`norm_before_residual` 为真时残差是归一化后的隐状态），一层 Llama 注意力 + MLP，`norm`，`lm_head` 出 32000 个 logits，预测 `t[p+2]`。也就是说头的行比 target 错一位：target 在位置 p 吃 `t[p]` 预测 `t[p+1]`，头在位置 p 吃 `t[p+1]`（和 target 对 p 的理解）预测 `t[p+2]`。
- 接着往后猜时没有 target 的隐状态了，头就用自己上一行的输出（最后一层的残差流，`norm` 之前的那个）当下一行的隐状态输入，token 用刚猜的草稿；这就是 EAGLE 的"自回归"。
- 注意力：Llama 风格，RoPE 的 theta 按 `transformer_layer_config` 取 1e6（speculators 自带的参考实现里没有传位置编码，vLLM 的 `llama_eagle3` 传了；头是 vLLM 的训练/验证栈出来的，照 vLLM 做）。

### 接进 nano-vllm：隐状态 cache + 头的 KV 复用 target 的块表

草稿模型版（见上）的骨架原样可用：`propose` 先补齐、再逐步猜；头的 KV cache 和 target 用同一张块表、同一组 slot（一层，每块 1 MB）。多出来的是头要 target 的隐状态，而且要的是"上一步算过的那些位置"的隐状态——不是这一步。两个办法：

1. 每步把 target 算出的 (B, k+1, 4096) 融合隐状态留着，下一步按接受数 gather。但不带草稿的步（大 batch 关草稿、自适应 k）、异步调度、抢占后重新 prefill、前缀缓存命中，每一种都要单独处理"隐状态在哪"。
2. **按 slot 存一份隐状态 cache**：target 每算一行，就把这一行的融合隐状态写到 KV 同一个 slot 上（`num_blocks × 256 × 4096` 的 bf16，每块 2 MB，对 8B 每块 37.7 MB 的 KV 是 5%）；头补齐时按补齐位置的 slot 读出来。KV 的记账（哪些位置有效、块什么时候能 hash、抢占后重建）对隐状态同样成立，上面四种情况一个都不用单独处理。写在 target 的 forward 里（`Qwen3Model` 收集三层的残差流后交给头的 `fc`，再按 context 里的 slot_mapping 写），所以在 CUDA graph 里。

选 2。

头的 KV 和草稿模型一样会"掉队"，记账复用 `seq.num_draft_cached_tokens`，但含义改成头的 KV 里有效的位置数 c：
- 头的补齐行是位置 `c .. n-2`（n 是序列现在的 token 数），每行吃 `t[p+1]`，也就是序列最后 `m = n-1-c` 个 token——和草稿模型补齐时的 `tail` 一模一样，只是位置、slot 都往前错一位，再多 gather 一份隐状态；最后一行（位置 n-2，吃最新的 token `t[n-1]`，隐状态是 target 上一步对 n-2 的理解）出第一个草稿。
- 猜第 i 个草稿（i ≥ 2）的行在位置 `n-3+i`，就是 target 给第 i-1 列的位置和 slot；context 长度比 target 的少一。
- 一步带草稿的 decode 之后，c = 这步开始时的 n-1：接受的那几行头虽然在猜草稿时算过（用自己的隐状态），下一步还是用 target 的隐状态重算一遍（vLLM 也这么做：头训练时上下文全是 target 的隐状态，自己猜的那份只是权宜）。所以每步的补齐行数就是上一步接受的 token 数（1 .. k+1），不带草稿的步让它多掉几行，下次一起补。
- 异步调度下 in-flight 的序列：c = in-flight 那步开始时的 n-1，在 GPU 上就是 `num_tokens - num_inflight - 1`。
- prefill：头和 target 同一个 varlen context 跑一遍，id 整体左移一位；一个 chunk 的最后一行吃 prompt 里的下一个 token（还有 chunk 时它是知道的），prompt 已经完整时最后一行没有 token 可吃，填 0，它的 KV 在第一步 decode 的补齐里被重写（c = `num_cached_tokens - 1`）。前缀缓存命中的块里头的 KV 和隐状态都齐（hash 的条件还是 `min(num_cached_tokens, num_draft_cached_tokens)`）。
- 草稿词表：头的 32000 个 logits 按 `d2t` 散到 target 词表宽的 `-inf` 张量里再交给 `DraftSampler` / `RejectionSampler`，两个采样器一行不改；q 在草稿词表之外是 0，`min(1, p/q)` 照样精确。argmax 也在散开后的张量上做（多读 151936 个数，batch 32 下 µs 级）。
- CUDA graph：头的补齐步每序列 1 .. K+1 行（上一步接受了多少），每个行数一组 graph；掉队更多（不带草稿的步之后）就 eager 跑一次。隐状态经 graph 的输入缓冲区进头。
- 没有改的：调度器、块管理器、拒绝采样器、自适应 k、按序列 k（pad 模式）；`speculative_model` 指向头的目录时自动按 `speculators_model_type: "eagle3"` 识别。

### 正确性验证（CPU）

模拟器里加一个假的头（`FakeEagleHead`）代替真头跑真的 `ModelRunner.propose`：
- 假 target 每算一行，把这行的前缀哈希写进假的隐状态 cache（和它写 KV 的同一个 slot）；假头检查补齐行读到的隐状态就是位置 p 的前缀哈希（`tokens[:p+1]`），token 是 `t[p+1]`，位置、slot、context 长度都比草稿模型版少一；没 mask 的行写自己的 KV（另一个种子的哈希），读时逐位置核对；猜草稿的行检查隐状态是自己上一行的输出、token 是上一个草稿。
- 其余检查（输出和参考逐 token 相同、块的 hash 时机、异步、抢占、前缀缓存、自适应 k、pad 模式的 ragged 批）和草稿模型版相同，模式 `eagle1` / `eagle4` / `async_eagle4` / `eagle4_adaptive` / `async_eagle4_adaptive` / `eagle4_acc` / `eagle4_perseq` / `async_eagle4_perseq`，100 个种子每种。
- 模拟器抓到的两处：prefill 完整 prompt 后最后一行的头 KV 还没算（吃的 token 还没采出来），那一块不能在 prefill 这步就 hash（`Scheduler.postprocess` 的 prefill 分支原来按 target 的位置 hash）；异步调度下 in-flight 的步接受了几个 token CPU 不知道，补齐行数只能按它最多能加的算，和草稿模型版固定 2 行是一个道理。
- 前缀缓存共享的块里，最后一个位置的头 KV 是哪条序列先 hash 这块、就用它的下一个 token 算的（块的 hash 只盖到块内的 token）：头的行比 target 错一位，这一位天生不在 hash 里。vLLM 的 EAGLE 也一样（草稿的 KV 用 target 的 slot，前缀命中时不重算）。它只影响草稿质量，不影响正确性；模拟器在块末位置只核对前缀哈希那一半（`FakeModel.head_kv_matches`）。
- 变异体（`eagle` 模式各 12 个种子）：草稿行不错位、草稿步 context 不减一、补齐位置不减一、补齐 context 不减一、把归一化后的输出当隐状态喂回、隐状态从错的 slot 读、补齐少一行、异步 cached 差一、postprocess 沿用草稿模型的规则、prefill 后 c 不退一、prefill 按 target 的位置 hash——11 个全部被抓住。

### 预期

- 头一次 forward ≈ target 的 1/36 层 + 32000 宽的 lm_head + embedding 查表；k=4 时每步 1 次补齐 + 3 次单行，比 0.6B 草稿模型（28 层）便宜得多。
- 接受率：RedHatAI 的数字换算过来，chat 上每步大约接受 1.4–1.7 个草稿（k=3–7），比 0.6B 的 0.42 × k 高；T=0 的输出和不带草稿的 8B 逐 token 相同（这是 GPU 测试的硬检查，头的好坏只影响速度）。

### 实测（作业 1733657，2026-11-10，代码 534ef3f，66 分钟，300 W 节点）

脚本 `cluster/nanovllm-eagle1-a40.sbatch`：先下载头（2.04 GB，16 分钟）、列出 checkpoint 的张量（和上面写的一致：`d2t` 的范围 0–119669、`t2d` 里 32000 个 True），再跑 GPU 测试，然后 25 行吞吐，每种负载 / batch 先跑一行不投机的基线，T=0 的行把输出存下来逐 token 比对。原始行在 `docs/benchmarks/qwen3-8b-a40-eagle3.txt`。单位 tok/s，括号里是对本次基线的倍数和接受率。

| 负载，T=0 | batch | 基线 | 头 k=4 | 头，别的 k | 0.6B 草稿模型 |
|---|---|---|---|---|---|
| chat | 1 | 39.1 | 71.0（×1.82，0.32） | k=6 67.5（×1.73，0.22） | k=4 67.4（×1.72，0.41） |
| | 8 | 293.6 | 431.1（×1.47，0.32） | | k=4 409.5（×1.39，0.41） |
| | 32 | 1046.3 | 1316.6（×1.26，0.33） | k=3 1396.8（×1.33，0.40） | k=4 1115.4（×1.07，0.41） |
| edit | 1 | 38.6 | 105.9（×2.74，0.63） | k=6 110.8（×2.87，0.50） | k=6 124.2（×3.22，0.82） |
| | 32 | 681.6 | 1079.3（×1.58，0.59） | | k=4 997.7（×1.46，0.85） |
| mixed | 32 | 846.2 | 1043.1（×1.23，0.43） | | |

其余的行（都是 chat batch 32，基线 1046.3 / T=0.8 时 1043.8）：异步调度 + 头 k=4 1341.4（×1.28）；K=6 + `min_acceptance=0.3` 1353.4（×1.29，566 步里 392 步 k=2、131 步 k=1）；T=0.8 下按头的分布采草稿 1195.4（×1.15，0.30），argmax 草稿 1220.6（×1.17，0.30）。

- **头在 chat 上赢草稿模型，在 edit 上输。** chat batch 32 头 k=3 ×1.33、k=4 ×1.26，草稿模型 ×1.07；batch 8 ×1.47 对 ×1.39；batch 1 ×1.82 对 ×1.72。edit batch 1 头 k=6 ×2.87，草稿模型 k=6 ×3.22；edit batch 32 头 ×1.58 对 ×1.46。
- **赢在便宜，输在准。** 每步时间 = 行的时间 / 步数。chat batch 32 基线每步 29.1 ms，头 k=4 48.6 ms，草稿模型 60.8 ms：头的 4 次 forward（1 次补齐 + 3 次单行）比 0.6B 的 28 层少 12 ms；batch 1 上头每步比基线多 6.3 ms（31.9 对 25.6），草稿模型多 13.3 ms。但头每步接受的 token 少：chat 上各位的接受率 0.62 / 0.39 / 0.20 / 0.10（平均 1.31 个），草稿模型 0.64 / 0.45 / 0.31 / 0.22（1.62 个）；edit 上 0.80 / 0.66 / 0.52 / 0.40 对 0.92 / 0.86 / 0.83 / 0.80。哪个赢，看每步省下的时间够不够抵接受数的差：chat 上够，edit 上不够。
- **头的接受率为什么掉得快。** 第一位 0.62 和草稿模型持平，往后一位比一位掉得快：第二个草稿起头吃的是自己上一行的隐状态（不是 target 的），误差逐位累积，这是 EAGLE 自回归的本性。edit 上第一位 0.80 也比草稿模型的 0.92 低一截：草稿词表只有 32000 个 token，源文件里的标识符、标点组合、缩进有不少在词表之外，头永远提不出它们（q = 0，必被拒），而 edit 正是复述输入的负载。RedHatAI 公布的 HumanEval 平均接受长度（k=3 时 2.39，含最后那个 bonus token）换算成每步接受的草稿数是 1.39，这里 chat k=3 是 1.19，一个量级。
- **k 怎么选。** chat batch 32 上 k=3 比 k=4 快（1396.8 对 1316.6）：第四位只有 0.10 的接受率，抵不过头多跑一次 forward 加 target 多算一列。自适应开关 K=6 + `min_acceptance=0.3` 自己落到了 k=2 和 k=1，1353.4，比固定 k=3 略低（探测步的代价），说明 batch 32 上 k=2 也该量一下（下个作业）。edit batch 1 上 k=6 比 k=4 快（110.8 对 105.9），和草稿模型一样。
- **采样草稿在头上不赚。** T=0.8 的 chat batch 32，按头的分布采草稿 1195.4，argmax 草稿 1220.6，接受率 0.296 对 0.303。草稿模型那条线上采样赢 4–8%，前提是 q 和 p 接近；头的 q 从第二位起就是自己猜的隐状态算出来的，离 target 的 p 远，从 q 里采等于把 argmax 的把握换成了噪声。这是推测，没有单独验证；默认值不改（对草稿模型是对的），用头时加 `--greedy-drafts`。
- **异步调度照常有效：** ×1.26 → ×1.28（每步 48.6 → 47.8 ms），和草稿模型版的收益一个量级。
- **正确性。** T=0 下头 k=4 和草稿模型 k=4 的输出在 chat batch 1 上 8 条共 3905 个 token 逐个相同；batch 8 有 2/16 条、edit batch 32 有 3/64 条、chat batch 32 有 24/64 条在第 450–490 个 token 之后分叉。和基线比，两种草稿都是 64/64 条在同一个位置（第 0 条的第 75 个 token）分叉，头 k=4 和 k=3 也在那里分叉。分叉跟着 q（一步算几列）和 batch 的组成走，不跟着草稿来源走：bf16 下 (B, k+1) 和 (B, 1) 两种形状的 GEMM 在接近平局的位置各取一边，复测 2 的 T=0 对照组（同 k 时逐 token 相同）已经确认过这一点。GPU 测试的 eagle 模式（头给 8B 打草稿，贪心输出和 transformers 的 bf16 参考逐 token 核对）3 个全过。
- **测试夹具的问题。** GPU 测试在一个进程里按模式依次建引擎，eagle 过了之后 async_eagle 和 eagle_acceptance 在建引擎时断言 `num_kvcache_blocks > 0` 失败（KV 预算 = 显存 × 占比 − 已用 − 本进程的峰值分配），0.6B 上的草稿模型回归也一样（sync 之后的每个模式）。原因是上一个引擎的显存还没还：`LLMEngine.exit` 只 `del` 了 runner，对象图里有环，真正释放要等垃圾回收，而下一个引擎先量了显存。之前的全套 GPU 测试没碰上，是因为模式之间跑了很多测试，回收早就发生了；这次 `-k` 只选了几条，sync 模式的测试被跳过，拆了就建。修法：`ModelRunner.exit` 显式删掉模型、两套 KV cache、隐状态 cache、CUDA graph 和它们的输入缓冲，再 `gc.collect()` + `empty_cache()`；夹具拆完也回收一次；断言带上三个数。下个作业每个 eagle 模式单独一个 pytest 进程，每次之间打印显存占用，两头保险。
- 每行的 recompile 数和草稿模型的行一样（基线 11、k=4 18、开关 23），都在启动预热里；头没有带来新的编译。

### 复测（作业 1734939，2026-11-11，代码 fabf36c，36 分钟，300 W 节点）

脚本 `cluster/nanovllm-eagle2-a40.sbatch`：先验证夹具的修法，再补上一次缺的 k。原始行在 `docs/benchmarks/qwen3-8b-a40-eagle3-k.txt`。

- **夹具修好了。** 三个 eagle 模式各自一个进程（每个 3 过 2 跳），0.6B 上的草稿模型回归照上次那样在一个进程里跑完 15 个模式（15 过 10 跳，上次从第二个模式起全挂）；每次 pytest 之间 `nvidia-smi` 显示显存占用 0 MiB，说明引擎退出时显式释放是够的。
- **头在 chat 上要 k=3（batch 32 和 8 都是），k=2 只差一点。** batch 32（基线 1045.8）：k=2 1396.7（×1.34）、k=3 1418.2（×1.36）、上次的 k=4 1316.6（×1.26）；batch 8（基线 293.3）：k=2 430.9（×1.47）、k=3 444.0（×1.51）、k=4 430.5（×1.47）。每步时间 batch 32：k=2 39.5 ms、k=3 41.2、k=4 48.6（上次）。k=2 → k=3 多一次单行 forward（1.7 ms），换来每步多接受 0.20 个 token；k=3 → k=4 却多了 7.4 ms，远不止一次 forward：batch 32 下 q=4 是 128 行，q=5 是 160 行，target 的 GEMM 从一个 128 行的 tile 变成两个，第四位 0.10 的接受率抵不过这一跳（推测，没有单独量 target 的那一步）。
- **异步调度在头上值 4%：** batch 32 k=2 ×1.34 → ×1.39（1455.0），k=3 ×1.36 → ×1.41（1470.9），每步 41.2 → 39.6 ms。草稿模型版上异步只值 2%：头的每步更短，CPU 那几毫秒占比更大。
- **混合负载 k=3 ×1.35**（1137.1，上次 k=4 ×1.23）：chat 那半要 k=3，edit 那半 k=4 也只多一点，k=3 是 batch 级的折中。
- **edit batch 32 k=6 反而慢**（1004.2，×1.47；k=4 1083.0，×1.59）：第五、六位接受率 0.28 / 0.21，每步多两次 forward 加 target 从 160 行到 224 行，多接受的 0.44 个 token 不够抵。edit batch 1 上 k=6 赢 k=4 是因为 batch 1 下 target 多算几列几乎免费。
- 输出：同 k 的同步 / 异步两次运行在第 450–500 个 token 之后分叉（k=2 8/64 条、k=3 32/64 条），前 450 个 token 每条都相同；异步改变了 batch 的组成，和上一节的解释一致。

结论：头的默认用法是 k=3（chat、混合负载），edit 用 k=4；加异步调度。README 的数字按这次更新。

### 头和 target 共用一张 embedding 表（2026-11-18）

头的 checkpoint 里带着一份 `embed_tokens`（151936 × 4096，bf16，1.24 GB，占头 2.04 GB 权重的六成），加载后和 target 的那张各占一份显存。EAGLE 头的 embedding 和 target 的有三种关系，vLLM 加载 EAGLE 头时分的也是这三种（`vllm/v1/spec_decode/llm_base_proposer.py`）：

1. **checkpoint 里没有这张表**：头训练时用的就是 target 的 embedding，运行时也得用它。
2. **有，而且和 target 的逐位相同**：是份拷贝，留一张就够。
3. **有，而且不一样**：头有自己的表，留着。

`ModelRunner` 把两个模型都加载完之后调 `Eagle3Head.share_embeddings`，传进 target 的 `embed_tokens` 和 `own_loaded`（checkpoint 里有没有这张表，来自 `load_model` 新加的返回值：它实际加载了哪些张量）。前两种情况把头的 `embed_tokens` 换成 target 的那个模块，自己那份当场释放；第三种保持原样。在这之前第一种情况是个不报错的坑：loader 只按 checkpoint 里的 key 往模型里填，表不在 checkpoint 里的话，头的 embedding 就是 `torch.empty` 留下的未初始化内存，草稿是拿它算出来的，而输出照样正确（有 target 验证兜底），只会表现为接受率低，不容易发现。

两个细节：

- **释放要赶在算 KV 预算之前。** `allocate_kv_cache` 的预算是 `total × gpu_memory_utilization − 已用 − 预热峰值 + 当前`，"已用"是那一刻显卡上实际占着的。共享发生在 `warmup_model` 之前（它开头就 `empty_cache`），所以省下的 1.24 GB 会直接变成 KV 块：带头时一个块是 37.7 MB（target 的 KV）+ 1.0 MB（头的 KV）+ 2.1 MB（隐状态 cache）= 40.9 MB，按这个算是 30 个块、7680 个 token 的位置。
- **光把模块换掉不会释放。** `VocabParallelEmbedding` 在参数上挂了 `weight.weight_loader = self.weight_loader`，参数 → 绑定方法 → 模块 → 参数是一个引用环，引用计数归不了零，要等 gc。`share_embeddings` 先 `del` 掉自己那个参数上的 `weight_loader` 再换模块，函数返回时那份表就没了，不依赖 gc 什么时候跑。CPU 测试用 weakref 卡这一条。

测试：`tests/test_eagle3_head.py` 在 CPU 上用真的 `Eagle3Head` 和 `VocabParallelEmbedding`（单进程 gloo 进程组）测：权重相同（共享、旧表立即释放、之后改 target 的表，头读到的也跟着变）、差一个元素、词表大小不同、dtype 不同（值相同，只有 dtype 检查拦得住）、checkpoint 不带表（表里是什么都共享；形状对不上则报错）、`load_model` 对带表和不带表的 checkpoint 各返回什么。十个变异（去掉 `del`、去掉 dtype 检查、去掉 `torch.equal`、不换模块、返回值写反、忽略 `own_loaded`、无条件共享、去掉形状断言、loader 不记名字两种）都被抓到。GPU 测试 `test_head_embeds_with_the_target_table_unless_it_has_its_own` 从 checkpoint 里直接读出头的表和 target 的比，断言引擎的选择和上面三种情况一致。

#### A40 实测（作业 1744637，代码 9789d2c，16 分钟）：这个头是第三种

写 9789d2c 的时候我以为 RedHatAI 这个头的表是 target 的拷贝（第二种），按块大小算能多出 30 个 KV 块。跑出来不是：`shared_embedding=False`，共享逻辑开着和关掉都是 603 个 KV 块，显存占用都是 41.13 GiB。GPU 测试在 async_eagle、eagle_acceptance 两个进程里通过（各 4 过 2 跳），它是从 checkpoint 直接读表来比的，结论一致：两张表不相等，引擎不共享是对的。原始行在 `docs/benchmarks/qwen3-8b-a40-eagle3-embed.txt`。

- chat batch 32、k=3 跑了两次（本来是"共享 / 不共享"各一次；既然都没共享，就是同一配置的两次重复）：1407.6 和 1408.9 tok/s，T=0 输出逐 token 相同，基线 1045.7（×1.35）。同一作业内重复一次差 0.1%；上次作业 1734939 的同一格是 1418.2，作业之间差 0.7%。以后 1% 以内的差别要当噪声看。
- 第一个 pytest 进程 17 个 error，是测试选择的问题，不是引擎的问题：新测试的函数名里带 "eagle"，`-k "eagle and not …"` 把它在所有模式下都选中了；草稿模型模式（8B 给自己打草稿，0.45 的显存预算放不下）建引擎失败，失败的引擎被 pytest 留着的 traceback 引用、没有释放，轮到 eagle 模式时显存已经满了（CUDA OOM）。测试已改名（名字里不带 eagle）。eagle 模式本身这次没有跑到，它上次通过是在作业 1734939。

#### 两张表差在哪（作业 1744730，CPU，41 秒）

`cluster/nanovllm-embdiff.sbatch` 分块读出两个 checkpoint 里的表直接比：

- 两边都是 bf16、形状相同；头的 `config.json` 里 verifier 写的就是 `Qwen/Qwen3-8B`。
- 99.992% 的元素不同，151936 行每一行都不同，草稿词表内外没有区别。
- 但每一行的方向都没变：行余弦最小 0.999997。最小二乘的缩放系数是 0.876864，范数比 0.876866。**头的表就是 target 的表整体乘了 0.877**，再舍入到 bf16（第 0 行前两个元素：0.04956 → 0.04346，0.03711 → 0.03247）。
- 为什么整体缩小，没有对着 speculators 的训练代码核实，只是推断：一张没有梯度的表如果还在优化器的 weight decay 里，每一步都是 `w ← w(1 − lr·λ)`，方向不变、模长一路缩，正好是这个样子。

所以"逐位相等才共享"在这个头上不成立；按 vLLM 的判断（上面第三种），它加载这个头时两张表都留着。

#### 缩放对头有没有影响（作业 1744748，CPU，26 秒）

头只在 `input_layernorm`（RMSNorm）后面用到 embedding。RMSNorm 算的是 `x · rsqrt(mean(x²) + eps)`，一行整体乘上 c 之后是 `x · rsqrt(mean(x²) + eps/c²)`：缩放被除掉了，只是 eps 变成了 eps/c²。`cluster/nanovllm-embnorm.sbatch` 逐行算两张表过完 norm（不乘 weight，两边一样）之后的相对距离：

- 每一行的缩放系数很均匀：0.8757 到 0.8785，标准差 5e-5。
- 只看方向（相当于 eps = 0）：中位数 0.19%，最大 0.25%，就是 bf16 舍入的大小。
- 带上 eps = 1e-6：中位数 0.23%，但 99.9 分位 2.9%，最大 12.1%；超过 1% 的有 1081 行，超过 5% 的 33 行。全是模长很小的行（target 的行均方最小 2.2e-8，低于 1e-5 的有 735 行），都在草稿词表之外；草稿词表里的 32000 行最大只有 0.29%。

所以直接换成 target 的表，常用 token 没有区别，一千来个冷门 token 上头看到的输入模长会差 1% 到 12%。要全词表一致，就得把系数补回去。

#### 把系数补回去，照样共享

`share_embeddings` 多认一种情况：头的表 = target 的表 × 同一个系数。`Eagle3Head.scale_of_copy` 先对整张表做最小二乘求出系数 c，再逐行检查 `‖own − c·target‖ ≤ 0.5% · ‖c·target‖`（bf16 每个元素的舍入最多是它自己的 0.4%；这个头实测行内的方向偏差最大 0.25%，行间的系数偏差最大 0.18%）。任何一行指向别处、或者缩放得和别的行不一样，就不算，头保留自己的表。认定之后头改用 target 的 `embed_tokens`，查表后把系数乘回去（`Eagle3Head.embed`：转 float32 乘 c 再转回原 dtype；在 bf16 里直接乘的话 c 自己先被舍入到 8 位），得到的就是头那张表本来的行，差别只剩 bf16 舍入。

两种做法比过：把 c 折进 `input_layernorm` 的 eps（改成 eps/c²，没有运行时开销），或者查表后乘回去（头每次 forward 多一次逐元素乘法）。选了后者：`RMSNorm.rms_forward` 是 `torch.compile` 过的，eps 是编进图里的常数，单给一个实例换 eps 会多出一套编译产物，recompile 的次数和上限都得重新在 GPU 上确认；而乘法作用在 (行数, 4096) 的张量上，行数最多几百，可以忽略。

CPU 测试（`tests/test_eagle3_head.py`，现在 14 个）：缩放拷贝（带 0.2% 的逐元素噪声、含一行全零）被认出来，系数对得上，`embed` 给回头原来的行；某一行多缩放了 2%、某一行转了 3% 的方向、噪声 3%、整张表取负，都不共享；`scale_of_copy` 的容差、分块、形状不符、target 全零。这部分的十四个变异都被抓到。GPU 测试改成：从 checkpoint 读出表，在 CPU 上判断它是拷贝、缩放拷贝还是别的，断言引擎的选择和系数与之一致。

#### A40 实测（作业 1744764，代码 8a8f7e4，22 分钟）：共享生效，多出 31 个 KV 块

这次作业落在另一台节点上：A40 的显存是 46068 MiB、功耗上限 250 W（前几次是 49140 MiB、300 W），所以块数和吞吐只在这次作业内部比，不和上面的 603 个块、1045.7 tok/s 比（这里的基线是 884.0 tok/s）。同一份代码建两次引擎，一次正常，一次把 `share_embeddings` 换成恒返回 False（头留着自己的表）：

| | 共享（查表后 × 0.876864） | 留自己的表 |
|---|---|---|
| KV 块 | 563 | 532 |
| 显存占用 | 38.45 GiB | 38.42 GiB |
| chat batch 32，k=3 | 1218.5 tok/s，接受率 0.397，532 步 | 1209.0 tok/s，0.397，532 步 |
| chat batch 1，k=3 | 61.4 tok/s，0.390，1800 步 | 61.6 tok/s，0.393，1793 步 |
| edit batch 32，k=4 | 952.9 tok/s，0.595，339 步 | 960.0 tok/s，0.594，340 步 |
| recompile 次数 | 18 | 18 |

- **判据过了**，系数和 CPU 上量的一样：`shared_embedding=True embed_scale=0.876864`。
- **多出 31 个块（+5.8%，7936 个 token 的位置）。** 省下的表是 1 244 659 712 字节，一个块 40 894 464 字节，相除是 30.4；两边的块数各自向下取整，差出来是 31。显存占用两边一样，省下的空间全给了 KV。
- **接受率没变。** 各草稿位的接受率，chat 是 0.62 / 0.37 / 0.20，edit 是 0.80 / 0.66 / 0.52 / 0.40，两边只有 chat batch 1 的第二位差 0.01；总接受率差在第三位小数，方向不一致。草稿并不是逐个相同的（batch 1 上 1800 步对 1793 步）：乘回来的行和头原来的行之间还差一个 bf16 舍入。
- **吞吐差在 ±0.8% 以内，方向不一致**（+0.8%、−0.3%、−0.7%）。chat batch 32 两边步数相同，共享的那次反而快 0.8%，所以这个量级是两次运行之间的波动，多出来的那次乘法量不出来。
- **输出。** T=0 下 chat batch 1 和 edit batch 32 逐 token 相同；chat batch 32 有 8/64 条不同，最早在第 0 条的第 457 个 token。形状和上面同步 / 异步那次一样（前 450 个 token 相同，之后分叉），原因按那一节的解释推断：草稿不同让 batch 的组成不同，接近平局的位置翻了；这次没有单独验证。batch 1 上组成变不了，草稿不同输出也相同。
- **编译。** 带头的每次运行都是 18 次 recompile（基线 11 次），共享与否一样。
- **GPU 测试。** eagle、async_eagle、eagle_acceptance 三个进程各 4 过 2 跳，其中的 embedding 测试在 CPU 上把 checkpoint 的表判成缩放拷贝，和引擎的选择、系数一致。上一次 `-k` 撞名带来的 17 个 error 没有了，进程之间显存回到 0 MiB。

这 31 个块是容量，不是速度：吞吐测试里 batch 最多 32、每条平均生成不到 500 个 token，用不满 KV，吞吐不变是预期的。并发更多、上下文更长、KV 先见底的时候才用得上，这一点没有测。

## 按代价选 k（2026-11-19）

`LLM(..., num_speculative_tokens=K, speculative_k_by_cost=True)`：不设阈值，每个 decode 步从 0 到 K 里挑每秒期望 token 最多的那个 k。

### 为什么阈值不够

接受率阈值问的是"这一位草稿被接受得够不够多"，该问的是"这一位多带来的 token 抵不抵得上它让这一步变长的时间"。同样 0.2 的接受率，batch 1 上多算几行几乎不要钱，值得提；batch 32 上要是正好让 target 的 GEMM 从一个 128 行的 tile 跨到两个，就不值得。EAGLE-3 头上这个差别量出来了：chat batch 32 上 K=6 + 阈值 0.3 自己落到了 k=2 和 k=1（1353.4 tok/s），而固定 k=3 是 1418.2、k=2 是 1396.7（作业 1733657、1734939，见上）。阈值只能按硬件、模型和 batch 一个个调；不如直接量出每个 k 的代价。

### 做法

- **目标**：每秒期望 token = (1 + a₁ + … + a_k) / T(k)。a_j 是已有的按位接受率：第 j 位被接受的前提是前 j−1 位都被接受，所以它们加起来就是一步期望接受的草稿数，再加上每步必有的那个 token。T(k) 是 k 个草稿时一步的实测时间。一个草稿值得提，当且仅当它的接受率高过它让一步变长的比例：接受率 5% 的位，抵得过让一步变长 4%，抵不过 6.7%（测试里就是这两个数）。
- **计时（`LLMEngine.time_decode_step`）**：每个 decode 步的结果回来时记一次时间，上一个回来的也是 decode 步的话，两次之差就是这一步的耗时，按（batch 大小，k）交给调度器。同步模式下这是整步的时间；异步模式下下一步已经排在 GPU 队列里，差值是这一步的 GPU 时间或 CPU 时间里长的那个，正是吞吐的瓶颈。prefill 之后的第一个 decode 步不记（差值里有 prefill）。
- **按 batch 档位分表**：档位用 CUDA graph 的尺寸（8、16、32、48……）：一个 batch 补到下一个 graph 尺寸去跑，GPU 时间就是那个尺寸的；8 条以下合成一档，这时一步基本就是把权重读一遍（A40 上 8B 的基线一步 batch 1 是 25.6 ms，batch 8 约 27 ms）。超过最大 graph 的 batch 走 eager，按自己的大小记。
- **估计**：每档每个 k 留最近 8 个时间（`STEP_TIME_WINDOW`），取低中位数：步时间的噪声几乎都是单向的（垃圾回收、缺页只会让一步变长），偶尔一次停顿不会让一个 k 看起来慢，大多数样本都变慢了才算。
- **先量再选**：一个 k 在当前档位的有效时间少于 2 个（`MIN_STEP_TIME_SAMPLES`），就先提它，从 K 往下（头几步提满 K，顺便把每一位的接受率量了）；全部量过之后才取最大值，平手取小的 k。超过 512 个 decode 步（`STEP_TIME_MAX_AGE`）的时间作废，那个 k 会被重新量：上下文变长、负载换了，步时间会跟着变，没被选中的 k 不会自己更新。
- **探测步保留**：选了 k 之后，k 以上那几位的接受率只有探测步（每 16 步一次提满 K）在量。按 batch 大小关草稿的规则照旧优先。和阈值、按序列 k 互斥（Config 里断言）。

探索的代价可以估：chat batch 32 用头、K=4 时，按上面量过的步时间和接受率，每秒期望 token 是 k=0 0.034、k=1 0.046（k=1 的时间没量过，按 35 ms 估）、k=2 0.050、k=3 0.053、k=4 0.047（每毫秒）；一个档位探索 10 步，比一直用 k=3 少出约 1.1 步的 token（k=0 两步就占一半），一次 chat batch 32 的运行约 530 步，0.2%。批尾的小档位也各要探索一次，但一共只有 8、16、32 三档。

### 测试

- **调度器（`tests/test_k_by_cost.py`，13 个）**：先量后选、从 K 往下；用头在 chat batch 32 上的实测接受率和步时间选出 k=3（阈值 0.3 选 2）；edit batch 1 上 0.6B 草稿模型的接受率选满 K；"接受率 5% 抵 4% 不抵 6.7%"；平手取小；低中位数挡住少数停顿、挡不住多数；窗口只留最近的；旧时间作废后重新量（逐步核对 k 的序列）；档位（1–8 一档，9–16、17–32……，超过 512 按自己）；探测步照旧；batch 大小规则优先；每个 q 都有 CUDA graph；引擎只给"前一个结果也是 decode"的步计时。
- **模拟器（`tests/engine_sim.py`，6 个新模式：n-gram、草稿模型、异步草稿模型、草稿模型 + batch 大小规则、头、异步头）**：假模型加了一个假 GPU 时钟（整数时间，一步排在上一步后面，读结果时引擎的时钟走到那一步结束），步时间随 batch 和 k 变，还有一个"跨过某个行数就跳一截"的 tile 效应，每个用例随机。检查三件事：引擎记下的每个时间正好是那一步的 batch、k 和假 GPU 时间，同步和异步都是，不多记也不漏记；每一步的 k 和模拟器自己按调度器的表算出来的一致（未量满的取最大，否则取每单位时间期望 token 最多的）；表里没有超龄的时间。输出照旧和参考逐 token 比对。
- **变异**：17 个（从小往大探索、量 1 次就选、不作废旧时间、作废差一、均值、最大值、期望不累加、平手取大、小 batch 不合档、探测被覆盖、步序号不涨、记错档、选错档、prefill 后不重置、异步不计时、k 差一、少捕 CUDA graph），17 个都被抓到。
- **GPU 测试**：新加 `draft_k_by_cost`（0.6B 给自己打草稿）、`eagle_k_by_cost`、`async_eagle_k_by_cost` 三个模式，贪心输出和参考逐 token 核对；步数够的话 k 会从 K 依次走到 0，每个 q 的 CUDA graph 都会用上。

### A40 实测（作业 1748113，2026-11-19，代码 2217aa6，60 分钟）

脚本 `cluster/nanovllm-kcost1-a40.sbatch`，全部对比在这一次作业里。基线 883.5 tok/s，和作业 1744764（46 GB、250 W 的那台）的 884.0 一样，推断是同一类节点，所以只和本次作业里的行比；作业末尾再跑的基线是 883.4，前后没有漂移。三个新的 GPU 测试模式都过了（`draft_k_by_cost` 3 过 3 跳，`eagle_k_by_cost`、`async_eagle_k_by_cost` 各 4 过 2 跳）。原始行（含每行的步时间表）在 `docs/benchmarks/qwen3-8b-a40-kcost.txt`。单位 tok/s，括号里是对本次基线的倍数。

| 负载，草稿 | batch | 基线 | 固定 k | 阈值 | 按代价 | 按代价时 k=0,1,2,… 的步数 |
|---|---|---|---|---|---|---|
| chat，头 | 32 | 883.5 | k=3 1216.0（×1.38），k=4 1158.3（×1.31） | 0.3：1157.7（×1.31） | **K=4 1235.2（×1.40）**，K=6 1210.8（×1.37） | 6, 9, 33, 435, 38 |
| chat，头，异步 | 32 | | k=3 1233.0（×1.40） | | **K=4 1259.9（×1.43）** | 8, 14, 42, 417, 40 |
| edit，头 | 32 | 582.7 | k=4 950.7（×1.63） | | K=6 935.7（×1.61） | 6, 6, 6, 9, 191, 74, 48 |
| edit，头 | 1 | 33.5 | k=6 96.0（×2.87） | | K=6 95.0（×2.84） | 4, 5, 4, 4, 4, 323, 475 |
| 混合，头 | 32 | 709.2 | k=3 968.8（×1.37） | | K=4 944.1（×1.33） | 6, 6, 9, 383, 121 |
| chat，0.6B 草稿模型 | 32 | 883.5 | | 0.2：1081.1（×1.22） | K=4 1061.2（×1.20） | 6, 9, 237, 213, 53 |
| chat，n-gram | 32 | 883.5 | | | K=4 860.3（×0.97） | 792, 26, 32, 74, 71 |

- **要解决的那一格解决了。** chat batch 32 用头：阈值 0.3 又落到 k=2 和 k=1（386 步、174 步），1157.7，和固定 k=4 一样慢；按代价 521 步里 435 步是 k=3，1235.2，比阈值快 6.7%，比最好的固定 k=3 还快 1.6%（每步 48.6 对 48.1 ms，每步出 59.97 对 58.44 个 token；多出来的这 1.6% 是哪些步贡献的，没有逐步的记录，拆不清）。加异步调度 1259.9（×1.43），比异步的固定 k=3 快 2.2%，是这台节点上 chat batch 32 目前最好的数。K=6 多两个要量的 k、探测步是 7 行（batch 32 档 69.5 ms 一步），比 K=4 慢 2%，和固定 k=3 差 0.4%。
- **其他格子差最好的固定 k 或阈值 1–2.6%，没有一格赢。** edit batch 32 −1.6%，edit batch 1 −1.0%，混合 batch 32 −2.5%，草稿模型 chat batch 32 比阈值 −1.8%。按代价选出的主力 k 大多是对的（edit batch 32 是 k=4、edit batch 1 在 5 和 6 之间、混合是 3），差在其余的步上。
- **原因一：不同时刻量的时间放在一起比。** 同一种步（chat、batch 32 档、k=0），头那行只在开头探索时量了两次，33.0 ms；n-gram 那行全程都在用 k=0，表里是 35.9 ms，差 9%：一次运行里同一种步的时间随上下文长度（和 batch 里是哪些请求）变。表里只有正在用的 k 和探测用的 K 是新的，其余的 k 停在它们被量的那一刻。chat 上头在 batch 32 档里 k=3 比次优的 k 好 8%，盖得过这点偏差；edit 和混合负载的 prompt 有两三千个 token，一步的时间变得更多，表就乱了：混合 batch 32 档里 k=2（57.9 ms）比 k=3（50.4 ms）还慢，edit batch 32 档里 k=3（68.7）比 k=4（67.3）还慢，这在同一时刻是不可能的（多一个草稿就多一次头的 forward 和 target 的 32 行）。
- **原因二：1–8 合成一档的假设在长上下文时不成立。** edit batch 32 的 8 档里 k=6 是 41.0 ms，比 k=4 的 47.4 还快：推测是 k=6 的样本来自批尾只剩一两条序列的时候、k=4 的来自还有七八条的时候（没有逐步的记录）。上下文两三千个 token 时注意力要按序列数读 KV，batch 1 和 batch 8 不再是"读一遍权重"的同一回事。设计时用来支持合档的数字（基线一步 batch 1 25.6 ms、batch 8 约 27 ms）是 chat 的短上下文。
- **原因三：探索和探测本身的代价。** edit batch 1 上 k=0–4 各被量了 4–5 次（运行超过 512 步，老时间作废后又量了一轮），batch 1 上 k=0 一步只出 1 个 token、k=6 出 3.9 个，按表里的步时间算，这 21 步比一直用最优的 k 少出约 20 个 token，占这行 3186 个的 0.6%，是那 1% 的大头。n-gram 在 chat 上 995 步里 792 步不出草稿，输了 2.6%：71 个 k=4 的步（探测加探索；batch 32 档一步 50.7 ms，k=0 是 35.9 ms）多花约 1 s，另有 132 个 k=1–3 的步：按表里的数，批尾的 16 档上 k=3（39.0 ms 出 1.28 个 token）比 k=0（32.4 ms 出 1 个）划算，实际赚没赚，这一行里拆不出来。两项各占这 2.6% 的多少也拆不开。探测这一项阈值模式也有（作业 232099 里 n-gram 加阈值是 ×0.99），不是按代价特有的。
- 每行的 recompile 数：头按代价 23（和阈值那行一样，都要预热 q=1..5），固定 k 18，基线 11，草稿模型两行都是 24，n-gram 按代价 14。

结论：`speculative_k_by_cost` 默认关。给头在 chat 上用（以及这类"次优的 k 比最优的差得多"的情况）是对的；接受率阈值在别处照样能用。要在 edit、混合负载上也追平固定 k，时间得能跨时刻比：下一步把步时间拆成"和 k 有关的部分 + 和这一步要读的 KV token 数成正比的部分"，在每档的窗口里用最小二乘拟合，比较时都换算到当前的 KV 量；小档按序列数分开或者也用同一个模型。这两项都在 CPU 上能测（假时钟里加一个随上下文涨的项）。

### 步时间随上下文变：按 KV 量拟合（2026-11-21）

作业 1748113 输掉的那几格，原因一和原因二都是"不同时刻、不同上下文长度下量的时间放在一起比"。一步 decode 要把 batch 里每条序列的 KV 读一遍：Qwen3-8B 每个 token 的 KV 是 144 KB（36 层 × 8 个 KV 头 × 128 × K 和 V × bf16），按 A40 的带宽约 0.25 µs；chat batch 32 两万个 KV token 就是 5 ms 上下，和同一种步 33.0 → 35.9 ms 的漂移对得上（这是估算，不是逐步量的）。所以不再把每个 k 的时间当常数，而是当成 KV 量的直线：

- **模型**：T_k(x) = c_k + s_k · x，x 是这一步各序列已缓存的 token 数之和（这一步要读的 KV）。引擎计时时从 `commit` 留下的每条序列的起点加出来；调度器选 k 时，用即将调度的那一批（running 队列的前 B 条）的已缓存 token 数之和，两边是同一时刻的同一个量，异步模式下都少算还在 GPU 上的那一步，偏差一致。
- **斜率**：只看每个 k 自己的时间随 x 怎么动（组内最小二乘：每个 k 一个截距，斜率共用）。只在一个 x 上量过的 k（探索的那两步）对斜率没有贡献，只定截距；动过的主要是正在用的 k（每步一个样本）和 K（探测步每 16 步一次，分布在几百步上），所以窗口从 8 加到 32，让正在用的 k 也有一段 x 的跨度。没有任何 k 动过，斜率为 0，退回原来的直接比较。
- **草稿模型的斜率随 k 涨**：0.6B 草稿模型每个草稿要再读一遍自己的 KV（28 层，每 token 112 KB，约 0.2 µs），所以 s_k = a + b·k；两个以上的 k 动过才能把 a、b 分开，只有一个动过就用共用斜率。EAGLE-3 头的 KV 只有一层、n-gram 没有 KV，斜率各 k 共用，不去拟合一个噪声大于信号的 b。
- **约束**：斜率夹在 0 和"每个样本 t/x 的最小值"之间（KV 不可能占掉一整步以上；越界只会是噪声或换了负载）；截距取 (t − s_k·x) 的低中位数，停顿只会让一步变长的理由不变。选 k 时把每条线换算到当前的 KV 量再比。
- **1–8 合档保留**：原因二推测是 batch 1 和 batch 8 读的 KV 差了好几倍，这部分现在在 x 里；剩下的每行计算在 8 行以下很小。推测，要 A40 复测确认。
- **开销**：每步在 Python 里拟合一次，K=4、每个 k 满 32 个样本时约 30 µs（容器 CPU 上量的），是 30 ms 一步的 0.1%。

**测试。** 单测新增 5 个：头在 chat 上 k=2 早期在 4000 个 KV token 时量、k=3 在长上下文量，不换算时 k=2 看起来便宜 11 ms 会被选中，换算到当前 20000 后选 k=3，拟合出的截距和斜率等于造数据用的那条线；草稿模型两个 k 动过时拟合出 a、b（0.25 + 0.2k µs），短上下文提满 4 个、20 万 KV token 时只提 2 个，只有一个 k 动过时退回共用斜率；同样的数据头和草稿模型拟合出不同的斜率（池化 vs 随 k 涨）；斜率的上下限；选 k 用的是前 B 条序列的 KV 量。引擎计时的单测加了 KV 量。模拟器：假时钟加了"每个 KV token"和"每个 KV token 每个草稿"两项，以及每隔几步一次的停顿（每个用例随机，可以为 0），新增两项检查：调度器问 k 时给的 batch 大小和 KV 量与当时的 running 队列一致；选出的 k 用 `Fraction` 精确重算（独立写的：对含截距哑变量的整个法方程做消元，而不是调度器的组内闭式解）是最优的（差在 1e-9 以内）。6 个按代价模式 × 60 个用例里，两参数拟合走了 125 次、共用斜率 215 次、无斜率 474 次，上限生效 136 次，有 131 次选择和不换算时不一样。变异 19 个，单测抓到 18 个（剩下那个是把窗口改回 8，调参常数）；只跑模拟器时，斜率的下限、上限、截距用中位数、头不拟合 b 这 4 个在 20 个用例下漏掉，在 CI 的默认 300 个用例下都抓到了。

#### A40 复测（作业 1770341，2026-12-05，代码 19b822c，63 分钟）

和作业 1748113 同样的格子（原始行在 `docs/benchmarks/qwen3-8b-a40-kcost2.txt`），这次是 300 W 的节点，基线比上次高 19%（1048.4 对 883.5 tok/s），所以只和同一个作业里的格子比。按代价选 k 相对最好的固定 k（或阈值）：

| 格子 | 1748113（按常数比） | 1770341（按 KV 直线比） |
|---|---|---|
| 头，chat batch 32，对 k=3 | +1.6% | −1.6%（K=6：−1.0%） |
| 头，chat batch 32，对阈值 0.3 | +6.7% | +3.0% |
| 头 + 异步，chat batch 32，对异步 k=3 | +2.2% | **+3.2%**（×1.41） |
| 头，edit batch 32，K=6 对 k=4 | −1.6% | −1.2% |
| 头，edit batch 1，K=6 对 k=6 | −1.0% | −1.1% |
| 头，mixed batch 32，对 k=3 | −2.5% | −1.4% |
| 0.6B 草稿模型，chat batch 32，对阈值 0.2 | −1.8% | **+0.7%** |
| n-gram，chat batch 32，对阈值 0.2 | — | −1.3%（两者都低于基线：0.96x / 0.97x） |

- **选得对了**：每一格里用得最多的 k 都是最好的那个固定 k（chat、mixed 是 k=3，468/535 和 452/524 步；edit batch 32 是 k=4，234/341；edit batch 1 是 k=6 和 k=5，584 + 238 / 844，两者在直线上差不到 1%）。上次输的那几格（mixed、草稿模型）差距缩小了一半以上或者翻过来了，说明"不同时刻的时间不可比"这个原因是对的，KV 直线把它去掉了。
- **剩下的 1–1.6% 是探索和探测的钱**：用 chat batch 32 拟合出的直线（10k KV token 处 k=0..4 一步 32.0 / 37.9 / 41.0 / 42.3 / 48.4 ms）和接受率算，不在 k=3 的那些步（k=0 6 步、k=1 6 步、k=2 15 步，每个桶先把每个 k 量两遍；k=4 40 步，多数是每 16 步一次的探测）按各自的每 token 速度比 k=3 少拿的 token，合起来约 330 ms，是 22.4 s 的 1.5%，和量到的 −1.6% 对得上。选择本身已经没有可挑的了；要追平固定 k，得让探索和探测更便宜（选择稳定后拉长探测间隔、小桶共用大桶的直线），这是下一步。异步时步与步重叠，探测步多出来的时间有一部分被藏住，所以按代价反而比固定 k=3 快 3.2%（它在 75 步上选了 k=2）。
- **默认值**：同步时仍比最好的固定 k 差 1–1.6%，但不用调参（固定 k 要按负载和 batch 大小挑：chat 上 k=4 比 k=3 慢 7.7%）；异步时是这一组里最快的。继续默认关，README 写清楚什么时候开。
- **斜率**：头在 batch 32 的桶里，chat 拟合出每个 KV token 0.48–0.54 µs，是按带宽估算（0.25 µs）的两倍，edit 和 mixed（上下文到 2–3 万 token）是 0.91–0.95 µs；batch 8 的桶里 0.8–1.2 µs。读 KV 显然到不了满带宽，小 batch 时分页 decode 注意力的并行度更低。这些直线只在量到的那一段 x 上可信：edit 的 k=0 截距外推到 7.5 ms，并不是 x = 0 时真的步时间，选 k 时只在当前的 x 上比，用不到外推。草稿模型的 a + b·k 在 batch 8 的桶里 b = +0.39 µs（随 k 涨，符合预期），在 16 和 32 的桶里 b 为负（−0.10、−0.05）：上下文到 1 万 token 左右时，0.6B 每个草稿再读一遍 KV 的那点时间（约 0.2 µs/token）还淹没在噪声里，这时的 b 只是拟合误差，选择不受影响（这两个桶里选的 k 和阈值一样是 k=3）。
- **n-gram 在 chat 上**：两种开关都救不回来（阈值 0.97x，按代价 0.96x）。按代价的直线上 k=0 和 k=3 只差 2%（接受率 0.17 / 0.09 / 0.05），测出的接受率一抖就翻，所以在 k=3、k=4 上花了 196 步；这一格本来就不该开 n-gram。
- GPU 测试：`draft_k_by_cost`、`eagle_k_by_cost`、`async_eagle_k_by_cost` 全过。

## n-gram 草稿搬到 GPU，给异步调度用（2026-12-03，第一步）

异步调度下，上一步每条序列接受了几个 token 只有 GPU 知道（`last_token_ids`，−1 补齐），CPU 上的 `NgramProposer` 看不到最新的 1 到 k+1 个 token，要么等上一步落地（vLLM 的做法，等于放弃异步），要么在 GPU 上查。所以到现在 n-gram 和异步调度是互斥的（`Config` 里的 assert），草稿模型版早就合并了。这一步先把查找本身搬到 GPU，结果和 CPU 提议器逐个相等；接进引擎是下一步。

- **`ngram_drafts(history, lengths, K, max_n)`**：每行一条序列。对 n = 1..max_n，列 c 匹配 = c 前面的 n 个 token 等于最后 n 个；每加一个 n 只多比一次（右移一位再比，和前面的结果取 AND），所有 n 一共 max_n 次比较/每 token。取有匹配的最大 n、其中最晚的 c；草稿是 `row[c + j mod (length − c)]`，即匹配之后的 token，碰到结尾就循环重复；没有匹配时 c = length − 1，重复最后一个 token。和 `NgramProposer` 的规则一样。右移补 −1，没有 token 等于它，所以 c ≥ n 不用单独判断。
- **`NgramHistory`**：每条被调度的序列在 GPU 上占一行。CPU 知道的 token 增量上传（每步只传新的，pinned + non_blocking）；上一步在 GPU 上接受的 token 按序列的 `inflight_row` 从那一步的输出里取出来，写在后面，没拿到的（−1）写进行尾多出的一列废列，所以没有布尔索引，全程不等 GPU。一步里没出现的序列（结束、被抢占、等在飞的那一步）先释放行，所以 max_num_seqs 行就够；回来时重新上传。查找只看到 batch 里最长序列可能到的长度（CPU 知道上界 len + num_inflight），代价跟着上下文走，不跟 max_model_len 走。
- **代价（估算，没量）**：batch 32、4000 token 上下文、max_n = 4，每步约 50 万次比较、几 MB 的读写，GPU 上是微秒级；eager 下 40 多次 kernel launch，几百 µs 的 CPU 时间，异步时和 GPU 上的上一步重叠，不够再放进 CUDA graph 或 `torch.compile`。要 A40 上量。

**测试。** 5 个单测在 CPU 上跑同一份张量代码：固定的例子；300 组随机序列（词表 1–6，大量重复和平局；行尾补 −1、0 或真 token，验证长度之外的列从来不读）；最长匹配优先、再取最晚；120 步模拟异步引擎（4 行给 6 条序列轮流用，在飞那一步的输出行乱序，还混了一行别的序列的），每步草稿都等于 CPU 提议器在"CPU 上的 token + 在飞的 token"上的结果，行里的内容和空闲行的账也对；不带在飞 token 时只增量上传。变异 20 个全部抓到（原来有两处边界判断是多余的，被变异暴露出来后删掉了）。

### 第二步：接进引擎（2026-12-05）

- **去掉互斥**：`Config` 不再拒绝 `async_scheduling` + n-gram。异步时调度器不建 `NgramProposer`，只定每条序列几个草稿（`num_scheduled_tokens`），草稿由 model runner 在 GPU 上填。同步模式不变，仍在 CPU 上查。
- **布局**：异步 n-gram 的 decode 输入走草稿模型版的那套（`prepare_decode_with_draft_model`）：序列长度、位置、slot、最新 token 都在 GPU 上从在飞那一步的输出算，草稿模型的追赶输入跳过，改为记下"在飞那一步的输出 + 每条序列在其中的行"。各种 k（自适应、按代价、每条序列不同 k 的 pad / varlen）都复用那套布局的 `write_index`。
- **填草稿**（`ModelRunner.propose_ngram`）：rank 0 用 `NgramHistory.drafts` 查出 (B, k) 的草稿，写进 `input_ids[write_index]`；某条序列草稿少时，多出的写进它的空行或废行，和草稿模型一样。TP > 1 时 worker 进程只拿到序列最后几个 token（`Sequence.__getstate__`），所以只在 rank 0 查，再 `broadcast`，和草稿模型的草稿一样，不用限制 TP = 1。
- **显存**：`NgramHistory` 在 rank 0 上、KV cache 分配之前建，max_num_seqs × (max_model_len + 1 + K) 个 int32（512 × 4101 约 8 MB），KV cache 按剩下的算。

**测试。** 模拟器加了 6 个异步 n-gram 模式（k=1、k=4、按 batch 大小关、接受率阈值、每条序列不同 k、按代价），每步检查：调度器没在 CPU 上提议；草稿 = 一个独立的 `NgramProposer` 在"CPU 上的 token + 在飞的 token"上的结果（草稿少的序列取前几个）；位置、slot、KV 读写、拒绝采样和原来一样逐一核对；输出等于参考答案。CI 默认 300 个用例，6 个模式全过。另加两个单测：一个跑完整的异步引擎模拟，确认草稿确实在 GPU 路径上查、被接受、行都还回去；一个直接调 `decode_logits`，确认模型拿到的输入是"在飞的最新 token + 全部 token 上的草稿"。接线的 8 个变异（不传在飞 token、草稿写到 `token_index`、走 CPU 布局、k 用 K、`decode_logits` 不填草稿、调度器照样在 CPU 上提议、草稿错一位等）全部抓到；第一个单测补上之前，"`decode_logits` 不填草稿"这个漏掉了，因为模拟器自己替 `decode_logits` 调草稿。

**还要 A40 量**：异步 + n-gram 对同步 n-gram 快多少；GPU 上查找本身的开销（eager 下 40 多次 kernel launch，和上一步重叠）；以及 n-gram 在 chat 上接受率低、本来就靠开关关掉的场景下，异步能不能把开关的探测步变便宜。

### A40 实测（作业 1772843，2026-12-07，代码 e1ecb53，48 分钟）

原始数据在 `docs/benchmarks/qwen3-8b-a40-kcost3.txt`。Qwen3-8B，n-gram k=4（chat 上加阈值 0.2 的开关），同步和异步各跑一次：

| 格子 | 同步 | 异步 | 异步对同步 |
|---|---|---|---|
| edit batch 1，基线 | 38.2 | 38.9 | +1.8% |
| edit batch 1，n-gram k=4 | 112.5（×2.95） | 114.7 | +2.0% |
| edit batch 32，基线 | 662.3 | — | |
| edit batch 32，n-gram k=4 | 1003.1（×1.51） | 945.0 | **−5.8%** |
| chat batch 32，n-gram 阈值 0.2 | 1016.0（×0.97） | 1035.7（×0.99） | +1.9% |

- **正确性**：GPU 上的 n-gram 和异步测试 26 个过、1 个挂；挂的是测试自己的设备问题（`test_ngram_gpu` 的 decode 一步测试把 `NgramHistory` 建在 CPU 上，runner 的 token 在 GPU 上），已改成跟着 CUDA 走。两边接受率和步数一样（edit batch 32 都是 0.523、406 步；batch 1 都是 0.543），和 CPU 上"异步时每个草稿都等于同步提议器的"那组测试对得上。之后在集群上逐条比了 T=0 的输出（每格 64 条，batch 1 是 8 条）：batch 1 的同步和异步一个 token 都不差（n-gram 和基线都是）；batch 32 上 edit n-gram 只有 1 条不同，第 473 个 token 才分开，头 k=3 有 16 条，最早在第 428 个；chat 上加阈值开关的 n-gram 64 条都不同，最早第 35 个，因为同步和异步每步选的 k 不一样。对照：基线和再跑一遍的基线完全一样；基线和任何一种投机（头、n-gram）都是 64 条全不同，而且都从第 34–35 个 token 开始（中位数 102），Triton 和 torch 拒绝采样核之间、batch 1 按代价和固定 k 之间则完全一样。所以这是 bf16 下结果随 batch 形状变（矩阵乘法按 M 选不同的 kernel，近乎打平的 token 会翻），不是接受错了草稿；同样的形状就同样的输出。
- **edit batch 32 慢了**：同样 406 步，异步多用 1.53 s，每步多 3.8 ms（61.0 → 64.7 ms）。这个作业没量 edit batch 32 的异步基线，分不清是异步本身在这一格吃亏，还是 n-gram 那条路径的开销；查找本身解释不了（见下）。下次加 `edit32_async_base` 和这一格的 `--profile`。
- **查找本身**：`ngram_drafts`（k=4、max_n=4）每次 0.63–0.76 ms，batch 1 到 32、长度 1000 到 4000 都差不多；两个 CUDA event 之间的 GPU 时间和 CPU 墙钟时间几乎一样，说明 GPU 一直在等 CPU 发 kernel：一次查找约 30 个小 kernel，eager 下全是 Python 和 launch 的开销，GPU 上真正的计算可以忽略。异步时这段 CPU 时间应该和上一步的 GPU 重叠；要省，就把它放进 CUDA graph 或 `torch.compile`。
- **结论**：batch 1 和 chat 上异步 n-gram 各赚 2%，edit batch 32 亏 5.8%，默认值不变（异步默认关）。

### 异步基线和 profile（作业 1810925，2026-12-23，代码 101eb30）

edit batch 32，同一场作业，按 sync / async 成对跑：

| 格子 | 同步 | 异步 | 异步对同步 |
|---|---|---|---|
| 基线，64 个请求（两批） | 640.5 | 621.1 | −3.0% |
| n-gram k=4，64 个请求 | 849.1（×1.33） | 797.5 | **−6.1%** |
| n-gram k=4，32 个请求（一批，profile 之后计时） | 920.5 | 925.5 | +0.5% |

- **不是 n-gram 的事**：不投机的异步基线也慢 3.0%。两边步数、接受率一模一样（406 步、0.527）。
- **只有一批时不慢**：同样的 32 个 prompt 跑一批，异步反而快 0.5%。
- **profile（一批 32 条）里慢的是 prefill**：同样的 kernel、调用次数相同（decode 注意力差 0.6%），异步时 prefill 那几个每次都慢 40–50%：prefill 的 GEMM（972 次）3.01 → 4.29 ms，prefill 注意力（flash varlen，72 次）1.46 → 2.11 ms，RMSNorm 311 → 472 µs，SiLU 0.99 → 1.49 ms。decode 的 GEMM 几乎不变（579 → 586 µs、222 → 224 µs），decode 注意力慢 14%（619 → 704 µs）。CPU 侧：同步时 97% 的时间在 `cudaMemcpyAsync` 里等 GPU，异步时 94% 在 `cudaEventSynchronize` 里等，都是 GPU 在忙；异步时多出 2.2 万次 kernel launch，是 GPU 上的 n-gram 查找（eager），但它们不在慢的那几行里。
- **推断（没坐实）**：算力受限的 kernel 变慢、读显存为主的不变，像是 GPU 降了频（功耗或温度），不像是多做了事或 CPU 拖后腿。每对里异步都是后跑的那个。作业只在每次跑完后记一次温度、频率和功耗（跑完是空闲的读数），看不出跑的过程中是否降频。
- **下一步**：下个作业里 sync / async 的顺序交替，跑的时候每秒采一次 SM 频率和功耗；如果坐实是降频，这一格的结论就是"异步没有输"，不需要改代码。

## 按代价选 k：选择稳定后拉长探测间隔（2026-12-07）

作业 1770341 里同步模式按代价比最好的固定 k 慢 1–1.6%，按拟合的直线算，大约一半是探测步：chat batch 32 上 40 个 k=4 的步多数是每 16 步一次的探测，约占 0.65%。按代价选 k 时，探测量的是 k 以上那几位的接受率和 K 的步时间；选择定下来以后，大多数探测量完什么也不改。

- **做法**：按代价时，每次探测之后间隔翻倍（16 → 32 → 64，上限 `PROBE_INTERVAL_MAX` = 64）。只要某一步调度出的选择和上一步不同，间隔就回到 `PROBE_INTERVAL`。选择变化的原因可能是换了档、上下文涨过两条直线的交点、探测改变了接受率，或者旧时间作废后重新量。只有真正调度出去的步才算：选了 k 却一条序列都没排上的那一次不算（异步时序列都在等在飞的那一步）。阈值模式和按序列 k 的探测间隔不变。
- **为什么上限是 64**：K 的步时间只靠探测更新。在 `STEP_TIME_MAX_AGE` = 512 步里，每 64 步一次还能留下 8 个样本，K 的直线仍然覆盖一段 x。代价是 k 以上几位的接受率更新慢了 4 倍。选择一变间隔就回到 16，能补回一部分；但如果换了负载、只是 k 以上的位变好了（比如 chat 换成 edit），要等到下一次探测才会发现，最慢 64 步。
- **估计（没量）**：探测步减到约 1/4，chat batch 32 同步模式下那 0.65% 能省下一半到四分之三。剩下的是探索（每个档里每个 k 先量两遍，约 0.7%），这次没动。`bench_spec.py --probe-interval-max 16` 就是原来的行为，可以在同一个作业里对照。
- **测试**：单测 `test_probes_back_off_while_the_choice_stays_and_start_over_when_it_moves`：k=2 稳定时，探测落在第 2、7、16、25 步（间隔 2、4、8、8）；接受率变了、改选 k=3 之后，间隔回到 2 再翻倍；阈值模式的间隔不变。原来的探测单测把上限设成和起点一样。模拟器的 7 个按代价模式各自独立复刻这个间隔（每次探测翻倍、有上限、新选择回到起点），`PROBE_INTERVAL_MAX` 在 1–40 里随机，有时比 `PROBE_INTERVAL` 还小；每种 300 个用例全过。100 个种子里翻倍 1371 次、回到起点 1009 次、停在上限 500 步。变异 13 个全部抓到：不退避、上限低于起点时用上限、没有上限、翻倍写成加倍、从不回到起点、每步都回到起点、不记上一个选择、不标记按代价选的步、阈值模式也退避、被 batch 大小规则清零的探测也翻倍、选 k 的步也翻倍、没排上的选择也算（只有模拟器抓到）、回到起点只退一级。

### A40 实测（作业 1772843，2026-12-07，代码 e1ecb53）

每个按代价的格子跑两遍：`--probe-interval-max 16`（不退避，等于作业 1770341）和默认的 64。基线 1050.9 tok/s，最后再跑一遍 1039.6。

| 格子 | 固定 k=3 | 每 16 步探测 | 退避到 64 | 退避对不退避 |
|---|---|---|---|---|
| 头，chat batch 32，同步 | 1370.4 | 1401.0（+2.2%；k_steps 6,6,27,435,47） | 1326.8（55,6,12,460,24） | **−5.3%** |
| 头，chat batch 32，异步 | 1418.6 | 1431.9（+0.9%；9,9,66,403,39） | 1413.2（9,9,84,406,27） | −1.3% |
| 头，mixed batch 32，同步 | 1020.0 | 1010.4（−0.9%；6,6,6,466,40） | 1025.4（6,6,6,463,35） | +1.5% |

- **退避做到了它该做的**：k=4 的步（大多是探测）从 47 / 39 / 40 降到 24 / 27 / 35。
- **但 chat 同步多跑了 49 步 k=0**（55 对 6；6 步是每个桶开头各量两遍）。batch ≤ 8 那个桶的 k=0 留了 32 个样本（窗口上限），另两个桶各 2 个，所以至少 30 步在一批快跑完、只剩几条序列的时候。这个桶里 k=0 一步 26.8 ms、k=3 一步 34.5 ms，按全程的接受率（0.60 / 0.36 / 0.19）k=3 每条序列一步出 2.15 个 token，只有前三位的接受率加起来掉到 0.29 以下 k=0 才会赢，所以当时量到的接受率一定掉下去过。k=0 时没有任何一位在被量，只有探测能把它拉回来，一次探测只有几条序列的样本（窗口 64 个），退避又把探测间隔拉到 32、64 步，于是一直停在 k=0。按每步约 10.7 ms 的损失算（26.8 − 34.5 / 2.15），这 49 步约 0.53 s，占 −5.3% 里的一半左右。
- **剩下的一半算噪声**：同一格两次作业之间差得不少：固定 k=3 在作业 1770341 是 1417.2，这次 1370.4（−3.3%），基线却几乎一样（1046.1 / 1050.9）。另两对（异步 −1.3%、mixed +1.5%）也在这个范围里。
- **CPU 回放复现不出来**：用这一行自己的直线回放（`bench_k_replay.py`；batch ≤ 8 的桶里 k=1 的时间到最后都过期了，行里写成 `k1=-`，回放原来会把后面的 k 错位，现在取两边 k 的中间），退避比不退避还快 0.6%，一步 k=0 都没多跑；用不退避那一行的直线也是 +0.35%。回放里每一位的接受率是固定的、所有序列一样，不会掉下去，所以上面的原因是推断，没有坐实。

### 选 k=0 时不退避（2026-12-22）

- **改法**：只有当前选择是 k ≥ 1 时，探测之后才把间隔翻倍；选 k=0 时探测间隔保持 `PROBE_INTERVAL`（16 步）。理由不依赖上面的推断：退避的前提是"探测只量选择以上那几位，选中的几位每步都在量"，k=0 时这个前提不成立，没有一位在被量；而且 k=0 选错的代价是整个加速。代价：k=0 本来就对的时候（chat 上的 n-gram）探测回到作业 1770341 的频率。
- **测试**：单测 `test_no_backing_off_while_no_draft_is_chosen`（k=0 时探测一直每 2 步一次，接受率回来、改选 k=2 之后又按 2、4、8 退避）；模拟器里独立复刻的探测间隔也改成 k=0 时不翻倍，把这条规则去掉模拟器会报错。
- **逐步记录**：`bench_spec.py --save-outputs X.json` 现在同时写 `X.k_trace.json`（`Scheduler.k_trace`）：每个 decode 步的序号、batch 大小、k、是否探测、是否按代价选、选的时候用的各位接受率，以及每个记下的步时间（序号、batch、k、KV token 数、ms）。排队中的作业 1809659 开跑时取 main，会带上这条规则和记录，chat batch 32 按代价对固定 k=3 那一格可以逐步看批尾发生了什么。单测 `test_the_trace_logs_every_choice_with_its_rates_and_every_time`，7 个变异抓到 7 个。

### A40 实测（作业 1810925，2026-12-23，代码 101eb30）

头，chat batch 32，同一场：固定 k=3 1280.4，按代价 1280.2，**打平**（作业 1809659 −1.0%，作业 1772843 退避时 −5.3%）。基线 1012.6，最后再跑一遍 1013.3。

- **k=0 只剩 2 步**（作业 1772843 是 55 步）：逐步记录里 512 步，k=3 490 步，k=4 14 步，k=1 4 步、k=2 2 步、k=0 2 步，都在开头量每个 k 的那几步和一次接受率掉下去的地方。
- **退避照常**：k=4 的探测在 k=3 稳定时按 16 → 32 → 64 步拉开（k 的段落：`3x16 4x1 3x32 4x1 3x64 4x1 …`），中间一次选择变了（`1x1`）又从 16 开始。9 次探测，503 步按代价选。
- **步时间**：batch > 8 时 k=3 平均 46.1 ms、k=4 57.1 ms、k=0 29.0 ms（各 479、12、2 步）。
- T=0 下按代价和固定 k=3 的 64 条输出全不同（第 35 个 token 起，中位数 102），基线和任一种投机也是（第 34 个起）：每步的 k 不一样，batch 形状就不一样，bf16 的结果跟着变；基线和再跑一遍的基线一个 token 不差。

## 按代价选 k：接近打平时多提草稿，容差随 batch 缩小（2026-12-13）

上一节留下 edit batch 1 的差距，原计划是"过期的 k 如果离最好的很远就不再重量"。先拆账，发现这一项只值零点几个点，大头在别处。

- **重跑和拆账**（回放，edit batch 1 头 K=6，40 个种子。12-11 那张表里这一行只用了 10 个种子，噪声大，这里以 40 个种子为准）：
  - 相对最好的固定 k（k=6）：探测 16 是 −1.27%，探测退避是 −1.58%，再加借用不变（只有一个桶）。
  - `bench_k_replay.py --decompose` 把调度器里的接受率换成真值，差距只剩 −0.55%。
  - 让步时间永不过期，只省 0.2 个点左右。
- **原因**：第 j 位只在提出它的步里被量。
  - 选中的位每步都有样本。选中之外的位只靠探测步量，batch 1 时一次探测只带回一个样本。
  - edit 上第 6 位的接受率是 0.18，按步时间直线，它值得提的门槛约 0.15；64 个样本的窗口，估计的标准差约 0.05。所以几次连续拒绝就会把估计拉到门槛以下，第 6 位被去掉。
  - 去掉以后，要等某次探测里它被接受，估计才回到门槛以上。平均要 5–6 次探测，每次间隔 16–64 步。这段时间跑的是 k=5，每步慢 0.7–1.4%。
  - 回放里 k=5 的步数比 k=6 还多（507 对 267）。探测退避在这里反而更差（−1.58% 对 −1.27%）：选择不变时探测间隔拉长，卡得更久。
  - batch 32 时一次探测带回 32 个样本，一两次探测就恢复，所以只有小 batch 有这个问题。
- **试过、没用的**（回放，各行相对最好的固定 k）：
  - 乐观估计：选中之外的位加一到两个标准差，或者所有位都加 0.5 到一个标准差。edit b1（10 个种子）从 −2.2% 到 −1.3% 至 −1.7%，但 chat batch 32 的 n-gram 从 −1.50% 掉到 −1.8% 至 −4.5%。
  - 没被提出的位，按间隔衰减它的样本数（半衰期 16、64、256 步）：各行有好有坏，不稳定。
  - 不随 batch 变的固定容差（0.5%、1%、2%）：edit b1 最好到 −0.6%，但 n-gram 掉 0.05–0.45 个点，2% 时 edit batch 32 也掉 0.23 个点。
  - 容差按 batch 缩放但取得更大：4% / batch 时 chat batch 1（K=4）是 −0.76%，比 2% / batch 的 −0.51% 差；8% / batch 时 chat batch 1 掉到 −3.7%（K=4）和 −5.4%（K=6）。
- **做法（`MORE_DRAFTS_MARGIN = 0.02`）**：
  - 算出每个 k 的期望 token/秒后，在比最好的低不超过 2% / batch 大小的那些 k 里，选草稿最多的。batch 1 是 2%，batch 8 是 0.25%，batch 32 是 0.06%。
  - 理由：容差内多提的那一位，代价最多是这点速率，换来的是它每步都被量到，不会因为一阵拒绝就被去掉、卡住几百步。batch 越大，一次探测带回的样本越多，容差就越小。
  - 完全打平时也改成多提草稿（原来是少提）。
- **回放结果**（相对最好的固定 k。batch 32 各行 10 个种子，batch 1 各行 40 个种子。后两列是在默认做法上再换真接受率、再让步时间不过期，用来看还剩什么）：

| 行 | 退避 + 借用 | + 容差（默认） | 真接受率 | 步时间不过期 |
|---|---|---|---|---|
| edit b1 头 K=6 | −1.58% | **−0.60%** | −0.55% | −0.36% |
| chat b1 头 K=4 | −0.80% | **−0.51%** | −0.28% | −0.35% |
| chat b1 头 K=6 | −0.75% | **−0.60%** | −0.49% | −0.37% |
| chat b32 头 K=4 | −0.39% | −0.39% | −0.39% | −0.39% |
| chat b32 头 K=6 | −1.15% | −1.15% | −1.15% | −1.15% |
| chat b32 0.6B 草稿模型 | −0.49% | −0.46% | −0.43% | −0.46% |
| chat b32 n-gram | −1.50% | −1.52% | −1.61% | −1.21% |
| 混合 b32 头 | −0.65% | −0.65% | −0.65% | −0.65% |
| edit b32 头 K=6 | −1.00% | −0.87% | −0.98% | −0.87% |

  - edit b1 的 k 分布：k=5 从 507 步降到 145 步，k=6 从 267 步升到 660 步。剩下的 0.6 个点几乎都是把每个 k 量两遍（k=0..4 各 4 步），和换真接受率的 −0.55% 差不多。
  - chat b1 两行用的是 chat batch 32 那一行里 8 号桶的直线和整体接受率，真实 batch 1 的接受率会不同，只看相对差别。
  - batch 32 各行在 ±0.15 个点内，属于回放的噪声。
- **和 A40 的关系**：A40 上 edit b1（作业 1770341，探测 16）选 k=5 的只有 238 步（回放里是 505 步），差距 −1.1%（回放 −1.27%）。A40 上卡住的程度比回放轻，所以真实收益可能小于回放里的 1 个点。等笔记本能连上集群，下一次 A40 作业同时量探测退避、借用和这个容差。
- **测试**：
  - 单测（`tests/test_k_by_cost.py`）：同一组直线，batch 1、2、4、8 分别选 2、1、0、0 个草稿（各自的容差是 2%、1%、0.5%、0.25%），走一步调度也提 2 个；容差设成 0 时选最好的那个；完全打平时选多的。原来"打平时少提"的那条测试换成这条。
  - 模拟器（`tests/engine_sim.py`）的独立核对改成：选中的 k 必须是精确算术下、在容差内的 k 里最大的那个；容差在 0、默认值、0 到 0.5 之间随机取。按代价的模式 300 个随机用例全过。
  - 变异 10 个全部抓到：容差不除以 batch、乘以 batch、加在最好的上面、去掉容差、容差内取最少的、严格小于、只看下一个 k、容差改成 1% 或 3%、按桶大小而不是 batch 大小。其中 4 个关键的（不除以 batch、加在上面、去掉容差、取最少）单靠模拟器也能抓到。

## 按代价选 k：过期的步时间留着当估计，只重量可能胜出的 k（2026-12-17）

上一节说 edit batch 1 剩下的 0.6 个点是"把每个 k 量两遍"。细看分两块：一开始每个 k 都得量一次，这在长时间运行的服务里会被摊薄；但样本超过 `STEP_TIME_MAX_AGE`（512 步）就作废，作废的 k 要从 K 往下重新量一遍，这一块每 512 步都要付一次，长跑里不会消失。edit batch 1 上 k=0..3 比 k=6 慢 12–65%（k=0 一步只出 1 个 token，k=6 出 3.9 个），每次重量它们各两步就是这一块的大头。

- **做法**：
  - 样本过期时不再扔掉，挪进这个桶、这个 k 的"旧样本"（`stale_step_times`，同样最多留 `STEP_TIME_WINDOW` 个，最新的留下）。
  - 新样本不够 `MIN_STEP_TIME_SAMPLES` 个、但新旧加起来够的 k，用新旧样本一起拟合的直线代替它。从没量过的 k 照旧：有别的桶可借就借，没有就从大到小量。
  - 用旧直线算出的速率如果离最好的不到 `RETIME_MARGIN`（2%），就先把它重量一遍（多个时先量大的），其余照常按容差选。离得远的 k 就一直用旧直线，不再重量。
  - 旧直线不做缩放：K 每次探测都量，选中的 k 每步都量，所以只有离最好的很远的 k 在用旧样本。它们的时间要变得比这段差距还多，才会改变选择。
  - `KEEP_STALE_STEP_TIMES = False` 是原来的行为，`bench_spec.py --no-stale-times` 可以在同一个作业里对照。
- **回放结果**（相对最好的固定 k；参数见下；"步时间不过期"是在新默认上把 `STEP_TIME_MAX_AGE` 设成无穷大，可以看作这一项的上限）：

| 行 | 12-13 的默认 | + 旧样本（新默认） | 步时间不过期 | 真接受率 |
|---|---|---|---|---|
| edit b1 头 K=6，8 个请求 | −0.60% | **−0.35%** | −0.36% | −0.29% |
| edit b1 头 K=6，32 个请求 | −0.43% | **−0.17%** | −0.17% | −0.06% |
| chat b1 头 K=4，8 个请求 | −0.51% | **−0.36%** | −0.35% | −0.14% |
| chat b1 头 K=4，32 个请求 | −0.35% | **−0.13%** | −0.11% | −0.09% |
| chat b1 头 K=6，8 个请求 | −0.60% | **−0.41%** | −0.37% | −0.27% |
| chat b32 n-gram | −1.52% | **−1.29%** | −1.21% | −1.60% |
| chat b32 头 K=4 / K=6、0.6B 草稿模型、混合 b32、edit b32 | 不变 | 不变 | 不变 | — |

  - edit batch 1 长跑（32 个请求）的 k 分布：k=0..3 从各 14 步降到各 2 步，也就是只剩开头那一次。
  - batch 32 的行一次跑不到几次过期（一共五六百步），所以不变；n-gram 那一行跑了近 1000 步，有过期，省了 0.23 个点。
  - 容差在回放里试过 2%、5%、10%：2% 在各行都和"步时间不过期"差不到 0.1 个点；5% 和 10% 在 edit batch 1 上有时好零点零几个点，但在 n-gram（−1.45% / −1.54%）和 chat batch 1 K=6（−0.47% / −0.50%）上明显更差，所以取 2%。
  - 回放参数（`bench_k_replay.py docs/benchmarks/qwen3-8b-a40-kcost2.txt <行名> --decompose ...`）：chat b32 各行 `--seeds 10`；混合 `--prompt-tokens 520 --early-stop 0.25 --seeds 10`；edit b32 `--prompt-tokens 850 --early-stop 0.5 --seeds 10`；edit b1 `edit1_eagle_cost6 --batch-size 1 --num-prompts 8 --prompt-tokens 2000 --early-stop 0.5 --seeds 40`（长跑改成 `--num-prompts 32 --seeds 10`）；chat b1 用 `chat32_eagle_cost` / `chat32_eagle_cost6` 加 `--batch-size 1 --num-prompts 8 --seeds 40`（长跑 32 个请求、10 个种子）。12-13 那张表用的也是这组参数，当时没写下来。
- **测试**：
  - 单测（`tests/test_k_by_cost.py`）：
    - 过期后，离最好的远的 k 不再重量（k=4 一直选下去）；k=3 只差 1.1% 时会被重量一次；关掉开关就回到"从 K 往下全部重量"。原来那条"旧时间都要重量"的测试换成这条。
    - 两次过期后，旧样本按顺序只留最新的 `STEP_TIME_WINDOW` 个。
    - 有旧样本的 k 用自己的旧直线，不去借别的桶；关掉开关、旧样本没了，才借。
    - 另外三条见下面的变异检查。
  - 模拟器（`tests/engine_sim.py`）的独立核对加上：新样本都在 512 步内、旧样本都更早、按时间顺序、不超过窗口、关掉开关时没有旧样本、每个样本都是引擎为这个 k 真记下的那一条；选择按精确算术重算：有从没量过的 k 时选最大的那个，否则旧样本上的 k 在 `RETIME_MARGIN` 内的选最大的那个，否则按容差。`RETIME_MARGIN` 在 0、2%、0–50% 随机、100% 里取，开关 75% 开着。按代价的 7 种模式各 60 个用例全过。
  - 变异检查 15 个：过期的 k 全部重量、全不重量、先量最少的、容差加在最好的上面、计数不算新样本、直线忽略旧样本、过期时直接扔掉、开关不起作用、旧样本不限窗口、旧样本留最早的、旧样本上的 k 仍当作没量过、出借的桶不清理过期样本，这 12 个一开始就被单测或模拟器抓到。漏掉的 3 个是重量容差也除以 batch、旧样本上的 k 的直线只用旧样本、容差按新样本里最好的那个算；各补了一条单测（batch 4 时 1.5% 的差距照样重量；新旧样本一起取低中位数；最好的是旧样本上的 k 时，离它远的不重量），现在 15 个全抓到。

## 按代价选 k：CPU 上回放，以及小桶借用别的桶的直线（2026-12-11）

A40 一次作业一个多小时，排队和 ssh 还常常不通，探索和探测的这些小改动每次差零点几个百分点，等 GPU 量太慢。于是先做一个回放工具，在 CPU 上估算。

- **回放（`bench_k_replay.py`）**：用真的 `Scheduler`，步时间取 A40 某一行记下的 step_ms 直线（桶 b、k 个草稿、x 个 KV token 的一步是 c_k + s·x，加 1% 噪声），接受率取那一行的 acc_pos（累积值：第 j 位被接受的前提是前面都被接受）。负载和 bench_spec 一样：64 个请求，每次 32 个。同一个种子下请求和草稿结果都相同：每个请求每个位置上"连续能被接受几个草稿"只抽一次，所以两种做法的差别只来自它们选的 k。同时跑固定 k、1770341 时的按代价（每 16 步探测一次，每个桶自己把每个 k 都量一遍）、加探测退避、再加借用，以及一个 oracle（知道真实直线和接受率，不量时间、不探测）。
- **和 A40 对得上多少**：按代价比最好的固定 k 差多少，回放里 chat batch 32 头 K=4 是 −1.15%（A40 −1.6%），混合 −1.5%（A40 −1.4%），edit batch 32 −1.4%（A40 −1.2%）。K=6 的两行回放偏悲观：chat −3.1%（A40 −1.0%），edit batch 1 −2.7%（A40 −1.1%）。绝对吞吐比 A40 高约 6%：直线是低中位数，没有 prefill 和停顿。所以回放只用来比较几种做法的相对差别。
- **先拆账**（8 个种子，相对 oracle）：chat batch 32 上，把除最大桶以外的桶预先填上真实直线（等于借用完美无误），差距从 −0.69% 缩到 −0.39%；所有桶都预先填上，缩到 −0.18%。所以剩下的钱一部分花在 batch 收尾时经过的 16、8 两个小桶上：它们每个 k 都要自己再量两遍，而这时 acceptance 早就量好了，大桶的直线也在。
- **做法（`BORROW_STEP_TIMES`，默认开）**：一个桶里有 k 没量够（少于 `MIN_STEP_TIME_SAMPLES` 次），而另一个桶每个 k 都量够了，并且样本还没过期，就从最近的那个桶借直线（两个一样近时借大的）。借来的直线要乘一个比例：本桶量得最多的那个 k（一样多时取大的）在当前 x 上的时间，除以出借桶同一个 k 的时间；本桶一次都没量过时比例是 1。本桶量够了的 k 用自己的直线。第一步直接按借来的直线选 k，本桶只量它选中的 k，再加上探测步量的 K，不再从 K 往下每个 k 量两遍。找不到出借的桶（只有一个桶，比如 batch 1；或者所有样本都过期了）时行为不变。
- **回放结果**（10 个种子，相对最好的固定 k；"探测 16"是作业 1770341 的做法）：

| 行 | 探测 16 | 探测退避 | 退避 + 借用 | oracle |
|---|---|---|---|---|
| chat b32 头 K=4 | −1.15% | −0.74% | −0.39% | 0 |
| chat b32 头 K=6 | −3.06% | −1.54% | −1.15% | 0 |
| chat b32 0.6B 草稿模型 | −0.90% | −0.57% | −0.49% | −0.04% |
| chat b32 n-gram | −2.65% | −1.62% | −1.50% | −0.15% |
| 混合 b32 头 | −1.53% | −0.98% | −0.65% | −0.24% |
| edit b32 头 K=6 | −1.38% | −1.10% | −1.00% | +0.21% |
| edit b1 头 K=6 | −2.65% | −2.22% | −2.22% | 0 |

  探测退避在每一行都省 0.3–1.5 个点，借用在多个桶的行上再省 0.1–0.4 个点，batch 1 只有一个桶，借用不起作用。oracle 偶尔比最好的固定 k 略低：每一步按当时最快的 k 选，并不等于整段吞吐最高。
- **还剩什么**：edit batch 1 还差 2.2 个点，全是探索。只有一个桶，每个 k 都要量两遍，运行超过 512 步后样本过期还要重来一遍。在 edit 上一个 k=0 的步比 k=6 少出 3 个多 token。下一步可以考虑：过期的 k，如果按旧直线离最好的那个很远，就不再重量。
- **测试**：单测 5 个（`tests/test_k_by_cost.py`）：
  - 新桶先按出借桶的选择走，只量自己选的 k；关掉开关就从 K 开始量。
  - 比例按本桶量得最多的 k 在当前 x 上算，量得一样多时取大的 k。
  - 本桶量够的 k 用自己的直线。
  - 从最近的桶借，一样近时借大的；没量全或样本过期的桶不借。
  - 原来"换桶从 K 开始"的那条断言改成借用。

  模拟器里 batch 不超过 8，只有一个桶，所以借用在模拟器里不会触发，它原来的逐步核对照旧成立。变异 15 个，抓到 14 个；剩下那个改的是比例的除零保护，和原写法等价（直线不会低于 0），已经把保护改成只判断分母。

## 按代价选 k：全部加上之后的 A40 复测（作业 1809659，2026-12-22，代码 e2ddad1）

探测退避、桶之间借直线、接近打平时多提草稿（容差 2% / batch）、过期时间留着当估计，全部打开，和最好的固定 k 比；再各关掉一项看它值多少。回放一列是 `bench_k_replay.py` 用作业 1770341 的直线算出的差（README 里的数；edit batch 1 32 个请求那两行是"运行长 4 倍"的回放）。原始数据在 `docs/benchmarks/qwen3-8b-a40-kcost4.txt`。这个作业早于 89a2f64（k=0 时不退避）。

| 格子 | 固定 k | 按代价 | 差 | 作业 1770341 | CPU 回放预测 |
|---|---|---|---|---|---|
| 头，chat batch 32 | k=3：1301.5 | 1287.9 | −1.0% | −1.6% | −0.39% |
| 同上，不借直线 | | 1254.8 | −3.6% | | −0.74% |
| 头，mixed batch 32 | k=3：965.9 | 965.7 | 0.0% | −1.4% | |
| 头，edit batch 1，K=6 | k=6：103.9 | 104.5 | +0.6% | −1.1% | −0.35% |
| 同上，容差 0 | | 102.9 | −1.0% | | |
| 头，chat batch 1 | k=3：69.3 | 68.9 | −0.6% | | −0.36% |
| 同上，容差 0 | | 67.8 | −2.2% | | |
| 头，edit batch 1，32 个请求 | k=6：103.1 | 103.4 | +0.3% | | −0.17% |
| 同上，过期时间不留 | | 103.0 | −0.1% | | −0.43% |

- **噪声有多大**：同一格（chat batch 32、T=0.8、0.6B 草稿 k=4）跑两遍差 3.1%（942.1 / 912.9）；同一个节点上基线从作业 1772843 的 1050.9 变成 1020.1。所以两行之间 3% 以内的差别不能当真。
- **结论**：所有格子都在最好的固定 k 的 ±1% 以内，而且不用按负载和 batch 挑 k。和回放的预测方向一致，大小在噪声里。
- **借直线值 2.6%**：不借时 batch ≤ 8 的桶只量了 k=0 和 k=4（k=1–3 都是 `-`），两个 k 拟合出每 token 5.7 µs 的斜率，跑了 19 步 k=0，和作业 1772843 批尾停在 k=0 是一回事。
- **容差在 batch 1 值 1.6%**（两格都是）：容差 0 时 chat batch 1 有 1079 步停在 k=2，edit 有 756 步停在 k=5，都是某一位的接受率掉下去之后只靠探测慢慢拉回来。
- **过期时间值 0.4%**：不留时每个 k 每 512 步要重量一遍（k=0–5 各 14–16 步，留着时 2–13 步）。
- **chat batch 32 选在 k=2 和 k=3 之间**（215 / 258 步）：这次的直线上两者只差约 3%，所以来回换；固定 k=3 那一行也只快 1.0%。
- **默认值**：仍然默认关（行为变化要使用者自己打开），README 写清楚现在的结论：不用调参，和最好的固定 k 持平。

## TP 下各 rank 的 KV 块数要一致（2026-12-09）

上游 issue #312 报的问题，这个仓库也有：`allocate_kv_cache` 用本 rank 这张卡的空闲显存算块数，写进本进程的 `config.num_kvcache_blocks`，而调度器的 `BlockManager` 只看 rank 0 的数，所有 rank 拿到的都是 rank 0 发出的块号。某张卡空闲更少（同卡上有别的进程、warmup 的峰值更高）时，那个 rank 的 cache 比块号短，`store_kvcache` 写出界。草稿模型的 KV cache 和 EAGLE-3 头的 hidden cache 用的是同一个数，一样出界。

- **做法**：`world_size > 1` 时，各 rank 先 `all_reduce(MIN)` 出最小的块数再分配（`ModelRunner.min_over_ranks`，进程组在 init 时已经建好）。检查"放不下 cache"的 assert 放在取最小值之后：只有一个 rank 放不下时，所有 rank 一起报错（报错里说是本 rank 还是别的 rank 没地方），而不是只有它报错、其他 rank 卡在下一次集合通信上。
- **测试**（`tests/test_tp_kv_blocks.py`）：每个 rank 一个 spawn 出来的进程，用 gloo 进程组，显存数字是编的：3 个 rank 空闲和峰值各不相同时，三个都拿到最小的数，target 和草稿两个 cache 都按它分配；一个 rank 放不下（包括只差不到一个块）时，两个 rank 都报错，60 秒内都返回。变异 8 个全部抓到（不取最小、取最大、求和、先检查再取最小（另一个 rank 挂住）、草稿 cache 或 target cache 用本地数、只在 3 个以上 rank 时取、报错时差一）。GPU 上没有多卡测试，A40 是单卡。

## 还没做的

- GPU 上 Qwen3-8B 的吞吐对比：已做（见上）。原文：注意力的 `(B, k+1)` 形状、CUDA graph、编译后的拒绝采样器都只能在 GPU 上验证。A40 作业脚本 `cluster/nanovllm-a40.sbatch` 会跑 GPU 测试（贪心结果和 transformers 对比，同步、异步、投机三种模式），以及吞吐对比：随机 prompt（ngram 基本猜不中，看最坏情况）、代码修改任务（让模型给源文件加 docstring 后原样输出）和开放问答，batch 1/8/32，k=0/2/4。草稿模型的 GPU 测试（0.6B 给自己打草稿，接受率应接近 1）在 `tests/test_model_gpu.py` 的 `draft` 模式里。
- ngram 版和异步调度合并：要把 ngram 查找搬到 GPU 上（vLLM 的做法是 CPU 上查、但等上一步落地，等于放弃了异步）。草稿模型版已经合并（见上）。第一步（GPU 上的查找和每条序列的 token 历史，2026-12-03）和第二步（接进引擎，2026-12-05）已做（见上），A40 上量过（作业 1772843）：edit batch 1 和 chat 上异步赚 2%，edit batch 32 亏 5.8%；作业 1810925 加了异步基线和 profile：不投机的异步也亏 3%，一批 32 条时不亏，慢的是算力受限的 prefill kernel，推断是降频，下次交替顺序并采频率。
- k 自适应：按 batch 大小关草稿已做并复测（batch 32 关草稿时 edit ×0.98、chat ×1.00）；按每个草稿位的接受率调 k 已做并同场复测（草稿模型上 edit batch 1 ×3.2、chat batch 32 ×1.19，固定 k=4 只有 ×1.04；n-gram 在 chat batch 32 上从 ×0.74 回到 ×0.99，差距查清是三条 `torch.compile` 守卫，见上）。每条序列一个 k（混合负载需要）已做并在 A40 上量完（见上）：机制对、接受率涨，但哪一格都没赢过 batch 级开关——varlen 丢 CUDA graph，pad 算的行和草稿步数与 batch 用 k_max 一样多，而混合负载里"白算"的位置在读权重为主的 decode 下本来只值两个点；要赢得把 ragged 注意力放进 CUDA graph（按总行数分桶）并让草稿模型只给需要的序列跑需要的步数，还没做；第一步，能进 graph 的分页注意力核本身，2026-12-21 已做；第二步，接进引擎（`speculative_ragged="graph"`，按 batch 桶和每序列行数抓图），2026-12-22 已做；核本身 A40 上量过（作业 1809659：每序列 1 + k 行时比 flash-attn 快 2.3–2.9 倍，到显存带宽；作业 1810925：batch 1–8 也快 1.2–2.25 倍）；graph 模式端到端也量过（作业 1810925）：三种按序列模式里最快，mixed batch 32 第一次赢了 batch 级开关（+1.8%），batch 8 仍慢 7.1%。所有带草稿的步（uniform 也算）都走这个核：已做（`speculative_verify_attention="paged"`，2026-12-25，A40 上还没量）。下一步：草稿模型只给要提草稿的序列跑。还没做的还有把 batch 大小的阈值按 target 何时算力受限来定（这台 A40 上 8B + 0.6B 用 8 太低），让 K 本身跟着负载走，以及按行数在 varlen 和 pad 之间自动选。
- 从草稿模型的分布采样草稿（而不是 argmax），按 `min(1, p/q)` 接受：已做并在 A40 上量完（见上）：chat 接受率 0.39 → 0.42，吞吐 batch 8 +2–7%、batch 32 +4–8%，edit 不变，T=0 一个 token 都不变；每步多出的 2 ms 查到是 Inductor 不切分带 argmax 的归约，采样器先改成两级分块归约（e88f54d、62ddc96），三次 A40 作业量下来 `Sampler` 和拒绝采样器快了 15–26%，`DraftSampler` 却纹丝不动——Inductor 对 persistent / looped 的选择控制不了、噪声张量去不掉；`DraftSampler` 和 `Sampler` 在 GPU 上改成手写的 Triton 融合核（`fused_sample`，噪声寄存器内生成、logits 只读一遍），第六次 A40 作业（996212）量到两个采样器的 GPU 时间 207 / 167 → 64 µs、每步差距收窄到 0.6 ms；Philox 改成 `rand4x` 后 kernel 再快 25%（作业 1275031：GPU 49 µs 一次），每步差距 0.4–0.8 ms，占一步的 1%，能逐项对账；这条线到此为止（见复测 6）。
- EAGLE-3 草稿头：已做并在 A40 上量完（见上，两次作业）。chat batch 32 ×1.36（k=3；加异步 ×1.41）、batch 8 ×1.51、batch 1 ×1.82，edit batch 32 ×1.59、batch 1 ×2.87，混合 ×1.35；chat 上赢 0.6B 草稿模型（×1.07 / ×1.72），edit 上输给它（×3.22），原因是头便宜但接受率低（自回归的隐状态逐位累积误差、32000 的草稿词表）。头和 target 共用 embedding 表的三种情况已做，A40 上量过：RedHatAI 这个头的表是 target 的 × 0.877，属于"自己有表"，没有共享，显存没省下（见上）。缩放拷贝的共享（查表后乘回 0.877）已做并在 A40 上验证（作业 1744764）：KV 块 532 → 563，接受率和吞吐不变（见上）。还可以做的：前缀缓存共享块末位那一位的头 KV。让 k 落到 3 而不是阈值开关的 2：按代价选 k 已做并在 A40 上量过（作业 1748113）：chat batch 32 落在 k=3，比阈值快 6.7%、比固定 k=3 快 1.6%，加异步 ×1.43；edit、混合负载上差最好的固定 k 1–2.6%，原因是不同时刻量的步时间在上下文变长后不可比；步时间按 KV 量拟合成直线已做（2026-11-21）并在 A40 上复测（作业 1770341）：每一格都选中最好的固定 k，剩下 1–1.6% 是探索和探测步的开销，异步时比固定 k=3 快 3.2%（见上）。选择稳定后拉长探测间隔已做（2026-12-07，A40 上还没量）。小桶借用大桶的直线已做（2026-12-11，CPU 回放里多桶的行再省 0.1–0.4 个点，A40 上还没量）。batch 1 这种只有一个桶的情况：拆账后大头是末尾几位的接受率卡在门槛以下，接近打平时多提草稿已做（2026-12-13，回放里 edit batch 1 从 −1.6% 到 −0.6%，A40 上还没量）；过期的步时间留着当估计、只重量离最好不到 2% 的 k 已做（2026-12-17，回放里 edit batch 1 到 −0.35%，长跑 −0.17%，A40 上还没量），剩下的是开头把每个 k 量一遍。
- ngram 索引在 CPU 上：长 prompt 第一次 decode 要建索引，每个 token 4 次字典写入。

## 面试时可以讲的取舍

- 为什么 one-hot 提议下拒绝采样是精确的：接受概率 `min(1, p/q)` 在 q 是 one-hot 时就是 `p(d)`；残差 `max(0, p-q)` 就是把 d 的概率置零。任何只依赖上下文的确定性猜法都满足这个条件。 反过来，有草稿模型时按 q 采样再按 `min(1, p/q)` 验证，接受率从 `p(argmax)` 升到 `Σ min(p, q)`，输出分布不变——"精确"和"接受率"是两回事，one-hot 只是把后者放弃了。A40 上量到的是：接受率涨多少取决于草稿模型的分布和 target 有多像，Qwen3-0.6B 对 8B 在 chat 上只多 0.03，吞吐 +5%，而存 q 的开销不加编译就吃掉一半；0.6B 给自己打草稿时接受率 > 0.9。
- 为什么 batch 里所有序列都是 k+1 个 query：形状统一才能用 `flash_attn_with_kvcache` 和 CUDA graph。代价是没猜中的序列也算 k+1 个位置；vLLM 用 varlen 注意力支持每条序列草稿数不同。后来加的 `speculative_per_sequence` 就是这条路，A40 上量完的结论是在这个组合上不值：读权重为主的 decode 里多几行接近免费，砍掉 chat 一半的位置最多省两个点，而 ragged 步要么丢 CUDA graph（batch 8 上值 25%）要么（补空行）算得和不砍一样多。能说清"为什么没赢、上限是多少、要赢还缺什么"比一个赢了的数字更有用。
- 为什么不回收多分配的块：下一步写的位置从 `L+a` 开始，到 `L+a+k` 结束，需要的块数不会少于这一步，回收了马上又要分配。
- EAGLE 头和草稿模型怎么选：头一次 forward 是一层加 32000 宽的 lm_head，比 0.6B 的 28 层便宜一半以上，但第二个草稿起吃的是自己的隐状态，接受率逐位掉得快，草稿词表之外的 token 提不出来。decode 每步的时间省得多（chat）就头赢，接受率差得多（复述输入的 edit，接受率 0.85 对 0.6）就草稿模型赢；两个都要存一套 KV（头 1 层，模型 28 层）。
- 什么时候有用：decode 受内存带宽限制（小 batch、大模型）而且输出复述输入的时候。随机文本或大 batch 下会变慢，这是 benchmark 里要老实展示的。
