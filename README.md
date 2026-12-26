# Attention Lab by PyTorchKR

[한국어](README.ko.md) · [Open the lab](https://attention-lab.pytorch.kr/) · [83 methods](#all-83-methods) · [Run locally](#run-locally) · [Offline study guide (PDF)](site/attention-lab-en.pdf)

Pick a word in a sentence and trace how attention builds its output, from the first dot product to the weighted sum. The globe menu switches between English and Korean while keeping your selection and calculation step.

Attention Lab was inspired by Sebastian Raschka’s [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/#architecture-gallery).

[![Self-attention in “The cat sat on the mat” with sat selected and the strongest connection going to cat at 42.6%](docs/screenshots/lab-en.png)](https://attention-lab.pytorch.kr/#self)

## Can the output change if the weights stay the same?

In [Self-Attention](https://attention-lab.pytorch.kr/#self), select the cell where the **sat** row meets the **cat** column. The graph, matrix and **X → QKV** view follow the same token pair. Use the left and right arrow keys to step through the calculation or select **Play**.

Open the [Q · K · V experiment](https://attention-lab.pytorch.kr/#learn/qkv) and compare **Original** with **V = 0**. The weight on `cat` stays at **42.6%** (rounded to `0.43` in the table), yet the output changes from `[0.52, 0.84]` to `[0.38, 0.27]`. The query and keys still give the same scores. Only the value that `cat` contributes to the sum has changed.

![The original and zero-value rows have identical weights and different output vectors](docs/screenshots/questions-en.png)

Explore the other eight experiments.

- **Scores and context** · [Scaling](https://attention-lab.pytorch.kr/#learn/scale) · [Masks](https://attention-lab.pytorch.kr/#learn/mask) · [Cross-attention](https://attention-lab.pytorch.kr/#learn/cross)
- **Heads and memory** · [Joining heads](https://attention-lab.pytorch.kr/#learn/heads) · [KV cache](https://attention-lab.pytorch.kr/#learn/cache) · [Efficiency](https://attention-lab.pytorch.kr/#learn/cost)
- **Variations** · [Signed weights](https://attention-lab.pytorch.kr/#learn/signs) · [Composition](https://attention-lab.pytorch.kr/#learn/combine)

## Compare two methods

Open [MHA and GQA](https://attention-lab.pytorch.kr/#compare/mha/gqa) and follow the arrows from **KV 1**. In this example, both methods have four query heads. MHA gives each head its own keys and values. GQA shares one set between heads 1 and 2 and another between heads 3 and 4. Press **Play** to advance both calculations together.

![Four query heads connect to four sets of keys and values in MHA and two in GQA](docs/screenshots/compare-en.png)

In the [gallery](https://attention-lab.pytorch.kr/#gallery), select the compare icon on any two cards. Switch to **Matrices only** to see which tokens each query can read. A dash marks an excluded position. A small weight can round to zero and still count as a connection.

![Gallery cards for self-attention, causal attention and cross-attention show where Q, K and V come from](docs/screenshots/gallery-en.png)

## Check the paper and run the example

Choose **Math & code** on a method page to find the source equation or algorithm. **Copy full code** includes the inputs and NumPy functions for the current selection. In [Papers](https://attention-lab.pytorch.kr/#library), filter by method, model or author and choose **Save CSV** to export the matching examples with their sources.

![Papers filtered to Heads and KV sharing, with references and model examples for MQA, GQA and MLA](docs/screenshots/papers-en.png)

## All 83 methods

Each link opens a worked example. The [catalog](site/catalog.js) also covers techniques you can combine, such as position encodings, cache policies and execution strategies. The examples use six tokens and hand-picked vectors. They illustrate the calculations without running a trained model or benchmarking hardware.

### Attention basics (5)

[Self-Attention](https://attention-lab.pytorch.kr/#self) ·
[Causal Attention](https://attention-lab.pytorch.kr/#causal) ·
[Cross-Attention](https://attention-lab.pytorch.kr/#cross) ·
[Multi-Head Attention (MHA)](https://attention-lab.pytorch.kr/#mha) ·
[Prefix LM Attention](https://attention-lab.pytorch.kr/#prefix)

### Heads and KV sharing (7)

[Multi-Query Attention (MQA)](https://attention-lab.pytorch.kr/#mqa) ·
[Grouped-Query Attention (GQA)](https://attention-lab.pytorch.kr/#gqa) ·
[Multi-Head Latent Attention (MLA)](https://attention-lab.pytorch.kr/#mla) ·
[Cross-Layer Attention (CLA)](https://attention-lab.pytorch.kr/#cla) ·
[Tensor Product Attention (TPA)](https://attention-lab.pytorch.kr/#tpa) ·
[Compressed Convolutional Attention (CCA)](https://attention-lab.pytorch.kr/#cca) ·
[K=V Attention](https://attention-lab.pytorch.kr/#kvshare)

### Fixed sparse patterns (9)

[Sliding Window Attention (SWA)](https://attention-lab.pytorch.kr/#window) ·
[Local + Global Attention](https://attention-lab.pytorch.kr/#global) ·
[Interleaved Attention](https://attention-lab.pytorch.kr/#alternating) ·
[Strided Attention](https://attention-lab.pytorch.kr/#stride) ·
[BigBird Attention](https://attention-lab.pytorch.kr/#bigbird) ·
[Dilated Attention](https://attention-lab.pytorch.kr/#dilated) ·
[Attention Sinks](https://attention-lab.pytorch.kr/#sinks) ·
[DuoAttention](https://attention-lab.pytorch.kr/#duo) ·
[Shifted Short Attention](https://attention-lab.pytorch.kr/#shift)

### Dynamic sparse selection (15)

[Top-k Attention](https://attention-lab.pytorch.kr/#topk) ·
[LSH Attention](https://attention-lab.pytorch.kr/#lsh) ·
[Routing Attention](https://attention-lab.pytorch.kr/#routing) ·
[Landmark Attention](https://attention-lab.pytorch.kr/#landmark) ·
[Mixture of Block Attention (MoBA)](https://attention-lab.pytorch.kr/#moba) ·
[Native Sparse Attention (NSA)](https://attention-lab.pytorch.kr/#nsa) ·
[DeepSeek Sparse Attention (DSA)](https://attention-lab.pytorch.kr/#dsa) ·
[MiniMax Sparse Attention (MSA)](https://attention-lab.pytorch.kr/#msa) ·
[Qwen Sparse Attention (QSA)](https://attention-lab.pytorch.kr/#qsa) ·
[Compressed Sparse Attention (CSA)](https://attention-lab.pytorch.kr/#csa) ·
[Heavily Compressed Attention (HCA)](https://attention-lab.pytorch.kr/#hca) ·
[Compressed Sparse Attention 2 (CSA2)](https://attention-lab.pytorch.kr/#csa2) ·
[Latent Sparse Attention (LSA)](https://attention-lab.pytorch.kr/#lsa) ·
[XAttention](https://attention-lab.pytorch.kr/#xattn) ·
[Native Compressed Attention (NCA)](https://attention-lab.pytorch.kr/#nca)

### Linear attention and memory (17)

[Linear Attention](https://attention-lab.pytorch.kr/#linear) ·
[Performer](https://attention-lab.pytorch.kr/#performer) ·
[Multi-Scale Retention (RetNet)](https://attention-lab.pytorch.kr/#retention) ·
[Lightning Attention](https://attention-lab.pytorch.kr/#lightning) ·
[Gated Linear Attention (GLA)](https://attention-lab.pytorch.kr/#gla) ·
[DeltaNet](https://attention-lab.pytorch.kr/#delta) ·
[Gated DeltaNet (GDN)](https://attention-lab.pytorch.kr/#gdn) ·
[Kimi Delta Attention (KDA)](https://attention-lab.pytorch.kr/#kda) ·
[DeltaProduct](https://attention-lab.pytorch.kr/#product) ·
[Gated DeltaNet-2 (GDN-2)](https://attention-lab.pytorch.kr/#gdn2) ·
[Solar Delta Attention (SDA)](https://attention-lab.pytorch.kr/#sda) ·
[Infini-attention](https://attention-lab.pytorch.kr/#infini) ·
[Segment Recurrence](https://attention-lab.pytorch.kr/#xl) ·
[Compressive Memory](https://attention-lab.pytorch.kr/#compressive) ·
[kNN Attention](https://attention-lab.pytorch.kr/#knn) ·
[Log-Linear Attention](https://attention-lab.pytorch.kr/#loglinear) ·
[Sparse Delta Memory (SDM)](https://attention-lab.pytorch.kr/#sdm)

### Position and scoring (16)

[Relative Position Attention](https://attention-lab.pytorch.kr/#relative) ·
[Relative Position Bias](https://attention-lab.pytorch.kr/#bucket) ·
[Disentangled Attention](https://attention-lab.pytorch.kr/#disentangled) ·
[Rotary Position Embedding (RoPE)](https://attention-lab.pytorch.kr/#rope) ·
[ALiBi](https://attention-lab.pytorch.kr/#alibi) ·
[Query-Key Normalization (QKNorm)](https://attention-lab.pytorch.kr/#qknorm) ·
[Forgetting Attention (FoX)](https://attention-lab.pytorch.kr/#fox) ·
[Sparsemax Attention](https://attention-lab.pytorch.kr/#sparsemax) ·
[1.5-Entmax Attention](https://attention-lab.pytorch.kr/#entmax) ·
[Sigmoid Attention](https://attention-lab.pytorch.kr/#sigmoid) ·
[Differential Attention (DIFF)](https://attention-lab.pytorch.kr/#diff) ·
[Gated Attention](https://attention-lab.pytorch.kr/#gated) ·
[Learnable Attention Sink](https://attention-lab.pytorch.kr/#sinklogit) ·
[Talking-Heads Attention](https://attention-lab.pytorch.kr/#talking) ·
[Mixture-of-Head Attention (MoH)](https://attention-lab.pytorch.kr/#moh) ·
[Attention Residuals (AttnRes)](https://attention-lab.pytorch.kr/#attnres)

### Approximation and inference (12)

[Linformer](https://attention-lab.pytorch.kr/#linformer) ·
[Nyström Attention](https://attention-lab.pytorch.kr/#nystrom) ·
[FlashAttention](https://attention-lab.pytorch.kr/#flash) ·
[PagedAttention](https://attention-lab.pytorch.kr/#paged) ·
[Ring Attention](https://attention-lab.pytorch.kr/#ring) ·
[H₂O](https://attention-lab.pytorch.kr/#h2o) ·
[SnapKV](https://attention-lab.pytorch.kr/#snapkv) ·
[Quest](https://attention-lab.pytorch.kr/#quest) ·
[MInference](https://attention-lab.pytorch.kr/#minference) ·
[KIVI](https://attention-lab.pytorch.kr/#kivi) ·
[SageAttention](https://attention-lab.pytorch.kr/#sage) ·
[Async Attention](https://attention-lab.pytorch.kr/#async)

### Early attention methods (2)

[Additive Attention](https://attention-lab.pytorch.kr/#additive) ·
[Multiplicative Attention](https://attention-lab.pytorch.kr/#luong)

## Run locally

Serve the static files from the repository root, then open [localhost](http://127.0.0.1:4278/). No build step is required.

```sh
python3 -m http.server 4278 --bind 127.0.0.1 --directory site
```

Run `node --test` with Node.js 24. With Python 3 and NumPy installed, the tests also check the exported examples against the JavaScript calculations.

## License

Attention Lab is distributed under the [BSD 3-Clause License](LICENSE). Third-party materials retain their original licenses. See the [paper figure credits](site/figures/CREDITS.md) for details.
