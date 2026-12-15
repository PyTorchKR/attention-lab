# Attention Lab

[한국어](README.ko.md) · [Open the lab](https://9bow.github.io/attention-lab/) · [80 methods](#all-80-methods) · [Run locally](#run-locally)

Pick a word in a sentence and trace how attention builds its output, from the first dot product to the weighted sum. The globe menu switches between English and Korean while keeping your selection and calculation step.

Attention Lab was inspired by Sebastian Raschka’s [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/#architecture-gallery).

[![Self-attention in “The cat sat on the mat” with sat selected and the strongest connection going to cat at 42.6%](docs/screenshots/lab-en.png)](https://9bow.github.io/attention-lab/#self)

## Can the output change if the weights stay the same?

In [Self-Attention](https://9bow.github.io/attention-lab/#self), select the cell where the **sat** row meets the **cat** column. The graph, matrix and **X → QKV** view follow the same token pair. Use the left and right arrow keys to step through the calculation or select **Play**.

Open the [Q · K · V experiment](https://9bow.github.io/attention-lab/#learn/qkv) and compare **Original** with **V = 0**. The weight on `cat` stays at **42.6%** (rounded to `0.43` in the table), yet the output changes from `[0.52, 0.84]` to `[0.38, 0.27]`. The query and keys still give the same scores. Only the value that `cat` contributes to the sum has changed.

![The original and zero-value rows have identical weights and different output vectors](docs/screenshots/questions-en.png)

Explore the other eight experiments.

- **Scores and context** · [Scaling](https://9bow.github.io/attention-lab/#learn/scale) · [Masks](https://9bow.github.io/attention-lab/#learn/mask) · [Cross-attention](https://9bow.github.io/attention-lab/#learn/cross)
- **Heads and memory** · [Joining heads](https://9bow.github.io/attention-lab/#learn/heads) · [KV cache](https://9bow.github.io/attention-lab/#learn/cache) · [Efficiency](https://9bow.github.io/attention-lab/#learn/cost)
- **Variations** · [Signed weights](https://9bow.github.io/attention-lab/#learn/signs) · [Composition](https://9bow.github.io/attention-lab/#learn/combine)

## Compare two methods

Open [MHA and GQA](https://9bow.github.io/attention-lab/#compare/mha/gqa) and follow the arrows from **KV 1**. In this example, both methods have four query heads. MHA gives each head its own keys and values. GQA shares one set between heads 1 and 2 and another between heads 3 and 4. Press **Play** to advance both calculations together.

![Four query heads connect to four sets of keys and values in MHA and two in GQA](docs/screenshots/compare-en.png)

In the [gallery](https://9bow.github.io/attention-lab/#gallery), select the compare icon on any two cards. Switch to **Matrices only** to see which tokens each query can read. A dash marks an excluded position. A small weight can round to zero and still count as a connection.

![Gallery cards for self-attention, causal attention and cross-attention show where Q, K and V come from](docs/screenshots/gallery-en.png)

## Check the paper and run the example

Choose **Math & code** on a method page to find the source equation or algorithm. **Copy full code** includes the inputs and NumPy functions for the current selection. In [Papers](https://9bow.github.io/attention-lab/#library), filter by method, model or author and choose **Save CSV** to export the matching examples with their sources.

![Papers filtered to Heads and KV sharing, with references and model examples for MQA, GQA and MLA](docs/screenshots/papers-en.png)

## All 80 methods

Each link opens a worked example. The [catalog](site/catalog.js) also covers techniques you can combine, such as position encodings, cache policies and execution strategies. The examples use six tokens and hand-picked vectors. They illustrate the calculations without running a trained model or benchmarking hardware.

### Attention basics (5)

[Self-Attention](https://9bow.github.io/attention-lab/#self) ·
[Causal Attention](https://9bow.github.io/attention-lab/#causal) ·
[Cross-Attention](https://9bow.github.io/attention-lab/#cross) ·
[Multi-Head Attention (MHA)](https://9bow.github.io/attention-lab/#mha) ·
[Prefix LM Attention](https://9bow.github.io/attention-lab/#prefix)

### Heads and KV sharing (7)

[Multi-Query Attention (MQA)](https://9bow.github.io/attention-lab/#mqa) ·
[Grouped-Query Attention (GQA)](https://9bow.github.io/attention-lab/#gqa) ·
[Multi-Head Latent Attention (MLA)](https://9bow.github.io/attention-lab/#mla) ·
[Cross-Layer Attention (CLA)](https://9bow.github.io/attention-lab/#cla) ·
[Tensor Product Attention (TPA)](https://9bow.github.io/attention-lab/#tpa) ·
[Compressed Convolutional Attention (CCA)](https://9bow.github.io/attention-lab/#cca) ·
[K=V Attention](https://9bow.github.io/attention-lab/#kvshare)

### Fixed sparse patterns (9)

[Sliding Window Attention (SWA)](https://9bow.github.io/attention-lab/#window) ·
[Local + Global Attention](https://9bow.github.io/attention-lab/#global) ·
[Interleaved Attention](https://9bow.github.io/attention-lab/#alternating) ·
[Strided Attention](https://9bow.github.io/attention-lab/#stride) ·
[BigBird Attention](https://9bow.github.io/attention-lab/#bigbird) ·
[Dilated Attention](https://9bow.github.io/attention-lab/#dilated) ·
[Attention Sinks](https://9bow.github.io/attention-lab/#sinks) ·
[DuoAttention](https://9bow.github.io/attention-lab/#duo) ·
[Shifted Short Attention](https://9bow.github.io/attention-lab/#shift)

### Dynamic sparse selection (14)

[LSH Attention](https://9bow.github.io/attention-lab/#lsh) ·
[Routing Attention](https://9bow.github.io/attention-lab/#routing) ·
[Landmark Attention](https://9bow.github.io/attention-lab/#landmark) ·
[Mixture of Block Attention (MoBA)](https://9bow.github.io/attention-lab/#moba) ·
[Native Sparse Attention (NSA)](https://9bow.github.io/attention-lab/#nsa) ·
[DeepSeek Sparse Attention (DSA)](https://9bow.github.io/attention-lab/#dsa) ·
[MiniMax Sparse Attention (MSA)](https://9bow.github.io/attention-lab/#msa) ·
[Qwen Sparse Attention (QSA)](https://9bow.github.io/attention-lab/#qsa) ·
[Compressed Sparse Attention (CSA)](https://9bow.github.io/attention-lab/#csa) ·
[Heavily Compressed Attention (HCA)](https://9bow.github.io/attention-lab/#hca) ·
[Compressed Sparse Attention 2 (CSA2)](https://9bow.github.io/attention-lab/#csa2) ·
[Latent Sparse Attention (LSA)](https://9bow.github.io/attention-lab/#lsa) ·
[XAttention](https://9bow.github.io/attention-lab/#xattn) ·
[Native Compressed Attention (NCA)](https://9bow.github.io/attention-lab/#nca)

### Linear attention and memory (17)

[Linear Attention](https://9bow.github.io/attention-lab/#linear) ·
[Performer](https://9bow.github.io/attention-lab/#performer) ·
[Multi-Scale Retention (RetNet)](https://9bow.github.io/attention-lab/#retention) ·
[Lightning Attention](https://9bow.github.io/attention-lab/#lightning) ·
[Gated Linear Attention (GLA)](https://9bow.github.io/attention-lab/#gla) ·
[DeltaNet](https://9bow.github.io/attention-lab/#delta) ·
[Gated DeltaNet (GDN)](https://9bow.github.io/attention-lab/#gdn) ·
[Kimi Delta Attention (KDA)](https://9bow.github.io/attention-lab/#kda) ·
[DeltaProduct](https://9bow.github.io/attention-lab/#product) ·
[Gated DeltaNet-2 (GDN-2)](https://9bow.github.io/attention-lab/#gdn2) ·
[Solar Delta Attention (SDA)](https://9bow.github.io/attention-lab/#sda) ·
[Infini-attention](https://9bow.github.io/attention-lab/#infini) ·
[Segment Recurrence](https://9bow.github.io/attention-lab/#xl) ·
[Compressive Memory](https://9bow.github.io/attention-lab/#compressive) ·
[kNN Attention](https://9bow.github.io/attention-lab/#knn) ·
[Log-Linear Attention](https://9bow.github.io/attention-lab/#loglinear) ·
[Sparse Delta Memory (SDM)](https://9bow.github.io/attention-lab/#sdm)

### Position and scoring (14)

[Relative Position Attention](https://9bow.github.io/attention-lab/#relative) ·
[Relative Position Bias](https://9bow.github.io/attention-lab/#bucket) ·
[Disentangled Attention](https://9bow.github.io/attention-lab/#disentangled) ·
[Rotary Position Embedding (RoPE)](https://9bow.github.io/attention-lab/#rope) ·
[ALiBi](https://9bow.github.io/attention-lab/#alibi) ·
[Query-Key Normalization (QKNorm)](https://9bow.github.io/attention-lab/#qknorm) ·
[Forgetting Attention (FoX)](https://9bow.github.io/attention-lab/#fox) ·
[Sigmoid Attention](https://9bow.github.io/attention-lab/#sigmoid) ·
[Differential Attention (DIFF)](https://9bow.github.io/attention-lab/#diff) ·
[Gated Attention](https://9bow.github.io/attention-lab/#gated) ·
[Learnable Attention Sink](https://9bow.github.io/attention-lab/#sinklogit) ·
[Talking-Heads Attention](https://9bow.github.io/attention-lab/#talking) ·
[Mixture-of-Head Attention (MoH)](https://9bow.github.io/attention-lab/#moh) ·
[Attention Residuals (AttnRes)](https://9bow.github.io/attention-lab/#attnres)

### Approximation and inference (12)

[Linformer](https://9bow.github.io/attention-lab/#linformer) ·
[Nyström Attention](https://9bow.github.io/attention-lab/#nystrom) ·
[FlashAttention](https://9bow.github.io/attention-lab/#flash) ·
[PagedAttention](https://9bow.github.io/attention-lab/#paged) ·
[Ring Attention](https://9bow.github.io/attention-lab/#ring) ·
[H₂O](https://9bow.github.io/attention-lab/#h2o) ·
[SnapKV](https://9bow.github.io/attention-lab/#snapkv) ·
[Quest](https://9bow.github.io/attention-lab/#quest) ·
[MInference](https://9bow.github.io/attention-lab/#minference) ·
[KIVI](https://9bow.github.io/attention-lab/#kivi) ·
[SageAttention](https://9bow.github.io/attention-lab/#sage) ·
[Async Attention](https://9bow.github.io/attention-lab/#async)

### Early attention methods (2)

[Additive Attention](https://9bow.github.io/attention-lab/#additive) ·
[Multiplicative Attention](https://9bow.github.io/attention-lab/#luong)

## Run locally

Serve the static files from the repository root, then open [localhost](http://127.0.0.1:4278/). No build step is required.

```sh
python3 -m http.server 4278 --bind 127.0.0.1 --directory site
```

Run `node --test` with Node.js 24. With Python 3 and NumPy installed, the tests also check the exported examples against the JavaScript calculations.
