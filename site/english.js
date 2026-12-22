// Only language-specific fields live here. Method IDs, sources and calculations are shared.
const english = {
  self: {
    alias: 'Intra-attention',
    summary: 'Each token gathers information from every token in the sentence, weighted by relevance.',
    detail:
      'Queries (Q), keys (K) and values (V) come from the same sentence. Context can change what a word means.',
    limit: 'Doubling the sequence length quadruples the number of pairwise scores.',
    finding:
      'The Transformer connected any two words directly within a layer. This shortened the path for learning long-range dependencies and allowed parallel processing across the sentence.',
  },
  causal: {
    alias: 'Causal mask · Masked Self-Attention',
    summary: 'To predict the next word, each position can see itself and earlier tokens.',
    detail:
      'Masking future scores before normalization prevents the answer from leaking into the prediction.',
    limit: 'Even the lower triangle contains a quadratic number of pairs.',
    finding:
      'The Transformer decoder shifts the target sequence by one position and masks the future. Training can process many positions in parallel without revealing the next word.',
  },
  cross: {
    alias: 'Encoder-decoder attention',
    summary: 'Each query in the translation looks up relevant information in the source sentence.',
    detail:
      'Q comes from the decoder. K and V come from encoder outputs. The two sequences can have different lengths.',
    limit: 'The number of scores equals source length times target length.',
    finding:
      'Each target position can look at every source position. The full Transformer with this mechanism scored 28.4 BLEU on WMT14 English to German translation.',
  },
  mha: {
    alias: 'MHA',
    summary: 'Multiple heads read the same sentence from different perspectives.',
    detail:
      'Each head projects its own Q, K and V. An output projection mixes the concatenated weighted sums.',
    limit: 'Generation caches separate keys and values for every head.',
    finding:
      'The heads attend to different positions and representation subspaces in parallel. Smaller dimensions per head kept total compute close to that of one large head in the Transformer.',
  },
  prefix: {
    alias: 'Bidirectional prefix',
    summary: 'Input tokens see each other. Generated tokens can only look back and at themselves.',
    detail: 'One mask gives the input full context while hiding future outputs from the decoder.',
    limit: 'You must define the boundary. Attention inside the prefix is still dense.',
    equation: 'Jᵢ = {j | j < p or j ≤ i},  p = 3\noᵢ = Aᵢ(Jᵢ)',
    finding:
      'UniLM changed masks to train one model for understanding and generation. The authors evaluated the pretrained model on summarization and question answering, among other tasks.',
  },
  mqa: {
    alias: 'MQA',
    summary: 'All query heads share a single set of keys and values.',
    detail: 'Each query computes its own weights while decoding loads just one set of K and V.',
    limit: 'Sharing saves memory bandwidth but prevents heads from learning separate keys.',
    finding:
      'Reducing repeated KV reads during sequential decoding made decoding faster, with a small quality drop relative to the baseline.',
  },
  gqa: {
    alias: 'GQA',
    summary: 'Query heads share keys and values within groups.',
    detail: 'One group gives MQA. One group per query head gives MHA.',
    limit: 'More groups increase both representational flexibility and cache size.',
    finding:
      'After additional training of existing multi-head checkpoints, the authors reported quality close to MHA and inference speed close to MQA.',
  },
  mla: {
    alias: 'MLA',
    summary: 'Store a small latent vector that can reconstruct keys and values.',
    detail:
      'Heads apply separate projections to a shared compressed vector. The paper also uses a separate key path for position information.',
    limit: 'The storage savings depend on the latent dimension and come with reconstruction work.',
    finding:
      'DeepSeek-V2 cut the KV cache by 93.3% relative to DeepSeek 67B. This comparison covers entire models, including changes such as MLA and MoE.',
  },
  cla: {
    alias: 'Inter-layer sharing · CLA',
    summary: 'Later layers reuse keys and values from an earlier layer.',
    detail: 'Adjacent layers share a KV cache while each layer makes new queries.',
    limit: 'Sharing limits the ability to learn independent keys per layer.',
    finding:
      'In experiments training 1B and 3B models, sharing KV across two adjacent layers could halve the cache while nearly matching MQA accuracy.',
  },
  tpa: {
    alias: 'Tensor product · TPA',
    summary: 'Each token builds head vectors by summing outer products of small factors.',
    detail: 'Store low-rank factors along the head and feature axes and reconstruct the needed components.',
    limit: 'Higher ranks reduce the cache savings.',
    finding:
      'Low-rank factors per token aim to fit longer inputs in the same memory. The authors evaluated perplexity and downstream task performance on T6 language models.',
  },
  cca: {
    alias: 'Compressed convolution · CCA',
    summary: 'Project Q, K and V into a smaller space and compute attention there.',
    detail: 'Neighbor mixing and compression keep both scoring and value aggregation in fewer dimensions.',
    limit: 'Higher compression can discard more information.',
    finding:
      'On an H100 with 16K inputs, fused CCA and CCGQA kernels sped up prefill by about 1.7× and the backward pass by about 1.3× relative to MHA.',
  },
  kvshare: {
    alias: 'Shared key-value projection',
    summary: 'One normalized vector supplies both the value and a position-aware key.',
    detail: 'Global layers can derive K from V by scaling and partially rotating it.',
    limit: 'Memory savings depend on whether the serving engine implements sharing.',
    finding:
      'A serving study of the global layers in Gemma 4 31B stored 640 numbers per token per KV head instead of 1,024. At the same batch size, eager execution was 4–9% slower.',
  },
  window: {
    alias: 'Local window · SWA',
    summary: 'Read only a fixed window of recent tokens.',
    detail:
      'As the window slides right, older keys drop out. Information can travel farther across multiple layers.',
    limit: 'A single layer has no direct access beyond the window.',
    finding:
      'Mistral 7B uses a fixed window to bound cache reads in each layer. Stacking layers carries information beyond one window.',
  },
  global: {
    alias: 'Local and global attention',
    summary: 'Read designated global tokens alongside nearby words.',
    detail: 'Global tokens read every position and relay information between distant tokens.',
    limit: 'The choice of global positions matters. Cost grows with their number.',
    equation: 'J₀ = all,  Jᵢ = {0} ∪ {j | |i − j| ≤ 1}\noᵢ = Aᵢ(Jᵢ)',
    finding:
      'With a fixed window and a fixed number of global tokens, Longformer uses a linear number of connections. It outperformed RoBERTa on the long-document tasks WikiHop and TriviaQA.',
  },
  alternating: {
    alias: 'Interleaved local and global layers',
    summary: 'Alternate narrow windows with layers that read the full history.',
    detail: 'Each layer uses one mask. Models vary in how frequently they insert global layers.',
    limit: 'Global layers still need a full-context cache.',
    equation: 'w_{ℓ} = 2 (ℓ even),  ∞ (ℓ odd)\noᵢ = Aᵢ({j | 0 ≤ i − j < w_{ℓ}})',
    finding:
      'In Table 10 of the Gemma 2 paper, validation perplexity for the 9B model stayed at 1.63 when the inference window shrank from 4,096 to 2,048. At 1,024 it rose to 1.64.',
  },
  stride: {
    alias: 'Strided sparse attention',
    summary: 'Read nearby positions densely and distant ones at regular intervals.',
    detail: 'Combining connections at different strides lets information travel far with fewer comparisons.',
    limit: 'Fixed strides can miss important keys between sampled positions.',
    equation: 'r = i − j\nJᵢ = {j ≤ i | r < 2 or r mod 3 = 0}',
    finding:
      'Sparse Transformer chose strides based on length n, reducing time and memory complexity to O(n√n). This example fixes the stride at 3.',
  },
  bigbird: {
    alias: 'Random block sparsity',
    summary: 'Add random long-range links to local and global connections.',
    detail: 'Split a long document into blocks and combine local, global and random paths.',
    limit: 'Some pairs need multiple hops when the number of links is limited.',
    equation: 'J₀ = all,  Jᵢ = {0, rᵢ} ∪ {j | |i − j| ≤ 1}',
    finding:
      'BigBird combined these three kinds of connections to preserve long-range context. The authors reported sequences up to 8× longer on comparable hardware.',
  },
  dilated: {
    alias: 'Dilated attention',
    summary: 'Sample segments of different lengths at different intervals.',
    detail:
      'Longer segments use wider gaps. Combining results across heads and segments preserves local detail.',
    limit: 'Segment boundaries and strides determine which positions are reachable.',
    equation: 'r = i − j\nJᵢ = {j ≤ i | r < 2 or r mod 2 = 0}',
    finding:
      'LongNet increases dilation with segment length to connect distant tokens with linear compute. This example combines two strides in one row.',
  },
  sinks: {
    alias: 'Initial token retention',
    summary: 'Keep the first few tokens as the window slides.',
    detail:
      'Some models assign large weights to early tokens regardless of content. Retaining them stabilizes streaming.',
    limit: 'Evicted tokens in the middle cannot be retrieved.',
    finding:
      'StreamingLLM preserved initial tokens to prevent quality collapse during streaming. It ran up to 22.2× faster than recomputing the entire window.',
  },
  duo: {
    alias: 'Retrieval and streaming heads',
    summary: 'Only heads that retrieve distant information get a full cache.',
    detail: 'Retrieval heads see the full history. Streaming heads see the first and most recent tokens.',
    limit: 'Retrieval heads must be identified in advance.',
    equation: 'Jᵢ = {j ≤ i} (retrieval head)\nJᵢ = {0} ∪ {j | 0 ≤ i − j < 2} (streaming head)',
    finding:
      'Compared with full attention, long-context decoding was up to 2.18× faster for MHA models and up to 1.50× faster for GQA models.',
  },
  shift: {
    alias: 'Shifted windows · S²-Attn',
    summary: 'Some heads shift their segment boundaries to connect neighboring blocks.',
    detail:
      'During fine-tuning, one group keeps the original segments and another shifts by half a segment. Inference can use full attention.',
    limit: 'Training and inference may use different patterns.',
    finding:
      'LongLoRA reduced fine-tuning costs enough to extend Llama 2 7B from 4K to 100K context on eight A100 GPUs. Full attention remains available at inference.',
  },
  topk: {
    alias: 'Top-k selection',
    summary: 'Keep the k highest scoring keys for each query.',
    detail: 'Here only the best two of six scores enter softmax. Even if the second and third scores nearly tie, the third value contributes nothing.',
    limit: 'Exact ranking still compares every key. The paper also chunks queries to reduce peak memory.',
    finding: 'The authors tested top-k attention on Long Range Arena and also applied it to feed-forward layers by treating them as attention.',
  },
  lsh: {
    alias: 'Hash buckets',
    summary: 'Group vectors that point in similar directions and compare them locally.',
    detail: 'Random projections hash queries and keys. Sorting by hash limits reads to nearby groups.',
    limit: 'Relevant tokens may land in different buckets, so multiple hashing rounds can help.',
    finding:
      'Reformer sorted by hash and searched a limited neighborhood, reducing attention complexity to O(n log n) for length n.',
  },
  routing: {
    alias: 'Cluster routing',
    summary: 'Group similar tokens by content and read within each cluster.',
    detail: 'Online clustering assigns each query and key to its nearest centroid.',
    limit: 'Updating clusters adds work, and boundaries can separate relevant tokens.',
    finding:
      'Routing Transformer reduced perplexity on WikiText-103 from 18.3 for the sparse baseline to 15.8. Lower perplexity is better.',
  },
  landmark: {
    alias: 'Landmark tokens',
    summary: 'Scan markers for each block, then read the relevant passages.',
    detail:
      'A learned landmark token represents each block. The model scores blocks and words within blocks separately.',
    limit: 'Landmark tokens require training and block management.',
    finding:
      'Retrieving blocks through landmarks reduced the number of tokens read per step. A fine-tuned LLaMA 7B ran inference on contexts longer than 32K.',
  },
  moba: {
    alias: 'Mixture of blocks · MoBA',
    summary: 'Compare the query with each block’s mean key to pick relevant blocks.',
    detail: 'Compute token scores only in the current block and past blocks picked by the router.',
    limit: 'A large block can dilute a useful key in its average.',
    equation: 'B* = argmax_{B∈past} qᵢᵀ mean(K_{B})\nJᵢ = B* ∪ {j ≤ i in current block}',
    finding:
      'MoBA allows switching between full and sparse attention during training. The authors report using it for long-context requests in Kimi.',
  },
  nsa: {
    alias: 'Native sparsity · NSA',
    summary: 'Read compressed summaries, selected blocks and a local window in parallel.',
    detail: 'Learned gates combine the three outputs. The selected blocks recover fine detail.',
    limit: 'Efficiency depends on designing the three paths and their kernels together.',
    equation: 'oᵢ = 0.2 A_{compressed} + 0.5 A_{selected} + 0.3 A_{window}',
    finding:
      'At 64K tokens, decoding and both training passes ran faster than full attention. Pretrained models matched or improved general and long-context evaluation results.',
  },
  dsa: {
    alias: 'Token selection · DSA',
    summary: 'A lightweight indexer picks candidate tokens first.',
    detail: 'For each query, the main attention path scores only the keys ranked highest by the indexer.',
    limit: 'Indexing still costs work, and discarded tokens are inaccessible directly.',
    finding:
      'DeepSeek-V3.2 aims to reduce long-context attention compute while preserving model performance. Only shortlisted tokens enter the main path.',
  },
  msa: {
    alias: 'Per-group block selection · MSA',
    summary: 'Each GQA group selects its own blocks.',
    detail:
      'A small indexing path ranks blocks. The main path computes attention inside the selected blocks.',
    limit: 'Group-specific choices must align with block execution.',
    finding:
      'With a 109B model and a 1M-token context, per-token attention compute fell to 1/28.4 of GQA while performance stayed similar.',
  },
  qsa: {
    alias: 'Micro-blocks · QSA',
    summary: 'An index of compressed micro-blocks quickly narrows the context.',
    detail:
      'In a hybrid with Gated DeltaNet, sparse layers replace global layers and read individual tokens in the chosen regions.',
    limit: 'Block size affects both indexing cost and selection precision.',
    finding:
      'Qwen3.8-Flash-Next replaced global layers with QSA during continued pretraining. Its compressed indexer selects small blocks to reduce long-context processing costs.',
  },
  csa: {
    alias: 'Compressed sparsity · CSA',
    summary: 'Compress the past and read only the summaries relevant to the query.',
    detail: 'Recent tokens retain full resolution. Older history is indexed in compressed units.',
    limit: 'Both compression and selection can lose detail.',
    equation: 'B* = argmax_{B} qᵢᵀ mean(K_{B})\noᵢ = Attn(qᵢ, Pool(B*) ∪ recent KV)',
    finding:
      'At 1M tokens, DeepSeek-V4-Pro used 27% of the single-token inference FLOPs of V3.2. This is a model-wide result that includes both CSA and HCA.',
  },
  hca: {
    alias: 'High compression · HCA',
    summary: 'Compress distant history more aggressively and read every summary.',
    detail:
      'Read all compressed segments alongside the recent window without a separate top-k selection step.',
    limit: 'Individual words within a summary are harder to distinguish.',
    equation: 'P = {Pool(B) | B ∈ past blocks}\noᵢ = Attn(qᵢ, P ∪ recent KV)',
    finding:
      'At 1M tokens, the DeepSeek-V4-Pro KV cache was 10% the size of V3.2’s. It combined HCA, which reads all summaries, with selective CSA.',
  },
  csa2: {
    alias: 'Cross-layer compression sharing · CSA2',
    summary: 'Reuse compressed history across layers.',
    detail:
      'Combine CSA selection with cross-layer KV reuse. The report also applies cache quantization separately.',
    limit: 'Training must accommodate the shared cache across layers.',
    equation: 'P_{ℓ} = P_{shared}\noᵢ = Attn(qᵢ, Top1(P_{ℓ}) ∪ recent KV)',
    finding:
      'With cross-layer reuse and an FP4 cache, DeepSeek-V4.1-Flash reduced global KV storage to 890 bytes per token, about 1/4 of V4-Flash.',
  },
  lsa: {
    alias: 'Hierarchical clustering · LSA',
    summary: 'Narrow the search from large key clusters to smaller groups.',
    detail: 'Find relevant clusters in latent space and search their subgroups.',
    limit: 'Keys missed early are hard to recover later.',
    finding:
      'In a GLM-5.3-Flash experiment with 10M tokens, D-LSA sped up single-layer prefill by 22.7× and decoding by 4.6× over the previous sparse attention method.',
  },
  xattn: {
    alias: 'Antidiagonal block selection',
    summary: 'Sample from the upper right to the lower left before scoring an entire block.',
    detail: 'Antidiagonal scores estimate block importance and determine which blocks to keep.',
    limit: 'A missed clue can cause its entire block to be discarded.',
    finding:
      'The authors reported accuracy close to full attention on language, video understanding and video generation benchmarks, with up to 13.5× faster attention.',
  },
  nca: {
    alias: 'Nonuniform compression · NCA',
    summary: 'Keep important tokens in each segment intact and summarize the rest.',
    detail: 'A learned scorer picks anchor tokens. More sensitive heads retain more tokens.',
    limit: 'Existing models need additional training to read compressed history.',
    finding:
      'After further training on three models, 4–8× compression preserved similar average scores on long-context and reasoning tasks. This example ranks by key norm.',
  },
  linear: {
    alias: 'Kernel linear attention',
    summary: 'Accumulate keys and values in a small matrix, then read it with a query.',
    detail:
      'Positive features and associative matrix multiplication let us change the order of operations. A separate key sum provides the denominator.',
    limit: 'The state has fixed size, but results differ from standard softmax.',
    finding:
      'With a fixed feature dimension, reordering the products reduces compute from quadratic to linear in sequence length. Generation keeps only the state and the normalization sum.',
  },
  performer: {
    alias: 'FAVOR+ random features',
    summary: 'Approximate the softmax kernel with random features.',
    detail:
      'Project Q and K onto random orthogonal directions, then use positive features for linear attention.',
    limit: 'Fewer features can increase approximation error.',
    finding:
      'FAVOR+ uses random features to avoid storing the full softmax matrix. The example fixes four directions for repeatable comparisons.',
  },
  retention: {
    alias: 'Multi-scale retention · RetNet',
    summary: 'Each head forgets older information at a different rate.',
    detail:
      'Accumulate decaying outer products of keys and values. The same operation supports parallel or token-by-token execution.',
    limit: 'Very old information fades over time.',
    finding:
      'RetNet expressed the computation in parallel, recurrent and chunkwise recurrent forms. Training runs in parallel. Decoding reads a fixed-size state regardless of context length.',
  },
  lightning: {
    alias: 'Blockwise linear attention',
    summary: 'Process each segment in parallel and pass state between segments.',
    detail: 'Linear attention combines comparisons inside a tile with memory accumulated in earlier tiles.',
    limit: 'Efficiency depends on tile size and hardware.',
    finding:
      'Lightning Attention-2 separated work within and between segments to reduce GPU memory traffic. The authors reported stable training and inference throughput even for long inputs.',
  },
  gla: {
    alias: 'Gated linear attention · GLA',
    summary: 'The input controls how much of each memory component to keep.',
    detail: 'A token-dependent gate scales the memory matrix before adding new information.',
    limit: 'A small gate may erase useful history.',
    finding:
      'A GLA Transformer trained at length 2K showed little degradation in perplexity when evaluated at 20K and beyond.',
  },
  delta: {
    alias: 'Delta rule',
    summary: 'Write only the difference between the predicted and incoming values.',
    detail:
      'Read memory with the current key and scale the error by a learning rate. This refreshes stale information for similar keys.',
    limit: 'The update can also change information associated with other similar keys.',
    finding:
      'In a comparison of 1.3B models trained on 100B tokens, DeltaNet achieved lower perplexity and higher zero-shot scores than Mamba and GLA.',
  },
  gdn: {
    alias: 'Gated delta rule · GDN',
    summary: 'Decay memory first, then correct the prediction error.',
    detail:
      'Separate head-wide forgetting from key-specific updates to erase old state and overwrite selected information.',
    limit: 'Too many keys in a fixed-size memory can interfere with one another.',
    finding:
      'Combining forgetting with selective overwrites outperformed Mamba2 and DeltaNet on tasks including in-context retrieval and length extrapolation.',
  },
  kda: {
    alias: 'Kimi Linear · KDA',
    summary: 'Set a separate forgetting rate for each key component.',
    detail:
      'This controls decay more finely than Gated DeltaNet. Kimi Linear interleaves these layers with MLA variants.',
    limit: 'Efficient execution requires parallelizing component-specific decay.',
    finding:
      'Compared with an all-MLA model, Kimi Linear combined KDA and MLA to cut KV cache size by up to 75% and deliver up to 6× decoding throughput at 1M tokens.',
  },
  product: {
    alias: 'Sequential delta updates',
    summary: 'Update memory several times per token.',
    detail:
      'Successive delta updates along different key directions increase how much the state can change in one step.',
    limit: 'Each extra update adds work per token.',
    finding:
      'Multiple updates increased the range of state transitions per step. The authors reported better state tracking, language modeling and generalization beyond training lengths than DeltaNet.',
  },
  gdn2: {
    alias: 'Separate gates · GDN-2',
    summary: 'Use different gates to erase and write memory.',
    detail:
      'After component-wise decay, control how much of the old prediction to subtract and how much new information to add independently.',
    limit: 'Independent gates require care with stability and extra computation.',
    finding:
      'For 1.3B models trained on 100B FineWeb-Edu tokens, separate erase and write gates were especially effective on long-context multi-key retrieval in RULER.',
  },
  sda: {
    alias: 'Grouped decay · SDA',
    summary: 'Share one forgetting rate across each group of channels.',
    detail: 'This sits between per-head and per-channel decay. The paper uses one rate per 16 key channels.',
    limit: 'Components in the same group cannot decay independently.',
    finding:
      'On Blackwell GPUs with 8K tokens, the forward and backward passes of FlashSDA were about 3× faster than the baseline KDA kernel in Flash Linear Attention.',
  },
  infini: {
    alias: 'Compressive memory',
    summary: 'Read recent tokens in detail and retrieve older segments from memory.',
    detail:
      'A gate combines softmax over the current segment with a linear memory read over earlier segments.',
    limit: 'Individual tokens in previous segments cannot be retrieved separately.',
    equation: 'L = φ(qᵢ)ᵀ S / (φ(qᵢ)ᵀ z)\noᵢ = 0.4 L + 0.6 Aᵢ(recent window)',
    finding:
      'Fixed-size compressed memory aims to handle long contexts. Evaluations included finding a passkey segment in 1M tokens and summarizing a 500K-token book.',
  },
  xl: {
    alias: 'Segment recurrence · Transformer-XL',
    summary: 'Use hidden states from the preceding segment as keys for the next one.',
    detail:
      'Freeze earlier states and concatenate them with the current segment. Relative positions preserve distance across the boundary.',
    limit: 'Direct access ends at the oldest cached segment.',
    finding:
      'Transformer-XL reduced context fragmentation at segment boundaries and reported a perplexity of 18.3 on WikiText-103.',
  },
  compressive: {
    alias: 'Compressed memory',
    summary: 'Compress evicted cache entries to keep them longer.',
    detail:
      'The current query reads both a recent window and a separate compressed memory for older entries.',
    limit: 'Compression blurs individual keys.',
    equation: 'P = Pool(KV_{past})\noᵢ = Attn(qᵢ, P ∪ recent KV)',
    finding:
      'By retaining older information, Compressive Transformer achieved perplexity of 17.1 on WikiText-103 and 0.97 bits per character on Enwik8.',
  },
  knn: {
    alias: 'External memory retrieval',
    summary: 'Find keys close to the query in external memory and combine them with recent context.',
    detail:
      'Keep past key-value pairs. Compute retrieval and local attention separately, then combine their outputs.',
    limit: 'Searching a large external memory adds latency.',
    equation: 'j* = argmax_{j∈past} qᵢᵀ kⱼ\noᵢ = 0.6 Aᵢ(recent window) + 0.4 v_{j*}',
    finding:
      'Memorizing Transformer improved steadily as external memory grew to 262K tokens. It could use functions and theorems first defined at test time.',
  },
  loglinear: {
    alias: 'Log-linear attention',
    summary: 'Split long histories into segments of different sizes and keep separate states.',
    detail:
      'Combine segment states according to the query. The number of states grows logarithmically with sequence length.',
    limit: 'Tracking several states requires more bookkeeping than single-state linear attention.',
    finding:
      'The design allows logarithmic growth in the state count with O(n log n) parallel work. The authors evaluated it with Mamba-2 and Gated DeltaNet.',
  },
  sdm: {
    alias: 'Sparse delta memory · SDM',
    summary: 'Update only selected addresses in a large memory with the delta rule.',
    detail: 'Read the prediction at the address specified by the key and write the error back only there.',
    limit: 'Writes to the same address can interfere with one another.',
    finding:
      'With compute and parameter counts matched, increasing the capacity of sparsely accessed memory improved in-context learning and long-context retrieval.',
  },
  relative: {
    alias: 'Relative position representations',
    summary: 'Include the distance between tokens in their comparison.',
    detail: 'Add a relative-distance vector to the key. Values can also receive a separate position vector.',
    limit: 'Distances beyond the configured maximum are hard to distinguish.',
    finding:
      'Compared with absolute positions on WMT14, BLEU improved by 1.3 for English to German and 0.3 for English to French.',
  },
  bucket: {
    alias: 'Relative distance buckets',
    summary: 'Apply the same score adjustment to similar distances.',
    detail: 'Learn a bias for each bucket, using narrow buckets nearby and wider ones farther away.',
    limit: 'This bias alone cannot distinguish distances in the same bucket.',
    finding:
      'T5 reduced the cost of a separate vector per distance by using 32 buckets. All layers share bias parameters, with distinct values per head.',
  },
  disentangled: {
    alias: 'Disentangled content and position',
    summary: 'Compare word content and relative position separately and across each other.',
    detail: 'Sum the content-to-content, content-to-position and position-to-content scores.',
    limit: 'This needs extra position projections and score calculations.',
    finding:
      'DeBERTa separated content from position and also improved the decoder. A single 1.5B-parameter model averaged 89.9 on SuperGLUE.',
  },
  rope: {
    alias: 'Rotary position embeddings · RoPE',
    summary: 'Rotate queries and keys by position to encode relative distance.',
    detail:
      'Rotating two vectors by the same angle preserves their dot product. Only the difference between their position angles matters.',
    limit: 'Performance can change beyond the training range.',
    finding:
      'The design uses absolute positions for rotation while the dot product encodes relative distance. RoFormer outperformed the position encodings tested in long-text classification.',
  },
  alibi: {
    alias: 'Linear position bias',
    summary: 'Subtract a larger penalty for more distant tokens.',
    detail: 'Each head uses a different slope to apply a distance penalty before softmax.',
    limit: 'Strong penalties can weaken useful distant signals.',
    finding:
      'A 1.3B model trained at 1,024 tokens and evaluated at 2,048 matched the perplexity of a sinusoidal model trained at 2,048. Training was 11% faster and used 11% less memory.',
  },
  qknorm: {
    alias: 'Query-key normalization · QKNorm',
    summary: 'Normalize vector lengths to focus on directional similarity.',
    detail:
      'Take the dot product of unit Q and K vectors, then apply a learned scale to control the score distribution.',
    limit: 'The original vector magnitudes no longer contribute directly.',
    finding:
      'Normalization reduces softmax saturation from large vector norms. On five low-resource translation pairs from TED Talks and IWSLT 2015, it beat previous best results by an average of 0.928 BLEU.',
  },
  fox: {
    alias: 'Forgetting gate · FoX',
    summary: 'Reduce past scores using a forgetting rate for each intervening token.',
    detail:
      'Add the log forget gates between key and query to the score. This makes the distance effect context dependent.',
    limit: 'A useful key that gets suppressed receives little weight after softmax.',
    finding:
      'FoX outperformed the baseline Transformer on long-context language modeling and length extrapolation and performed similarly on long-context applications.',
  },
  sparsemax: {
    alias: 'Sparse simplex projection',
    summary: 'Subtract a common threshold from the scores and clip negative results to zero.',
    detail: 'Each row gets a threshold that makes its weights sum to one. If the best score leads by at least one, a single key gets all the weight.',
    limit: 'A small change below the threshold leaves the weight at zero, so no gradient flows through that score.',
    finding: 'The authors compared sparsemax, softmax and independent logistic attention on the SNLI natural language inference task.',
  },
  entmax: {
    alias: 'Entmax with alpha = 1.5',
    summary: 'Halve each score and square the part above a shared threshold.',
    detail: 'Choose the threshold so the squared terms sum to one. Compare the number of surviving keys with Sparsemax on the same scores.',
    limit: 'This example uses bisection, which reads each row of scores repeatedly.',
    finding: 'The paper studied sparse attention and sparse output distributions separately in machine translation and morphological inflection.',
  },
  sigmoid: {
    alias: 'Sigmoid gating',
    summary: 'Open or close each connection independently.',
    detail: 'Apply sigmoid to each score without requiring the weights to sum to one.',
    limit: 'Output scale can vary with length, making bias selection important.',
    finding:
      'With normalization adjustments, performance was similar to softmax on language, vision and speech tasks. The inference kernel ran 17% faster than FlashAttention-2 on H100.',
  },
  diff: {
    alias: 'Differential attention · DIFF',
    summary: 'Subtract two attention distributions to reduce signals they share.',
    detail:
      'Compute softmax for two Q and K pairs, then subtract a scaled copy of the second distribution from the first.',
    limit: 'Coefficients can be negative and cannot be interpreted as probabilities.',
    finding:
      'By reducing common noise, Diff Transformer reduced hallucinations in question answering and summarization and was more robust to example order in in-context learning.',
  },
  gated: {
    alias: 'Output gating',
    summary: 'Control how much information passes through after aggregation.',
    detail:
      'A sigmoid gate derived from the query input scales the head output, controlling how much of the values gets through.',
    limit: 'The gate requires an extra projection.',
    finding:
      'Query-dependent gating reduced the concentration of attention on initial tokens and improved performance beyond the training context length.',
  },
  sinklogit: {
    alias: 'Learnable sink',
    summary: 'Reserve some attention weight without assigning it to any token.',
    detail: 'Include a learned score per head in the softmax denominator and give its share a value of zero.',
    limit: 'Weights on actual tokens sum to less than one.',
    finding:
      'The gpt-oss model card describes adding a learnable term to the denominator so a head can choose to attend to no token.',
  },
  talking: {
    alias: 'Cross-head mixing',
    summary: 'Mix scores and weights across heads.',
    detail:
      'Linear transformations along the head axis let heads exchange information before and after softmax.',
    limit: 'Exchanging information adds computation and memory traffic.',
    finding:
      'Communication across heads reduced masked language modeling perplexity and improved transfer to reading comprehension and question answering.',
  },
  moh: {
    alias: 'Head selection · MoH',
    summary: 'Select a subset of heads for each word and combine their outputs.',
    detail: 'Use shared heads alongside routed heads. Their contributions vary by token.',
    limit: 'Routing needs to avoid overloading a few heads.',
    equation: 'Oᵢ = Σ_{h∈selected} g_{ih} H_{ih}',
    finding:
      'After further training, MoH-LLaMA3-8B averaged 64.0% accuracy across 14 benchmarks using 75% of its heads. The example selects two of four heads.',
  },
  attnres: {
    alias: 'Attention residuals · AttnRes',
    summary: 'Learn how much information to take from each earlier layer.',
    detail:
      'Attention runs along depth. A layer-specific query weights earlier hidden states at the same position.',
    limit: 'Keeping layer outputs costs memory, so some variants group layers into blocks.',
    finding:
      'When trained on 1.4 trillion tokens with Kimi Linear, layer output magnitudes and gradients were more evenly distributed and all evaluated downstream tasks improved.',
  },
  linformer: {
    alias: 'Low-rank projection',
    summary: 'Project long key and value sequences into shorter ones.',
    detail: 'Multiply along the sequence axis by small matrices. Queries read only the projected positions.',
    limit: 'A poor low-rank approximation loses information.',
    finding:
      'With a fixed projected length, time and memory scale linearly with sequence length. The authors reported task performance similar to the baseline Transformer.',
  },
  nystrom: {
    alias: 'Nyström approximation',
    summary: 'Approximate all connections with a few representative queries and keys.',
    detail: 'A pseudoinverse of the landmark matrix connects the two matrices relating tokens and landmarks.',
    limit: 'Results depend on landmark placement and the stability of the inverse approximation.',
    finding:
      'Landmarks reduced the cost of long sequences. Results on GLUE and IMDB were broadly similar to standard self-attention, with small gains on some tasks.',
  },
  flash: {
    alias: 'Tiled online softmax · FlashAttention-2 · FlashAttention-3 · FlashAttention-4',
    summary: 'Accumulate exact attention tile by tile without storing the full score matrix.',
    detail:
      'Rescale the denominator and weighted sum when a new maximum appears. Later versions improve work distribution, asynchronous execution and hardware-specific pipelines.',
    limit: 'Memory traffic falls, but all pairs still require computation.',
    finding:
      'By reducing GPU memory traffic while preserving exact attention, end-to-end BERT-large training at length 512 ran 15% faster than the previous MLPerf 1.1 record.',
  },
  paged: {
    alias: 'Paged KV cache',
    summary: 'Use a page table to read scattered KV blocks in sequence.',
    detail:
      'Map logical token positions to physical memory blocks to reduce wasted space and duplicate storage during serving.',
    limit: 'Page table lookups and block management add overhead.',
    finding:
      'At comparable latency, vLLM delivered 2–4× the throughput of systems including FasterTransformer and Orca. This measures the whole serving system, including paging.',
  },
  ring: {
    alias: 'Distributed ring computation',
    summary: 'Keep queries local and circulate KV blocks between neighboring devices.',
    detail:
      'Each device accumulates incoming blocks. After a full rotation, every device has read the entire context.',
    limit: 'Efficiency requires sufficient overlap between communication and computation.',
    finding:
      'Overlapping transfers with computation allowed contexts beyond a single device’s memory. Compared with earlier memory-efficient Transformers, the maximum length gain scaled up to the number of devices.',
  },
  h2o: {
    alias: 'Heavy-Hitter Oracle · H2O',
    summary: 'Keep recent tokens and those that received substantial attention in the past.',
    detail: 'Accumulate attention received so far. Evict low-contribution tokens first when the cache fills.',
    limit: 'Evicted keys remain inaccessible even if later queries need them.',
    equation: 'cⱼ = Σ_{t≤i} a_{tj}\nJᵢ = recent window ∪ Top1_{past}(cⱼ)',
    finding:
      'On OPT-6.7B and OPT-30B, an implementation with a 20% heavy-hitter ratio delivered up to 3× the throughput of FlexGen.',
  },
  snapkv: {
    alias: 'Observation window compression',
    summary: 'Each head retains earlier positions favored by the end of the prompt.',
    detail:
      'Aggregate scores in a short observation window and pool nearby positions to choose cache entries for generation.',
    limit: 'A shift in focus during generation may leave useful information out of reach.',
    equation: 'cⱼ = Σ_{t∈observation} a_{tj}\nJᵢ = observation window ∪ Top1_{past}(cⱼ)',
    finding:
      'With 16K input tokens, generation speed reached 3.6× and memory efficiency 8.2× the baseline. Performance remained similar across 16 long-context datasets.',
  },
  quest: {
    alias: 'Query-aware page selection',
    summary: 'Estimate each page’s maximum possible score to decide which pages to read.',
    detail: 'Store per-component key minima and maxima. Use the query signs to bound the score from above.',
    limit: 'Loose bounds can admit irrelevant pages.',
    finding:
      'Fetching only selected pages sped up self-attention by up to 2.23× with minimal accuracy loss on tasks requiring long-range dependencies.',
  },
  minference: {
    alias: 'Dynamic prefill',
    summary: 'Use per-head patterns to reduce the initial cost of reading a long prompt.',
    detail:
      'Choose patterns such as vertical and diagonal lines, blocks, or initial tokens and a window. Fill in important positions for each input.',
    limit: 'Pattern selection requires advance analysis and input-specific search.',
    equation:
      'cⱼ = Σ_{t∈observation} a_{tj}\nJᵢ = Top1_{past}(cⱼ) ∪ last 2 positions\nor Jᵢ = {0} ∪ last 3 positions',
    finding:
      'The authors picked sparse patterns by input and head without further training. On A100 GPUs, prefill ran up to 10× faster for long-context models including LLaMA-3-1M.',
  },
  kivi: {
    alias: 'Low-bit KV quantization',
    summary: 'Store older keys and values at low precision along different axes.',
    detail: 'Quantize keys per channel and values per token, keeping the latest segment at higher precision.',
    limit: 'Rounding introduces errors in exchange for storage savings.',
    finding:
      'On Llama, Falcon and Mistral, a 2-bit KV cache reduced peak memory including model weights to about 38% of baseline and increased throughput to 2.35–3.47×.',
  },
  sage: {
    alias: '8-bit attention',
    summary: 'Center the keys before taking low-precision dot products.',
    detail:
      'Subtracting a common vector from all keys preserves softmax for each query in exact arithmetic. Then quantize Q and K.',
    limit: 'Integer rounding introduces small score errors.',
    finding:
      'The authors measured about 2.1× the operations per second of FlashAttention-2 and 2.7× that of xFormers. These figures measure kernel throughput only.',
  },
  async: {
    alias: 'Asynchronous attention',
    summary: 'Delay the use of attention results to overlap long cache reads with other work.',
    detail: 'Send a query early and pass the result to a later step once it is ready.',
    limit: 'The change in information flow requires separate training and validation.',
    finding:
      'For contexts from 128K to 10M, the authors reported a 1.9–4.9× decoding speedup for dense GPU attention. Average accuracy fell by 0.3 percentage points, with no prefill speedup.',
  },
  additive: {
    alias: 'Bahdanau attention',
    summary:
      'Combine the decoder state and each source word by addition, then score them with a small network.',
    detail:
      'Revisiting the source at each output position reduces the burden of fitting everything into a single fixed-length vector.',
    limit: 'Each pair of positions needs a nonlinear function.',
    finding:
      'The design eased the fixed-length encoding bottleneck. English to French translation results were comparable to contemporary phrase-based systems.',
  },
  luong: {
    alias: 'Luong attention',
    summary: 'Multiply the decoder state and source representation to score relevance.',
    detail:
      'Score with a dot product or insert a learned matrix between the vectors. The authors studied global and local alignment.',
    limit: 'Global attention reads every source position and gets expensive for long sentences.',
    equation: 's_{ij} = qᵢᵀ kⱼ or qᵢᵀ W kⱼ\noᵢ = Σⱼ softmax(sᵢ)ⱼ vⱼ',
    finding:
      'In English–German translation experiments, local attention gained 5.0 BLEU over a model without attention. This example shows the global dot-product variant.',
  },
}

const categories = {
  '기본 어텐션': 'Attention basics',
  '헤드와 KV 공유': 'Heads and KV sharing',
  '고정 희소 패턴': 'Fixed sparse patterns',
  '동적 희소 선택': 'Dynamic sparse selection',
  '선형 어텐션과 메모리': 'Linear attention and memory',
  '위치와 점수 변형': 'Position and scoring',
  '근사와 추론 최적화': 'Approximation and inference',
  '초기 어텐션': 'Early attention methods',
}
const examples = {
  'Transformer 디코더': 'Transformer decoder',
  'CLA 논문': 'CLA paper',
  'Gemma 4 31B 전역 층': 'Gemma 4 31B global layers',
  'Shaw 외': 'Shaw et al.',
  'Luong 외': 'Luong et al.',
}

export function englishCatalog(groups, methods, notes) {
  const translatedNotes = {}
  const translated = methods.map((m) => {
    const { equation, finding, ...text } = english[m.id]
    translatedNotes[m.id] = [equation ?? notes[m.id][0], finding]
    return {
      ...m,
      ...text,
      category: categories[m.category],
      examples: m.examples.map((e) => ({ ...e, name: examples[e.name] ?? e.name })),
    }
  })
  return {
    groups: groups.map((g, i) => ({
      name: categories[g.name],
      techniques: translated.filter((m) => m.group === i),
    })),
    methods: translated,
    notes: translatedNotes,
  }
}
