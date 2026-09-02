import type { AttentionFamily, AttentionTechnique } from './attentionTechniques';

export type Language = 'ko' | 'en';

type EnglishTechniqueCopy = {
  summary: string;
  intuition: string;
  formulaNote: string;
  complexity: string;
  memory: string;
  exactness: string;
  kvCache: string;
  comparedWithSelfAttention: string;
  strengths: string[];
  tradeoffs: string[];
  modelNotes: string[];
};

export type LocalizedTechniqueCopy = Omit<EnglishTechniqueCopy, 'modelNotes'> & {
  family: string;
  status: string;
  listName: string;
  secondaryName: string;
  modelNotes: string[];
};

export const familyNames: Record<Language, Record<AttentionFamily, string>> = {
  ko: {
    '기초 구조': '기초 구조',
    'KV 효율화': 'KV 효율화',
    '희소 패턴': '희소 패턴',
    '선형·근사': '선형·근사',
    '실행 최적화': '실행 최적화',
    '신흥 구조': '신흥 구조'
  },
  en: {
    '기초 구조': 'Foundation',
    'KV 효율화': 'KV efficiency',
    '희소 패턴': 'Sparse pattern',
    '선형·근사': 'Linear / approximate',
    '실행 최적화': 'Systems',
    '신흥 구조': 'Emerging'
  }
};

const statusNames: Record<Language, Record<AttentionTechnique['status'], string>> = {
  ko: {
    '표준': '표준',
    '실전 채택': '실전 채택',
    '연구 단계': '연구 단계',
    '서빙 기술': '서빙 기술'
  },
  en: {
    '표준': 'Standard',
    '실전 채택': 'Deployed',
    '연구 단계': 'Research',
    '서빙 기술': 'Serving system'
  }
};

export const englishTechniqueCopy: Record<string, EnglishTechniqueCopy> = {
  'self-attention': {
    summary: 'The Transformer baseline: Q, K, and V from one sequence score every token pair.',
    intuition: 'Each token compares what it seeks (Q) with every token’s index (K), then mixes the matching content (V).',
    formulaNote: 'Dividing by √dₖ keeps large dot products from saturating softmax as the head dimension grows.',
    complexity: 'O(n²d)',
    memory: 'O(n²)',
    exactness: 'Exact softmax',
    kvCache: '100% MHA baseline',
    comparedWithSelfAttention: 'This is the reference point. It offers direct token-to-token interaction, but cost grows quadratically with sequence length.',
    strengths: ['Direct interaction between every token pair', 'Parallel computation on GPUs', 'Simple, general-purpose structure'],
    tradeoffs: ['The n² score matrix limits long contexts', 'Autoregressive decoding needs a large KV cache'],
    modelNotes: ['Introduced as MHA in the encoder and decoder', 'Decoder built on masked self-attention', 'MHA combined with RoPE']
  },
  'causal-attention': {
    summary: 'Masks future positions to −∞ so each token can attend only to itself and earlier tokens.',
    intuition: 'The model cannot look ahead: position t can read positions 0 through t, but nothing after them.',
    formulaNote: 'After masking and softmax, every future position receives exactly zero weight.',
    complexity: 'Training O(n²d)',
    memory: 'Training O(n²)',
    exactness: 'Exact on allowed positions',
    kvCache: '100% MHA baseline',
    comparedWithSelfAttention: 'The score rule is unchanged, but the upper triangle is blocked. This directed flow enables next-token prediction.',
    strengths: ['Required for autoregressive generation', 'All training positions can still run in parallel'],
    tradeoffs: ['Full history still has quadratic cost', 'Token generation remains sequential'],
    modelNotes: ['Default mask for decoder-only language models', 'Autoregressive Transformer', 'Causal attention with a sliding window']
  },
  'multi-head-attention': {
    summary: 'Splits Q, K, and V across representation subspaces so several relationships can be learned in parallel.',
    intuition: 'Different heads can specialize in syntax, reference, distance, or other signals instead of forcing one view to cover all of them.',
    formulaNote: 'Each head has its own Q/K/V projections; Wᴼ mixes the concatenated head outputs.',
    complexity: 'O(n²d)',
    memory: 'O(n² + nHdₕ)',
    exactness: 'Exact softmax',
    kvCache: 'H K/V heads',
    comparedWithSelfAttention: 'Runs H attention heads in parallel. The asymptotic cost is unchanged, but decoding stores K/V for every head.',
    strengths: ['Captures different relationships across heads', 'Well-tested baseline'],
    tradeoffs: ['KV reads scale with the number of heads', 'Some heads may be redundant'],
    modelNotes: ['96 attention heads in the 175B model', 'MHA configurations vary by model size']
  },
  'multi-query-attention': {
    summary: 'Keeps multiple Q heads but shares one K/V head across them, reducing cache size and decode bandwidth.',
    intuition: 'There are several questions, but every question uses the same index and content store.',
    formulaNote: 'Unlike MHA, Wᴷ and Wⱽ do not carry a head index.',
    complexity: 'O(n²d)',
    memory: 'Score matrix O(n²)',
    exactness: 'Exact softmax',
    kvCache: 'One K/V head · about 1/H',
    comparedWithSelfAttention: 'The attention pattern and softmax stay the same; only K/V heads are shared. Decoding is cheaper, with a possible capacity tradeoff.',
    strengths: ['Much smaller KV cache and read bandwidth', 'Useful for large decode batches'],
    tradeoffs: ['All Q heads share one K/V representation', 'Quality can fall relative to MHA'],
    modelNotes: ['MQA for fast, large-batch inference at 8K context', 'MQA for efficient large-scale decoding']
  },
  'grouped-query-attention': {
    summary: 'Groups Q heads and gives each group one shared K/V head, balancing MHA quality and MQA efficiency.',
    intuition: 'Question heads form teams; each team shares its own index and content store.',
    formulaNote: 'g(i) maps Q head i to a KV group. G=H gives MHA; G=1 gives MQA.',
    complexity: 'O(n²d)',
    memory: 'Score matrix O(n²)',
    exactness: 'Exact softmax',
    kvCache: 'G K/V heads · about G/H',
    comparedWithSelfAttention: 'Only the number of K/V heads changes. Token connectivity is unchanged, while cache size sits between MHA and MQA.',
    strengths: ['Quality close to MHA', 'Decode efficiency close to MQA', 'Can uptrain existing MHA checkpoints'],
    tradeoffs: ['The group count becomes a design choice', 'Less independent K/V capacity per Q head'],
    modelNotes: ['GQA in the largest Llama 2 model', 'GQA with Sliding Window Attention', 'GQA with alternating local and global attention']
  },
  'multi-head-latent-attention': {
    summary: 'Compresses K/V into a low-dimensional latent vector for caching, then reconstructs head representations when needed.',
    intuition: 'Cache a compact source representation instead of storing every finished K/V head.',
    formulaNote: 'Production MLA also separates the RoPE path. The central cache stores only cᴷⱽ during decoding.',
    complexity: 'Attention O(n²d)',
    memory: 'Low-dimensional latent cache',
    exactness: 'Learned compressed representation',
    kvCache: 'Substantially below MHA in the paper',
    comparedWithSelfAttention: 'MLA changes how K/V are represented. Unlike MQA or GQA sharing, it compresses them into a learned latent space.',
    strengths: ['Very small KV cache', 'Reconstruction retains per-head capacity', 'Efficient long-context decoding'],
    tradeoffs: ['More complex projection and absorption rules', 'Needs a separate path for RoPE', 'Not a drop-in MHA implementation'],
    modelNotes: ['First production use of MLA', '671B MoE retaining MLA', 'Reasoning model based on DeepSeek-V3-Base']
  },
  'sliding-window-attention': {
    summary: 'Restricts each token to a fixed local window, making attention linear in sequence length for constant window size.',
    intuition: 'Read recent context instead of the full history; deeper layers let information travel farther.',
    formulaNote: 'With causal window size w, each query attends to at most w keys.',
    complexity: 'O(nwd)',
    memory: 'O(nw)',
    exactness: 'Exact inside the window',
    kvCache: 'O(w) active window',
    comparedWithSelfAttention: 'Each token connects to w nearby tokens rather than all n tokens. Cost falls, but direct access outside the window disappears.',
    strengths: ['Linear scaling for fixed window size', 'Efficient when recent context dominates', 'Regular pattern suits optimized kernels'],
    tradeoffs: ['Weak direct retrieval of distant information', 'Effective receptive field depends on depth and window size'],
    modelNotes: ['SWA combined with GQA', 'Alternating local and global layers']
  },
  'local-global-attention': {
    summary: 'Uses local windows for most connections and a small number of global tokens or layers for long-range access.',
    intuition: 'Dense local streets handle nearby traffic; a few transfer hubs connect distant regions.',
    formulaNote: '𝒢 denotes globally connected tokens. Gemma 2 instead alternates local and global layers.',
    complexity: 'O(nw + n|𝒢|)',
    memory: 'Sparse O(nw)',
    exactness: 'Exact on selected edges',
    kvCache: 'Reduced by pattern',
    comparedWithSelfAttention: 'Local sparsity cuts cost, while a small global route restores some long-range connectivity.',
    strengths: ['Balances local and distant information', 'Useful for documents and query-focused tasks'],
    tradeoffs: ['Requires a global-token or global-layer design', 'Information paths differ from dense attention'],
    modelNotes: ['Local window plus task-selected global tokens', 'Local, global, and random edges', 'Alternating local and global layers']
  },
  'lsh-attention': {
    summary: 'Hashes similar Q/K vectors into buckets and computes attention only within matching buckets.',
    intuition: 'Group likely matches first, then compare tokens only inside each group.',
    formulaNote: 'Reformer shares Q and K and uses multiple hash rounds to reduce missed collisions.',
    complexity: 'O(n log n)',
    memory: 'O(n log n)',
    exactness: 'Hash-based approximation',
    kvCache: 'Implementation-dependent',
    comparedWithSelfAttention: 'Candidates are selected by vector similarity rather than position. It does not guarantee every pair is examined.',
    strengths: ['Content-dependent sparsity', 'Lower theoretical cost for long sequences'],
    tradeoffs: ['Hashing and sorting overhead', 'Irregular GPU access', 'Limited adoption in mainstream generative LLMs'],
    modelNotes: ['Research model introducing LSH attention']
  },
  'performer': {
    summary: 'Approximates the softmax kernel with positive orthogonal random features and reorders the computation for linear scaling.',
    intuition: 'Map Q and K to a smaller feature space and summarize KᵀV before applying each query, avoiding an n×n score matrix.',
    formulaNote: 'Reassociation avoids the n×n matrix. φ is the FAVOR+ random feature map.',
    complexity: 'O(nd²)',
    memory: 'O(nd)',
    exactness: 'Approximate softmax kernel',
    kvCache: 'Can use summarized state',
    comparedWithSelfAttention: 'It does not materialize every score. Linear scaling comes with approximation error and a feature-count choice.',
    strengths: ['Linear scaling in sequence length', 'No fixed sparse pattern required'],
    tradeoffs: ['Random-feature approximation error', 'Can underperform dense attention on exact retrieval'],
    modelNotes: ['Experiments on text, proteins, and images']
  },
  'flash-attention': {
    summary: 'An exact execution algorithm that tiles work in GPU SRAM and uses online softmax to reduce HBM traffic.',
    intuition: 'Compute and accumulate small tiles on fast on-chip memory instead of writing the full score matrix to HBM.',
    formulaNote: 'The result matches standard attention; only operation order and memory movement change.',
    complexity: 'Arithmetic O(n²d)',
    memory: 'O(n) auxiliary memory',
    exactness: 'Exact attention',
    kvCache: 'Architecture unchanged',
    comparedWithSelfAttention: 'This is not a new attention pattern. It evaluates the same dense attention with IO-aware scheduling.',
    strengths: ['Faster training and prefill without approximation', 'Avoids storing the n×n score matrix', 'Widely deployed kernel family'],
    tradeoffs: ['Arithmetic remains quadratic', 'Performance depends on hardware and kernel support'],
    modelNotes: ['Paper experiments validate exact attention speedups', 'Kernel can replace execution without changing model weights']
  },
  'ring-attention': {
    summary: 'Shards a sequence across devices and circulates K/V blocks around a ring while computing exact blockwise attention.',
    intuition: 'Each GPU keeps its Q block while K/V blocks travel around the ring until every pair has met.',
    formulaNote: 'Online-softmax statistics are merged across blocks to reproduce full softmax.',
    complexity: 'Total O(n²d)',
    memory: 'About O(n/p) per device',
    exactness: 'Exact attention',
    kvCache: 'Sharded across devices',
    comparedWithSelfAttention: 'Connectivity and equations stay intact; sequence storage and computation are distributed across devices.',
    strengths: ['Context length scales with device count', 'Overlaps communication and computation', 'No approximation'],
    tradeoffs: ['Requires multi-device communication', 'Does not reduce single-GPU latency'],
    modelNotes: ['Long-context language and reinforcement-learning experiments']
  },
  'paged-attention': {
    summary: 'Stores KV cache in fixed-size, non-contiguous blocks, reducing fragmentation and duplication during serving.',
    intuition: 'Allocate small pages as needed instead of reserving one long contiguous region for every request.',
    formulaNote: 'This changes KV address translation and memory management, not the attention score equation.',
    complexity: 'Same equation as the model',
    memory: 'Less fragmentation and duplication',
    exactness: 'Same model result',
    kvCache: 'Page-level allocation and sharing',
    comparedWithSelfAttention: 'The trained model is unchanged. Only the physical layout of the serving-time KV cache changes.',
    strengths: ['Lower KV-cache fragmentation', 'Block sharing between requests', 'Larger continuous batches'],
    tradeoffs: ['More complex serving engine', 'Does not reduce the model’s n² arithmetic'],
    modelNotes: ['LLM serving system implementing PagedAttention']
  },
  'differential-attention': {
    summary: 'Subtracts two softmax attention maps to cancel common noise and emphasize relevant context.',
    intuition: 'Subtract two similar images: shared background fades while distinct signals remain.',
    formulaNote: 'A learned scalar λ controls how strongly the secondary map is subtracted.',
    complexity: 'O(n²d)',
    memory: 'Dense-attention based',
    exactness: 'New exact operation',
    kvCache: 'Additional Q/K paths',
    comparedWithSelfAttention: 'Weights are the difference of two maps rather than one probability distribution, so they can be negative.',
    strengths: ['Suppresses irrelevant context noise', 'Can produce focused attention patterns', 'Potential long-context retrieval benefits'],
    tradeoffs: ['Computes two attention maps', 'Broad deployment in public production models is not yet established'],
    modelNotes: ['Language-model scaling experiments in the paper']
  },
  'native-sparse-attention': {
    summary: 'Jointly trains compressed global context, selected important blocks, and a recent local window in one sparse design.',
    intuition: 'Read a document summary, inspect a few selected source passages, and keep the most recent text at full detail.',
    formulaNote: 'A learned gate combines compression, selection, and sliding-window outputs.',
    complexity: 'Linear under a fixed selection budget',
    memory: 'Sparse blocks',
    exactness: 'Learned sparse pattern',
    kvCache: 'Selection and compression paths',
    comparedWithSelfAttention: 'Sparsity is trained from the start rather than pruning dense attention after training; hardware efficiency is part of the design.',
    strengths: ['Combines global summary, precise selection, and local detail', 'Sparse in training and inference', 'Designed around GPU block operations'],
    tradeoffs: ['Complex implementation and custom kernels', 'Broad model adoption was early at publication time'],
    modelNotes: ['Pretraining and inference experiments at 64K context']
  },
  'kimi-linear': {
    summary: 'Combines Kimi Delta Attention state updates with MLA layers to mix finite-state memory and full attention.',
    intuition: 'Update a compact recurrent state instead of retaining every past token, then use occasional full-attention layers for direct recall.',
    formulaNote: 'The displayed equation is a delta-rule state update; KDA adds channel-wise gating and hardware-efficient transitions.',
    complexity: 'Linear state update per token',
    memory: 'Fixed-size recurrent state',
    exactness: 'State-based replacement',
    kvCache: 'Below MLA in reported experiments',
    comparedWithSelfAttention: 'Past context is accumulated into fixed-size state instead of an n×n score matrix. MLA layers supplement exact recall.',
    strengths: ['Small cache for long contexts', 'Parallel training and recurrent decoding', 'Can be mixed with MLA'],
    tradeoffs: ['Cannot revisit every past token independently', 'Recent architecture with a developing ecosystem'],
    modelNotes: ['Open checkpoint combining KDA and MLA']
  },
  'attention-sinks': {
    summary: 'Keeps a few initial sink-token KVs plus a recent window so an existing LLM can process continuing streams without retraining.',
    intuition: 'Discard old dialogue while retaining a few opening anchor tokens and the most recent conversation in cache.',
    formulaNote: 'Cache s initial sinks and w recent tokens. Sink tokens absorb otherwise unused softmax mass even when they carry little semantic content.',
    complexity: 'Decode O((s+w)d)',
    memory: 'Fixed KV O(s+w)',
    exactness: 'Exact over retained cache',
    kvCache: 'Initial sinks + recent window',
    comparedWithSelfAttention: 'It drops most historical KVs. Initial sinks prevent the collapse seen with a plain sliding cache, but removed middle context cannot be retrieved.',
    strengths: ['Applies to existing LLMs without retraining', 'Cache stays constant with stream length', 'Useful for long-running dialogue'],
    tradeoffs: ['Forgets old details', 'Does not expand the model’s true context window', 'Requires sink and window choices'],
    modelNotes: ['Up to four-million-token streaming experiments without retraining']
  },
  'infini-attention': {
    summary: 'Combines exact causal attention inside a segment with compressed linear memory of prior segments for bounded-memory long inputs.',
    intuition: 'Read the current page verbatim while consulting an evolving compressed notebook for all previous pages.',
    formulaNote: 'The fixed-size memory M survives segment boundaries, and a learned gate mixes local attention with memory retrieval.',
    complexity: 'O(nwd) for fixed segments',
    memory: 'Fixed compressed memory + local window',
    exactness: 'Exact local + compressed long-term',
    kvCache: 'Segment-local KV',
    comparedWithSelfAttention: 'Earlier tokens are accumulated into fixed-size memory rather than retained as separate KVs, so long-term recall is compressed rather than dense.',
    strengths: ['Long-term memory independent of input length', 'Combines exact local and compressed global paths', 'Supports streaming inference'],
    tradeoffs: ['Compression can lose details', 'No confirmed broad production-model adoption', 'More complex segment and memory logic'],
    modelNotes: ['Research experiments on 1M passkey retrieval and 500K book summarization']
  },
  'gated-deltanet': {
    summary: 'Uses a gate to erase obsolete matrix state and a delta rule to correct only the prediction error associated with the current key.',
    intuition: 'Selectively erase an external notebook, then revise only what the new observation proves wrong.',
    formulaNote: 'Gₜ controls rapid forgetting while the delta term performs targeted key-specific updates; chunk algorithms enable parallel training.',
    complexity: 'Linear state update per token',
    memory: 'Fixed-size matrix state',
    exactness: 'State-based replacement',
    kvCache: 'Recurrent state instead of full KV',
    comparedWithSelfAttention: 'History is compressed into one matrix rather than scored token by token. This gives linear cost but prevents arbitrary independent rereading of every token.',
    strengths: ['Fixed memory and linear decoding', 'Selective memory through gates and delta updates', 'Deployed in modern hybrid LLMs'],
    tradeoffs: ['Exact long-range retrieval can trail full attention', 'Needs recurrent and chunk kernels', 'State dimension is a design choice'],
    modelNotes: ['Gated DeltaNet in 75% of layers', 'Three GDN layers for every gated full-attention layer']
  },
  'lightning-attention': {
    summary: 'Splits linear attention into intra-block and inter-block work, passing accumulated state only across block boundaries to stabilize long-sequence throughput.',
    intuition: 'Process tokens together within each page and pass only a compact summary between pages.',
    formulaNote: 'Causal execution separates masked intra-block work from inter-block accumulation, replacing token-wise cumsum bottlenecks with matrix multiplications.',
    complexity: 'O(nd²), linear in length',
    memory: 'Fixed state + block buffer',
    exactness: 'Linear-attention replacement',
    kvCache: 'Fixed recurrent state',
    comparedWithSelfAttention: 'It replaces the n×n softmax matrix with blockwise linear state and targets stable hardware throughput as sequence length grows.',
    strengths: ['Targets constant throughput on long sequences', 'Uses block GEMMs efficiently', 'Deployed in million-token models'],
    tradeoffs: ['Not equivalent to softmax attention', 'Exact retrieval relies on hybrid layers', 'Needs specialized kernels and parallelism'],
    modelNotes: ['456B MoE using Lightning Attention and 1M-token training context', 'Vision-language continuation of the same backbone']
  },
  'mixture-of-block-attention': {
    summary: 'Partitions context into KV blocks and routes each query to its top-scoring blocks, applying the Mixture-of-Experts idea to long-context attention.',
    intuition: 'Select the few chapters most relevant to the question before reading their full text.',
    formulaNote: 'Routing uses representative block keys; exact causal attention runs within selected blocks and can transition naturally from full to sparse training.',
    complexity: 'Linear in selected blocks',
    memory: 'Dynamic sparse blocks',
    exactness: 'Exact inside selected blocks',
    kvCache: 'Full KV with selective reads',
    comparedWithSelfAttention: 'Queries dynamically choose content-based blocks instead of using a fixed window. Compute and bandwidth become sparse, although all KVs may remain stored.',
    strengths: ['Content-dependent block routing', 'Continuous full-to-sparse transition', 'Deployed for Kimi long-context requests'],
    tradeoffs: ['The router can miss relevant blocks', 'Does not automatically shrink stored KV', 'Needs efficient block kernels'],
    modelNotes: ['MoBA deployed for long-context requests', 'Research checkpoints evaluating full-to-sparse transition and very long context']
  },
  'deepseek-sparse-attention': {
    summary: 'A lightweight indexer scores important past tokens for each query, then core attention reads only the top-k KVs for fine-grained long-context retrieval.',
    intuition: 'A cheap index first finds candidate sentences across a document; expensive attention reads only the selected originals.',
    formulaNote: 'A low-dimensional indexer is trained against full-attention distributions, after which MLA core attention runs only on selected tokens.',
    complexity: 'Core attention O(nkd)',
    memory: 'Full latent KV + top-k reads',
    exactness: 'Learned token selection',
    kvCache: 'MLA latent + indexer key',
    comparedWithSelfAttention: 'A cheap token-level indexer replaces expensive core attention over every past position, introducing index cost and selection risk.',
    strengths: ['Fine-grained token selection', 'Long-context efficiency combined with MLA', 'Deployed in public large models'],
    tradeoffs: ['Indexer training and cache are required', 'Top-k selection can bottleneck information', 'Depends on specialized sparse kernels'],
    modelNotes: ['Public reasoning model adding DSA over MLA', 'DSA for efficient long-context inference']
  },
  'qwen-sparse-attention': {
    summary: 'Compresses keys into micro-blocks before routing, reducing the quadratic cost of the sparse indexer itself in Qwen’s newest hybrid attention.',
    intuition: 'Index short paragraph summaries first, then expand selected paragraphs back to token-level detail.',
    formulaNote: 'Pooling r keys into each micro-block cuts index work by about 1/r before the selected mask is expanded to token resolution.',
    complexity: 'Indexer O(n²/r) + sparse core',
    memory: 'Compressed indexer + selected blocks',
    exactness: 'Learned block selection',
    kvCache: 'GDN state + QSA-layer KV',
    comparedWithSelfAttention: 'Global-attention layers remain, but a compressed block indexer selects which regions to read. It specifically lowers routing cost relative to token-level DSA.',
    strengths: ['Compresses indexer cost', 'Complements Gated DeltaNet layers', 'Designed for million-token prefill'],
    tradeoffs: ['Very new with early kernel support', 'Block pooling can hide fine signals', 'Tied to Qwen’s hybrid design'],
    modelNotes: ['One QSA layer after every three GDN layers']
  },
  'attention-residuals': {
    summary: 'Replaces unit-weight residual accumulation with content-dependent softmax selection over earlier layer or block representations.',
    intuition: 'Instead of stacking every earlier result equally, retrieve only the intermediate representations needed by the current layer.',
    formulaNote: 'Here Q/K/V refer to Transformer layers or blocks, not token positions. Block AttnRes groups layers to reduce memory.',
    complexity: 'Full O(L²d), Block O(LBd)',
    memory: 'Earlier layer or block states',
    exactness: 'Learned depth-wise selection',
    kvCache: 'Token KV remains separate',
    comparedWithSelfAttention: 'It does not replace token attention; it changes cross-layer information flow in the residual stream and can coexist with any token-attention backbone.',
    strengths: ['Mitigates dilution of layer contributions', 'Input-dependent depth selection', 'Compatible with existing attention backbones'],
    tradeoffs: ['Does not reduce token-attention cost', 'Stores or communicates earlier layer states', 'Currently validated at research-pretraining stage'],
    modelNotes: ['Block AttnRes evaluated in a 48B-A3B model pretrained on 1.4T tokens']
  },
  'cross-layer-attention': {
    summary: 'Keeps layer-specific queries while adjacent Transformer layers share K/V projections and cache, removing redundancy across depth.',
    intuition: 'Each layer asks its own questions while several layers share one index and content store.',
    formulaNote: 'r(l) identifies the representative layer providing K/V to layer l. More sharing lowers cache size but also reduces layer-specific K/V capacity.',
    complexity: 'Attention O(n²d)',
    memory: 'KV divided by sharing span',
    exactness: 'Exact over shared K/V',
    kvCache: 'Paper reports another 2× below MQA',
    comparedWithSelfAttention: 'MQA and GQA share K/V heads within a layer; CLA also reuses K/V across layers while preserving token connectivity.',
    strengths: ['Stacks with head-sharing cache savings', 'Queries remain layer-specific', 'Deployed in small public models'],
    tradeoffs: ['Less layer-specific K/V capacity', 'Requires a layer-sharing schedule', 'Limited prefill-compute reduction'],
    modelNotes: ['Training experiments with up to another 2× cache reduction over MQA', 'Some layers reuse KVs from the nearest earlier layer of the same attention type']
  },
  'compressed-convolutional-attention': {
    summary: 'Compresses Q/K/V channel dimensions and adds inexpensive convolutional mixing to Q/K, reducing cache and compute while restoring local context.',
    intuition: 'Shrink the index and content vectors, then enrich them with neighboring-token signals before attention.',
    formulaNote: 'Unlike MLA, core attention runs directly in the compressed latent space. CCGQA combines the design with grouped KV heads.',
    complexity: 'O(n²d_c), d_c≪d',
    memory: 'Compressed KV O(nd_c)',
    exactness: 'Learned latent-space attention',
    kvCache: 'Up to 8× below MHA reported for CCGQA',
    comparedWithSelfAttention: 'Token count stays unchanged while Q/K/V channels are narrowed. Convolutional mixing restores local information lost through compression.',
    strengths: ['Cuts both arithmetic and KV cache', 'Combines independently with GQA', 'Adds local context to compressed Q/K'],
    tradeoffs: ['Quality depends on compression width', 'Not a drop-in standard SDPA kernel', 'Few public-model deployments so far'],
    modelNotes: ['Open-weight 8B reasoning model using CCA']
  },
  'hybrid-compressed-attention': {
    summary: 'Compresses multiple past tokens into each KV entry, alternating lightly compressed sparse retrieval with heavily compressed dense global access.',
    intuition: 'Some layers choose relevant lightly summarized passages; others scan a much shorter summary of the whole document.',
    formulaNote: 'CSA applies DSA-style top-k after moderate compression; HCA densely reads a heavily compressed cache. A local window retains recent uncompressed tokens.',
    complexity: 'Sparse cost set by compression and top-k',
    memory: 'Sequence-compressed KV + local window',
    exactness: 'Learned compressed sparse hybrid',
    kvCache: 'Reported near 10% of DeepSeek-V3.2',
    comparedWithSelfAttention: 'Unlike MLA channel compression, it merges several tokens into each KV entry and shortens the cache sequence itself.',
    strengths: ['Compresses KV-cache length itself', 'Combines precise sparse retrieval and cheap global coverage', 'Deployed in million-token models'],
    tradeoffs: ['Sequence compression can lose detail', 'Needs compressor, indexer, and custom kernels', 'Very recent with early independent validation'],
    modelNotes: ['CSA/HCA hybrid with a default one-million-token context', 'Smaller active model using the same compressed attention']
  }
};

export function getTechniqueCopy(technique: AttentionTechnique, language: Language): LocalizedTechniqueCopy {
  if (language === 'ko') {
    return {
      family: familyNames.ko[technique.family],
      status: statusNames.ko[technique.status],
      listName: technique.koreanName,
      secondaryName: technique.koreanName,
      summary: technique.summary,
      intuition: technique.intuition,
      formulaNote: technique.formulaNote,
      complexity: technique.complexity,
      memory: technique.memory,
      exactness: technique.exactness,
      kvCache: technique.kvCache,
      comparedWithSelfAttention: technique.comparedWithSelfAttention,
      strengths: technique.strengths,
      tradeoffs: technique.tradeoffs,
      modelNotes: technique.models.map((model) => model.note)
    };
  }

  const copy = englishTechniqueCopy[technique.id];
  if (!copy) throw new Error(`Missing English copy for ${technique.id}`);
  return {
    family: familyNames.en[technique.family],
    status: statusNames.en[technique.status],
    listName: technique.name,
    secondaryName: technique.shortName === technique.name ? '' : technique.shortName,
    ...copy
  };
}
