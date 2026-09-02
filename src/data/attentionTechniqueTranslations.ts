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
