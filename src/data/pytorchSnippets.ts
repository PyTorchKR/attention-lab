import type { AttentionTechnique } from './attentionTechniques';
import type { Language } from './attentionTechniqueTranslations';

const manualDense = `import math
import torch

# X: [tokens, d_model]
X = torch.tensor([
    [1.0, 0.1, 0.3],
    [0.7, 0.5, -0.1],
    [0.2, 1.0, 0.6],
    [0.6, 0.9, 0.8],
])

d_model, d_head = 3, 3
Wq = torch.randn(d_model, d_head)
Wk = torch.randn(d_model, d_head)
Wv = torch.randn(d_model, d_head)

Q, K, V = X @ Wq, X @ Wk, X @ Wv
scores = Q @ K.T / math.sqrt(d_head)
weights = torch.softmax(scores, dim=-1)
output = weights @ V

print("weights:", weights.shape)  # [4, 4]
print("output:", output.shape)    # [4, 3]`;

const manualCausal = `import math
import torch

torch.manual_seed(7)
X = torch.randn(4, 3)  # [tokens, d_model]
Wq, Wk, Wv = [torch.randn(3, 3) for _ in range(3)]
Q, K, V = X @ Wq, X @ Wk, X @ Wv

scores = Q @ K.T / math.sqrt(Q.size(-1))
causal = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(causal, float("-inf"))
weights = torch.softmax(scores, dim=-1)
output = weights @ V

print(weights)
print(output)`;

function headSharing(shortName: string) {
  const config = shortName === 'MHA'
    ? { hq: 8, hkv: 8, gqa: 'False' }
    : shortName === 'MQA'
      ? { hq: 8, hkv: 1, gqa: 'True' }
      : { hq: 8, hkv: 2, gqa: 'True' };
  return `import torch
import torch.nn.functional as F

# shape: [batch, heads, tokens, head_dim]
B, Hq, Hkv, N, D = 1, ${config.hq}, ${config.hkv}, 16, 64
q = torch.randn(B, Hq, N, D, device="cuda", dtype=torch.float16)
k = torch.randn(B, Hkv, N, D, device="cuda", dtype=torch.float16)
v = torch.randn(B, Hkv, N, D, device="cuda", dtype=torch.float16)

output = F.scaled_dot_product_attention(
    q, k, v,
    is_causal=True,
    enable_gqa=${config.gqa},
)
print(output.shape)  # [1, ${config.hq}, 16, 64]

# ${shortName}: query heads=${config.hq}, KV heads=${config.hkv}`;
}

function sparsePattern(mode: 'sliding' | 'local-global') {
  const maskBody = mode === 'sliding'
    ? 'return (q_idx >= kv_idx) & ((q_idx - kv_idx) < WINDOW)'
    : 'return (q_idx >= kv_idx) & (((q_idx - kv_idx) < WINDOW) | (kv_idx == 0))';
  return `import torch
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

B, H, N, D = 1, 8, 4096, 64
WINDOW = 512
q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)

def mask_mod(b, h, q_idx, kv_idx):
    ${maskBody}

block_mask = create_block_mask(
    mask_mod, B=None, H=None, Q_LEN=N, KV_LEN=N, device="cuda"
)
output = flex_attention(q, k, v, block_mask=block_mask)
print(output.shape)`;
}

const flash = `import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

B, H, N, D = 1, 16, 2048, 64
q = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16)
k = torch.randn_like(q)
v = torch.randn_like(q)

# 수식은 표준 attention과 같고 CUDA 실행 백엔드만 고정합니다.
with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
    output = F.scaled_dot_product_attention(q, k, v, is_causal=True)

print(output.shape)`;

const mla = `import torch
import torch.nn as nn
import torch.nn.functional as F

B, N, D_MODEL, D_LATENT, H, D_HEAD = 1, 16, 512, 64, 8, 64
x = torch.randn(B, N, D_MODEL)
down_kv = nn.Linear(D_MODEL, D_LATENT, bias=False)
up_k = nn.Linear(D_LATENT, H * D_HEAD, bias=False)
up_v = nn.Linear(D_LATENT, H * D_HEAD, bias=False)
to_q = nn.Linear(D_MODEL, H * D_HEAD, bias=False)

c_kv = down_kv(x)  # 디코딩에서는 이 latent만 캐시
q = to_q(x).view(B, N, H, D_HEAD).transpose(1, 2)
k = up_k(c_kv).view(B, N, H, D_HEAD).transpose(1, 2)
v = up_v(c_kv).view(B, N, H, D_HEAD).transpose(1, 2)
output = F.scaled_dot_product_attention(q, k, v, is_causal=True)

# 교육용 핵심 구조입니다. 실제 MLA는 RoPE 분리 경로와 weight absorption을 더합니다.
print(c_kv.shape, output.shape)`;

const performer = `import torch
import torch.nn.functional as F

def phi(x):
    # FAVOR+의 랜덤 특징 대신 흐름을 보여 주는 양의 feature map
    return F.elu(x) + 1

B, H, N, D = 1, 8, 1024, 64
q = phi(torch.randn(B, H, N, D))
k = phi(torch.randn(B, H, N, D))
v = torch.randn(B, H, N, D)

# n×n 행렬 없이 KᵀV를 먼저 요약
kv = torch.einsum("bhnd,bhne->bhde", k, v)
normalizer = 1 / torch.einsum("bhnd,bhd->bhn", q, k.sum(dim=2)).clamp_min(1e-6)
output = torch.einsum("bhnd,bhde,bhn->bhne", q, kv, normalizer)
print(output.shape)`;

const differential = `import math
import torch

B, H, N, D = 1, 8, 16, 64
q1, q2, k1, k2, v = [torch.randn(B, H, N, D) for _ in range(5)]
causal = torch.triu(torch.ones(N, N, dtype=torch.bool), diagonal=1)

def attention_map(q, k):
    scores = q @ k.transpose(-2, -1) / math.sqrt(D)
    return torch.softmax(scores.masked_fill(causal, float("-inf")), dim=-1)

lambda_ = torch.tensor(0.45)
weights = attention_map(q1, k1) - lambda_ * attention_map(q2, k2)
output = weights @ v
print(output.shape)`;

const paged = `import torch
import torch.nn.functional as F

# 교육용 page-table 조회. 실제 vLLM은 이 gather를 커널 내부에서 융합합니다.
NUM_PAGES, PAGE, H, D = 32, 16, 8, 64
k_pages = torch.randn(NUM_PAGES, PAGE, H, D, device="cuda")
v_pages = torch.randn_like(k_pages)
block_table = torch.tensor([7, 2, 19, 4], device="cuda")

k = k_pages[block_table].flatten(0, 1).transpose(0, 1).unsqueeze(0)
v = v_pages[block_table].flatten(0, 1).transpose(0, 1).unsqueeze(0)
q = torch.randn(1, H, 1, D, device="cuda")
output = F.scaled_dot_product_attention(q, k, v)
print(output.shape)`;

const deltaRule = `import torch

# Kimi Delta Attention의 핵심인 delta-rule 상태 갱신을 단순화한 예
B, H, N, D = 1, 8, 32, 64
q, k, v = [torch.randn(B, H, N, D) for _ in range(3)]
beta = torch.sigmoid(torch.randn(B, H, N, 1))
state = torch.zeros(B, H, D, D)
outputs = []

for t in range(N):
    kt, vt = k[:, :, t], v[:, :, t]
    prediction = torch.einsum("bhde,bhd->bhe", state, kt)
    error = vt - prediction
    state = state + beta[:, :, t].unsqueeze(-1) * torch.einsum("bhd,bhe->bhde", kt, error)
    outputs.append(torch.einsum("bhde,bhd->bhe", state, q[:, :, t]))

output = torch.stack(outputs, dim=2)
print(output.shape)`;

const attentionSink = `import math
import torch

N, D, SINKS, WINDOW = 16, 32, 2, 6
q, k, v = [torch.randn(N, D) for _ in range(3)]
positions = torch.arange(N)

# 초기 sink 토큰과 최근 window만 보존
allowed = (positions[None, :] < SINKS) | (
    (positions[None, :] <= positions[:, None])
    & (positions[None, :] >= positions[:, None] - WINDOW + 1)
)
scores = q @ k.T / math.sqrt(D)
weights = torch.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
output = weights @ v
print(output.shape)`;

const infini = `import torch
import torch.nn.functional as F

N, D, SEGMENT = 32, 16, 8
q, k, v = [torch.randn(N, D) for _ in range(3)]
memory = torch.zeros(D, D)
normalizer = torch.zeros(D)
outputs = []

def phi(x):
    return F.elu(x) + 1

for start in range(0, N, SEGMENT):
    qs = phi(q[start:start + SEGMENT])
    ks = phi(k[start:start + SEGMENT])
    vs = v[start:start + SEGMENT]
    # 과거 세그먼트의 고정 크기 압축 메모리를 조회
    recalled = (qs @ memory) / (qs @ normalizer[:, None]).clamp_min(1e-6)
    outputs.append(recalled)
    memory = memory + ks.T @ vs
    normalizer = normalizer + ks.sum(dim=0)

output = torch.cat(outputs)
print(output.shape, memory.shape)`;

const gatedDelta = `import torch

B, H, N, D = 1, 8, 32, 64
q, k, v = [torch.randn(B, H, N, D) for _ in range(3)]
beta = torch.sigmoid(torch.randn(B, H, N, 1))
forget = torch.sigmoid(torch.randn(B, H, N, D))
state = torch.zeros(B, H, D, D)
outputs = []

for t in range(N):
    state = state * forget[:, :, t].unsqueeze(-1)
    prediction = torch.einsum("bhde,bhd->bhe", state, k[:, :, t])
    error = v[:, :, t] - prediction
    update = torch.einsum("bhd,bhe->bhde", k[:, :, t], error)
    state = state + beta[:, :, t].unsqueeze(-1) * update
    outputs.append(torch.einsum("bhde,bhd->bhe", state, q[:, :, t]))

output = torch.stack(outputs, dim=2)
print(output.shape)`;

const lightning = `import torch
import torch.nn.functional as F

B, H, N, D, BLOCK = 1, 8, 64, 32, 16
q, k = [F.elu(torch.randn(B, H, N, D)) + 1 for _ in range(2)]
v = torch.randn(B, H, N, D)
state = torch.zeros(B, H, D, D)
outputs = []

# 블록 사이에는 KᵀV 상태만 전달하는 교육용 inter-block 경로
for start in range(0, N, BLOCK):
    qb = q[:, :, start:start + BLOCK]
    kb = k[:, :, start:start + BLOCK]
    vb = v[:, :, start:start + BLOCK]
    outputs.append(torch.einsum("bhnd,bhde->bhne", qb, state))
    state = state + torch.einsum("bhnd,bhne->bhde", kb, vb)

output = torch.cat(outputs, dim=2)
print(output.shape)`;

function routedSparse(mode: 'moba' | 'dsa' | 'qsa') {
  const selector = mode === 'dsa'
    ? `index_scores = q @ index_k.T
top_tokens = index_scores.topk(k=TOP_K, dim=-1).indices
mask = torch.zeros(N, N, dtype=torch.bool)
mask.scatter_(1, top_tokens, True)`
    : `blocks = k.view(N // BLOCK, BLOCK, D).mean(dim=1)
block_scores = q @ blocks.T
top_blocks = block_scores.topk(k=TOP_BLOCKS, dim=-1).indices
mask = torch.zeros(N, N, dtype=torch.bool)
for token in range(N):
    for block in top_blocks[token]:
        start = int(block) * BLOCK
        mask[token, start:start + BLOCK] = True`;
  const indexer = mode === 'dsa' ? 'index_k = torch.randn(N, D // 4)' : '';
  const query = mode === 'dsa' ? 'q = torch.randn(N, D // 4)' : 'q = torch.randn(N, D)';
  return `import math
import torch

N, D, BLOCK, TOP_BLOCKS, TOP_K = 32, 16, 4, 2, 8
${query}
k, v = torch.randn(N, D), torch.randn(N, D)
${indexer}

# 경량 인덱서가 고른 토큰/블록만 core attention에 허용
${selector}
mask.fill_diagonal_(True)
causal = torch.arange(N)[:, None] >= torch.arange(N)[None, :]
core_q = torch.randn(N, D) if q.size(-1) != D else q
scores = core_q @ k.T / math.sqrt(D)
weights = torch.softmax(scores.masked_fill(~(mask & causal), float("-inf")), dim=-1)
output = weights @ v
print(output.shape)`;
}

const attentionResiduals = `import math
import torch

LAYERS, TOKENS, D = 6, 4, 16
layer_states = torch.randn(LAYERS, TOKENS, D)
query = torch.randn(TOKENS, D)

# 토큰이 아니라 이전 Transformer 층의 표현에 attention
layer_keys = layer_states.mean(dim=1)
scores = query @ layer_keys.T / math.sqrt(D)
weights = torch.softmax(scores, dim=-1)
mixed_residual = torch.einsum("nl,lnd->nd", weights, layer_states)
print(weights.shape, mixed_residual.shape)`;

const crossLayerAttention = `import torch
import torch.nn.functional as F

B, H, N, D, LAYERS = 1, 8, 16, 64, 4
x = torch.randn(B, H, N, D)
shared_k = torch.randn_like(x)
shared_v = torch.randn_like(x)

# 각 층은 Q만 새로 만들고 같은 K/V 캐시를 재사용
for layer in range(LAYERS):
    q = x + 0.01 * layer
    x = F.scaled_dot_product_attention(
        q, shared_k, shared_v, is_causal=True
    )

print(x.shape)`;

const compressedConvolutional = `import torch
import torch.nn as nn
import torch.nn.functional as F

B, N, D_MODEL, D_COMPRESSED, H = 1, 32, 256, 64, 4
x = torch.randn(B, N, D_MODEL)
to_q = nn.Linear(D_MODEL, D_COMPRESSED, bias=False)
to_k = nn.Linear(D_MODEL, D_COMPRESSED, bias=False)
to_v = nn.Linear(D_MODEL, D_COMPRESSED, bias=False)
mix_q = nn.Conv1d(D_COMPRESSED, D_COMPRESSED, 3, padding=1, groups=D_COMPRESSED)
mix_k = nn.Conv1d(D_COMPRESSED, D_COMPRESSED, 3, padding=1, groups=D_COMPRESSED)

# 압축 Q/K에 인접 토큰 합성곱을 적용
q = mix_q(to_q(x).transpose(1, 2)).transpose(1, 2)
k = mix_k(to_k(x).transpose(1, 2)).transpose(1, 2)
v = to_v(x)
q, k, v = [t.view(B, N, H, -1).transpose(1, 2) for t in (q, k, v)]
output = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(output.shape)`;

const hybridCompressed = `import math
import torch

N, D, CSA_BLOCK, HCA_BLOCK, TOP_K = 32, 16, 4, 8, 3
q, k, v = [torch.randn(N, D) for _ in range(3)]

# CSA는 가볍게 압축한 블록을 top-k로 선택
csa_k = k.view(-1, CSA_BLOCK, D).mean(dim=1)
csa_v = v.view(-1, CSA_BLOCK, D).mean(dim=1)
csa_scores = q @ csa_k.T / math.sqrt(D)
csa_mask = torch.zeros_like(csa_scores, dtype=torch.bool)
csa_mask.scatter_(1, csa_scores.topk(TOP_K, dim=-1).indices, True)
csa_out = torch.softmax(csa_scores.masked_fill(~csa_mask, float("-inf")), -1) @ csa_v

# HCA는 더 강하게 압축한 전체 캐시를 dense하게 조회
hca_k = k.view(-1, HCA_BLOCK, D).mean(dim=1)
hca_v = v.view(-1, HCA_BLOCK, D).mean(dim=1)
hca_out = torch.softmax(q @ hca_k.T / math.sqrt(D), -1) @ hca_v
output = 0.5 * (csa_out + hca_out)
print(output.shape)`;

const nativeSparse = `import torch
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

# NSA의 세 경로 중 selection + sliding-window 연결을 보여 주는 교육용 골격
B, H, N, D, WINDOW = 1, 8, 4096, 64, 512
q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)
selected_blocks = torch.randint(0, N // 128, (B, H, N, 4), device="cuda")

def nsa_like_mask(b, h, q_idx, kv_idx):
    local = (q_idx >= kv_idx) & ((q_idx - kv_idx) < WINDOW)
    selected = (selected_blocks[b, h, q_idx] == (kv_idx // 128)).any()
    return local | selected | (kv_idx == 0)

mask = create_block_mask(nsa_like_mask, B, H, N, N, device="cuda")
output = flex_attention(q, k, v, block_mask=mask)
print(output.shape)

# 실제 NSA는 별도의 compression 경로와 학습된 게이트도 결합합니다.`;

const lsh = `import math
import torch

torch.manual_seed(7)
N, D, HASH_BITS = 16, 32, 4
qk = torch.randn(N, D)  # Reformer는 Q와 K를 공유
v = torch.randn(N, D)
random_planes = torch.randn(D, HASH_BITS)

# 부호 해시를 정수 bucket id로 변환
bits = (qk @ random_planes > 0).to(torch.long)
powers = 2 ** torch.arange(HASH_BITS)
buckets = (bits * powers).sum(dim=-1)

scores = qk @ qk.T / math.sqrt(D)
same_bucket = buckets[:, None] == buckets[None, :]
causal = torch.arange(N)[:, None] >= torch.arange(N)[None, :]
weights = torch.softmax(scores.masked_fill(~(same_bucket & causal), float("-inf")), dim=-1)
output = weights @ v
print(buckets)
print(output.shape)`;

const ring = `import math
import torch

# 한 장치에서 ring attention의 online-softmax 병합을 재현한 예
N, D, BLOCK = 16, 32, 4
q = torch.randn(N, D)
k = torch.randn(N, D)
v = torch.randn(N, D)

running_max = torch.full((N, 1), float("-inf"))
running_sum = torch.zeros(N, 1)
running_out = torch.zeros(N, D)

for start in range(0, N, BLOCK):
    kb, vb = k[start:start + BLOCK], v[start:start + BLOCK]
    scores = q @ kb.T / math.sqrt(D)
    block_max = scores.max(dim=-1, keepdim=True).values
    new_max = torch.maximum(running_max, block_max)
    old_scale = torch.exp(running_max - new_max)
    block_exp = torch.exp(scores - new_max)
    running_out = running_out * old_scale + block_exp @ vb
    running_sum = running_sum * old_scale + block_exp.sum(dim=-1, keepdim=True)
    running_max = new_max

output = running_out / running_sum
print(output.shape)  # 전체 softmax attention과 같은 결과`;

const commentTranslations: Array<[string, string]> = [
  ['수식은 표준 attention과 같고 CUDA 실행 백엔드만 고정합니다.', 'The equation is standard attention; only the CUDA backend is fixed.'],
  ['디코딩에서는 이 latent만 캐시', 'cache only this latent during decoding'],
  ['교육용 핵심 구조입니다. 실제 MLA는 RoPE 분리 경로와 weight absorption을 더합니다.', 'Educational core only. Production MLA adds a separate RoPE path and weight absorption.'],
  ['FAVOR+의 랜덤 특징 대신 흐름을 보여 주는 양의 feature map', 'Positive feature map used to show the flow instead of FAVOR+ random features'],
  ['n×n 행렬 없이 KᵀV를 먼저 요약', 'Summarize KᵀV first without an n×n matrix'],
  ['교육용 page-table 조회. 실제 vLLM은 이 gather를 커널 내부에서 융합합니다.', 'Educational page-table lookup. vLLM fuses this gather inside a kernel.'],
  ['Kimi Delta Attention의 핵심인 delta-rule 상태 갱신을 단순화한 예', 'Simplified delta-rule state update at the core of Kimi Delta Attention'],
  ['NSA의 세 경로 중 selection + sliding-window 연결을 보여 주는 교육용 골격', 'Educational selection and sliding-window paths from the three-path NSA design'],
  ['실제 NSA는 별도의 compression 경로와 학습된 게이트도 결합합니다.', 'Production NSA also combines a compression path and learned gates.'],
  ['Reformer는 Q와 K를 공유', 'Reformer shares Q and K'],
  ['부호 해시를 정수 bucket id로 변환', 'Convert sign hashes to integer bucket IDs'],
  ['한 장치에서 ring attention의 online-softmax 병합을 재현한 예', 'Reproduce ring attention online-softmax merging on one device'],
  ['전체 softmax attention과 같은 결과', 'same result as full softmax attention'],
  ['초기 sink 토큰과 최근 window만 보존', 'Retain only initial sink tokens and the recent window'],
  ['과거 세그먼트의 고정 크기 압축 메모리를 조회', 'Read fixed-size compressed memory from earlier segments'],
  ['블록 사이에는 KᵀV 상태만 전달하는 교육용 inter-block 경로', 'Educational inter-block path that passes only KᵀV state between blocks'],
  ['경량 인덱서가 고른 토큰/블록만 core attention에 허용', 'Allow core attention only on tokens or blocks chosen by the lightweight indexer'],
  ['토큰이 아니라 이전 Transformer 층의 표현에 attention', 'Attend over earlier Transformer-layer representations rather than token positions'],
  ['각 층은 Q만 새로 만들고 같은 K/V 캐시를 재사용', 'Each layer creates a new Q while reusing the same K/V cache'],
  ['압축 Q/K에 인접 토큰 합성곱을 적용', 'Apply neighboring-token convolution to compressed Q/K'],
  ['CSA는 가볍게 압축한 블록을 top-k로 선택', 'CSA selects top-k lightly compressed blocks'],
  ['HCA는 더 강하게 압축한 전체 캐시를 dense하게 조회', 'HCA densely reads the more heavily compressed full cache']
];

function localizeSnippet(snippet: string, language: Language) {
  if (language === 'ko') return snippet;
  return commentTranslations.reduce((result, [korean, english]) => result.replaceAll(korean, english), snippet);
}

export function getPytorchSnippet(technique: AttentionTechnique, language: Language = 'ko') {
  let snippet = manualCausal;
  if (technique.id === 'self-attention') snippet = manualDense;
  else if (technique.id === 'causal-attention') snippet = manualCausal;
  if (['multi-head-attention', 'multi-query-attention', 'grouped-query-attention'].includes(technique.id)) {
    snippet = headSharing(technique.shortName);
  }
  else if (technique.id === 'multi-head-latent-attention') snippet = mla;
  else if (technique.id === 'sliding-window-attention') snippet = sparsePattern('sliding');
  else if (technique.id === 'local-global-attention') snippet = sparsePattern('local-global');
  else if (technique.id === 'performer') snippet = performer;
  else if (technique.id === 'flash-attention') snippet = flash;
  else if (technique.id === 'paged-attention') snippet = paged;
  else if (technique.id === 'lsh-attention') snippet = lsh;
  else if (technique.id === 'ring-attention') snippet = ring;
  else if (technique.id === 'differential-attention') snippet = differential;
  else if (technique.id === 'native-sparse-attention') snippet = nativeSparse;
  else if (technique.id === 'kimi-linear') snippet = deltaRule;
  else if (technique.id === 'attention-sinks') snippet = attentionSink;
  else if (technique.id === 'infini-attention') snippet = infini;
  else if (technique.id === 'gated-deltanet') snippet = gatedDelta;
  else if (technique.id === 'lightning-attention') snippet = lightning;
  else if (technique.id === 'mixture-of-block-attention') snippet = routedSparse('moba');
  else if (technique.id === 'deepseek-sparse-attention') snippet = routedSparse('dsa');
  else if (technique.id === 'qwen-sparse-attention') snippet = routedSparse('qsa');
  else if (technique.id === 'attention-residuals') snippet = attentionResiduals;
  else if (technique.id === 'cross-layer-attention') snippet = crossLayerAttention;
  else if (technique.id === 'compressed-convolutional-attention') snippet = compressedConvolutional;
  else if (technique.id === 'hybrid-compressed-attention') snippet = hybridCompressed;
  return localizeSnippet(snippet, language);
}
