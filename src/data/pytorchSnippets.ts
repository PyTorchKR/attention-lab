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
  ['전체 softmax attention과 같은 결과', 'same result as full softmax attention']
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
  return localizeSnippet(snippet, language);
}
