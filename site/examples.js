// Small, runnable NumPy equivalents of the selected row in math.js.
import { WQ, WK, WV } from './math.js'

const grouped = `def blocks(ids, size=2):
    return [ids[t:t+size] for t in range(0, len(ids), size)]

def pool(groups):
    keys = np.array([K[b].mean(0) for b in groups])
    values = np.array([V[b].mean(0) for b in groups])
    return softmax(keys @ q / np.sqrt(2)) @ values

def rank(groups, query=q):
    return sorted(groups, key=lambda b: query @ K[b].mean(0), reverse=True)

B = blocks(past)
old, recent = past[:-2], past[-2:]
local = blocks(recent, 1)`
const online = `m, z, u = -np.inf, 0., np.zeros(2)
for keys, values in tiles:
    scores = keys @ q / np.sqrt(2)
    new_max = max(m, scores.max())
    scale = np.exp(m - new_max)
    p = np.exp(scores - new_max)
    z = z * scale + p.sum()
    u = u * scale + p @ values
    m = new_max
out = u / z`
const linear = `keys = phi(K[past])
S = keys.T @ V[past]
z = keys.sum(0)
out = (phi(q) @ S) / (phi(q) @ z)`
const delta = (decay, update = 'S += 0.6 * np.outer(k, v - k @ S)', feature = 'unit') =>
  `S = np.zeros((len(${feature}(q)), 2))
for t in past:
    k, v = ${feature}(K[t]), V[t]
    ${decay ? 'S *= ' + decay + '\n    ' : ''}${update}
out = ${feature}(q) @ S`
const accumulate = 'S += np.outer(k, v)'
const compress = `top = rank(blocks(old))[:1]
out = pool(top + local)`
const hot = (start) => `c = np.zeros(len(K))
for t in range(${start}, i + 1):
    c[:t+1] += softmax(K[:t+1] @ Q[t] / np.sqrt(2))
top = old[np.argsort(-c[old], kind="stable")[:1]]
out = read(np.r_[top, recent])`
const rotary = `Q, K = rotate(Q, j * 0.5), rotate(K, j * 0.5)`
const scores = 's = K @ q / np.sqrt(2)'
const sparseWeights = (power) => `${scores}
z = s / ${power}
lo, hi = z.max() - 1, z.max()
for _ in range(50):
    t = (lo + hi) / 2
    if (np.maximum(z - t, 0) ** ${power}).sum() > 1:
        lo = t
    else:
        hi = t
w = np.maximum(z - hi, 0) ** ${power}
out = w @ V`
const code = {
  self: `scores = Q @ K.T / np.sqrt(K.shape[1])
out = softmax(scores[i]) @ V`,
  causal: `${scores}
masked = np.where(j <= i, s, -np.inf)
out = softmax(masked) @ V`,
  cross: `q = X[i] @ W_Q  # decoder
K, V = project(Y, 0)  # encoder
out = softmax(K @ q / np.sqrt(2)) @ V`,
  mha: `K, V = project(X, h)
out = read(past, K, V)`,
  prefix: `out = read(j[(j < 3) | (j <= i)])`,
  mqa: `K, V = project(X, 0)  # shared across heads
out = read(past, K, V)`,
  gqa: `group = h // 2
K, V = project(X, group)
out = read(past, K, V)`,
  mla: `c = X @ [0.5, 0, 0.3, 0.2]
K = rotate(np.stack([c, 0.7*c], 1), h * 0.45)
V = rotate(np.stack([0.3*c, c], 1), -h * 0.25)
out = read(past, K, V)`,
  cla: `shared = h // 4 * 4
K, V = project(X, shared)
out = read(past, K, V)`,
  tpa: `K = (1 + 0.2*h*X[:, :1]) * X[:, 2:]
V = (1 + 0.2*h*X[:, 3:]) * X[:, :2]
out = read(past, K, V)`,
  cca: `def compress(x):
    prev = x[np.maximum(j-1, 0), 1]
    return 0.7*x[:, 0] + 0.3*prev

scores = compress(Q)[i] * compress(K)[past]
out = np.array([softmax(scores) @ compress(V)[past], 0])`,
  kvshare: `V = unit(K)
K = rotate(1.3*V, 0.5*j)
q = rotate(q, 0.5*i)
out = softmax(K[past] @ q / np.sqrt(2)) @ V[past]`,
  window: `out = read(past[-3:])`,
  global: `keep = (i == 0) | (j == 0) | (abs(i-j) <= 1)
out = read(j[keep])`,
  alternating: `ids = past if h % 2 else past[-2:]
out = read(ids)`,
  stride: `r = i - past
out = read(past[(r < 2) | (r % 3 == 0)])`,
  bigbird: `r = [3, 5, 4, 1, 2, 3][i]
keep = (i == 0) | (j == 0) | (abs(i-j) < 2) | (j == r)
out = read(j[keep])`,
  dilated: `r = i - past
out = read(past[(r < 2) | (r % 2 == 0)])`,
  sinks: `out = read(past[(past == 0) | (i-past < 2)])`,
  duo: `stream = past[(past == 0) | (i-past < 2)]
out = read(past if h % 2 else stream)`,
  shift: `block = (past + h % 2) // 2
out = read(past[block == block[i]])`,
  topk: `${scores}
idx = np.argsort(-s, kind="stable")[:2]
out = softmax(s[idx]) @ V[idx]`,
  lsh: `q = K[i]
bucket = K.sum(1) > 0.5
out = read(j[bucket == bucket[i]])`,
  routing: `q = K[i]
cluster = K[:, 0] > K[:, 1]
out = read(j[cluster == cluster[i]])`,
  landmark: `outer = softmax(np.array([q @ K[b].mean(0) for b in B]))
out = outer @ np.array([read(b) for b in B])`,
  moba: `chosen = rank(B[:-1])[:1] + B[-1:]
out = read(np.concatenate(chosen))`,
  nsa: `chosen = rank(B)[0]
out = 0.2*pool(B) + 0.5*read(chosen) + 0.3*read(recent)`,
  dsa: `a, b = K[past].T
index = np.maximum(0, q[0]*a) + 0.3*q[1]*b
ids = np.argsort(-index, kind="stable")[:3]
out = read(ids)`,
  msa: `leader = rotate(q, -0.64 * (h % 2))
chosen = rank(B, leader)[:2]
out = read(np.concatenate(chosen))`,
  qsa: `index = lambda b: q[0] * K[b, 0].mean()
chosen = sorted(B, key=index, reverse=True)[:2]
out = read(np.concatenate(chosen))`,
  csa: compress,
  hca: `out = pool(blocks(old, 3) + local)`,
  csa2: `K, V = project(X, 0)  # shared across layers
${compress}`,
  lsa: `pos = K[past, 0] >= 0
groups = [past[pos], past[~pos]]
best = max((g for g in groups if len(g)), key=lambda g: q @ K[g].mean(0))
ids = best[np.argsort(-(K[best] @ q), kind="stable")[:2]]
out = read(ids)`,
  xattn: `def diagonal(b):
    return sum(Q[max(0, i-r)] @ K[t] for r, t in enumerate(b))

chosen = sorted(B, key=diagonal, reverse=True)[:2]
out = read(np.concatenate(chosen))`,
  nca: `groups = []
for b in blocks(past, 3):
    order = np.argsort(-np.linalg.norm(K[b], axis=1), kind="stable")
    anchors = b[order[:1 if h < 2 else 2]]
    groups.extend(blocks(anchors, 1))
    rest = np.setdiff1d(b, anchors)
    if len(rest):
        groups.append(rest)
out = pool(groups)`,
  linear: `def phi(x):
    return np.where(x > 0, 1 + x, np.exp(x))

${linear}`,
  performer: `def phi(x):
    z = np.concatenate([x, -x], axis=-1)
    return np.exp(np.sqrt(2)*z - (x*x).sum(-1, keepdims=True)/2) / 2

${linear}`,
  retention: `${rotary}
q = Q[i]
gamma = [0.55, 0.7, 0.85, 0.96][h]
${delta('gamma', accumulate)}`,
  lightning: `S = np.zeros((2, 2))
for b in blocks(past):
    decay = 0.82 ** (b[-1] - b)
    S = 0.82**len(b) * S + unit(K[b]).T @ (decay[:, None]*V[b])
out = unit(q) @ S`,
  gla: delta('sigmoid(1 + k)[:, None]', accumulate),
  delta: delta(''),
  gdn: delta('sigmoid(1 + k[0])'),
  kda: delta('sigmoid(1 + k)[:, None]'),
  product: delta(
    'sigmoid(1 + k[0])',
    `for key in (k, rotate(k, 0.8)):
        S += 0.6 * np.outer(key, v - key @ S)`,
  ),
  gdn2: delta(
    'sigmoid(1 + k)[:, None]',
    `erase = np.outer(k * [0.3, 0.65], k @ S)
    S += np.outer(k * [0.75, 0.45], v) - erase`,
  ),
  sda: `def feature(x):
    return unit(np.r_[x, rotate(x, 0.65)])

gates = np.repeat([0.6, 0.92], 2)
${delta('gates[:, None]', undefined, 'feature')}`,
  infini: `out = read(recent)
if len(old):
    phi = lambda x: np.where(x > 0, 1+x, np.exp(x))
    w = phi(K[old]) @ phi(q)
    out = 0.4 * (w @ V[old] / w.sum()) + 0.6 * out`,
  xl: `${scores}
ids = past[past // 2 >= i // 2 - 1]
scores = s[ids] + 0.2*q[0]*(ids-i)
out = softmax(scores) @ V[ids]`,
  compressive: `out = pool(blocks(old, 2) + local)`,
  knn: `out = read(recent)
if len(old):
    nearest = old[np.argmax(K[old] @ q)]
    out = 0.4 * V[nearest] + 0.6 * out`,
  loglinear: `bucket = np.floor(np.log2(i - past + 1))
groups = [past[bucket == r] for r in np.unique(bucket)]
gates = softmax(np.array([q @ K[b].mean(0) for b in groups]))
phi = lambda x: np.where(x > 0, 1+x, np.exp(x))
out = np.zeros(2)
for g, b in zip(gates, groups):
    w = phi(K[b]) @ phi(q)
    out += g * (w @ V[b] / w.sum())`,
  sdm: `def feature(x):
    a = unit(x)
    return np.r_[a, 0, 0] if x[0] >= 0 else np.r_[0, 0, a]

${delta('sigmoid(1 + k[0])', undefined, 'feature')}`,
  relative: `${scores}
r = np.clip(j - i, -2, 2)
out = softmax(s + 0.2*q[0]*r) @ V`,
  bucket: `${scores}
bias = np.array([0, -0.2, -0.4, -0.4, -0.8, -0.8])
out = softmax(s + bias[abs(i-j)]) @ V`,
  disentangled: `${scores}
position = 0.2 * (j-i)
scores = s + q[0]*position - K[:, 1]*position
out = softmax(scores) @ V`,
  rope: `${rotary}
q = Q[i]
out = read(past, K, V)`,
  alibi: `${scores}
m = 0.2 * (h+1)
out = softmax(s[past] - m*(i-past)) @ V[past]`,
  qknorm: `scores = 2 * (unit(K) @ unit(q))
out = softmax(scores) @ V`,
  fox: `${scores}
log_f = np.log(sigmoid(K[past, 0]))
prefix = np.cumsum(log_f)
out = softmax(s[past] + prefix[i] - prefix) @ V[past]`,
  sparsemax: sparseWeights(1),
  entmax: sparseWeights(2),
  sigmoid: `${scores}
w = sigmoid(s - np.log(len(K)))
out = w @ V`,
  diff: `${scores}
alt = K[past] @ rotate(q, 1.45) / np.sqrt(2)
w = softmax(s[past]) - 0.8 * softmax(alt)
out = w @ V[past]`,
  gated: `out = sigmoid(q[0]) * read(past)`,
  sinklogit: `${scores}
w = softmax(np.r_[s[past], 1.0])
out = w[:-1] @ V[past]`,
  talking: `${scores}
alt = K @ rotate(q, 1.45) / np.sqrt(2)
mixed = 0.7*s + 0.3*alt
out = (0.6*softmax(mixed) + 0.4*softmax(alt)) @ V`,
  moh: `active = h in (0, 1 + i % 3)
out = 0.5 * read(past) if active else np.zeros(2)`,
  attnres: `query = rotate(np.array([1., 0.3]), i*0.5)
scores = unit(K[past]) @ query / np.sqrt(2)
out = softmax(scores) @ V[past]`,
  linformer: `E = np.repeat(np.eye(2), 3, axis=1) / 3
scores = (E @ K) @ q / np.sqrt(2)
out = softmax(scores) @ (E @ V)`,
  nystrom: `def kernel(x, y):
    return softmax(x @ y.T / np.sqrt(2))

u = Q.reshape(2, 3, 2).mean(1)
k = K.reshape(2, 3, 2).mean(1)
mid = np.linalg.pinv(kernel(u, k))
out = kernel(q, k) @ mid @ kernel(u, K) @ V`,
  flash: `tiles = [(K[b], V[b]) for b in blocks(j)]
${online}`,
  paged: `pages = [4, 1, 7]
cache = {p: (K[b], V[b]) for p, b in zip(pages, blocks(j))}
tiles = [cache[p] for p in pages]
${online}`,
  ring: `devices = [(K[b], V[b]) for b in blocks(j)]
tiles = devices[::-1]  # C, B, A
${online}`,
  h2o: hot('0'),
  snapkv: hot('max(0, i-1)'),
  quest: `def bound(b):
    return (K[b] * q).max(axis=0).sum()

chosen = sorted(B, key=bound, reverse=True)[:2]
out = read(np.concatenate(chosen))`,
  minference: `${hot('max(0, i-1)')}
if h % 2:
    out = read(np.union1d([0], past[-3:]))`,
  kivi: `def quant(x, axis):
    lo = x.min(axis, keepdims=True)
    step = np.ptp(x, axis, keepdims=True) / 3
    levels = (x-lo) / np.where(step == 0, 1, step)
    return lo + step * np.floor(levels + 0.5)

K[:4] = quant(K[:4], 0)
V[:4] = quant(V[:4], 1)
out = read(past, K, V)`,
  sage: `quant = lambda x: np.floor(50*x + 0.5) / 50
keys = quant(K - K.mean(0))
out = softmax(keys @ quant(q) / np.sqrt(2)) @ V`,
  async: `pending = {}
pending[i+1] = read(past)
out = pending.pop(i+1)  # consumed one step later`,
  additive: `scores = np.tanh(q + K).sum(1)
out = softmax(scores) @ V`,
  luong: `scores = K @ q
out = softmax(scores) @ V`,
}

const array = (xs) => 'np.array([\n    ' + xs.map((x) => '[' + x.join(', ') + ']').join(',\n    ') + '\n])'

export function pythonExample(model, head, query) {
  const { id, source, inputs, kv } = model
  const setup = `import numpy as np

def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def rotate(x, a):
    c, s = np.cos(a), np.sin(a)
    u, v = x.T
    return np.stack([c*u - s*v, s*u + c*v], axis=-1)

def project(x, group):
    return x @ rotate(W_K, -0.5*group), x @ rotate(W_V, 0.5*group)

def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

X = ${array(inputs)}
Y = ${source === inputs ? 'X' : array(source)}
W_Q = ${array(WQ)}
W_K = ${array(WK)}
W_V = ${array(WV)}
i, h = ${query}, ${head}
j = np.arange(len(Y))
past = j[j <= i]
Q = X @ rotate(W_Q, h * 0.64)
K, V = project(Y, ${kv})
q = Q[i]

def read(ids, keys=K, values=V):
    scores = keys[ids] @ q / np.sqrt(2)
    return softmax(scores) @ values[ids]`
  const useBlocks = [
    'landmark',
    'moba',
    'nsa',
    'msa',
    'qsa',
    'csa',
    'hca',
    'csa2',
    'xattn',
    'nca',
    'lightning',
    'infini',
    'compressive',
    'knn',
    'flash',
    'paged',
    'ring',
    'h2o',
    'snapkv',
    'quest',
    'minference',
  ].includes(id)
  return {
    setup: setup + (useBlocks ? '\n\n' + grouped : ''),
    body: code[id] + '\nprint(out)',
  }
}
