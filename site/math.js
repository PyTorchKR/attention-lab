// Tiny, deterministic inputs. The two coordinate pairs of X act as Q and K
// projections. They illustrate arithmetic, not the tokenizer or weights of an LLM.
export const samples = [
  ['The cat sat on the mat', '그 고양이는 매트 위에 앉아 있었다'],
  ['작은 고양이가 창가에서 새를 보고 있어요', 'The kitten watches birds from inside'],
  ['She opened the book and smiled', '그녀는 책을 펼치고 활짝 미소를 지었다'],
]
const X = [
  [
    [-0.6, 0.8, -0.3, 0.1],
    [0.9, 0.9, 1.6, 0.95],
    [1.5, 0.6, 1, 0.85],
    [0.7, -1, 0.6, 0.22],
    [-0.3, 1, -0.5, 0.35],
    [1.3, -0.8, 1.36, -0.55],
  ],
  [
    [0.2, 1, 0.6, 0.5],
    [0.5, 1.4, -0.8, 1.3],
    [0.65, -1, 1.6, -0.25],
    [1, -1.4, 1.2, 0.5],
    [1.1, 0.65, -0.3, 0.1],
    [-0.2, 0.2, 0.8, -1],
  ],
  [
    [0.95, -1, 1.2, -0.9],
    [-0.7, 1.1, 0.15, 1],
    [-0.5, 0.9, 0.45, 0.04],
    [0.2, 1, -0.7, 1.6],
    [0.75, -0.4, 0.1, -0.2],
    [1.25, 0.5, 1, 0.65],
  ],
]
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0)
const scale = (x, n) => x.map((v) => n * v)
const unit = (x) => scale(x, 1 / Math.hypot(...x))
const plus = (x, y) => x.map((v, i) => v + y[i])
const sigmoid = (x) => 1 / (1 + Math.exp(-x))
const rotate = ([a, b], theta) => [
  a * Math.cos(theta) - b * Math.sin(theta),
  a * Math.sin(theta) + b * Math.cos(theta),
]
const sum = (a) => a.reduce((s, x) => s + x, 0)
const mix = (weights, vecs) =>
  vecs[0].map((_, d) =>
    dot(
      weights,
      vecs.map((v) => v[d]),
    ),
  )
const mean = (a) => scale(a.reduce(plus), 1 / a.length)
const range = (n) => Array.from({ length: n }, (_, i) => i)
const chunks = (n, size = 2) =>
  range(Math.ceil(n / size)).map((b) => range(Math.min(size, n - size * b)).map((j) => b * size + j))
const top = (list, score, k = 1) =>
  list
    .slice()
    .sort((a, b) => score(b) - score(a))
    .slice(0, k)
export const fmt = (x) => (Number.isFinite(x) ? (Math.abs(x) < 0.005 ? 0 : x).toFixed(2) : '−∞')
export const vec = (x) => '[' + x.map(fmt).join(', ') + ']'
export function softmax(a) {
  const m = Math.max(...a)
  if (m === -Infinity) return a.map(() => 0)
  const e = a.map((x) => Math.exp(x - m))
  return scale(e, 1 / sum(e))
}
const mask = (a, keep) => a.map((v, j) => (keep(j) ? v : -Infinity))
const weighted = (scores, keep) => softmax(mask(scores, keep))
const belongs = (id, ids) => ids.split(' ').includes(id)
export const multi = (id) =>
  belongs(
    id,
    'mha mqa gqa mla tpa cca cla alternating duo msa talking moh retention alibi minference csa2 shift nca',
  )
export const kvCount = { mha: 4, mqa: 1, gqa: 2, msa: 2 }
export const recurrent = (id) =>
  belongs(id, 'linear performer retention lightning gla delta gdn kda product gdn2 sda infini loglinear sdm')
const cross = (id) => belongs(id, 'cross additive luong')
const full = (id) =>
  cross(id) ||
  belongs(
    id,
    'self global bigbird lsh routing relative bucket disentangled qknorm sigmoid talking linformer nystrom flash paged ring sage',
  )
export const initialQuery = (id) => (full(id) || id === 'causal' ? 2 : 5)

// Evaluate a row in tiles. A larger local maximum rescales the previous sum.
export function online(scores, values, order) {
  let max = -Infinity,
    z = 0,
    acc = [0, 0]
  return order.map((block) => {
    const m = Math.max(max, ...block.map((j) => scores[j]))
    const rescale = Math.exp(max - m)
    const exps = block.map((j) => Math.exp(scores[j] - m))
    acc = plus(
      scale(acc, rescale),
      mix(
        exps,
        block.map((j) => values[j]),
      ),
    )
    z = z * rescale + sum(exps)
    max = m
    return { block, max, z, output: scale(acc, 1 / z) }
  })
}

// Track one column per original value to expose the equivalent coefficients
// of a recurrent read. Real recurrent inference stores only the small state.
function memory(id, q, keys, i, head, values) {
  const phi = ([a, b]) =>
    id === 'performer'
      ? [a, b, -a, -b].map((v) => Math.exp(Math.SQRT2 * v - (a * a + b * b) / 2) / 2)
      : [a, b].map((v) => (v > 0 ? 1 + v : Math.exp(v)))
  if (belongs(id, 'linear performer infini loglinear')) {
    const u = phi(q)
    const scores = keys.map((k, j) => (j <= i ? dot(u, phi(k)) : 0))
    if (id === 'loglinear') {
      const groups = [0, 1, 2]
        .map((b) => range(i + 1).filter((j) => Math.floor(Math.log2(i - j + 1)) === b))
        .filter((g) => g.length)
      const gates = softmax(groups.map((g) => dot(q, mean(g.map((j) => keys[j])))))
      const weights = scores.map(() => 0)
      groups.forEach((g, b) => {
        const z = sum(g.map((j) => scores[j]))
        for (const j of g) weights[j] = (scores[j] * gates[b]) / z
      })
      return {
        scores,
        weights,
        rule: '거리별 1·2·4칸 상태 → 가중 혼합',
        trace: '구간별 읽기 비중 ' + vec(gates),
      }
    }
    return {
      scores,
      weights: scale(scores, 1 / sum(scores)),
      rule: 'φ(q) · φ(k) / Σ φ(q) · φ(k)',
      trace: '양수 특징' + ' φ(q) = ' + vec(u) + ' · 분모 ' + fmt(sum(scores)),
    }
  }
  const delta = !belongs(id, 'retention lightning gla')
  const size = id === 'sda' || id === 'sdm' ? 4 : 2
  const firstBank = (x) => x[0] >= 0
  const feature = (x) =>
    id === 'sdm'
      ? firstBank(x)
        ? [...unit(x), 0, 0]
        : [0, 0, ...unit(x)]
      : unit(size === 4 ? x.concat(rotate(x, 0.65)) : x)
  // Collapse the per-token coefficients into the actual key × value state.
  const snapshot = () =>
    range(size).map((d) =>
      mix(
        state.map((s) => s[d]),
        values,
      ),
    )
  let state = keys.map(() => Array(size).fill(0)),
    transition,
    trace
  for (let j = 0; j <= i; j++) {
    const k = feature(keys[j])
    const gates = k.map((_, d) => {
      if (id === 'retention') return [0.55, 0.7, 0.85, 0.96][head]
      if (id === 'lightning') return 0.82
      if (id === 'delta') return 1
      if (id === 'sda') return d < 2 ? 0.6 : 0.92
      if (belongs(id, 'gla kda gdn2')) return sigmoid(1 + k[d])
      return sigmoid(1 + k[0])
    })
    if (id === 'gdn' && j === i) transition = { before: snapshot(), decay: gates[0], key: k }
    state = state.map((s) => s.map((v, d) => v * gates[d]))
    for (const key of id === 'product' ? [k, rotate(k, 0.8)] : [k]) {
      state = state.map((s, l) => {
        const pred = dot(s, key)
        return s.map((v, d) => {
          const erase = id === 'gdn2' ? [0.3, 0.65][d] : 0.6
          const write = id === 'gdn2' ? [0.75, 0.45][d] : 0.6
          return v + key[d] * ((l === j ? (delta ? write : 1) : 0) - (delta ? erase * pred : 0))
        })
      })
    }
    trace =
      '감쇠 ' +
      vec(gates) +
      (delta
        ? ' · ' + (id === 'gdn2' ? '지우기 [0.30, 0.65] · 쓰기 [0.75, 0.45]' : '수정률 0.60')
        : ' · 외적 누적')
  }
  const u = feature(q)
  return {
    memory: transition && { ...transition, query: u, after: snapshot() },
    scores: keys.map((k, j) => (j <= i ? dot(feature(k), u) : -Infinity)),
    weights: state.map((s) => dot(s, u)),
    visible: id === 'sdm' ? keys.map((k) => firstBank(k) === firstBank(q)) : undefined,
    rule:
      id === 'sdm'
        ? '첫 성분의 부호가 같은 주소에서 읽기'
        : delta
          ? '기억 감쇠 → 예측 오차로 수정 → q로 읽기'
          : 'Sₜ = γ ⊙ Sₜ₋₁ + kₜ vₜᵀ',
    trace,
  }
}

function project(id, sample, head) {
  const words = samples[sample][0].split(' ')
  const inputs = X[sample]
  const source = cross(id) ? X[(sample + 1) % X.length] : inputs
  const layer = belongs(id, 'cla alternating csa2')
  const kv = id === 'mqa' ? 0 : id === 'gqa' || id === 'msa' ? Math.floor(head / 2) : layer ? 0 : head
  let queries = inputs.map(([a, b]) => rotate([a, b], head * 0.64))
  let keys = source.map(([, , a, b]) => rotate([a, b], -kv * 0.5))
  let values = source.map(([a, b, c, d]) => rotate([0.7 * a - 0.3 * d, 0.4 * b + 0.6 * c], kv * 0.5))
  let setup = 'X → Q, K, V',
    note = '예제 입력의 앞 두 성분은 Q, 뒤 두 성분은 K로 읽습니다. V는 네 성분의 선형 조합입니다.'
  if (multi(id)) {
    setup = layer
      ? '층 ' + (head + 1) + (id === 'alternating' ? '' : ' · KV 공유 예제')
      : 'Q' + (head + 1) + ' → K' + (kv + 1) + ' / V' + (kv + 1)
    note =
      id === 'mqa'
        ? 'Q 4개가 KV 한 벌을 공유합니다.'
        : id === 'gqa' || id === 'msa'
          ? 'Q 1·2는 KV 1, Q 3·4는 KV 2를 읽습니다.'
          : '위의 선택기를 바꿔 같은 입력의 다른 경로와 비교하세요.'
  }
  if (id === 'mla') {
    const c = source.map(([a, b, x, y]) => 0.5 * a + 0.3 * x + 0.2 * y)
    keys = c.map((v) => rotate([v, 0.7 * v], kv * 0.45))
    values = c.map((v) => rotate([0.3 * v, v], -kv * 0.25))
    setup = 'X → c → K, V'
    note = '공유 잠재값 ' + vec(c) + '에서 K와 V를 복원합니다. 위치 전용 경로는 생략했습니다.'
  }
  if (id === 'tpa') {
    keys = source.map(([a, b, c, d]) => scale([c, d], 1 + head * a * 0.2))
    values = source.map(([a, b, c, d]) => scale([a, b], 1 + head * d * 0.2))
    setup = 'Kₕ = aₕ × b'
    note = '랭크 1 예시입니다. 토큰별 공통 방향에 헤드마다 다른 계수를 곱합니다.'
  }
  if (id === 'cca') {
    const compress = (list) => list.map((x, j) => [0.7 * x[0] + 0.3 * list[Math.max(j - 1, 0)][1], 0])
    queries = compress(queries)
    keys = compress(keys)
    values = compress(values)
    setup = '2차원 → 이웃 혼합 → 1차원'
    note = '현재 성분과 직전 성분을 7 대 3으로 합칩니다. 두 번째 축은 사용하지 않습니다.'
  }
  if (id === 'kvshare') {
    values = keys.map(unit)
    keys = values.map((v, j) => rotate(scale(v, 1.3), 0.5 * j))
    setup = 'V → 스케일 → 회전 → K'
    note = '차이를 보여 주기 위해 예제에서는 두 성분 모두 회전합니다.'
  }
  if (id === 'kivi') {
    const quant = (a) => {
      const min = Math.min(...a),
        step = (Math.max(...a) - min) / 3
      return step ? a.map((x) => min + step * Math.round((x - min) / step)) : a
    }
    const cols = [0, 1].map((d) => quant(keys.slice(0, 4).map((k) => k[d])))
    keys = keys.map((k, j) => (j < 4 ? cols.map((c) => c[j]) : k))
    values = values.map((v, j) => (j < 4 ? quant(v) : v))
    setup = 'KV → 2비트 · 최근 2개 유지'
    note = 'K는 열별, V는 행별로 네 수준을 사용합니다. 두 성분뿐인 V는 양 끝값이 그대로 남습니다.'
  }
  if (id === 'sage') {
    const center = mean(keys)
    const quant = (v) => v.map((x) => Math.round(x * 50) / 50)
    keys = keys.map((k) => quant(plus(k, scale(center, -1))))
    queries = queries.map(quant)
    setup = 'K − 평균 → 정수화'
    note = '평균 ' + vec(center) + '을 빼고 0.02 간격으로 양자화해 복원합니다.'
  }
  if (id === 'rope' || id === 'kvshare' || id === 'retention') {
    queries = queries.map((v, j) => rotate(v, 0.5 * j))
    if (id !== 'kvshare') keys = keys.map((v, j) => rotate(v, 0.5 * j))
    if (id === 'rope') {
      setup = 'Q, K → R(0.5 × 위치)'
      note = '위치 0에서 시작해 한 칸마다 0.5 라디안씩 회전합니다.'
    }
  }
  if (belongs(id, 'lsh routing')) {
    queries = keys
    setup = 'Q = K'
    note = '같은 벡터로 질문과 단서를 표현하는 예시입니다.'
  }
  if (id === 'attnres') {
    keys = keys.map(unit)
    queries = keys.map((_, j) => rotate([1, 0.3], j * 0.5))
    setup = '층별 질문 → 앞선 층의 상태'
    note = '각 칸은 단어가 아니라 같은 위치의 서로 다른 층입니다. 층마다 다른 질문으로 이전 상태를 읽습니다.'
  }
  const labels = id === 'attnres' ? words.map((_, j) => '층 ' + (j + 1)) : words
  const targets =
    id === 'attnres'
      ? words.map((_, j) => '층 ' + (j + 2))
      : cross(id)
        ? samples[sample][1].split(' ')
        : words
  return { inputs, source, keys, queries, values, labels, targets, kv, layer, setup, note }
}

// Compressed and routed examples expose effective contributions on the original
// tokens. Pooling, cluster centers and gates are deliberately tiny surrogates.
function sparse(id, i, q, keys, scores, head, queries) {
  const past = range(i + 1)
  const blocks = chunks(i + 1)
  const blockKey = (b) => mean(b.map((j) => keys[j]))
  const index = (b) => dot(q, blockKey(b))
  const recent = (j) => j >= i - 1
  const names = (b) => b.map((j) => j + 1).join('·')
  const restrict = (list, rule) => ({
    scores: mask(scores, (j) => list.includes(j)),
    rule,
    trace: '선택한 위치 ' + names(list.slice().sort((a, b) => a - b)),
  })
  const pool = (groups, rule, trace) => {
    const p = softmax(groups.map((b) => index(b) / Math.SQRT2))
    const weights = keys.map((_, j) => sum(groups.map((b, l) => (b.includes(j) ? p[l] / b.length : 0))))
    return {
      weights,
      visible: keys.map((_, j) => groups.some((b) => b.includes(j))),
      rule,
      trace: trace + ' · ' + groups.map((b, l) => names(b) + '번 ' + fmt(p[l])).join(' / '),
    }
  }
  if (id === 'dsa') {
    return restrict(
      top(past, (j) => Math.max(0, keys[j][0] * q[0]) + 0.3 * keys[j][1] * q[1], 3),
      '축소 인덱서 → 상위 3개 키',
    )
  }
  if (id === 'xattn') {
    const diagonal = (b) => sum(b.map((j, l) => dot(queries[Math.max(0, i - l)], keys[j])))
    return restrict(
      top(blocks, diagonal, 2).flat(),
      '역대각선 점수 합 ' + vec(blocks.map(diagonal)) + ' → 상위 2개',
    )
  }
  if (id === 'nca') {
    const budget = head < 2 ? 1 : 2
    const groups = chunks(i + 1, 3).flatMap((b) => {
      const anchors = top(b, (j) => Math.hypot(...keys[j]), budget)
      return [...anchors.map((j) => [j]), b.filter((j) => !anchors.includes(j))].filter((g) => g.length)
    })
    return pool(groups, '구간별 기준 토큰 ' + budget + '개 + 나머지 평균', '키 길이로 고른 예시')
  }
  if (id === 'knn') {
    const old = top(
      past.filter((j) => !recent(j)),
      (j) => dot(q, keys[j]),
    )
    const local = weighted(scores, (j) => recent(j) && j <= i)
    const weights = old.length ? local.map((x, j) => 0.6 * x + (j === old[0] ? 0.4 : 0)) : local
    return {
      weights,
      visible: keys.map((_, j) => old.includes(j) || (recent(j) && j <= i)),
      rule: '최근 2칸 + 외부 기억 상위 1개',
      trace: old.length ? '과거 ' + (old[0] + 1) + '번에 40% 배정' : '읽을 과거 구간이 없습니다.',
    }
  }
  if (id === 'lsa') {
    const buckets = [past.filter((j) => keys[j][0] >= 0), past.filter((j) => keys[j][0] < 0)].filter(
      (b) => b.length,
    )
    const best = top(buckets, index)[0]
    return restrict(
      top(best, (j) => index([j]), 2),
      '부호로 묶은 군집 → 군집 안 상위 2개',
    )
  }
  if (id === 'landmark') {
    const outer = softmax(blocks.map(index))
    const weights = keys.map(() => 0)
    blocks.forEach((b, l) => {
      const inner = softmax(b.map((j) => scores[j]))
      b.forEach((j, d) => (weights[j] = outer[l] * inner[d]))
    })
    return { weights, rule: '블록 비중 × 내부 비중', trace: '평균 키를 표지로 쓴 블록 비중 ' + vec(outer) }
  }
  if (belongs(id, 'csa csa2 hca infini compressive')) {
    const old = past.filter((j) => !recent(j))
    const groups = chunks(old.length, id === 'hca' ? 3 : 2)
    const local = past.filter(recent).map((j) => [j])
    if (id === 'compressive') return pool(groups.concat(local), '오래된 2칸씩 압축 + 최근 2칸', '압축 기억')
    if (id === 'infini' && old.length) {
      const mem = memory('linear', q, keys, old.length - 1).weights
      const localWeights = weighted(scores, (j) => recent(j) && j <= i)
      return {
        weights: plus(scale(mem, 0.4), scale(localWeights, 0.6)),
        rule: '0.4 × 과거 기억 + 0.6 × 최근 창',
        trace: '이전 구간의 선형 계수 ' + vec(mem.slice(0, old.length)),
      }
    }
    return pool(
      id === 'hca' ? groups.concat(local) : top(groups, index).concat(local),
      id === 'hca'
        ? '과거 3칸씩 압축 + 최근 2칸'
        : id === 'infini'
          ? '최근 2칸'
          : '과거 2칸씩 압축 → 상위 1개 + 최근 2칸',
      (id === 'csa2' ? '층 사이에 공유한 ' : '') + '평균 키·값',
    )
  }
  if (id === 'nsa') {
    const pooled = pool(blocks, '', '')
    const selected = top(blocks, index)[0]
    const detail = weighted(scores, (j) => selected.includes(j))
    const local = weighted(scores, (j) => recent(j) && j <= i)
    return {
      weights: plus(scale(pooled.weights, 0.2), plus(scale(detail, 0.5), scale(local, 0.3))),
      rule: '0.2 × 압축 + 0.5 × 선택 + 0.3 × 창',
      trace: '선택 블록 ' + names(selected) + '번 · 예시 게이트 사용',
    }
  }
  if (id === 'quest') {
    const bound = (b) => sum(q.map((x, d) => Math.max(...b.map((j) => keys[j][d] * x))))
    return restrict(
      top(blocks, bound, 2).flat(),
      '페이지별 내적 상한 ' + vec(blocks.map(bound)) + ' → 상위 2개',
    )
  }
  if (id === 'msa')
    return restrict(
      top(blocks, (b) => dot(rotate(q, -0.64 * (head % 2)), blockKey(b)), 2).flat(),
      '두 헤드가 대표 질문으로 상위 2개 블록 공유',
    )
  if (id === 'qsa') {
    const candidates = blocks.map((positions) => {
      const meanKey = blockKey(positions)[0]
      return { positions, meanKey, score: q[0] * meanKey }
    })
    const chosen = top(candidates, (b) => b.score, 2)
    return {
      ...restrict(
        chosen.flatMap((b) => b.positions),
        '첫 성분 인덱스 → 상위 2개 미세 블록',
      ),
      blocks: candidates.map((b) => ({ ...b, selected: chosen.includes(b) })),
    }
  }
  return restrict(
    [...top(blocks.slice(0, -1), index).flat(), ...blocks.at(-1)],
    '평균 키 상위 1개 + 현재 블록',
  )
}

function approximation(id, queries, keys, q) {
  const groups = [
    [0, 1, 2],
    [3, 4, 5],
  ]
  const representatives = (xs) => groups.map((b) => mean(b.map((j) => xs[j])))
  const kernel = (x, ys) => softmax(ys.map((y) => dot(x, y) / Math.SQRT2))
  const k = representatives(keys)
  const p = kernel(q, k)
  if (id === 'linformer')
    return {
      weights: p.flatMap((v) => Array(3).fill(v / 3)),
      rule: '고정 평균 투영 6 → 2',
      trace: '두 대표 키의 가중치 ' + vec(p) + '를 각각 3개 값에 나눕니다.',
    }
  const u = representatives(queries)
  const [[a, b], [c, d]] = u.map((x) => kernel(x, k))
  const det = a * d - b * c
  const middle = scale([d * p[0] - c * p[1], a * p[1] - b * p[0]], 1 / det)
  return {
    weights: mix(
      middle,
      u.map((x) => kernel(x, keys)),
    ),
    rule: 'A × B⁻¹ × C',
    trace: '대표점 2개 · ' + vec(p) + ' × 가운데 역행렬 = ' + vec(middle),
  }
}

export function calculate(id, sample = 0, head = 0) {
  const model = project(id, sample, head)
  const { keys, queries, values } = model
  const dots = (q) => keys.map((k) => dot(q, k) / Math.SQRT2)
  const rows = queries.map((q, i) => {
    const dist = (j) => Math.abs(i - j)
    const causal = (j) => j <= i
    let keep = full(id) ? () => true : causal
    let scores = dots(q),
      weights,
      trace = '',
      tiles
    let rule = full(id) ? 'q · k / √2' : 'q · k / √2  ·  현재와 과거만'
    const use = (fn, description) => {
      keep = fn
      rule = description
    }
    switch (id) {
      case 'prefix':
        use((j) => j < 3 || j <= i, '앞 3개 양방향 · 이후 인과 마스크')
        break
      case 'window':
        use((j) => j <= i && dist(j) < 3, '현재 포함 3칸')
        break
      case 'shift': {
        const offset = head % 2
        use(
          (j) => j <= i && Math.floor((j + offset) / 2) === Math.floor((i + offset) / 2),
          '2칸 단위 · 경계 ' + offset + '칸 이동',
        )
        break
      }
      case 'xl':
        use(
          (j) => j <= i && Math.floor(j / 2) >= Math.floor(i / 2) - 1,
          '이전 구간 2칸 + 현재 구간 · 상대 거리 보정',
        )
        scores = scores.map((x, j) => x + q[0] * (j - i) * 0.2)
        break
      case 'global':
        use((j) => i === 0 || j === 0 || dist(j) <= 1, '좌우 1칸 + 전역 1번')
        break
      case 'alternating':
        use((j) => j <= i && (head % 2 === 1 || dist(j) < 2), head % 2 ? '전역 층' : '지역 층 · 최근 2칸')
        break
      case 'stride':
        use((j) => j <= i && (dist(j) < 2 || dist(j) % 3 === 0), '최근 2칸 + 3칸 간격')
        break
      case 'bigbird':
        use(
          (j) => i === 0 || j === 0 || dist(j) < 2 || j === [3, 5, 4, 1, 2, 3][i],
          '전역 1번 + 이웃 + 고정 무작위 표본',
        )
        break
      case 'dilated':
        use((j) => j <= i && (dist(j) < 2 || dist(j) % 2 === 0), '최근 2칸 + 한 칸씩 건너뛴 경로')
        break
      case 'duo':
      case 'sinks': {
        const all = id === 'duo' && head % 2 === 1
        use(
          (j) => j <= i && (all || j === 0 || dist(j) < 2),
          all ? '검색 헤드 · 과거 전체' : '시작 1칸 + 최근 2칸',
        )
        break
      }
      case 'lsh':
      case 'routing': {
        const bucket = (v) => (id === 'lsh' ? v[0] + v[1] > 0.5 : v[0] > v[1])
        use(
          (j) => bucket(keys[j]) === bucket(keys[i]),
          id === 'lsh'
            ? '해시 1회 · 공유 키의 합이 0.5 초과인지로 분류'
            : '중심 (1, 0)과 (0, 1) 중 가까운 쪽으로 배정',
        )
        scores = dots(keys[i])
        break
      }
      case 'relative':
        scores = scores.map((s, j) => s + q[0] * 0.2 * Math.max(-2, Math.min(2, j - i)))
        rule = '내용 점수 + q에 따른 상대 위치 보정'
        break
      case 'bucket':
        scores = scores.map((s, j) => s - [0, 0.2, 0.4, 0.4, 0.8, 0.8][dist(j)])
        rule = '거리 0 / 1 / 2~3 / 4~5 → 보정 0 / −0.2 / −0.4 / −0.8'
        break
      case 'disentangled':
        scores = scores.map((s, j) => s + (j - i) * 0.2 * (q[0] - keys[j][1]))
        rule = '내용 ↔ 내용 + 내용 ↔ 위치 + 위치 ↔ 내용'
        break
      case 'qknorm':
        scores = keys.map((k) => 2 * dot(unit(q), unit(k)))
        rule = '2 × cos(q, k)'
        break
      case 'alibi':
        scores = scores.map((s, j) => s - dist(j) * 0.2 * (head + 1))
        rule = '내용 점수 − 거리 × ' + fmt(0.2 * (head + 1))
        break
      case 'fox':
        scores = scores.map((s, j) => s + sum(keys.slice(j + 1, i + 1).map((k) => Math.log(sigmoid(k[0])))))
        rule = '내용 점수 + 구간별 log(망각 게이트)의 합'
        break
      case 'additive':
        scores = keys.map((k) => sum(plus(q, k).map(Math.tanh)))
        rule = 'Σ tanh(q + k)'
        break
      case 'luong':
      case 'cca':
        scores = keys.map((k) => dot(q, k))
        rule = 'q · k'
        break
      case 'attnres':
        rule = '현재 층의 질문 × 이전 층의 정규화된 상태'
        break
      case 'minference':
      case 'snapkv':
      case 'h2o': {
        const start = id === 'h2o' ? 0 : Math.max(0, i - 1)
        const history = queries.slice(start, i + 1).map((x, t) => weighted(dots(x), (j) => j <= t + start))
        const hot = top(range(Math.max(0, i - 1)), (j) => sum(history.map((a) => a[j])), 1)
        const block = head % 2 && id === 'minference'
        use(
          (j) => j <= i && (block ? j === 0 || dist(j) < 3 : dist(j) < 2 || hot.includes(j)),
          block ? '시작 + 최근 3칸' : (id === 'h2o' ? '누적' : '마지막 두 행') + ' 최고점 1칸 + 최근 2칸',
        )
        trace = '예제 전체 점수표에서 후보를 고릅니다. 실제 캐시 퇴출과 풀링은 생략했습니다.'
        break
      }
    }
    scores = mask(scores, keep)
    const result =
      recurrent(id) && id !== 'infini'
        ? memory(id, q, keys, i, head, values)
        : belongs(id, 'landmark moba nsa dsa msa qsa csa hca csa2 lsa infini quest knn compressive xattn nca')
          ? sparse(id, i, q, keys, scores, head, queries)
          : belongs(id, 'linformer nystrom')
            ? approximation(id, queries, keys, q)
            : null
    if (result) {
      scores = result.scores ?? scores
      weights = result.weights
      rule = result.rule
      trace = result.trace
    }
    // A read can cancel to zero. Track reachable values independently of magnitude.
    const visible = scores.map((s, j) => keep(j) && Number.isFinite(s) && (result?.visible?.[j] ?? true))
    const alt = dots(rotate(q, 1.45))
    if (id === 'diff') {
      const other = weighted(alt, causal)
      weights = plus(softmax(scores), scale(other, -0.8))
      rule = 'softmax(A) − 0.8 × softmax(B)'
      trace = '현재까지의 두 번째 분포 ' + vec(other.slice(0, i + 1))
    }
    if (id === 'talking') {
      scores = plus(scale(scores, 0.7), scale(alt, 0.3))
      weights = plus(scale(softmax(scores), 0.6), scale(softmax(alt), 0.4))
      rule = '점수 7:3 → softmax → 가중치 6:4'
    }
    if (id === 'sigmoid') {
      weights = scores.map((s) => sigmoid(s - Math.log(keys.length)))
      rule = 'σ(점수 − log 6)'
    }
    if (id === 'sinklogit') {
      weights = softmax([...scores, 1]).slice(0, -1)
      rule = '점수 1인 가상 슬롯 추가'
      trace = '싱크 몫 ' + fmt(1 - sum(weights))
    }
    if (id === 'moh') {
      const active = head === 0 || head === 1 + (i % 3)
      if (!active) visible.fill(false)
      rule = '공통 헤드 1 + 선택 헤드 ' + (2 + (i % 3))
      weights = scale(softmax(scores), active ? 0.5 : 0)
      trace = active ? '이 헤드의 비중은 0.5입니다.' : '이 위치에서 선택되지 않은 헤드입니다.'
    }
    weights ??= softmax(scores)
    if (belongs(id, 'flash paged ring')) {
      const blocks = chunks(keys.length)
      if (id === 'ring') blocks.reverse()
      tiles = online(scores, values, blocks)
      rule =
        id === 'paged'
          ? '논리 블록 1·2·3 → 물리 페이지 4·1·7'
          : id === 'ring'
            ? '장치 C → B → A 순환'
            : '두 칸씩 온라인 소프트맥스'
      trace =
        '누적 분모 ' +
        tiles.map((t) => fmt(t.z)).join(' → ') +
        ' · 부분 출력 ' +
        tiles.map((t) => vec(t.output)).join(' → ')
    }
    let output = mix(weights, values)
    if (id === 'gated') {
      const gate = sigmoid(q[0])
      trace = '가중합 ' + vec(output) + ' × 통과율 ' + fmt(gate)
      output = scale(output, gate)
    }
    if (id === 'async') trace = '시점 ' + (i + 1) + '에서 계산 → 한 단계 늦춰 시점 ' + (i + 2) + '에서 사용'
    return {
      q,
      scores,
      weights,
      visible,
      output,
      rule,
      trace,
      tiles,
      memory: result?.memory,
      blocks: result?.blocks,
    }
  })
  return {
    id,
    ...model,
    rows,
    coefficient: belongs(
      id,
      'sigmoid diff nystrom moh sdm retention lightning gla delta gdn kda product gdn2 sda',
    ),
  }
}
