import { calculate, dot, mix, online, rotate, softmax } from './math.js'

function read(q, keys, values) {
  const scores = keys.map((k) => dot(q, k) / Math.sqrt(q.length))
  const weights = softmax(scores)
  return { scores, weights, output: mix(weights, values) }
}

export function changeVectors({ queries, keys, values }, i, j) {
  const increment = ([x, y]) => [x + 1, y]
  const q = queries[i]
  return {
    query: read(increment(q), keys, values),
    key: read(q, keys.with(j, increment(keys[j])), values),
    value: read(q, keys, values.with(j, [0, 0])),
  }
}

export function maskTrial(row, i, causal, padding) {
  const keep = (j) => j >= padding && (!causal || j <= i)
  const scores = row.scores.map((x, j) => keep(j) ? x : -Infinity)
  // An empty support has no probability distribution. Do not present the
  // numerical fallback used by the lab as a mathematical softmax.
  const weights = scores.some(Number.isFinite) ? softmax(scores) : null
  const after = row.weights.map((x, j) => keep(j) ? x : 0)
  return { scores, weights, after }
}

// Hand-picked, bias-free Wᴼ. Each consecutive pair of rows belongs to one head.
const matrix = [
  [0.6, 0, -0.2, 0],
  [0, 0.5, 0, 0.3],
  [0.2, 0, 0.6, 0],
  [0, -0.3, 0, 0.4],
  [0, 0.4, 0, -0.2],
  [-0.3, 0, 0.5, 0],
  [0, 0.2, 0, 0.5],
  [0.4, 0, -0.3, 0],
]

export function joinHeads(id, sample, i) {
  const heads = [0, 1, 2, 3].map((h) => {
    const { rows, kv } = calculate(id, sample, h)
    return { kv, ...rows[i] }
  })
  const joined = heads.flatMap((h) => h.output)
  return { heads, joined, matrix, output: mix(joined, matrix) }
}

// One sequence, equal key and value widths, no allocator overhead.
export const cacheBytes = (length, groups, layers, width, bytes) => 2 * length * groups * layers * width * bytes

export function decode({ queries, keys, values }, i) {
  return read(queries[i], keys.slice(0, i + 1), values.slice(0, i + 1))
}

export function tiledRow(scores, values) {
  const positions = scores.flatMap((x, j) => Number.isFinite(x) ? [j] : [])
  const blocks = []
  for (let j = 0; j < positions.length; j += 2) blocks.push(positions.slice(j, j + 2))
  return online(scores, values, blocks)
}

export function combine({ queries, keys, values }, i, rope, local) {
  const position = (v, j) => rope ? rotate(v, j * 0.5) : v
  const q = position(queries[i], i)
  const visible = keys.map((_, j) => j <= i && (!local || i - j < 3))
  const scores = keys.map((k, j) => visible[j] ? dot(q, position(k, j)) / Math.sqrt(q.length) : -Infinity)
  const weights = softmax(scores)
  return { visible, scores, weights, output: mix(weights, values), tiles: tiledRow(scores, values) }
}
