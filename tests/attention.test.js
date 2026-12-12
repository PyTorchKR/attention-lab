import { test } from 'node:test'
import assert from 'node:assert/strict'
import { calculate, samples, multi, softmax } from '../site/math.js'
import { methods, sources } from '../site/catalog.js'
import { walkthrough, matrix, explanation } from '../site/visual.js'

const close = (x, y) => assert.ok(Math.abs(x - y) < 1e-9, `${x} ≠ ${y}`)
const approxVec = (x, y) => x.forEach((v, i) => close(v, y[i]))
const sum = (xs) => xs.reduce((a, b) => a + b, 0)

test('every catalog entry links to a source and an application or a study', () => {
  assert.equal(new Set(methods.map((m) => m.id)).size, methods.length)
  const refs = new Set()
  for (const m of methods) {
    assert.ok(m.summary && m.detail && m.limit && m.examples.length)
    refs.add(m.source)
    m.examples.forEach((e) => refs.add(e.ref || m.source))
  }
  assert.deepEqual(refs, new Set(Object.keys(sources)))
  for (const [id, [title, author, url]] of Object.entries(sources)) {
    assert.ok(title && author)
    if (url) assert.ok(url.startsWith('https://huggingface.co/'))
    else assert.match(id, /^\d{4}\.\d{4,5}$/)
  }
})

test('softmax rescales large logits and ignores masks', () => {
  approxVec(softmax([3000, 3000, -Infinity]), [0.5, 0.5, 0])
  assert.deepEqual(softmax([-Infinity]), [0])
})
test('self-attention agrees with a direct dot product and normalized weighted sum', () => {
  const { rows, values, keys } = calculate('self')
  const row = rows[2]
  close(row.scores[1], (1.5 * 1.6 + 0.6 * 0.95) / Math.sqrt(2))
  const exp = keys.map(([x, y]) => Math.exp((1.5 * x + 0.6 * y) / Math.sqrt(2)))
  approxVec(
    row.weights,
    exp.map((e) => e / sum(exp)),
  )
  approxVec(
    row.output,
    [0, 1].map((d) => sum(values.map((v, i) => v[d] * exp[i])) / sum(exp)),
  )
})
test('head sharing changes only the intended K/V groups', () => {
  const heads = (id) => [0, 1, 2, 3].map((h) => calculate(id, 0, h))
  for (const [id, n] of [
    ['mha', 4],
    ['gqa', 2],
    ['mqa', 1],
    ['cla', 1],
  ]) {
    for (const part of ['values', 'keys', 'queries']) {
      const variants = new Set(heads(id).map((m) => JSON.stringify(m[part])))
      assert.equal(variants.size, part === 'queries' ? 4 : n)
    }
  }
})
test('visibility patterns, prefix boundary, cross-source data and rotations', () => {
  const seen = (id, i) => calculate(id).rows[i].weights.flatMap((w, j) => (w ? [j] : []))
  assert.deepEqual(seen('causal', 2), [0, 1, 2])
  assert.deepEqual(seen('window', 5), [3, 4, 5])
  assert.deepEqual(seen('prefix', 0), [0, 1, 2])
  assert.deepEqual(seen('sinks', 5), [0, 4, 5])
  assert.deepEqual(seen('global', 4), [0, 3, 4, 5])
  assert.notDeepEqual(calculate('cross').targets, calculate('cross').labels)
  const base = calculate('self')
  calculate('rope').rows.forEach((r, i) => close(r.scores[i], base.rows[i].scores[i]))
})
test('memory readout matches an independent recurrent accumulation', () => {
  for (const id of ['linear', 'gdn', 'delta']) {
    const { keys, values, rows } = calculate(id)
    const norm = (k) => k.map((x) => x / Math.hypot(...k))
    const phi = (k) => k.map((x) => (x > 0 ? x + 1 : Math.exp(x)))
    let S = [
        [0, 0],
        [0, 0],
      ],
      z = [0, 0]
    const read = (q) => [0, 1].map((d) => S[0][d] * q[0] + S[1][d] * q[1])
    rows.forEach(({ q, output }, i) => {
      const k = id === 'linear' ? phi(keys[i]) : norm(keys[i])
      if (id === 'gdn') S = S.map((row) => row.map((x) => x / (1 + Math.exp(-1 - k[0]))))
      const prediction = read(k)
      const step = values[i].map((x, d) => (id === 'linear' ? x : 0.6 * (x - prediction[d])))
      k.forEach((v, d) => {
        z[d] += v
        S[d] = S[d].map((x, col) => x + v * step[col])
      })
      const [a, b] = phi(q)
      approxVec(output, id === 'linear' ? read([a, b]).map((x) => x / (a * z[0] + b * z[1])) : read(norm(q)))
    })
  }
})
test('all exact execution schedules match dense attention at every position', () => {
  for (const id of ['flash', 'paged', 'ring'])
    for (const s of samples.keys()) {
      const ref = calculate('self', s)
      calculate(id, s).rows.forEach((r, i) => approxVec(r.tiles.at(-1).output, ref.rows[i].output))
    }
})
test('differential maps retain signed coefficients and sinks reserve probability', () => {
  assert.ok(calculate('diff').rows.some((r) => r.weights.some((w) => w < 0)))
  calculate('diff').rows.forEach((r) => close(sum(r.weights), 0.2))
  calculate('sinklogit').rows.forEach((r) => assert.ok(sum(r.weights) < 1))
})
test('all methods, samples, heads, rows and five stages render with valid numbers', () => {
  for (const m of methods)
    for (const sample of samples.keys())
      for (let h = 0; h < (multi(m.id) ? 4 : 1); h++) {
        const model = calculate(m.id, sample, h)
        assert.equal(model.targets.length, 6)
        assert.equal(model.labels.length, 6)
        model.rows.forEach((row, i) => {
          assert.ok([...row.weights, ...row.output].every(Number.isFinite), m.id)
          assert.ok(
            row.scores.every((s) => Number.isFinite(s) || s === -Infinity),
            m.id,
          )
          if (!model.coefficient && m.id !== 'sinklogit') close(sum(row.weights), 1)
          if (
            ![
              'self',
              'cross',
              'global',
              'bigbird',
              'lsh',
              'routing',
              'relative',
              'bucket',
              'disentangled',
              'qknorm',
              'sigmoid',
              'talking',
              'linformer',
              'nystrom',
              'flash',
              'paged',
              'ring',
              'sage',
              'additive',
              'luong',
              'prefix',
            ].includes(m.id)
          )
            assert.ok(
              row.weights.slice(i + 1).every((w) => !w),
              m.id,
            )
          for (let s = 0; s < 5; s++) {
            const html =
              walkthrough(model, i, s, null, h) +
              matrix(model, i, s, null) +
              explanation(m, model, i, s, null)
            assert.doesNotMatch(html, /NaN|undefined|Infinity/, m.id)
          }
        })
      }
})
