import { test } from 'node:test'
import assert from 'node:assert/strict'
import { calculate, samples, multi, softmax } from '../site/math.js'
import { methods, sources } from '../site/catalog.js'
import { notes } from '../site/notes.js'
import { walkthrough, matrix, explanation, galleryCard } from '../site/visual.js'
import { compareFigure, contrast, layerMap, qwenLayers } from '../site/compare.js'
import { pythonExample } from '../site/examples.js'
import { spawnSync } from 'node:child_process'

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
test('every method has an equation, a paper note, runnable code and an accurate gallery grid', () => {
  assert.deepEqual(new Set(Object.keys(notes)), new Set(methods.map((m) => m.id)))
  for (const m of methods) {
    const [equation, finding] = notes[m.id]
    assert.ok(equation && finding, m.id)
    const model = calculate(m.id)
    const { setup, body } = pythonExample(model, 0, 2)
    assert.match(setup, /i, h = 2, 0/)
    assert.match(body, /out = /, m.id)
    assert.doesNotMatch(body, /undefined|NaN/, m.id)
    const card = galleryCard(m, model)
    const visible = model.rows.flatMap((row) => row.visible).filter(Boolean).length
    assert.ok(card.includes(`href="#${m.id}"`))
    assert.ok(card.includes(`참조 ${visible} / 36`))
    assert.equal(card.match(/class="blocked"/g)?.length ?? 0, 36 - visible)
  }
})
test('gallery shows a distinct, accessible computation diagram for every method', () => {
  const diagrams = new Set()
  for (const m of methods) {
    const card = galleryCard(m, calculate(m.id))
    const svg = card.match(/<svg class="architecture"[^>]*>.*?<\/svg>/s)?.[0]
    assert.ok(svg, m.id)
    assert.ok(svg.includes(`aria-labelledby="${m.id}-title ${m.id}-desc"`))
    assert.ok(svg.includes(`<title id="${m.id}-title">${m.title}`))
    assert.match(svg, /marker-end=/)
    assert.doesNotMatch(svg, /NaN|undefined|Infinity/)
    const operations = [...svg.matchAll(/<text [^>]*>(.*?)<\/text>/g)].map((match) => match[1])
    assert.ok(operations.length >= 4, m.id)
    assert.ok(!diagrams.has(operations.join('|')), m.id)
    diagrams.add(operations.join('|'))
  }
})
test('identical weights can come from different KV layouts or execution schedules', () => {
  const card = (id) =>
    galleryCard(
      methods.find((m) => m.id === id),
      calculate(id),
    )
  for (const [id, count] of [
    ['mha', 4],
    ['gqa', 2],
    ['mqa', 1],
  ]) {
    assert.equal(card(id).match(/>KV [1-4]</g)?.length, count)
  }
  assert.match(card('flash'), /타일/)
  assert.match(card('paged'), /페이지 7/)
  assert.match(card('ring'), /장치 C/)
})
test('diagram slots follow the selected sample and query, including masked positions', () => {
  for (const [id, query] of [
    ['causal', 3],
    ['global', 4],
    ['bigbird', 5],
    ['dsa', 6],
    ['moba', 6],
    ['snapkv', 6],
  ]) {
    for (const sample of samples.keys()) {
      const model = calculate(id, sample)
      const card = galleryCard(
        methods.find((m) => m.id === id),
        model,
      )
      const slots = [...card.matchAll(/<text [^>]*>([1-6-])<\/text>/g)].slice(-6).map((m) => m[1])
      const expected = model.rows[query - 1].visible.map((visible, i) => (visible ? String(i + 1) : '-'))
      assert.deepEqual(slots, expected, `${id}/${sample}`)
    }
  }
})
test('Gated DeltaNet states and QSA index scores reproduce the displayed paths', () => {
  const read = (q, state) => state[0].map((_, j) => sum(q.map((x, d) => x * state[d][j])))
  for (const s of samples.keys()) {
    let previous = [
      [0, 0],
      [0, 0],
    ]
    const gdn = calculate('gdn', s)
    const qsa = calculate('qsa', s)
    for (const [i, row] of gdn.rows.entries()) {
      const { decay, before, after, query, key } = row.memory
      before.forEach((v, d) => approxVec(v, previous[d]))
      const pred = read(key, before).map((x) => x * decay)
      after.forEach((v, d) =>
        approxVec(
          v,
          before[d].map((x, j) => decay * x + 0.6 * key[d] * (gdn.values[i][j] - pred[j])),
        ),
      )
      approxVec(read(query, after), row.output)
      previous = after
      const { blocks, visible, q } = qsa.rows[i]
      assert.deepEqual(
        blocks.flatMap((b) => b.positions),
        Array.from({ length: i + 1 }, (_, j) => j),
      )
      for (const b of blocks) {
        close(b.score, (q[0] * sum(b.positions.map((j) => qsa.keys[j][0]))) / b.positions.length)
        assert.ok(b.positions.every((j) => visible[j] === b.selected))
      }
      assert.equal(blocks.filter((b) => b.selected).length, Math.min(2, blocks.length))
    }
  }
})
test('comparison connects the Qwen4 layer pattern to the two different computations', () => {
  assert.equal(qwenLayers.length, 40)
  assert.equal(qwenLayers.filter((id) => id === 'gdn').length, 30)
  assert.equal(layerMap('').match(/data-layer=/g).length, 40)
  for (let i = 0; i < 40; i += 4) assert.deepEqual(qwenLayers.slice(i, i + 4), ['gdn', 'gdn', 'gdn', 'qsa'])
  const pair = ['gdn', 'qsa'].map((id) => calculate(id))
  const core = pair.map((model, i) =>
    compareFigure(
      methods.find((m) => m.id === model.id),
      model,
      i,
      2,
      5,
      null,
      0,
    ),
  )
  assert.match(core[0], /새 상태 S/)
  assert.match(core[1], /선택/)
  assert.match(contrast(pair, 2, 5, null), /공통 4곳 · A만 2곳 · B만 0곳/)
  assert.match(contrast(pair, 3, 5, 5), /B 참조 안 함/)
  assert.match(contrast(pair, 4, 5, null), /출력 차이/)
  assert.match(contrast([calculate('self'), calculate('flash')], 0, 2, null), /계수가 같습니다/)
  assert.match(contrast([calculate('mha'), calculate('gqa')], 0, 2, null), /KV 4벌.*2벌/)
  assert.match(contrast([calculate('attnres'), calculate('self')], 2, 1, null), /다른 축/)
  assert.match(contrast([calculate('cross'), calculate('self')], 0, 2, null), /원문이 서로 다릅니다/)
})
test('NumPy examples reproduce every output in the visualization', (t) => {
  const cases = []
  for (const { id } of methods)
    for (const sample of samples.keys())
      for (let head = 0; head < (multi(id) ? 4 : 1); head++) {
        const model = calculate(id, sample, head)
        model.rows.forEach(({ output }, query) => {
          const { setup, body } = pythonExample(model, head, query)
          cases.push([`${id}/${sample}/${head}/${query}`, setup + '\n\n' + body, output])
        })
      }
  const check = `
import json, sys
try:
    import numpy as np
except ModuleNotFoundError:
    sys.exit(77)
for name, source, expected in json.load(sys.stdin):
    scope = {"print": lambda x: None}
    exec(compile(source, name, "exec"), scope)
    np.testing.assert_allclose(scope["out"], expected, atol=1e-9, rtol=0, err_msg=name)
`
  const result = spawnSync('python3', ['-c', check], { input: JSON.stringify(cases), encoding: 'utf8' })
  if (result.error?.code === 'ENOENT' || result.status === 77) return t.skip('Requires Python 3 and NumPy')
  assert.ifError(result.error)
  assert.equal(result.status, 0, result.stderr)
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
test('top-k masks by rank while sparse transforms keep all scores and can return exact zeros', () => {
  const dense = calculate('self').rows
  const top = calculate('topk').rows
  for (const [i, { scores }] of dense.entries()) {
    const best = scores.map((_, j) => j).sort((a, b) => scores[b] - scores[a]).slice(0, 2)
    assert.deepEqual(top[i].visible, scores.map((_, j) => best.includes(j)))
    approxVec(best.map((j) => top[i].weights[j]), softmax(best.map((j) => scores[j])))
  }
  for (const [id, power] of [['sparsemax', 1], ['entmax', 2]]) {
    const { scores, weights, visible } = calculate(id).rows[2]
    assert.deepEqual(scores, dense[2].scores)
    assert.ok(visible.every(Boolean) && weights.includes(0))
    const threshold = scores[1] / power - weights[1] ** (1 / power)
    approxVec(weights, scores.map((s) => Math.max(0, s / power - threshold) ** power))
    close(sum(weights), 1)
  }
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
  const seen = (id, i) => calculate(id).rows[i].visible.flatMap((v, j) => (v ? [j] : []))
  assert.deepEqual(seen('causal', 2), [0, 1, 2])
  assert.deepEqual(seen('window', 5), [3, 4, 5])
  assert.deepEqual(seen('prefix', 0), [0, 1, 2])
  assert.deepEqual(seen('sinks', 5), [0, 4, 5])
  assert.deepEqual(seen('global', 4), [0, 3, 4, 5])
  assert.deepEqual(seen('linear', 2), [0, 1, 2])
  assert.deepEqual(seen('csa', 5), [2, 3, 4, 5])
  assert.deepEqual(seen('knn', 5), [1, 4, 5])
  assert.deepEqual(seen('sdm', 5), [1, 2, 3, 5])
  assert.deepEqual(seen('nsa', 5), [0, 1, 2, 3, 4, 5])
  assert.ok(calculate('moh', 0, 1).rows[5].visible.every((v) => !v))
  assert.notDeepEqual(calculate('cross').targets, calculate('cross').labels)
  const base = calculate('self')
  calculate('rope').rows.forEach((r, i) => close(r.scores[i], base.rows[i].scores[i]))
})
test('excluded pairs use dashes throughout, while a visible zero stays numeric', () => {
  const model = calculate('causal')
  const method = methods.find((m) => m.id === model.id)
  for (const stage of [0, 2, 3, 4]) {
    for (const compact of [true, false]) {
      const grid = matrix(model, 2, stage, 4, compact)
      assert.match(grid, /aria-label="sat → the 참조 안 함"[^>]*data-pair="2,4">-<\/button>/)
    }
    const chart = walkthrough(model, 2, stage, 4, 0)
    assert.doesNotMatch(chart, />0\.0%<|>−∞</)
    assert.match(chart, />-</)
    assert.match(explanation(method, model, 2, stage, 4), /참조하지 않습니다/)
  }
  model.rows[2].weights[1] = 0
  assert.match(matrix(model, 2, 3, 1), /data-pair="2,1">0\.0%</)
  assert.match(walkthrough(model, 2, 0, 1, 0), />0\.0%</)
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
          assert.equal(row.visible.length, row.weights.length)
          row.visible.forEach((seen, j) => {
            assert.equal(typeof seen, 'boolean')
            if (!seen) close(row.weights[j], 0)
          })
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
              'topk',
              'sparsemax',
              'entmax',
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
              explanation(m, model, i, s, null) +
              compareFigure(m, model, 0, s, i, 0, h)
            assert.doesNotMatch(html, /NaN|undefined|Infinity/, m.id)
          }
        })
      }
})
