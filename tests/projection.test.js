import { test } from 'node:test'
import assert from 'node:assert/strict'
import { methods } from '../site/catalog.js'
import { calculate, fmt, multi, round, samples, vec } from '../site/math.js'
import { cellAddress, cellCount, cellIndex, products, projectionView } from '../site/projection.js'
import { matrix, walkthrough } from '../site/visual.js'
import { setLanguage } from '../site/language.js'

const close = (x, y) => assert.ok(Math.abs(x - y) < 1e-12, `${x} ≠ ${y}`)

test('the cell player visits every Q, K and V component once, in row order', () => {
  const model = calculate('self')
  let index = 0
  for (const name of ['Q', 'K', 'V']) {
    for (let row = 0; row < 6; row++) {
      const [a, b, c, d] = model.inputs[row]
      const expected = { Q: [a, b], K: [c, d], V: [0.7 * a - 0.3 * d, 0.4 * b + 0.6 * c] }
      for (let col = 0; col < 2; col++) {
        assert.deepEqual(cellAddress(index), { name, row, col })
        close(model.projections[name].result[row][col], expected[name][col])
        const html = projectionView(model, index, null, row, row, false)
        assert.ok(html.includes(`${name}[${row}, ${col}]`))
        assert.ok(html.includes(`${index + 1} / 36`))
        assert.equal(html.match(/class="numbers"/g).length, 3)
        index++
      }
    }
  }
  assert.equal(cellCount, index)
  assert.equal(fmt(model.values[2][0]), '0.80')
  assert.equal(fmt(-model.values[2][0]), '-0.80')
})

test('a matrix pair selects the query row for Q and the key row for both K and V', () => {
  for (const id of ['cross', 'causal', 'rope']) {
    const model = calculate(id)
    const query = 1, key = 4
    const graph = walkthrough(model, query, 0, key, 0)
    assert.match(graph, /data-query="1"[^>]+aria-pressed="true"/)
    assert.match(graph, /data-key="4" aria-pressed="true"/)
    const grid = matrix(model, query, 0, key)
    assert.match(grid, /aria-pressed="true" data-pair="1,4"/)
    assert.equal(grid.match(/aria-pressed="true" data-pair/g).length, 1)
    for (const [name, row] of [['Q', query], ['K', key], ['V', key]]) {
      for (const col of [0, 1]) {
        const index = cellIndex(name, query, key, col)
        assert.deepEqual(cellAddress(index), { name, row, col })
        const html = projectionView(model, index, null, query, key, false)
        assert.ok(html.includes(`data-cell="${index}" aria-pressed="true"`))
        for (const [token, vector] of [
          [model.targets[query], model.queries[query]],
          [model.labels[key], model.keys[key]],
          [model.labels[key], model.values[key]],
        ]) assert.ok(html.includes(`<b>${token}</b><span>${vec(vector)}</span>`))
        const input = id === 'cross' && name !== 'Q' ? 'Y' : 'X'
        assert.ok(html.includes(`${input}[${row}, :] · W<sub>${name}</sub>[:, ${col}]`))
      }
    }
  }
})

test('all projections use the displayed operands, including cross inputs and shared heads', () => {
  for (const { id } of methods) {
    for (const s of samples.keys()) {
      for (let h = 0; h < (multi(id) ? 4 : 1); h++) {
        const model = calculate(id, s, h)
        const final = { Q: model.queries, K: model.keys, V: model.values }
        for (let index = 0; index < cellCount; index++) {
          const { name, row, col } = cellAddress(index)
          const p = model.projections[name]
          if (name !== 'Q') assert.equal(p.input, model.source)
          else if (id !== 'attnres') assert.equal(p.input, model.inputs)
          let total = 0
          const terms = products(p, row, col)
          assert.equal(terms.length, p.input[row].length)
          terms.forEach(({ x, w, product, sum }, k) => {
            assert.equal(x, p.input[row][k])
            assert.equal(w, p.weights[k][col])
            close(product, x * w)
            total += x * w
            close(sum, total)
          })
          close(total, p.result[row][col])
          if (p.result !== final[name]) {
            const html = projectionView(model, index, 0, row, row, false)
            assert.ok(html.includes(`class="transform">${name}[${row}, ${col}]`), id)
            assert.ok(html.includes(`≈ ${round(final[name][row][col], 5)}</p>`), id)
          }
        }
      }
    }
  }
  const left = calculate('gqa', 0, 0).projections
  const right = calculate('gqa', 0, 1).projections
  assert.notDeepEqual(left.Q.weights, right.Q.weights)
  assert.deepEqual(left.K.weights, right.K.weights)
  assert.deepEqual(left.V.weights, right.V.weights)
  assert.deepEqual(calculate('self', 1).projections.V.weights, left.V.weights)
})

test('a selected coefficient shows a separate numerical SGD step without changing inference', () => {
  const model = calculate('self')
  const before = structuredClone(model)
  const html = projectionView(model, 28, 3, 2, 2, false)
  assert.match(html, /W<sub>V<\/sub>\[3, 0\] = -0.3/)
  assert.match(html, /누적합 0.795/)
  assert.match(html, /0.85 × -0.205 ≈ -0.17425/)
  assert.ok(html.includes('-0.3 − 0.1 × -0.17425 ≈ -0.28258'))
  assert.deepEqual(model, before)
})

test('English projection controls, operands and explanations cover each calculation path', (context) => {
  context.after(() => setLanguage('ko'))
  setLanguage('en')
  const words = new Set(samples[0][1].split(' '))
  for (const { id } of methods) {
    const model = calculate(id, 0, multi(id) ? 3 : 0)
    for (const index of [4, 16, 28]) {
      const html = projectionView(model, index, 1, 2, 2, false)
      assert.match(html, /Play cells/)
      assert.deepEqual((html.match(/[가-힣]+|NaN|undefined|Infinity/g) ?? []).filter((w) => !words.has(w)), [], id)
    }
  }
  const cross = calculate('cross')
  assert.match(projectionView(cross, 4, null, 2, 2, false), /<b>X<\/b> Decoder/)
  assert.match(projectionView(cross, 16, null, 2, 2, false), /<b>Y<\/b> Encoder/)
})
