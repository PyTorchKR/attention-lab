import { test } from 'node:test'
import assert from 'node:assert/strict'
import { calculate, kvCount, samples } from '../site/math.js'
import { changeVectors, maskTrial, joinHeads, cacheBytes, decode, tiledRow, combine } from '../site/experiments.js'
import { initialTrial, lessonPage, lessonView, topics, topicsFor } from '../site/learn.js'
import { setLanguage } from '../site/language.js'
import { methods } from '../site/catalog.js'
import { paperReference } from '../site/paper-view.js'

const sum = (xs) => xs.reduce((total, n) => total + n, 0)
const close = (x, y) => assert.ok(Math.abs(x - y) < 1e-12, `${x} ≠ ${y}`)
const same = (xs, ys) => {
  assert.equal(xs.length, ys.length)
  xs.forEach((x, i) => close(x, ys[i]))
}

test('changing only Q, K or V isolates scoring, row normalization and value mixing', () => {
  for (const s of samples.keys()) {
    const model = calculate('self', s)
    for (const [i, row] of model.rows.entries()) {
      for (const j of model.keys.keys()) {
        const { query, key: changed, value } = changeVectors(model, i, j)
        row.scores.forEach((score, k) => {
          close(query.scores[k] - score, model.keys[k][0] / Math.sqrt(2))
          close(changed.scores[k] - score, k === j ? row.q[0] / Math.sqrt(2) : 0)
        })
        close(sum(changed.weights), 1)
        assert.notEqual(changed.weights[j], row.weights[j])
        same(value.weights, row.weights)
        same(value.output, row.output.map((x, d) => x - row.weights[j] * model.values[j][d]))
      }
    }
    assert.deepEqual(model, calculate('self', s))
  }
})

test('key padding intersects causality, with no softmax defined on an empty set', () => {
  for (const s of samples.keys()) {
    const rows = calculate('self', s).rows
    const causal = calculate('causal', s).rows
    for (const [i, row] of rows.entries()) {
      same(maskTrial(row, i, true, 0).weights, causal[i].weights)
      for (const past of [true, false]) {
        for (const padding of [0, 2]) {
          const { scores, weights, after } = maskTrial(row, i, past, padding)
          const valid = (j) => j >= padding && (!past || j <= i)
          scores.forEach((x, j) => assert.equal(x, valid(j) ? row.scores[j] : -Infinity))
          if (past && i < padding) {
            assert.equal(weights, null)
            close(sum(after), 0)
          } else {
            close(sum(weights), 1)
            same(weights, after.map((x) => x / sum(after)))
          }
        }
      }
    }
  }
})

test('all four heads feed the 8 × 4 output projection in feature order', () => {
  for (const id of ['mha', 'gqa', 'mqa']) {
    for (const s of samples.keys()) {
      for (let i = 0; i < 6; i++) {
        const { heads, joined, matrix, output } = joinHeads(id, s, i)
        assert.deepEqual(heads.map((h) => h.kv), [0, 1, 2, 3].map((h) => Math.floor(h * kvCount[id] / 4)))
        const expected = [0, 1, 2, 3].flatMap((h) => calculate(id, s, h).rows[i].output)
        same(joined, expected)
        assert.equal(matrix.length, 8)
        assert.equal(output.length, 4)
        output.forEach((x, d) => close(x, sum(expected.map((v, k) => matrix[k][d] * v))))
      }
    }
  }
})

test('one query against the cached prefix and causal tiles both match the full masked row', () => {
  for (const s of samples.keys()) {
    for (const id of ['mha', 'mqa', 'gqa', 'causal']) {
      for (const h of id === 'causal' ? [0] : [0, 1, 2, 3]) {
        const model = calculate(id, s, h)
        for (const [i, row] of model.rows.entries()) {
          const step = decode(model, i)
          same(step.weights, row.weights.slice(0, i + 1))
          same(step.output, row.output)
          const tiles = tiledRow(row.scores, model.values)
          assert.deepEqual(tiles.flatMap((t) => t.block), Array.from({ length: i + 1 }, (_, j) => j))
          same(tiles.at(-1).output, row.output)
        }
      }
    }
  }
})

test('KV payload counts both tensors, groups, positions, layers and element size', () => {
  assert.equal(cacheBytes(6, 4, 1, 2, 2), 192)
  assert.equal(cacheBytes(6, 2, 1, 2, 2), 96)
  assert.equal(cacheBytes(6, 1, 1, 2, 2), 48)
  assert.equal(cacheBytes(4096, 8, 32, 128, 2), 512 * 1024 ** 2)
})

test('combining KV sharing, RoPE and local masking preserves the tiled result', () => {
  for (const s of samples.keys()) {
    for (const id of ['mha', 'gqa', 'mqa']) {
      for (const h of [0, 1, 2, 3]) {
        const model = calculate(id, s, h)
        for (const [i, row] of model.rows.entries()) {
          for (const rope of [false, true]) {
            for (const local of [false, true]) {
              const combined = combine(model, i, rope, local)
              const expected = row.visible.map((v, j) => v && (!local || j >= i - 2))
              assert.deepEqual(combined.visible, expected)
              assert.deepEqual(combined.tiles.flatMap((t) => t.block), expected.flatMap((v, j) => v ? [j] : []))
              same(combined.tiles.at(-1).output, combined.output)
              close(combined.scores[i], row.scores[i])
              if (!local && !rope) same(combined.output, row.output)
              if (h === 0 && !(local && rope)) {
                const baseline = calculate(rope ? 'rope' : local ? 'window' : 'causal', s)
                same(combined.weights, baseline.rows[i].weights)
              }
            }
          }
        }
      }
    }
  }
})

test('experiments link back to the same methods and versioned sources in both languages', (context) => {
  context.after(() => setLanguage('ko'))
  assert.equal(new Set(topics.map((topic) => topic.id)).size, topics.length)
  for (const topic of topics) {
    for (const [index, lang] of ['ko', 'en'].entries()) {
      setLanguage(lang)
      const state = initialTrial(topic)
      const page = lessonPage(topic, '')
      assert.ok(page.includes(`href="#learn/${topic.id}" aria-current="page"`))
      assert.ok(page.includes(topic.name[index]))
      const view = lessonView(topic, 0, state)
      assert.ok(view.includes(topic.question[index]))
      for (const id of topic.methods) {
        const method = methods.find((m) => m.id === id)
        assert.ok(topicsFor(id).includes(topic))
        assert.ok(view.includes(`href="#${id}"`))
        assert.ok(view.includes(paperReference(method).url))
      }
      if (lang === 'en') {
        const words = new Set(samples[0][1].split(' '))
        const korean = (page + view).match(/[가-힣]+/g) || []
        assert.deepEqual(korean.filter((word) => !words.has(word)), [], topic.id)
      }
      for (const s of samples.keys()) {
        for (let i = 0; i < 6; i++) {
          const html = lessonView(topic, s, { ...state, i, key: 5 - i, pad: 1 })
          assert.doesNotMatch(html, /undefined|Infinity|NaN|null/)
          assert.ok(html.includes(`data-trial="i" value="${i}" aria-pressed="true"`))
          if (topic.id === 'cross') {
            assert.equal(html.match(/scope="row"/g).length, i + 1)
            assert.equal(html.match(/class="trial-weight"/g).length, 6 * (i + 1))
          }
        }
      }
    }
  }
})

test('opening a linked question keeps the relevant position, key and KV layout', () => {
  const topic = (id) => topics.find((item) => item.id === id)
  const qkv = initialTrial(topic('qkv'), 'self', 4, 0)
  assert.equal(qkv.i, 4)
  assert.equal(qkv.key, 0)
  for (const [layout, id] of ['mha', 'gqa', 'mqa'].entries()) {
    const state = initialTrial(topic('heads'), id, 0, null)
    assert.equal(state.i, 0)
    assert.equal(state.layout, layout)
  }
})
