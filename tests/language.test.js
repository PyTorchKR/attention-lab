import { test } from 'node:test'
import assert from 'node:assert/strict'
import { resolveLanguage, setLanguage } from '../site/language.js'
import { groups, methods } from '../site/catalog.js'
import { notes } from '../site/notes.js'
import { englishCatalog } from '../site/english.js'
import { calculate, samples } from '../site/math.js'
import { galleryCard, walkthrough, explanation, matrix, steps } from '../site/visual.js'
import { compareFigure, compareNote, compareSteps, contrast, layerMap } from '../site/compare.js'

test('automatic selection uses the first supported browser language, then falls back to English', () => {
  assert.equal(resolveLanguage('auto', ['fr-FR', 'ko-KR', 'en-US']), 'ko')
  assert.equal(resolveLanguage(null, ['EN-GB', 'ko']), 'en')
  assert.equal(resolveLanguage('auto', [], 'ko'), 'ko')
  assert.equal(resolveLanguage(null, undefined, 'ko-KR'), 'ko')
  assert.equal(resolveLanguage('auto', ['fr', 'ja']), 'en')
  assert.equal(resolveLanguage(), 'en')
})

test('only an explicit supported preference overrides the browser', () => {
  assert.equal(resolveLanguage('ko', ['en-US']), 'ko')
  assert.equal(resolveLanguage('en', ['ko-KR']), 'en')
  assert.equal(resolveLanguage('invalid', ['ko-KR']), 'ko')
})

const en = englishCatalog(groups, methods, notes)
test('English covers the same catalog, paper findings and examples as Korean', () => {
  assert.doesNotMatch(JSON.stringify(en), /[가-힣]/)
  assert.deepEqual(
    en.groups.flatMap((g) => g.techniques),
    en.methods,
  )
  for (const [i, m] of en.methods.entries()) {
    const original = methods[i]
    assert.equal(m.id, original.id)
    assert.equal(m.source, original.source)
    assert.ok(m.alias && m.category && m.summary && m.detail && m.limit, m.id)
    assert.equal(m.category, en.groups[m.group].name)
    const refs = (method) => method.examples.map(({ ref, study }) => [ref, study])
    assert.deepEqual(refs(m), refs(original))
    const [equation, finding] = en.notes[m.id]
    assert.ok(equation && finding, m.id)
    if (!/[가-힣]/.test(notes[m.id][0])) assert.equal(equation, notes[m.id][0])
  }
})

test('switching language translates all five stages without changing the calculation', (context) => {
  context.after(() => setLanguage('ko'))
  const baseline = methods.map((m) => calculate(m.id))
  setLanguage('en')
  assert.doesNotMatch([...steps(), ...compareSteps(), layerMap('')].join(''), /[가-힣]/)
  const sourceWords = new Set(samples[0][1].split(' '))
  for (const [i, m] of en.methods.entries()) {
    const model = calculate(m.id)
    const numeric = ({ rows }) => rows.map(({ weights, visible, output }) => [weights, visible, output])
    assert.deepEqual(numeric(model), numeric(baseline[i]), m.id)
    let html = galleryCard(m, model) + matrix(model, 2, 3, 5)
    for (let stage = 0; stage < 5; stage++) {
      html += walkthrough(model, 2, stage, 5, 0) + explanation(m, model, 2, stage, 5)
      html += compareFigure(m, model, 0, stage, 2, 5, 0) + compareNote(m, model, stage, 2, 5)
      html += contrast([model, model], stage, 2, null)
    }
    assert.deepEqual(
      (html.match(/[가-힣]+|undefined|NaN/g) ?? []).filter((word) => !sourceWords.has(word)),
      [],
      m.id,
    )
  }
  setLanguage('ko')
  assert.match(galleryCard(methods[0], baseline[0]), /같은 입력 X/)
})
