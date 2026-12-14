import { test } from 'node:test'
import assert from 'node:assert/strict'
import { existsSync } from 'node:fs'
import { groups, methods, sources } from '../site/catalog.js'
import { notes } from '../site/notes.js'
import { englishCatalog } from '../site/english.js'
import { setLanguage } from '../site/language.js'
import { papers } from '../site/papers.js'
import { paperReference, paperView } from '../site/paper-view.js'

test('every method explains its reference in both languages with shared math and exact PDF pages', (context) => {
  context.after(() => setLanguage('ko'))
  assert.deepEqual(Object.keys(papers).sort(), methods.map((m) => m.id).sort())
  const en = englishCatalog(groups, methods, notes)
  for (const [i, m] of methods.entries()) {
    const p = papers[m.id]
    assert.equal([p.section, p.eq, p.algorithm].filter(Boolean).length, 1, m.id)
    assert.ok(p.version > 0 && p.page > 0 && /[=←]/.test(p.math), m.id)
    assert.match(p.ko, /[가-힣].*\n.*[가-힣]/, m.id)
    assert.doesNotMatch(p.en, /[가-힣]/, m.id)
    assert.equal(p.en.split('\n').length, 2, m.id)
    const pdf = `https://arxiv.org/pdf/${m.source}v${p.version}#page=`
    for (const [language, method] of [['ko', m], ['en', en.methods[i]]]) {
      setLanguage(language)
      const ref = paperReference(method)
      const html = paperView(method)
      assert.equal(ref.url, pdf + p.page, m.id)
      assert.equal(ref.description, p[language], m.id)
      assert.equal(ref.math, p.math, m.id)
      assert.ok(html.includes(sources[m.source][0]) && html.includes(ref.url), m.id)
      assert.doesNotMatch(html, /undefined|NaN|[_^]\{/, m.id)
      if (language === 'en') assert.doesNotMatch(html, /[가-힣]/, m.id)
      if (p.figure) assert.ok(html.includes(pdf + p.figure[1]), m.id)
    }
  }
})

test('numbered equations, restated algorithms and section summaries have distinct labels', (context) => {
  context.after(() => setLanguage('ko'))
  const reference = (id) => paperReference(methods.find((m) => m.id === id))
  setLanguage('ko')
  assert.match(reference('self').reference, /식 \(1\)/)
  assert.equal(reference('self').url, 'https://arxiv.org/pdf/1706.03762v7#page=4')
  assert.match(reference('flash').reference, /알고리즘 1/)
  setLanguage('en')
  assert.match(reference('gqa').reference, /§ 2\.2/)
  assert.equal(reference('gqa').figureUrl, 'https://arxiv.org/pdf/2305.13245v3#page=2')
  assert.equal(reference('kda').figureUrl, 'https://arxiv.org/pdf/2510.26692v2#page=6')
  assert.equal(reference('mqa').figureUrl, '')
})

test('figures use the cited version, credited local excerpts or an explicitly labeled lab diagram', () => {
  for (const m of methods) {
    const p = papers[m.id]
    const { image } = paperReference(m)
    const html = paperView(m)
    if (!image) {
      assert.match(html, /학습용 구조도|Illustration by Attention Lab/)
      assert.doesNotMatch(html, /id="paperFigure"/)
      continue
    }
    assert.ok(html.includes(`src="${image}"`), m.id)
    assert.match(html, /loading="lazy" referrerpolicy="no-referrer"/)
    if (p.license) {
      assert.ok(existsSync(new URL(`../site/${image}`, import.meta.url)), m.id)
      assert.ok(html.includes(sources[m.source][1]), m.id)
      assert.match(html, /creativecommons\.org\//)
    } else {
      assert.equal(image, `https://arxiv.org/html/${m.source}v${p.version}/${p.figure[2]}`)
    }
  }
})
