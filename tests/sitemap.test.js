import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { sitemap } from '../scripts/sitemap.mjs'

test('the published sitemap is current', () => {
  const published = readFileSync(new URL('../site/sitemap.xml', import.meta.url), 'utf8')
  assert.equal(published, sitemap, 'Run node scripts/sitemap.mjs')
})

test('every view and guide links back to its Korean and English versions', () => {
  const entries = new Map()
  for (const [, loc, links] of sitemap.matchAll(/<loc>([^<]+)<\/loc>([\s\S]*?)<\/url>/g)) {
    assert.ok(!entries.has(loc), loc)
    entries.set(loc, Object.fromEntries([...links.matchAll(/hreflang="([^"]+)" href="([^"]+)"/g)].map(([, lang, url]) => [lang, url])))
  }
  assert.ok(entries.has('https://attention-lab.pytorch.kr/'))
  for (const [loc, links] of entries) {
    const pdf = loc.endsWith('.pdf')
    const url = new URL(loc.replaceAll('&amp;', '&'))
    const lang = pdf ? loc.slice(-6, -4) : url.searchParams.get('lang') ?? 'x-default'
    assert.equal(links[lang], loc)
    assert.deepEqual(Object.keys(links).sort(), pdf ? ['en', 'ko'] : ['en', 'ko', 'x-default'])
    for (const alternate of Object.values(links)) assert.deepEqual(entries.get(alternate), links)
  }
})
