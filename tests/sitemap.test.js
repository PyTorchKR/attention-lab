import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { sitemap } from '../scripts/sitemap.mjs'

test('the published sitemap is current', () => {
  const published = readFileSync(new URL('../site/sitemap.xml', import.meta.url), 'utf8')
  assert.equal(published, sitemap, 'Run node scripts/sitemap.mjs')
})
