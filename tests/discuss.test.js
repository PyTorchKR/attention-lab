import { test } from 'node:test'
import assert from 'node:assert/strict'
import { methods, sources } from '../site/catalog.js'
import { discussionLinks, postsFor } from '../site/discuss.js'
import { setLanguage } from '../site/language.js'

test('community links point to distinct PyTorchKR posts for each method', () => {
  const ids = new Set(methods.map((m) => m.id))
  for (const id of ids) {
    const posts = postsFor(id)
    const seen = new Set()
    for (const post of posts) {
      const url = new URL(post.url)
      assert.equal(url.origin, 'https://discuss.pytorch.kr')
      assert.match(url.pathname, /^\/t\/\d+\/1$/)
      assert.ok(!seen.has(url.pathname), id)
      seen.add(url.pathname)
      assert.ok(post.methods.every((key) => ids.has(key)))
      assert.ok(post.ko && post.en && !/[가-힣]/.test(post.en))
      assert.match(post.date, /^\d{4}-\d{2}-\d{2}$/)
    }
    if (!posts.length) assert.equal(discussionLinks(id), '')
  }
  assert.doesNotMatch(JSON.stringify(sources), /discuss\.pytorch\.kr/)
})

test('localized links retain their original Korean destinations and section anchors', (context) => {
  context.after(() => setLanguage('ko'))
  for (const [id, topic] of [['self', 9745], ['qsa', 12752], ['gdn', 12752], ['flash', 4857]]) {
    const post = postsFor(id).find((p) => p.url.includes('/t/' + topic + '/'))
    assert.ok(post, id)
    for (const lang of ['ko', 'en']) {
      setLanguage(lang)
      const html = discussionLinks(id)
      assert.ok(html.includes(post[lang]))
      assert.ok(html.includes(`href="${post.url}" hreflang="ko"`))
      if (lang === 'en') assert.match(html, /PyTorchKR Discuss · Korean/)
    }
  }
  const section = (id) => postsFor(id).find((p) => p.url.includes('/t/9745/')).url
  assert.notEqual(section('self'), section('causal'))
})
