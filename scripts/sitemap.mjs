import { writeFileSync } from 'node:fs'
import { methods } from '../site/catalog.js'
import { topics } from '../site/learn.js'

const base = 'https://attention-lab.pytorch.kr/'
const views = [
  '',
  ...methods.map(({ id }) => `?view=${encodeURIComponent(id)}`),
  ...topics.map(({ id }) => `?view=learn/${encodeURIComponent(id)}`),
  '?view=compare',
  '?view=library',
]

function entries(versions) {
  const links = Object.entries(versions)
    .map(([lang, url]) => `    <xhtml:link rel="alternate" hreflang="${lang}" href="${url}" />`)
    .join('\n')
  return Object.values(versions).map((url) => `  <url>
    <loc>${url}</loc>
${links}
  </url>`)
}

const urls = views.flatMap((view) => {
  const url = base + view
  const prefix = url + (view ? '&amp;' : '?') + 'lang='
  return entries({ 'x-default': url, ko: prefix + 'ko', en: prefix + 'en' })
})
urls.push(...entries({ ko: base + 'attention-lab-ko.pdf', en: base + 'attention-lab-en.pdf' }))

export const sitemap = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">
${urls.join('\n')}
</urlset>
`

if (import.meta.main) writeFileSync(new URL('../site/sitemap.xml', import.meta.url), sitemap)
