import { writeFileSync } from 'node:fs'
import { methods } from '../site/catalog.js'
import { topics } from '../site/learn.js'

const paths = [
  '',
  ...methods.map(({ id }) => `?view=${encodeURIComponent(id)}`),
  ...topics.map(({ id }) => `?view=learn/${encodeURIComponent(id)}`),
  '?view=compare',
  '?view=library',
  'attention-lab-ko.pdf',
  'attention-lab-en.pdf',
]

export const sitemap = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${paths.map((path) => `  <url><loc>https://attention-lab.pytorch.kr/${path}</loc></url>`).join('\n')}
</urlset>
`

if (import.meta.main) writeFileSync(new URL('../site/sitemap.xml', import.meta.url), sitemap)
