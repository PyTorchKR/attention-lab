import { createRequire } from 'node:module'
import { readFileSync } from 'node:fs'
import { groups, methods, sources } from '../site/catalog.js'
import { notes } from '../site/notes.js'
import { englishCatalog } from '../site/english.js'
import { setLanguage, t } from '../site/language.js'
import { calculate, initialQuery, vec, fmt } from '../site/math.js'
import { architecture } from '../site/architecture.js'
import { pairValue } from '../site/visual.js'

const { chromium } = createRequire(import.meta.url)('playwright-core')
const style = readFileSync(new URL('guide.css', import.meta.url), 'utf8')
const number = n => String(n).padStart(2, '0')
const contentsPages = Math.ceil(methods.length / 40)
const pageOf = i => i + contentsPages + 2
const contents = () => t('목차', 'Contents')

function sheet(id, page, label, body) {
  return `<article id="${id}">
    <header><strong lang="en">Attention Lab <small>by PyTorchKR</small></strong><span>${label}</span></header>
    ${body}
    <footer><a href="#index-0">↑ ${contents()}</a><b>${number(page)} / ${pageOf(methods.length - 1)}</b></footer>
  </article>`
}

function introduction() {
  const model = calculate('self')
  const row = model.rows[2]
  const term = j => vec(model.values[j].map(x => x * row.weights[j]))
  return sheet('intro', 1, t('오프라인 학습서', 'Offline study guide'), `
    <h1>${t('어텐션을 읽는 법', 'Reading attention')}</h1>
    <p class="lead">${t(`${groups.length}개 분류 · ${methods.length}개 기법`, `${groups.length} families · ${methods.length} methods`)}</p>
    <h2>The cat <em>sat</em> on the mat</h2>
    <p>${t('‘sat’의 출력을 구해 봅시다. 질문 Q를 각 단어의 키 K와 비교해 가중치를 정합니다. 실제로 출력에 더하는 정보는 값 V에서 옵니다.', 'How do we build the output for “sat”? Compare its query Q with each key K to get weights. Each value V carries the information added to the output.')}</p>
    <div class="formula">Q(sat) · K(cat) / √2 = ${vec(row.q)} · ${vec(model.keys[1])} / √2 ≈ ${fmt(row.scores[1])}
softmax → exp(${fmt(row.scores[1])}) / ${fmt(row.scores.reduce((s,x) => s + Math.exp(x), 0))} ≈ ${pairValue(model,row,1)}</div>
    <table><tr><th>K</th><th>${t('점수','Score')}</th><th>${t('가중치','Weight')}</th><th>V</th><th>${t('기여','Contribution')}</th></tr>
    ${model.labels.map((word,j) => `<tr class="${j === 1 ? 'selected' : ''}"><th>${word}</th><td>${fmt(row.scores[j])}</td><td>${pairValue(model,row,j)}</td><td>${vec(model.values[j])}</td><td>${term(j)}</td></tr>`).join('')}</table>
    <p>${t('맨 오른쪽 열을 성분별로 더한 결과는 다음과 같습니다.', 'Sum the last column component by component to get')} <b>O(sat) ≈ ${vec(row.output)}</b>.</p>
    <h3>${t('직접 확인하기', 'Try it yourself')}</h3>
    <p>${t('‘cat’의 V만 [0, 0]으로 바꾸면 어떻게 될까요? 점수와 가중치는 그대로입니다. 전체 출력에서 ‘cat’의 기여만 빼면 됩니다.', 'What if only V(cat) becomes [0, 0]? Scores and weights stay fixed. Subtract the contribution of “cat” from the output.')}</p>
    <div class="formula">${vec(row.output)} − ${term(1)} ≈ ${vec(row.output.map((x,i) => x - model.values[1][i]*row.weights[1]))}</div>
    <h3>${t('다른 기법과 비교하기', 'Compare the other methods')}</h3>
    <p>${t('각 행은 질문, 각 열은 키입니다. 대시는 참조하지 않는 위치이며 0으로 반올림된 값과 다릅니다. 분홍색은 음수입니다. 기여 계수는 확률과 달리 합이 1이 아닐 수 있습니다.', 'Rows are queries and columns are keys. A dash marks an excluded position. A rounded zero still counts as a connection. Pink marks negative entries. Coefficients need not sum to one.')}</p>
    <p>${t('직접 정한 벡터로 계산한 뒤 표시할 때 반올림했습니다. 헤드가 여러 개면 첫 헤드만 표시합니다. 예제는 학습된 모델의 예측이나 성능 측정과 구분해 읽어 주세요.', 'Examples use hand-picked vectors, rounded for display, and show the first head where applicable. They illustrate calculations without running a trained model or benchmarking hardware.')}</p>`)
}

function index(list, page) {
  const size = Math.ceil(list.length / (2 * contentsPages))
  const column = start => list.slice(start,start+size).map((m,j) => {
    const i = start+j
    return `${!j || m.group !== list[i-1].group ? `<h3>${number(m.group+1)} · ${m.category}</h3>` : ''}
      <a href="#method-${m.id}">${m.title}<b>${number(pageOf(i))}</b></a>`
  }).join('')
  return sheet('index-'+page, page+2, contents(), `<h1>${contents()} · ${number(page+1)}</h1>
    <nav><div>${column(2*size*page)}</div><div>${column(2*size*page+size)}</div></nav>`)
}

function methodPage(m,i,[math,finding]) {
  const model = calculate(m.id)
  const q = initialQuery(m.id)
  const row = model.rows[q]
  const magnitudes = row.weights.map(Math.abs)
  const k = magnitudes.indexOf(Math.max(...magnitudes))
  const peak = Math.max(...model.rows.flatMap(r => r.weights.map(Math.abs)), 0.001)
  const equation = math.replaceAll('<','&lt;').replace(/_\{([^}]+)\}/g,'<sub>$1</sub>').replace(/\^\{([^}]+)\}/g,'<sup>$1</sup>')
  const [title,author] = sources[m.source]
  const cells = r => r.weights.map((v,j) => {
    const color = v < 0 ? '244,103,137' : '41,184,173'
    return `<td style="background:rgba(${color},${r.visible[j] ? .06+.54*Math.abs(v)/peak : 0})">${pairValue(model,r,j)}</td>`
  }).join('')
  return sheet('method-'+m.id,pageOf(i),`${number(m.group+1)} · ${m.category}`,`
    <h1>${m.title}</h1><small>${m.alias} · ${m.year}</small>
    <p class="lead">${m.summary}</p><p>${m.detail}</p>
    <section><div><h3>${t('구조','Architecture')}</h3>${architecture(m,model)}</div>
    <div><h3>${model.coefficient ? t('기여 계수','Coefficients') : t('가중치','Weights')}</h3>
    <table><tr><th>Q ↓</th>${model.labels.map(x=>`<th>${x}</th>`).join('')}</tr>
    ${model.rows.map((r,j)=>`<tr class="${j===q?'selected':''}"><th>${model.targets[j]}</th>${cells(r)}</tr>`).join('')}</table></div></section>
    <h3>${t('계산 예시','Worked example')} · ${model.targets[q]} → ${model.labels[k]}</h3>
    <div class="formula">${equation}</div>
    <p>${model.note}</p>
    <p>${model.setup} · ${row.rule}${row.trace ? '<br>'+row.trace : ''}</p>
    <div class="result"><span>${pairValue(model,row,k)} × ${vec(model.values[k])} ≈ ${vec(model.values[k].map(x=>x*row.weights[k]))}</span><b>O(${model.targets[q]}) ≈ ${vec(row.output)}</b></div>
    <h3>${t('한계와 비용','Trade-offs')}</h3><p>${m.limit}</p>
    <h3>${t('논문에서 확인한 내용','Paper findings')}</h3><p>${finding}</p>
    <aside><b>${author}</b> · ${title} · <a href="https://arxiv.org/abs/${m.source}">arXiv:${m.source}</a></aside>`)
}

const browser = await chromium.launch({channel:'chrome'})
try {
  for (const lang of ['ko','en']) {
    setLanguage(lang)
    const data = lang === 'ko' ? {methods,notes} : englishCatalog(groups,methods,notes)
    const page = await browser.newPage()
    await page.setContent(`<!doctype html><html lang="${lang}"><meta charset="utf-8">
      <title>Attention Lab by PyTorchKR · ${t('어텐션 학습서','Study guide')}</title><style>${style}</style>
      ${introduction()}${Array.from({length:contentsPages},(_,i)=>index(data.methods,i)).join('')}
      ${data.methods.map((m,i)=>methodPage(m,i,data.notes[m.id])).join('')}</html>`)
    const bad = await page.evaluate(async () => {
      await document.fonts.ready
      return [...document.querySelectorAll('article')].filter(a =>
        a.querySelector('footer').previousElementSibling.getBoundingClientRect().bottom >
          a.querySelector('footer').getBoundingClientRect().top - 8 ||
        a.scrollWidth > a.clientWidth || /undefined|NaN/.test(a.innerText)
      ).map(a => a.id)
    })
    if (bad.length) throw new Error(lang+' layout or data: '+bad.join(', '))
    await page.pdf({path:`site/attention-lab-${lang}.pdf`,preferCSSPageSize:true,printBackground:true,outline:true})
    await page.close()
  }
} finally {
  await browser.close()
}
