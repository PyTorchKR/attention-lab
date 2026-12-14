import { language, t } from './language.js'
import { sources } from './catalog.js'
import { papers } from './papers.js'
import { icon } from './icons.js'
import { architecture } from './architecture.js'
import { calculate } from './math.js'

const licenses = {
  by: ['CC BY 4.0', 'licenses/by/4.0'],
  'by-sa': ['CC BY-SA 4.0', 'licenses/by-sa/4.0'],
  zero: ['CC0 1.0', 'publicdomain/zero/1.0'],
}

export function paperReference(m) {
  const p = papers[m.id]
  const version = `${m.source}v${p.version}`
  const pdf = (page) => `https://arxiv.org/pdf/${version}#page=${page}`
  const [panel, page, asset] = p.figure || []
  const reference = p.eq
    ? t(`식 (${p.eq}) · 표기 정리`, `Eq. (${p.eq}) · adapted notation`)
    : p.algorithm
      ? t(`알고리즘 ${p.algorithm}을 식으로 정리`, `Algorithm ${p.algorithm} expressed as a formula`)
      : t(`§ ${p.section}의 설명을 식으로 정리`, `Formula based on § ${p.section}`)
  return {
    reference,
    url: pdf(p.page),
    description: p[language],
    math: p.math,
    figure: panel ? t(`그림 ${panel}`, `Figure ${panel}`) : '',
    figureUrl: panel ? pdf(page) : '',
    image: asset && !p.license ? `https://arxiv.org/html/${version}/${asset}` : asset,
  }
}

const external = (url, label) =>
  `<a href="${url}" target="_blank" rel="noopener">${label} ${icon('external', 14)}</a>`
const equation = (value) =>
  value.replaceAll('<', '&lt;').replace(/_\{([^}]+)\}/g, '<sub>$1</sub>').replace(/\^\{([^}]+)\}/g, '<sup>$1</sup>')

export function studyDiagram(m) {
  return `${architecture(m, calculate(m.id), 'paper-illustration')}
    <small>${t('학습용 구조도', 'Illustration by Attention Lab')}</small>`
}

export function paperView(m) {
  const p = papers[m.id]
  const [title, author] = sources[m.source]
  const { reference, url, description, math, figure, figureUrl, image } = paperReference(m)
  const [license, path] = licenses[p.license] || []
  const credit = license
    ? `<small>${author} ${t('외 · PDF에서 그림 발췌', 'et al. · figure extracted from PDF')} · ${external(`https://creativecommons.org/${path}/`, license)}</small>`
    : ''
  const preview = image
    ? `<button id="paperFigure" aria-haspopup="dialog" aria-label="${t(`${figure} 확대`, `Enlarge ${figure}`)}">
        <img src="${image}" alt="${m.title} · ${figure}" loading="lazy" referrerpolicy="no-referrer">
        <span>${icon('expand', 15)} ${t('확대', 'Enlarge')}</span></button>`
    : studyDiagram(m)
  return `<section id="study" class="further" tabindex="-1" aria-labelledby="paperTitle">
    <div>
      <h2 id="paperTitle">${icon('book')} ${t('논문으로 이해하기', 'Inside the paper')}</h2>
      <div class="paper-cite">${external(url, `${reference} · PDF p. ${p.page}`)}</div>
      <div class="equation">${equation(math)}</div>
      ${description.split('\n').map((text) => `<p>${text}</p>`).join('')}
    </div>
    <div class="paper-art">
      <figure>
        ${preview}
        <figcaption>
          ${figure ? external(figureUrl, `${t('원문', 'Original')} ${figure} · PDF p. ${p.figure[1]}`) : ''}
          <small>${title} · arXiv:${m.source}v${p.version}</small>
          ${credit}
        </figcaption>
      </figure>
    </div>
  </section>`
}

export function enlargePaper(m) {
  const { figure, figureUrl, image } = paperReference(m)
  const dialog = document.querySelector('#paperZoom')
  dialog.innerHTML = `<form method="dialog"><button aria-label="${t('닫기', 'Close')}" class="icon">${icon('close')}</button></form>
    <h2 id="paperZoomTitle">${m.title} · ${figure}</h2>
    <div class="zoom-canvas" tabindex="0"><img src="${image}" alt="${m.title} · ${figure}" referrerpolicy="no-referrer"></div>
    ${external(figureUrl, t('원문에서 보기', 'Open in the paper'))}`
  dialog.showModal()
}
