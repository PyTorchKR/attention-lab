import { language, resolveLanguage, setLanguage, t } from './language.js'
import { englishCatalog } from './english.js'
import { discussionLinks, postsFor } from './discuss.js'
import { initialTrial, lessonPage, lessonTitle, lessonView, topics, topicsFor } from './learn.js'
import { groups as koGroups, methods as koMethods, sources } from './catalog.js'
import { notes as koNotes } from './notes.js'
import { pythonExample } from './examples.js'
import { architecture } from './architecture.js'
import { calculate, samples, initialQuery, multi, vec } from './math.js'
import {
  compareSteps,
  compareFigure,
  compareNote,
  contrast,
  pairedMask,
  layerMap,
  qwenLayers,
} from './compare.js'
import { icon } from './icons.js'
import { papers } from './papers.js'
import { enlargePaper, paperReference, paperView, studyDiagram } from './paper-view.js'
import { cellAddress, cellCount, cellIndex, projectionView } from './projection.js'
import { steps, walkthrough, matrix, explanation, mini, pairValue, galleryCard } from './visual.js'

const korean = { groups: koGroups, methods: koMethods, notes: koNotes }
const english = englishCatalog(koGroups, koMethods, koNotes)
let { groups, methods, notes } = korean

const $ = (selector) => document.querySelector(selector)
const $$ = (selector) => [...document.querySelectorAll(selector)]
const main = $('main')
const siteTitle = document.title
const paperUrl = (id) => sources[id][2] || 'https://arxiv.org/abs/' + id
const link = (id, label, cls = '') =>
  `<a href="${paperUrl(id)}" target="_blank" rel="noopener" class="${cls}">${label} ${icon('external', 15)}</a>`
const byId = (id) => methods.find((m) => m.id === id) ?? methods[0]
const examples = (m) =>
  m.examples
    .map((e) => link(e.ref || m.source, (e.study ? t('연구 · ', 'Study · ') : '') + e.name, 'example'))
    .join('')
const normalize = (value) => value.toLowerCase().replace(/[\s·-]/g, '')
// Search either language so changing the interface preserves the result set.
const searchIndex = new Map(
  koMethods.map((m, i) => {
    const en = english.methods[i]
    const text = [
      m.title,
      m.alias,
      m.category,
      m.year,
      m.summary,
      papers[m.id].ko,
      papers[m.id].en,
      papers[m.id].math,
      en.alias,
      en.category,
      en.summary,
      ...en.examples.map((e) => e.name),
      ...topicsFor(m.id).flatMap((topic) => [...topic.name, ...topic.question]),
      ...postsFor(m.id).flatMap((post) => ['PyTorchKR Discuss', post.ko, post.en]),
      ...sources[m.source],
      ...m.examples.flatMap((e) => [e.name, ...sources[e.ref || m.source]]),
    ].join('')
    return [m.id, normalize(text)]
  }),
)
const matches = (m, s) => searchIndex.get(m.id).includes(normalize(s))
let method = methods[0],
  page,
  sample = 0,
  head = 0,
  stage = 0,
  query = 2,
  focus = null,
  speed = 1,
  timer
let projection = 'Q',
  column = 0,
  factor = null,
  playingCells = false
const currentCell = () => cellIndex(projection, query, focus, column)
let pair = ['self', 'causal']
let topic, trial
let layer = null,
  pinned = null
const option = (v, name, selected) =>
  `<option value="${v}" ${selected === v ? 'selected' : ''}>${name}</option>`
const select = (id, label, options) =>
  `<label class="select"><select id="${id}" aria-label="${label}">${options}</select>${icon('down', 15)}</label>`
const button = (id, title, symbol, disabled = false) =>
  `<button id="${id}" class="icon" aria-label="${title}" title="${title}" ${disabled ? 'disabled' : ''}>${icon(symbol)}</button>`
const samplePicker = () =>
  select(
    'sample',
    t('예문 선택', 'Select a sentence'),
    samples.map(([s], i) => option(i, s, sample)).join(''),
  )
const groupsMarkup = () =>
  groups
    .map(
      ({ name, techniques }) => `<details open>
  <summary>${name}${icon('down', 16)}</summary>
  ${techniques
    .map(({ id }) => {
      const m = byId(id)
      return `<a href="#${id}" data-method="${id}">${mini(m, calculate(id))}<span>${m.title}</span></a>`
    })
    .join('')}</details>`,
    )
    .join('')
const methodCount = (n) => t(`${n}개 기법`, `${n} ${n === 1 ? 'method' : 'methods'}`)

function filterNav() {
  let count = 0
  $$('aside details').forEach((group) => {
    for (const row of group.querySelectorAll('a')) {
      row.hidden = !matches(byId(row.dataset.method), $('#search').value)
      if (!row.hidden) count++
    }
    group.hidden = !group.querySelector('a:not([hidden])')
    if (!group.hidden) group.open = true
  })
  $('#count').textContent = count
  $('#list .empty')?.remove()
  if (!count)
    $('#list').insertAdjacentHTML(
      'beforeend',
      t('<p class="empty">검색 결과가 없습니다.</p>', '<p class="empty">No results found.</p>'),
    )
}
function info(m) {
  const [title, author] = sources[m.source]
  return `<section class="info">
    <h3>${icon('doc')} ${t('대표 논문', 'Reference paper')}</h3>${link(m.source, title, 'paper-name')}
    <small>${author} · ${m.year}</small>
    <h3>${icon('bulb')} ${t('설계 목적과 보고된 결과', 'Design goals and reported results')}</h3><p>${notes[m.id][1]}</p>
    <h3>${icon('layers')} ${t('관련 모델 · 연구', 'Related models and studies')}</h3><div class="examples">${examples(m)}</div>
    ${discussionLinks(m.id)}
  </section>`
}
function study(m) {
  const equation = notes[m.id][0].replaceAll('<', '&lt;').replace(/_\{([^}]+)\}/g, '<sub>$1</sub>')
  return `${paperView(m)}
    <dialog id="paperZoom" aria-labelledby="paperZoomTitle"></dialog>
    <section class="further">
    <div><h3>${icon('doc')} ${t('핵심 수식', 'Key equation')} <small>${t('학습용 예제', 'Worked example')}</small></h3><p>${m.detail}</p>
      <div class="equation">${equation}</div>
      <details class="notation"><summary>${t('기호와 예제 범위', 'Notation and scope')} ${icon('down', 15)}</summary>
        <p>${t(
          `i는 질문 위치, j는 참조 위치, h는 헤드, ℓ은 층으로 모두 0부터 셉니다.
        X는 입력, W는 투영 행렬, d는 키 차원, ᵀ는 전치, ⊙는 원소별 곱, σ는 시그모이드입니다.`,
          `Indices start at zero. i is the query position, j the key position, h the head and ℓ the layer. X is the input, W a projection matrix and d the key dimension. ᵀ denotes transpose, ⊙ element-wise multiplication and σ sigmoid.`,
        )}</p>
        ${multi(m.id) ? t('<p>H는 질문 헤드 수, G는 KV 그룹 수입니다. 헤드 선택기에서 1번을 고르면 코드에서 h = 0입니다. 층을 선택하는 기법에서는 h가 층 번호입니다.</p>', '<p>H counts query heads and G counts KV groups. Head 1 corresponds to h = 0 in the code. For layer-based methods, h indexes the layer.</p>') : ''}
        <p>${t(
          `Attn은 점수 QKᵀ/√d에 행별 소프트맥스를 적용해 V를 가중합합니다.
        sᵢⱼ는 점수, aᵢⱼ는 가중치, Jᵢ는 읽을 위치의 집합, Aᵢ(Jᵢ)는 그 위치만 사용한 출력입니다.`,
          `Attn applies row-wise softmax to QKᵀ/√d and takes a weighted sum of V. sᵢⱼ is the score, aᵢⱼ the weight, Jᵢ the set of accessible positions and Aᵢ(Jᵢ) the output using only those positions.`,
        )}</p>
        ${m.group === 4 ? t('<p>Sₜ는 t번째까지의 기억, γ는 남길 비율, β는 수정률입니다. 재귀 예제에서는 보통 qₜᵀ Sₜ로 읽습니다.</p>', '<p>Sₜ is memory through step t, γ is the retained fraction and β is the update rate. Recurrent examples typically read with qₜᵀ Sₜ.</p>') : ''}
        ${/Top|Pool/.test(equation) ? t('<p>Top은 점수가 높은 항목부터 지정된 수만큼 고르고 Pool은 묶음의 평균을 냅니다.</p>', '<p>Top selects the specified number of highest-scoring items. Pool averages a group.</p>') : ''}
        <p>${t('핵심 연산에 맞춰 표기를 단순화했습니다. 구체적인 숫자와 선택 규칙은 여섯 토큰 예제용이며, 여러 헤드나 층은 하나씩 계산합니다.', 'Notation highlights the main operation. Numbers and selection rules are specific to this six-token example, which computes one head or layer at a time.')}</p>
      </details>
      <h3>${icon('info')} ${t('고려할 점', 'Limitations')}</h3><p>${m.limit}</p>
    </div>${info(m)}</section>
    <section class="implementation">
      <div class="code-head"><h3>${t('예제 구현', 'Implementation')} <small>Python · NumPy</small></h3>
        <button class="outline" id="copyCode" aria-live="polite">${t('전체 코드 복사', 'Copy full code')}</button></div>
      <p>${t('선택한 질문의 출력을 재현합니다. 압축·라우팅·게이트는 축소한 규칙을 쓰며 장치와 캐시 동작은 모의 계산입니다.', 'Reproduce the output for the selected query. The code simplifies compression, routing and gating and simulates devices and caches.')}</p>
      <div class="source-code">
        <details><summary>${t('예제 입력과 공통 함수', 'Inputs and helper functions')} ${icon('down', 15)}</summary><pre><code id="setup"></code></pre></details>
        <pre><code id="implementation"></code></pre>
        <div id="expected"></div>
      </div>
    </section>`
}
async function copyCode(b) {
  stop()
  const source = $('#setup').textContent + '\n\n' + $('#implementation').textContent
  try {
    await navigator.clipboard.writeText(source)
    b.textContent = t('복사했습니다', 'Copied')
  } catch {
    if (!b.isConnected) return
    $('.source-code details').open = true
    b.textContent = t('코드를 직접 복사해 주세요', 'Please copy the code manually')
  }
}
function player(labels) {
  return `<div class="player">
    <div class="controls">${button('prev', t('이전 단계', 'Previous step'), 'prev')}${button('play', t('재생', 'Play'), 'play')}${button('next', t('다음 단계', 'Next step'), 'next')}</div>
    <div class="progress">${labels.map((s, n) => `<button data-stage="${n}"><i></i><span>${s}</span></button>`).join('')}</div>
    <div class="settings">${select('speed', t('재생 속도', 'Playback speed'), [0.5, 1, 1.5, 2].map((v) => option(v, v + '×', speed)).join(''))}${button('reset', t('처음으로', 'Reset'), 'reset')}</div>
  </div>`
}
function openLab() {
  const lessons = topicsFor(method.id)
  main.innerHTML = `<div class="heading"><div><div class="title"><h1>${method.title}</h1><span class="year">${method.year}</span></div>
    <p>${method.summary}</p>
    ${lessons.length ? `<div class="lesson-links">${icon('bulb', 16)} ${t('기본 개념', 'Basic concepts')}
      ${lessons.map((item) => `<a href="#learn/${item.id}">${t(...item.name)}</a>`).join('')}</div>` : ''}
    </div><div class="study-links">
      <button id="toStudy" class="outline">${t('수식·코드', 'Math & code')} ${icon('down', 15)}</button>
      ${link(method.source, icon('doc', 17) + t('논문 보기', 'Read paper'), 'outline')}</div></div>
    <section id="board" aria-label="${t('어텐션 시각화', 'Attention visualization')}">
      <div class="toolbar">
        <h2 class="view-title" id="graphTitle">${icon('network')}${t('연결도', 'Graph')}</h2>
        <div class="selectors">
          ${multi(method.id) ? select('head', t('헤드 또는 층 선택', 'Select a head or layer'), [0, 1, 2, 3].map((h) => option(h, (calculate(method.id).layer ? t('층 ', 'Layer ') : t('헤드 ', 'Head ')) + (h + 1), head)).join('')) : ''}
          ${method.id !== 'attnres' ? samplePicker() : ''}
          ${button('expand', t('확대 보기', 'Expand'), 'expand')}
        </div>
      </div>
      <section id="figure" aria-labelledby="graphTitle"></section>
      ${player(steps())}
      <div id="details" aria-live="polite"></div>
      <section class="lab-view" aria-labelledby="matrixTitle">
        <div class="view-header">
          <h2 class="view-title" id="matrixTitle">${icon('grid')}${t('행렬', 'Matrix')}</h2>
          <div id="matrixPair"></div>
        </div>
        <div id="matrixView"></div>
      </section>
      <section class="lab-view" id="projectionView" aria-labelledby="projectionTitle"></section>
    </section>
    ${study(method)}
    <p class="footnote">${t('학습용 예제 · 모형 벡터로 계산하며 실제 모델의 내부 수치와 다릅니다.', 'This example uses illustrative vectors. The numbers do not come from a trained model.')}</p>`
  const preview = $('#paperFigure')
  if (preview) {
    preview.querySelector('img').onerror = () => {
      preview.outerHTML = studyDiagram(method)
    }
  }
  update()
}
function resetSelection() {
  stage = head = column = 0
  query = initialQuery(page === 'compare' ? pair[0] : method.id)
  focus = null
  projection = 'Q'
  factor = null
}
function chooseCell(index, term = null) {
  const { name, row, col } = cellAddress(index)
  projection = name
  column = col
  factor = term
  if (name === 'Q') query = row
  else focus = row
}
function update() {
  $$('[data-stage]').forEach((b, i) => {
    b.className = i < stage ? 'done' : ''
    b.setAttribute('aria-current', i === stage ? 'step' : 'false')
  })
  $('#prev').disabled = stage === 0
  $('#next').disabled = stage === 4
  setPlay()
  if (page === 'compare') return updateComparison()
  const model = calculate(method.id, sample, head)
  const row = model.rows[query]
  const { setup, body } = pythonExample(model, head, query)
  $('#setup').textContent = setup
  $('#implementation').textContent = body
  $('#expected').textContent =
    `${model.targets[query]} · i = ${query}${multi(method.id) ? ' · h = ' + head : ''} → ${vec(row.output)}`
  $('#copyCode').textContent = t('전체 코드 복사', 'Copy full code')
  const j = focus ?? row.weights.map(Math.abs).indexOf(Math.max(...row.weights.map(Math.abs)))
  const active = document.activeElement
  const panel = active.closest('#figure, #matrixView, #projectionView')
  const index = panel ? [...panel.querySelectorAll('button')].indexOf(active) : -1
  $('#figure').innerHTML = walkthrough(model, query, stage, focus, head)
  $('#matrixView').innerHTML = matrix(model, query, stage, focus)
  $('#matrixPair').innerHTML = `${model.targets[query]} ${icon('arrow', 16)} <span style="color:var(--c${j})">${model.labels[j]}</span>
    <b>${row.visible[j] ? pairValue(model, row, j, stage === 2) : t('참조 안 함', 'Excluded')}</b>`
  $('#projectionView').innerHTML = projectionView(model, currentCell(), factor, query, j, playingCells)
  if (index >= 0) {
    let next = panel.querySelectorAll('button')[index]
    // A boundary can disable the step button, and Q and K can have different input sizes.
    if (panel.id === 'projectionView' && (!next || next.disabled || active.closest('.y')))
      next = panel.querySelector('.y [aria-pressed="true"]')
    next?.focus({ preventScroll: true })
  }
  const detail =
    stage === 1
      ? [t('쿼리 Q', 'Query Q'), t('키 K', 'Key K'), t('값 V', 'Value V')]
      : stage === 4
        ? [
            t('값 V', 'Value V'),
            t('기여 벡터', 'Contribution'),
            ['mha', 'gqa', 'mqa'].includes(method.id)
              ? t(`헤드 ${head + 1} 출력`, `Head ${head + 1} output`)
              : t('최종 출력', 'Final output'),
          ]
        : [
            t('유사도 점수', 'Similarity score'),
            model.coefficient ? t('기여 계수', 'Coefficient') : t('가중치', 'Weight'),
            t('값 V', 'Value V'),
          ]
  const nums =
    stage === 1
      ? [vec(row.q), vec(model.keys[j]), vec(model.values[j])]
      : stage === 4
        ? [
            vec(model.values[j]),
            row.visible[j] ? vec(model.values[j].map((v) => v * row.weights[j])) : '-',
            vec(row.output),
          ]
        : [pairValue(model, row, j, true), pairValue(model, row, j), vec(model.values[j])]
  $('#details').innerHTML =
    explanation(method, model, query, stage, j) +
    `<div class="inspect"><h3><span class="lightdot"></span>${model.targets[query]} ${icon('arrow', 16)}<span style="color:var(--c${j})">${model.labels[j]}</span><small>${row.visible[j] ? t('계산 상세', 'Details') : t('참조 안 함', 'Excluded')}</small></h3>
    ${detail.map((name, n) => `<div>${name}<b>${nums[n]}</b></div>`).join('')}</div>`
}
function setPlay() {
  if (!$('#play')) return
  const playing = timer && !playingCells
  const label = playing ? t('일시 정지', 'Pause') : stage === 4 ? t('다시 재생', 'Replay') : t('재생', 'Play')
  $('#play').innerHTML = icon(playing ? 'pause' : 'play', 19)
  $('#play').title = label
  $('#play').setAttribute('aria-label', label)
}
function stop() {
  clearInterval(timer)
  timer = null
  if (playingCells && $('#playCells')) $('#playCells').innerHTML = icon('play', 15) + t('칸별 재생', 'Play cells')
  playingCells = false
  setPlay()
}
function play(cells = false) {
  if (timer) {
    const pause = playingCells === cells
    stop()
    if (pause) return
  }
  playingCells = cells
  if (cells && currentCell() === cellCount - 1) chooseCell(0)
  if (!cells && stage === 4) stage = 0
  timer = setInterval(() => {
    if (cells) chooseCell(currentCell() + 1)
    else stage++
    if (cells ? currentCell() === cellCount - 1 : stage === 4) stop()
    update()
  }, (cells ? 1500 : 3000) / speed)
  update()
}

function compare() {
  const pick = (id) =>
    groups
      .map(
        (g) =>
          `<optgroup label="${g.name}">${g.techniques.map((m) => option(m.id, m.title, id)).join('')}</optgroup>`,
      )
      .join('')
  const heads = pair.some(multi)
    ? select(
        'head',
        t('같은 번호의 헤드 또는 층', 'Use the same head or layer number'),
        [0, 1, 2, 3].map((h) => option(h, t('헤드·층 ', 'Head/layer ') + (h + 1), head)).join(''),
      )
    : ''
  const qwen = pair.includes('gdn') && pair.includes('qsa')
  const presets = [
    ['gdn/qsa', t('Qwen4 · GDN과 QSA', 'Qwen4 · GDN vs QSA')],
    ['mha/gqa', t('KV 공유 · MHA와 GQA', 'KV sharing · MHA vs GQA')],
    ['self/flash', t('타일 연산 · Self와 Flash', 'Tiling · Self vs Flash')],
  ]
  main.innerHTML = `<div class="heading compare-title"><h1>${t('기법 비교', 'Compare methods')}</h1><div class="selectors">${heads}${samplePicker()}</div></div>
    <div class="presets">${presets.map(([ids, label]) => `<a href="#compare/${ids}" ${ids === pair.join('/') ? 'aria-current="true"' : ''}>${label}</a>`).join('')}</div>
    ${qwen ? layerMap(link('qwen4', t('모델 카드', 'Model card'), 'paper-name')) : ''}
    <div class="compare-player">${player(compareSteps())}
      <div class="readout"><div><span id="contrast" aria-live="polite"></span>
        <div id="pairedMask" role="group" aria-label="${t('질문이 참조하는 위치', 'Positions read by the query')}"></div></div>
        <div id="positions" class="choose-row"></div></div>
    </div>
    <div class="two">${pair
      .map((id, n) => {
        const m = byId(id)
        const spec =
          id === 'gdn'
            ? t('Q·K 16헤드 / V 32헤드 · 128차원', '16 Q/K heads / 32 V heads · 128D')
            : t('Q 16헤드 / KV 2헤드 · 256차원', '16 Q heads / 2 KV heads · 256D')
        return `<section class="comparison ${qwen ? id : ''}" aria-label="${m.title}">
        <div class="pick"><b>${n ? 'B' : 'A'}</b>${select('pick' + n, (n ? t('오른쪽', 'Right') : t('왼쪽', 'Left')) + t(' 기법', ' method'), pick(id))}</div>
        ${qwen ? `<span class="spec">Qwen4 · ${spec}</span>` : ''}
        <div class="scene"></div>
        <strong class="output-value"></strong><p class="compare-note"></p>
        <details><summary>${t('특징과 한계', 'Features and limitations')} ${icon('down', 15)}</summary><p>${m.summary} ${m.limit}</p>${discussionLinks(m.id)}</details>
        <a class="outline" href="#${m.id}">${t('시각화와 수식 열기', 'Explore graph and math')} ${icon('arrow', 16)}</a>
      </section>`
      })
      .join('')}</div>
    <p class="footnote">${t('두 기법에 같은 예문과 위치 번호를 적용합니다. 구조도는 대표 경로를 보여 줍니다. 계수는 음수가 될 수 있고, 행렬의 진하기는 각각의 최댓값 기준입니다. 압축과 기억을 거친 참조도 포함합니다.', 'Both methods use the same example and position indices. Diagrams show representative paths. Coefficients can be negative. Each matrix uses its own maximum for shading and includes paths through compression and memory.')}${qwen ? t(' 층 배치와 차원은 Qwen4 사양이며, 예제는 각 층의 학습된 가중치를 사용하지 않습니다.', ' Layer order and dimensions follow the Qwen4 specification. The example uses illustrative weights.') : ''}</p>`
  if (layer !== null) showLayer()
  update()
}

function showLayer() {
  $$('[data-layer]').forEach((el, i) => el.setAttribute('aria-pressed', i === layer))
  $('#layerLabel').textContent = $$('[data-layer]')[layer].title + ' ·'
}

function updateComparison() {
  const models = pair.map((id) => calculate(id, sample, multi(id) ? head : 0))
  const active = document.activeElement
  const parent = active.closest('.scene, #positions')
  const index = parent ? [...parent.querySelectorAll('button')].indexOf(active) : -1
  $('#contrast').textContent = contrast(models, stage, query, focus)
  $('#pairedMask').innerHTML = stage ? pairedMask(models, query, !!$('.layer-map')) : ''
  const same = models[0].targets.join() === models[1].targets.join()
  $('#positions').innerHTML =
    stage === 0
      ? ''
      : models[0].targets
          .map(
            (w, i) =>
              `<button data-query="${i}" aria-label="${t(`${i + 1}번 질문`, `Query ${i + 1}`)}" aria-pressed="${i === query}">${same ? w : i + 1 + t('번', '')}</button>`,
          )
          .join('')
  $$('.comparison').forEach((panel, n) => {
    const model = models[n]
    const m = byId(model.id)
    const row = model.rows[query]
    panel.classList.toggle('selected-layer', layer !== null && qwenLayers[layer] === m.id)
    panel.querySelector('.scene').innerHTML = compareFigure(m, model, n, stage, query, focus, head)
    panel.querySelector('.output-value').textContent =
      stage === 0 ? m.summary : `${model.targets[query]} → ${vec(row.output)}`
    panel.querySelector('.compare-note').textContent = compareNote(m, model, stage, query, focus)
  })
  if (index >= 0) parent.querySelectorAll('button')[index]?.focus({ preventScroll: true })
}
const searchFilters = () =>
  `<label class="search">${icon('search')}<input type="search" id="term" placeholder="${t('기법, 논문, 저자, 모델 검색', 'Methods, papers, authors, models')}" aria-label="${t('기법, 논문, 저자, 모델 검색', 'Search methods, papers, authors or models')}"></label>
  ${select('category', t('분류 선택', 'Choose category'), option(-1, t('모든 분류', 'All categories'), -1) + groups.map((g, i) => option(i, g.name, -1)).join(''))}
  ${select('order', t('대표 논문 공개 시점 정렬', 'Sort by first paper release'),
    (page === 'gallery' ? option('group', t('분류별', 'By category')) : '') +
    option('old', t('오래된 순', 'Oldest first')) + option('new', t('최신순', 'Newest first')))}`

function gallery(patterns) {
  main.innerHTML = `<div class="heading"><div><h1>${t('어텐션 한눈에 보기', 'Attention gallery')}</h1>
    <p id="galleryIntro">${t('주황색은 핵심 연산입니다. 카드에서 비교 아이콘을 눌러 두 기법을 함께 재생하세요.', 'Orange marks the key operation. Select the compare icon on two cards to step through them together.')}</p></div>
    <a class="quick-pair" href="#compare/gdn/qsa">${icon('layers', 17)}${t('Qwen4 · GDN과 QSA 비교', 'Qwen4 · Compare GDN and QSA')} ${icon('arrow', 15)}</a></div>
    <div class="filters">${searchFilters()}${samplePicker()}</div>
    <div class="gallery-key"><strong id="total" aria-live="polite"></strong>
      <span class="structure-key"><span><i class="input"></i>${t('입력·질문', 'Input / query')}</span> <span><i class="memory"></i>${t('키·값·기억', 'Key / value / memory')}</span> <span><i class="key-op"></i>${t('핵심 연산', 'Key operation')}</span> <span><i class="output"></i>${t('출력', 'Output')}</span></span>
      <span class="matrix-key"><span><i class="positive"></i>${t('양수', 'Positive')}</span> <span><i class="negative"></i>${t('음수', 'Negative')}</span> ${t('진하기는 기법별 최댓값 기준', 'Each method uses its own scale')}</span>
      <span class="mask-key"><b>-</b>${t('참조 안 함', 'Excluded')}</span>
      <label><input type="checkbox" id="patterns">${t('행렬만 보기', 'Matrices only')}</label>
    </div>
    <div id="galleryList"></div>
    <div id="pinned" role="status" hidden></div>
    <dialog id="diagramZoom" aria-labelledby="zoomTitle"></dialog>
    <p class="footnote">${t('구조도는 핵심 경로를 단순화한 예시입니다. 계산 화면에서는 한 번에 한 헤드 또는 층을 봅니다. 행렬과 참조 수는 첫 번째 헤드 또는 층 기준이며, 압축과 기억을 거친 경로도 포함하므로 실제 연산량과 다릅니다.', 'Diagrams simplify the main paths. The lab shows one head or layer at a time. Matrices and pair counts use the first head or layer and include indirect paths through compression and memory. They do not measure computational cost.')}</p>`
  const intro = $('#galleryIntro')
  const description = intro.textContent
  $('#patterns').checked = patterns
  $('#patterns').onchange = () => {
    intro.textContent = $('#patterns').checked
      ? t(
          '행은 질문, 열은 참조할 위치입니다. 같은 예문에서 첫 번째 헤드 또는 층을 비교하세요.',
          'Rows are queries and columns are keys. Compare the first head or layer on the same sentence.',
        )
      : description
  }
  $('#patterns').onchange()
}
function markPinned() {
  const box = $('#pinned')
  box.hidden = !pinned
  box.innerHTML = pinned
    ? `<strong>A · ${byId(pinned).title}</strong>${t('비교할 두 번째 기법을 선택하세요.', 'Choose a second method to compare.')}${button('unpin', t('선택 취소', 'Clear selection'), 'close')}`
    : ''
  $$('[data-pin]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.pin === pinned))
}
function enlargeDiagram(id) {
  const m = byId(id)
  const dialog = $('#diagramZoom')
  dialog.innerHTML = `<form method="dialog"><button aria-label="${t('닫기', 'Close')}" class="icon">${icon('close')}</button></form>
    <h2 id="zoomTitle">${m.title}</h2>
    ${architecture(m, calculate(id, sample), 'zoom')}
    <p>${m.detail}</p>
    <a class="outline" href="#${id}">${t('계산 살펴보기', 'Explore calculation')} ${icon('arrow', 16)}</a>`
  dialog.showModal()
}
function filterGallery() {
  const data = filtered()
  const grouped = $('#order').value === 'group'
  const sections = new Map()
  for (const m of data) {
    const label = grouped ? m.category : m.year + t('년', '')
    if (!sections.has(label)) sections.set(label, [])
    sections.get(label).push(m)
  }
  $('#total').textContent = methodCount(data.length)
  $('#galleryList').innerHTML =
    [...sections]
      .map(([label, members]) => `<section><h2>${label} <small>· ${methodCount(members.length)}</small></h2>
      <div class="cards">${members.map((m) => galleryCard(m, calculate(m.id, sample))).join('')}</div></section>`)
      .join('') ||
    t('<p class="empty">조건에 맞는 기법이 없습니다.</p>', '<p class="empty">No matching methods.</p>')
  markPinned()
}
function library() {
  main.innerHTML = `<div class="heading"><div><h1>${t('논문·모델', 'Papers and models')}</h1><p>${t('대표 논문과 적용 사례를 기법별로 연결했습니다. 연구 표시는 논문에서 실험한 사례입니다.', 'Find the reference paper and examples for each method. “Study” marks experiments reported in a paper.')}</p></div>
    <button class="outline" id="download">${icon('download')}${t('CSV 저장', 'Save CSV')}</button></div>
    <div class="filters">${searchFilters()}</div>
    <p id="results"></p><div id="papers"></div>`
}
function filtered() {
  const group = +$('#category').value
  const term = $('#term').value
  const data = methods.filter((m) => (group < 0 || group === m.group) && matches(m, term))
  if ($('#order').value !== 'group') {
    // The reference IDs are arXiv submission numbers (YYMM.sequence).
    const direction = $('#order').value === 'new' ? -1 : 1
    data.sort((a, b) => direction * a.source.localeCompare(b.source))
  }
  return data
}
function filterLibrary() {
  const data = filtered()
  $('#results').textContent =
    t('총 ', '') +
    methodCount(data.length) +
    t(
      ' · 연도는 대표 논문의 첫 공개 기준입니다.',
      ' · Years refer to the first release of each reference paper.',
    )
  $('#papers').innerHTML =
    data
      .map(
        (
          m,
        ) => `<article><div><a href="#${m.id}">${mini(m, calculate(m.id))}${m.title}</a><small>${m.category}</small></div>
    <div>${link(m.source, sources[m.source][0], 'paper-name')}<small>${sources[m.source][1]} · ${m.year}</small>${discussionLinks(m.id)}</div>
    <div class="examples">${examples(m)}</div></article>`,
      )
      .join('') ||
    t('<p class="empty">조건에 맞는 논문이 없습니다.</p>', '<p class="empty">No matching papers.</p>')
  $('#download').disabled = !data.length
}
function download() {
  const rows = [
    [
      t('분류', 'Category'),
      t('기법', 'Method'),
      t('다른 이름', 'Aliases'),
      t('설명', 'Summary'),
      t('원리', 'Mechanism'),
      t('한계', 'Limitations'),
      t('연도', 'Year'),
      t('대표 논문', 'Reference paper'),
      t('출처', 'Source'),
      t('논문 해설', 'Paper explanation'),
      t('수식', 'Formula'),
      t('수식 근거', 'Formula reference'),
      t('원문 페이지', 'Paper page'),
      t('그림 번호', 'Figure'),
      t('그림 페이지', 'Figure page'),
      t('사례', 'Example'),
      t('구분', 'Type'),
      t('근거', 'Evidence'),
      t('PyTorchKR Discuss 관련 글', 'PyTorchKR Discuss posts (Korean)'),
      t('관련 실험 질문', 'Related questions'),
    ],
  ]
  for (const m of filtered()) {
    const paper = paperReference(m)
    for (const e of m.examples)
      rows.push([
        m.category,
        m.title,
        m.alias,
        m.summary,
        m.detail,
        m.limit,
        m.year,
        sources[m.source][0],
        paperUrl(m.source),
        paper.description,
        paper.math,
        paper.reference,
        paper.url,
        paper.figure,
        paper.figureUrl,
        e.name,
        e.study ? t('연구', 'Study') : t('모델·시스템', 'Model or system'),
        paperUrl(e.ref || m.source),
        postsFor(m.id).map((post) => post.url).join(' | '),
        topicsFor(m.id).map((item) => t(...item.question)).join(' | '),
      ])
  }
  const csv = rows.map((r) => r.map((v) => '"' + v.replaceAll('"', '""') + '"').join(',')).join('\r\n')
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob(['\ufeff', csv], { type: 'text/csv;charset=utf-8' }))
  a.download = 'attention-lab.csv'
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

function route() {
  stop()
  document.body.classList.remove('drawer', 'expanded')
  const view = location.hash.slice(1) || new URLSearchParams(location.search).get('view') || 'gallery'
  const [id, left, right] = view.split('/')
  pinned = null
  const previous = page
  page = ['compare', 'library', 'gallery', 'learn'].includes(id) ? id : 'lab'
  if (page === 'learn') {
    topic = topics.find((item) => item.id === left) ?? topics[0]
    trial = initialTrial(topic, previous === 'lab' ? method.id : null, query, focus)
  }
  if (page === 'lab') {
    method = byId(id)
    resetSelection()
    if (previous === 'learn' && topic.methods.includes(id)) {
      query = trial.i
      if (topic.id === 'qkv' || topic.id === 'scale') focus = trial.key
      if (topic.id === 'cache' && id === 'gqa') head = 1
      if (topic.id === 'combine' && multi(id)) head = 3
    }
    $('#labNav').href = '#' + method.id
    if (!matches(method, $('#search').value)) $('#search').value = ''
    filterNav()
  }
  if (page === 'compare') {
    const explicit = byId(left).id === left && byId(right).id === right
    pair = explicit ? [left, right] : [method.id, method.id === 'self' ? 'causal' : 'self']
    stage = 0
    if (explicit) head = 0
    query = initialQuery(pair[0])
    layer = focus = null
  }
  renderPage()
  window.scrollTo(0, 0)
  const active = $('#list [aria-current]')
  if (active) active.scrollIntoView({ block: 'nearest' })
}
function renderPage({ term = '', category = -1, order = page === 'gallery' ? 'group' : 'new', patterns = false } = {}) {
  for (const a of $$('nav a, #list a')) {
    const active = a.id ? a.id === page + 'Nav' : a.dataset.method === method.id && page === 'lab'
    if (active) a.setAttribute('aria-current', 'page')
    else a.removeAttribute('aria-current')
  }
  let title = page === 'lab' ? method.title : $('#' + page + 'Nav').textContent
  if (page === 'lab') openLab()
  if (page === 'learn') {
    main.innerHTML = lessonPage(topic, samplePicker())
    title = `${t(...lessonTitle)}: ${t(...topic.question)}`
    $('#lesson').innerHTML = lessonView(topic, sample, trial)
  }
  if (page === 'compare') compare()
  if (page === 'gallery' || page === 'library') {
    if (page === 'gallery') gallery(patterns)
    else library()
    $('#term').value = term
    $('#category').value = category
    $('#order').value = order
    if (page === 'gallery') filterGallery()
    else filterLibrary()
  }
  document.title = `${title} · ${siteTitle}`
}
function toggleExpand() {
  const expanded = document.body.classList.toggle('expanded')
  const b = $('#expand')
  b.innerHTML = icon(expanded ? 'shrink' : 'expand')
  b.title = expanded ? t('확대 닫기', 'Exit expanded view') : t('확대 보기', 'Expand')
  b.setAttribute('aria-label', b.title)
  window.scrollTo(0, 0)
}
function theme(light) {
  document.documentElement.classList.toggle('light', light)
  $('#theme').innerHTML = icon(light ? 'moon' : 'sun', 20)
  $('#theme').setAttribute(
    'aria-label',
    light ? t('어두운 테마로 전환', 'Switch to dark theme') : t('밝은 테마로 전환', 'Switch to light theme'),
  )
}
// Keep the original text nodes so changing language leaves icons and listeners intact.
const labels = $$('[data-en]').map((el) => [el.firstChild, el.textContent, el.dataset.en])
const accessibleNames = $$('[data-en-label]').map((el) => [
  el,
  el.getAttribute('aria-label'),
  el.dataset.enLabel,
])
const description = $('meta[name="description"]')
const koDescription = description.content
const picker = $('#language')
let storage
try {
  storage = window.localStorage
} catch {
  // The interface also works when browser storage is blocked.
}
const saved = storage?.getItem('attention-lab.language')
const linked = new URLSearchParams(location.search).get('lang')
picker.value = [linked, saved].find((value) => value === 'ko' || value === 'en') ?? 'auto'

function applyLanguage() {
  setLanguage(resolveLanguage(picker.value, navigator.languages, navigator.language))
  document.documentElement.lang = language
  description.content = t(
    koDescription,
    'Explore attention from self-attention to sparse and linear methods. Trace token connections and weights step by step and compare papers and models.',
  )
  for (const [node, ko, en] of labels) node.textContent = t(ko, en)
  for (const [el, ko, en] of accessibleNames) el.setAttribute('aria-label', t(ko, en))
  $('#locale').textContent = language.toUpperCase()
  $('#search').placeholder = t('기법 검색', 'Search methods')
  const catalog = t(korean, english)
  groups = catalog.groups
  methods = catalog.methods
  notes = catalog.notes
  method = byId(method.id)
  $('#list').innerHTML = groupsMarkup()
  filterNav()
  theme(document.documentElement.classList.contains('light'))
}
function changeLanguage() {
  const open = $$('main details').map((el) => el.open)
  applyLanguage()
  renderPage({
    term: $('#term')?.value,
    category: $('#category')?.value,
    patterns: $('#patterns')?.checked,
    order: $('#order')?.value,
  })
  $$('main details').forEach((el, i) => (el.open = open[i]))
}
picker.onchange = () => {
  const url = new URL(location.href)
  if (url.searchParams.has('lang')) {
    if (picker.value === 'auto') url.searchParams.delete('lang')
    else url.searchParams.set('lang', picker.value)
    history.replaceState(null, '', url)
  }
  changeLanguage()
  if (picker.value === 'auto') storage?.removeItem('attention-lab.language')
  else storage?.setItem('attention-lab.language', picker.value)
}
window.addEventListener('languagechange', () => {
  if (picker.value === 'auto') changeLanguage()
})
$$('[data-icon]').forEach((el) => el.insertAdjacentHTML('afterbegin', icon(el.dataset.icon)))
theme(storage?.theme === 'light')
$('#theme').onclick = () => {
  const light = !document.documentElement.classList.contains('light')
  theme(light)
  storage?.setItem('theme', light ? 'light' : 'dark')
}
$('#menu').onclick = () => {
  document.body.classList.add('drawer')
  $('#search').focus()
}
$('.veil').onclick = $('#closeMenu').onclick = () => document.body.classList.remove('drawer')
$('#list').onclick = (e) => {
  if (e.target.closest('a')) document.body.classList.remove('drawer')
}
$('#help').onclick = () => {
  stop()
  $('#guide').showModal()
}
$('#search').oninput = filterNav
main.addEventListener('click', (e) => {
  const b = e.target.closest('button')
  if (!b) return
  const d = b.dataset
  if (page === 'learn') {
    trial[d.trial] = +b.value
    $('#lesson').innerHTML = lessonView(topic, sample, trial)
    $('#lesson [data-trial="' + d.trial + '"][aria-pressed="true"]').focus({ preventScroll: true })
    return
  }
  if (page === 'gallery') {
    if (d.diagram) enlargeDiagram(d.diagram)
    if (d.pin || b.id === 'unpin') {
      if (pinned && d.pin && d.pin !== pinned) location.hash = `compare/${pinned}/${d.pin}`
      else {
        pinned = pinned === d.pin ? null : d.pin
        markPinned()
      }
    }
    return
  }
  if (page === 'library') {
    if (b.id === 'download') download()
    return
  }
  if (b.id === 'play') return play()
  if (b.id === 'playCells') return play(true)
  if (b.id === 'copyCode') return copyCode(b)
  if (b.id === 'paperFigure') {
    stop()
    return enlargePaper(method)
  }
  if (b.closest('dialog')) return
  if (b.id === 'toStudy') {
    stop()
    $('#study').focus({ preventScroll: true })
    $('#study').scrollIntoView()
    return
  }
  if (b.id === 'expand') return toggleExpand()
  stop()
  if (d.cell) chooseCell(+d.cell, d.factor === undefined ? null : +d.factor)
  if (d.stage) stage = +d.stage
  if (d.layer) {
    layer = +d.layer
    stage = 2
    focus = null
    showLayer()
  }
  if (d.head) {
    head = +d.head
    $('#head').value = d.head
  }
  if (d.query) {
    query = +d.query
    if (page === 'compare') focus = null
    else projection = 'Q'
  }
  if (d.key) {
    focus = focus === +d.key ? null : +d.key
    projection = focus === null ? 'Q' : projection === 'V' ? 'V' : 'K'
  }
  if (d.pair) [query, focus] = d.pair.split(',').map(Number)
  if (d.query || d.key || d.pair) factor = null
  if (b.id === 'prev') stage--
  if (b.id === 'next') stage++
  if (b.id === 'reset') {
    resetSelection()
    if (page === 'compare') {
      layer = null
      return compare()
    }
    if ($('#head')) $('#head').value = '0'
  }
  update()
  if (d.layer) {
    const panel = $('.selected-layer')
    const top = panel.getBoundingClientRect().top
    const player = $('.compare-player')
    const offset = $('header').offsetHeight + player.offsetHeight
    if (top + panel.querySelector('.scene').offsetHeight + 100 > window.innerHeight)
      window.scrollBy(0, top - offset - 10)
  }
})
main.addEventListener('input', (e) => {
  if (e.target.id !== 'term') return
  if (page === 'gallery') filterGallery()
  else filterLibrary()
})
main.addEventListener('change', (e) => {
  const { id, value } = e.target
  if (id === 'term' || id === 'patterns') return
  if (id === 'sample') sample = +value
  if (page === 'learn') {
    $('#lesson').innerHTML = lessonView(topic, sample, trial)
    return
  }
  if (page === 'gallery') return filterGallery()
  if (page === 'library') return filterLibrary()
  if (page === 'compare' && id.startsWith('pick')) {
    stop()
    pair[+id.at(-1)] = value
    if (!pair.some(multi)) head = 0
    layer = focus = null
    history.replaceState(null, '', '#compare/' + pair.join('/'))
    compare()
    $('#' + id).focus({ preventScroll: true })
    return
  }
  if (id === 'speed') {
    speed = +value
    if (timer) {
      const cells = playingCells
      stop()
      play(cells)
    }
  } else {
    stop()
    if (page === 'compare') focus = null
    if (id === 'head') head = +value
    update()
  }
})
document.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || $('dialog[open]')) return
  if (e.key === 'Escape') {
    if (document.body.classList.contains('expanded')) toggleExpand()
    document.body.classList.remove('drawer')
  }
  if (e.target.matches('input,select')) return
  if (e.key === '/' && !document.body.classList.contains('expanded')) {
    e.preventDefault()
    if (window.innerWidth <= 900) $('#menu').click()
    $('#search').focus()
  }
  if (page !== 'lab' && page !== 'compare') return
  if (e.key === ' ' && !e.target.closest('button,a,summary')) {
    e.preventDefault()
    play()
  }
  if (['ArrowLeft', 'ArrowRight'].includes(e.key)) {
    e.preventDefault()
    stop()
    const delta = e.key === 'ArrowLeft' ? -1 : 1
    if (e.target.closest('.projection')) chooseCell(Math.max(0, Math.min(cellCount - 1, currentCell() + delta)))
    else stage = Math.max(0, Math.min(4, stage + delta))
    update()
  }
})
window.addEventListener('hashchange', route)
applyLanguage()
document.body.hidden = false
route()
