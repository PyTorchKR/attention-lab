import { groups, methods, sources } from './catalog.js'
import { notes } from './notes.js'
import { pythonExample } from './examples.js'
import { architecture } from './architecture.js'
import { calculate, samples, initialQuery, multi, vec, kvCount } from './math.js'
import { icon } from './icons.js'
import { steps, walkthrough, matrix, explanation, mini, pairValue, galleryCard } from './visual.js'

const $ = (selector) => document.querySelector(selector)
const $$ = (selector) => [...document.querySelectorAll(selector)]
const main = $('main')
const paperUrl = (id) => sources[id][2] || 'https://arxiv.org/abs/' + id
const link = (id, label, cls = '') =>
  `<a href="${paperUrl(id)}" target="_blank" rel="noopener" class="${cls}">${label} ${icon('external', 15)}</a>`
const byId = (id) => methods.find((m) => m.id === id) ?? methods[0]
const examples = (m) =>
  m.examples.map((e) => link(e.ref || m.source, (e.study ? '연구 · ' : '') + e.name, 'example')).join('')
const matches = (m, s) => {
  const text = [
    m.title,
    m.alias,
    m.category,
    m.year,
    m.summary,
    ...sources[m.source],
    ...m.examples.flatMap((e) => [e.name, ...sources[e.ref || m.source]]),
  ].join('')
  const normalize = (value) => value.toLowerCase().replace(/[\s·-]/g, '')
  return normalize(text).includes(normalize(s))
}
let method = methods[0],
  page = 'lab',
  sample = 0,
  head = 0,
  stage = 0,
  query = 2,
  focus = null,
  mode = 'graph',
  speed = 1,
  timer
let pair = ['self', 'causal']
let compareRow = 2,
  compareKey = null,
  compareHead = 0
const option = (v, name, selected) =>
  `<option value="${v}" ${selected === v ? 'selected' : ''}>${name}</option>`
const select = (id, label, options) =>
  `<label class="select"><select id="${id}" aria-label="${label}">${options}</select>${icon('down', 15)}</label>`
const button = (id, title, symbol, disabled = false) =>
  `<button id="${id}" class="icon" aria-label="${title}" title="${title}" ${disabled ? 'disabled' : ''}>${icon(symbol)}</button>`
const samplePicker = () =>
  select('sample', '예문 선택', samples.map(([s], i) => option(i, s, sample)).join(''))
const groupsMarkup = groups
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
$('#list').innerHTML = groupsMarkup
$('#count').textContent = methods.length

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
  if (!count) $('#list').insertAdjacentHTML('beforeend', '<p class="empty">검색 결과가 없습니다.</p>')
}
function info(m) {
  const [title, author] = sources[m.source]
  return `<section class="info">
    <h3>${icon('doc')} 대표 논문</h3>${link(m.source, title, 'paper-name')}
    <small>${author} · ${m.year}</small>
    <h3>${icon('bulb')} 설계 목적과 보고된 결과</h3><p>${notes[m.id][1]}</p>
    <h3>${icon('layers')} 관련 모델 · 연구</h3><div class="examples">${examples(m)}</div>
  </section>`
}
function study(m) {
  const equation = notes[m.id][0].replaceAll('<', '&lt;').replace(/_\{([^}]+)\}/g, '<sub>$1</sub>')
  return `<section class="further" id="study" tabindex="-1">
    <div><h3>${icon('doc')} 핵심 수식 <small>학습용 예제</small></h3><p>${m.detail}</p>
      <div class="equation">${equation}</div>
      <details class="notation"><summary>기호와 예제 범위 ${icon('down', 15)}</summary>
        <p>i는 질문 위치, j는 참조 위치, h는 헤드, ℓ은 층으로 모두 0부터 셉니다.
        X는 입력, W는 투영 행렬, d는 키 차원, ᵀ는 전치, ⊙는 원소별 곱, σ는 시그모이드입니다.</p>
        ${multi(m.id) ? '<p>H는 질문 헤드 수, G는 KV 그룹 수입니다. 헤드 선택기에서 1번을 고르면 코드에서 h = 0입니다. 층을 선택하는 기법에서는 h가 층 번호입니다.</p>' : ''}
        <p>Attn은 점수 QKᵀ/√d에 행별 소프트맥스를 적용해 V를 가중합합니다.
        sᵢⱼ는 점수, aᵢⱼ는 가중치, Jᵢ는 읽을 위치의 집합, Aᵢ(Jᵢ)는 그 위치만 사용한 출력입니다.</p>
        ${m.group === 4 ? '<p>Sₜ는 t번째까지의 기억, γ는 남길 비율, β는 수정률입니다. 재귀 예제에서는 보통 qₜᵀ Sₜ로 읽습니다.</p>' : ''}
        ${/Top|Pool/.test(equation) ? '<p>Top은 점수가 높은 항목부터 지정된 수만큼 고르고 Pool은 묶음의 평균을 냅니다.</p>' : ''}
        <p>핵심 연산에 맞춰 표기를 단순화했습니다. 구체적인 숫자와 선택 규칙은 여섯 토큰 예제용이며, 여러 헤드나 층은 하나씩 계산합니다.</p>
      </details>
      <h3>${icon('info')} 고려할 점</h3><p>${m.limit}</p>
    </div>${info(m)}</section>
    <section class="implementation">
      <div class="code-head"><h3>예제 구현 <small>Python · NumPy</small></h3>
        <button class="outline" id="copyCode" aria-live="polite">전체 코드 복사</button></div>
      <p>선택한 질문의 출력을 재현합니다. 압축·라우팅·게이트는 축소한 규칙을 쓰며 장치와 캐시 동작은 모의 계산입니다.</p>
      <div class="source-code">
        <details><summary>예제 입력과 공통 함수 ${icon('down', 15)}</summary><pre><code id="setup"></code></pre></details>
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
    b.textContent = '복사했습니다'
  } catch {
    if (!b.isConnected) return
    $('.source-code details').open = true
    b.textContent = '코드를 직접 복사해 주세요'
  }
}
function openLab() {
  main.innerHTML = `<div class="heading"><div><div class="title"><h1>${method.title}</h1><span class="year">${method.year}</span></div>
    <p>${method.summary}</p></div><div class="study-links">
      <button id="toStudy" class="outline">수식·코드 ${icon('down', 15)}</button>
      ${link(method.source, icon('doc', 17) + '논문 보기', 'outline')}</div></div>
    <section id="board" aria-label="어텐션 시각화">
      <div class="toolbar">
        <div class="seg"><button data-mode="graph">${icon('network', 16)}연결도</button><button data-mode="matrix">${icon('grid', 16)}행렬</button></div>
        <div class="selectors">
          ${multi(method.id) ? select('head', '헤드 또는 층 선택', [0, 1, 2, 3].map((h) => option(h, (calculate(method.id).layer ? '층 ' : '헤드 ') + (h + 1), head)).join('')) : ''}
          ${method.id !== 'attnres' ? samplePicker() : ''}
          ${button('expand', '확대 보기', 'expand')}
        </div>
      </div>
      <div id="figure"></div>
      <div class="player">
        <div class="controls">${button('prev', '이전 단계', 'prev')}${button('play', '재생', 'play')}${button('next', '다음 단계', 'next')}</div>
        <div class="progress">${steps.map((s, n) => `<button data-stage="${n}"><i></i><span>${s}</span></button>`).join('')}</div>
        <div class="settings">${select('speed', '재생 속도', [0.5, 1, 1.5, 2].map((v) => option(v, v + '×', speed)).join(''))}${button('reset', '처음으로', 'reset')}</div>
      </div>
      <div id="details" aria-live="polite"></div>
    </section>
    ${study(method)}
    <p class="footnote">학습용 예제 · 모형 벡터로 계산하며 실제 모델의 내부 수치와 다릅니다.</p>`
  update()
}
function update() {
  const model = calculate(method.id, sample, head)
  const row = model.rows[query]
  const { setup, body } = pythonExample(model, head, query)
  $('#setup').textContent = setup
  $('#implementation').textContent = body
  $('#expected').textContent =
    `${model.targets[query]} · i = ${query}${multi(method.id) ? ' · h = ' + head : ''} → ${vec(row.output)}`
  $('#copyCode').textContent = '전체 코드 복사'
  const j = focus ?? row.weights.map(Math.abs).indexOf(Math.max(...row.weights.map(Math.abs)))
  const previous = document.activeElement
  const index = previous.closest('#figure')
    ? [...$('#figure').querySelectorAll('button')].indexOf(previous)
    : -1
  $('#figure').innerHTML =
    mode === 'graph' ? walkthrough(model, query, stage, focus, head) : matrix(model, query, stage, focus)
  if (index >= 0) $('#figure').querySelectorAll('button')[index]?.focus({ preventScroll: true })
  $$('[data-mode]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.mode === mode))
  $$('[data-stage]').forEach((b, i) => {
    b.className = i < stage ? 'done' : ''
    b.setAttribute('aria-current', i === stage ? 'step' : 'false')
  })
  $('#prev').disabled = stage === 0
  $('#next').disabled = stage === steps.length - 1
  const detail =
    stage === 1
      ? ['쿼리 Q', '키 K', '값 V']
      : stage === 4
        ? ['값 V', '기여 벡터', '최종 출력']
        : ['유사도 점수', model.coefficient ? '기여 계수' : '가중치', '값 V']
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
    explanation(method, model, query, stage, focus) +
    `<div class="inspect"><h3><span class="lightdot"></span>${model.targets[query]} ${icon('arrow', 16)}<span style="color:var(--c${j})">${model.labels[j]}</span><small>${row.visible[j] ? '계산 상세' : '참조 안 함'}</small></h3>
    ${detail.map((name, n) => `<div>${name}<b>${nums[n]}</b></div>`).join('')}</div>`
  setPlay()
}
function setPlay() {
  if (!$('#play')) return
  const label = timer ? '일시 정지' : stage === 4 ? '다시 재생' : '재생'
  $('#play').innerHTML = icon(timer ? 'pause' : 'play', 19)
  $('#play').title = label
  $('#play').setAttribute('aria-label', label)
}
function stop() {
  clearInterval(timer)
  timer = null
  setPlay()
}
function play() {
  if (timer) return stop()
  if (stage === 4) stage = 0
  timer = setInterval(() => {
    if (++stage === 4) stop()
    update()
  }, 3000 / speed)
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
        'compareHead',
        '같은 번호의 헤드 또는 층',
        [0, 1, 2, 3].map((h) => option(h, '헤드·층 ' + (h + 1), compareHead)).join(''),
      )
    : ''
  main.innerHTML = `<div class="heading"><div><h1>기법 비교</h1><p>행렬에서 같은 두 위치를 골라 결과를 비교하세요.</p></div><div class="selectors">${heads}${samplePicker()}</div></div>
    <div class="two">${pair
      .map((id, n) => {
        const m = byId(id)
        const model = calculate(id, sample, multi(id) ? compareHead : 0)
        const row = model.rows[compareRow]
        const kv = kvCount[id]
        const setup = kv ? '질문 헤드 4개 · KV ' + kv + '벌 · ' + model.setup : model.setup
        return `<section class="comparison">${select('pick' + n, (n ? '오른쪽' : '왼쪽') + ' 기법', pick(id))}
        <p>${m.summary}</p>${matrix(model, compareRow, 3, compareKey, true)}
        <p class="formula">${model.targets[compareRow]} → ${vec(row.output)}</p><p>${setup}<br>${row.rule}</p>
        <h3>고려할 점</h3><p>${m.limit}</p>
        <a class="outline" href="#${m.id}">시각화 열기 ${icon('arrow')}</a></section>`
      })
      .join(
        '',
      )}</div><p class="footnote">같은 예제 입력을 사용합니다. 여러 헤드나 층을 다루는 기법에는 선택한 번호를 적용합니다. 축과 투영 방식에 따라 값의 의미가 다릅니다. 색의 진하기는 각 행렬의 최댓값 기준입니다.</p>`
}
const searchFilters = () =>
  `<label class="search">${icon('search')}<input type="search" id="term" placeholder="기법, 논문, 저자, 모델 검색" aria-label="기법, 논문, 저자, 모델 검색"></label>
  ${select('category', '분류 선택', option(-1, '모든 분류', -1) + groups.map((g, i) => option(i, g.name, -1)).join(''))}`

function gallery() {
  main.innerHTML = `<div class="heading"><div><h1>어텐션 한눈에 보기</h1>
    <p id="galleryIntro">화살표를 따라 입력부터 출력까지 비교하세요. 주황색은 기법마다 달라지는 핵심 연산입니다.</p></div></div>
    <div class="filters">${searchFilters()}${samplePicker()}</div>
    <div class="gallery-key"><strong id="total" aria-live="polite"></strong>
      <span class="structure-key"><i class="input"></i>입력·질문 <i class="memory"></i>키·값·기억 <i class="key-op"></i>핵심 연산 <i class="output"></i>출력</span>
      <span class="matrix-key"><i class="positive"></i>양수 <i class="negative"></i>음수 · 진하기는 기법별 최댓값 기준</span>
      <span class="mask-key"><b>-</b>참조 안 함</span>
      <label><input type="checkbox" id="patterns">행렬만 보기</label>
    </div>
    <div id="galleryList"></div>
    <dialog id="diagramZoom" aria-labelledby="zoomTitle"></dialog>
    <p class="footnote">구조도는 핵심 경로를 단순화한 예시입니다. 계산 화면에서는 한 번에 한 헤드 또는 층을 봅니다. 행렬과 참조 수는 첫 번째 헤드 또는 층 기준이며, 압축과 기억을 거친 경로도 포함하므로 실제 연산량과 다릅니다.</p>`
  const intro = $('#galleryIntro')
  const description = intro.textContent
  $('#patterns').onchange = (e) => {
    intro.textContent = e.target.checked
      ? '행은 질문, 열은 참조할 위치입니다. 같은 예문에서 첫 번째 헤드 또는 층을 비교하세요.'
      : description
  }
  filterGallery()
}
function enlargeDiagram(id) {
  const m = byId(id)
  const dialog = $('#diagramZoom')
  dialog.innerHTML = `<form method="dialog"><button aria-label="닫기" class="icon">${icon('close')}</button></form>
    <h2 id="zoomTitle">${m.title}</h2>
    ${architecture(m, calculate(id, sample), 'zoom')}
    <p>${m.detail}</p>
    <a class="outline" href="#${id}">계산 살펴보기 ${icon('arrow', 16)}</a>`
  dialog.showModal()
}
function filterGallery() {
  const data = filtered()
  $('#total').textContent = data.length + '개 기법'
  $('#galleryList').innerHTML =
    groups
      .map((g, i) => {
        const members = data.filter((m) => m.group === i)
        if (!members.length) return ''
        return `<section><h2>${g.name} <small>${members.length}</small></h2>
      <div class="cards">${members.map((m) => galleryCard(m, calculate(m.id, sample))).join('')}</div></section>`
      })
      .join('') || '<p class="empty">조건에 맞는 기법이 없습니다.</p>'
}
function library() {
  main.innerHTML = `<div class="heading"><div><h1>논문·모델</h1><p>대표 논문과 적용 사례를 기법별로 연결했습니다. 연구 표시는 논문에서 실험한 사례입니다.</p></div>
    <button class="outline" id="download">${icon('download')}CSV 저장</button></div>
    <div class="filters">${searchFilters()}
    ${select('order', '정렬', option('new', '최신순', 'new') + option('old', '오래된 순', 'new'))}</div>
    <p id="results"></p><div id="papers"></div>`
  filterLibrary()
}
function filtered() {
  const group = +$('#category').value
  const term = $('#term').value
  const data = methods.filter((m) => (group < 0 || group === m.group) && matches(m, term))
  if (page === 'library') {
    const direction = $('#order').value === 'new' ? -1 : 1
    data.sort((a, b) => direction * a.source.localeCompare(b.source))
  }
  return data
}
function filterLibrary() {
  const data = filtered()
  $('#results').textContent = '총 ' + data.length + '개 기법 · 연도는 대표 논문의 첫 공개 기준입니다.'
  $('#papers').innerHTML =
    data
      .map(
        (
          m,
        ) => `<article><div><a href="#${m.id}">${mini(m, calculate(m.id))}${m.title}</a><small>${m.category}</small></div>
    <div>${link(m.source, sources[m.source][0], 'paper-name')}<small>${sources[m.source][1]} · ${m.year}</small></div>
    <div class="examples">${examples(m)}</div></article>`,
      )
      .join('') || '<p class="empty">조건에 맞는 논문이 없습니다.</p>'
  $('#download').disabled = !data.length
}
function download() {
  const rows = [
    [
      '분류',
      '기법',
      '다른 이름',
      '설명',
      '원리',
      '한계',
      '연도',
      '대표 논문',
      '출처',
      '사례',
      '구분',
      '근거',
    ],
  ]
  for (const m of filtered())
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
        e.name,
        e.study ? '연구' : '모델·시스템',
        paperUrl(e.ref || m.source),
      ])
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
  const id = location.hash.slice(1)
  page = ['compare', 'library', 'gallery'].includes(id) ? id : 'lab'
  if (page === 'lab') {
    method = byId(id)
    head = stage = 0
    focus = null
    query = initialQuery(method.id)
    $('#labNav').href = '#' + method.id
    if (!matches(method, $('#search').value)) $('#search').value = ''
    filterNav()
  }
  for (const a of $$('nav a, #list a')) {
    const active = a.id ? a.id === page + 'Nav' : a.dataset.method === method.id && page === 'lab'
    if (active) a.setAttribute('aria-current', 'page')
    else a.removeAttribute('aria-current')
  }
  document.title = (page === 'lab' ? method.title : $('#' + page + 'Nav').textContent) + ' · Attention Lab'
  if (page === 'lab') openLab()
  if (page === 'gallery') gallery()
  if (page === 'compare') {
    pair = [method.id, method.id === 'self' ? 'causal' : 'self']
    compareRow = initialQuery(method.id)
    compareKey = null
    compareHead = head
    compare()
  }
  if (page === 'library') library()
  window.scrollTo(0, 0)
  const active = $('#list [aria-current]')
  if (active) active.scrollIntoView({ block: 'nearest' })
}
function toggleExpand() {
  const expanded = document.body.classList.toggle('expanded')
  const b = $('#expand')
  b.innerHTML = icon(expanded ? 'shrink' : 'expand')
  b.title = expanded ? '확대 닫기' : '확대 보기'
  b.setAttribute('aria-label', b.title)
  window.scrollTo(0, 0)
}
function theme(light) {
  document.documentElement.classList.toggle('light', light)
  $('#theme').innerHTML = icon(light ? 'moon' : 'sun', 20)
  $('#theme').setAttribute('aria-label', light ? '어두운 테마로 전환' : '밝은 테마로 전환')
}
$$('[data-icon]').forEach((el) => el.insertAdjacentHTML('afterbegin', icon(el.dataset.icon)))
theme(localStorage.theme === 'light')
$('#theme').onclick = () => {
  const light = !document.documentElement.classList.contains('light')
  theme(light)
  localStorage.theme = light ? 'light' : 'dark'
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
  if (page === 'gallery') {
    if (d.diagram) enlargeDiagram(d.diagram)
    return
  }
  if (page === 'library') {
    if (b.id === 'download') download()
    return
  }
  if (page === 'compare') {
    if (d.pair) [compareRow, compareKey] = d.pair.split(',').map(Number)
    if (d.query) {
      compareRow = +d.query
      compareKey = null
    }
    compare()
    return
  }
  if (b.id === 'play') return play()
  if (b.id === 'copyCode') return copyCode(b)
  if (b.id === 'toStudy') {
    stop()
    $('#study').focus({ preventScroll: true })
    $('#study').scrollIntoView()
    return
  }
  if (b.id === 'expand') return toggleExpand()
  if (d.mode) mode = d.mode
  else stop()
  if (d.stage) stage = +d.stage
  if (d.head) {
    head = +d.head
    $('#head').value = d.head
  }
  if (d.query) {
    query = +d.query
    focus = null
  }
  if (d.key) focus = focus === +d.key ? null : +d.key
  if (d.pair) [query, focus] = d.pair.split(',').map(Number)
  if (b.id === 'prev') stage--
  if (b.id === 'next') stage++
  if (b.id === 'reset') {
    stage = 0
    query = initialQuery(method.id)
    focus = null
    head = 0
    if ($('#head')) $('#head').value = '0'
  }
  update()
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
  if (page === 'gallery') return filterGallery()
  if (page === 'library') return filterLibrary()
  if (page === 'compare') {
    if (id.startsWith('pick')) pair[+id.at(-1)] = value
    if (id === 'compareHead') compareHead = +value
    compare()
    $('#' + id).focus()
    return
  }
  if (id === 'speed') {
    speed = +value
    if (timer) {
      stop()
      play()
    }
  } else {
    stop()
    focus = null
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
  if (page !== 'lab') return
  if (e.key === ' ' && !e.target.closest('button,a,summary')) {
    e.preventDefault()
    play()
  }
  if (['ArrowLeft', 'ArrowRight'].includes(e.key)) {
    e.preventDefault()
    stop()
    stage = Math.max(0, Math.min(4, stage + (e.key === 'ArrowLeft' ? -1 : 1)))
    update()
  }
})
window.addEventListener('hashchange', route)
route()
