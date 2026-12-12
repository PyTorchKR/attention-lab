import { groups, methods, sources } from './catalog.js'
import { calculate, samples, initialQuery, multi, vec, fmt } from './math.js'
import { icon } from './icons.js'
import { steps, walkthrough, matrix, explanation, mini } from './visual.js'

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
    <h3>${icon('layers')} 관련 모델 · 연구</h3><div class="examples">${examples(m)}</div>
  </section>`
}
function openLab() {
  main.innerHTML = `<div class="heading"><div><div class="title"><h1>${method.title}</h1><span class="year">${method.year}</span></div>
    <p>${method.summary}</p></div>${link(method.source, icon('doc', 17) + '논문 보기', 'outline')}</div>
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
    <section class="further"><div><h3>${icon('bulb')} 핵심 원리</h3><p>${method.detail}</p>
      <h3>${icon('info')} 고려할 점</h3><p>${method.limit}</p></div>${info(method)}</section>
    <p class="footnote">학습용 예제 · 모형 벡터로 계산하며 실제 모델의 내부 수치와 다릅니다.</p>`
  update()
}
function update() {
  const model = calculate(method.id, sample, head)
  const row = model.rows[query]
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
  const current = stage === 4 ? row.output : row.weights[j]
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
        ? [vec(model.values[j]), vec(model.values[j].map((v) => v * row.weights[j])), vec(current)]
        : [
            fmt(row.scores[j]),
            model.coefficient ? fmt(current) : (current * 100).toFixed(1) + '%',
            vec(model.values[j]),
          ]
  $('#details').innerHTML =
    explanation(method, model, query, stage, focus) +
    `<div class="inspect"><h3><span class="lightdot"></span>${model.targets[query]} ${icon('arrow', 16)}<span style="color:var(--c${j})">${model.labels[j]}</span><small>계산 상세</small></h3>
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
        const kv = { mha: 4, mqa: 1, gqa: 2, msa: 2 }[id]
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
function library() {
  main.innerHTML = `<div class="heading"><div><h1>논문·모델</h1><p>대표 논문과 적용 사례를 기법별로 연결했습니다. 연구 표시는 논문에서 실험한 사례입니다.</p></div>
    <button class="outline" id="download">${icon('download')}CSV 저장</button></div>
    <div class="filters"><label class="search">${icon('search')}<input type="search" id="term" placeholder="기법, 논문, 저자, 모델 검색" aria-label="논문과 모델 검색"></label>
    ${select('category', '분류 선택', option(-1, '모든 분류', -1) + groups.map((g, i) => option(i, g.name, -1)).join(''))}
    ${select('order', '정렬', option('new', '최신순', 'new') + option('old', '오래된 순', 'new'))}</div>
    <p id="results"></p><div id="papers"></div>`
  filterLibrary()
}
function filtered() {
  return methods
    .filter(
      (m) => (+$('#category').value < 0 || +$('#category').value === m.group) && matches(m, $('#term').value),
    )
    .sort((a, b) => ($('#order').value === 'new' ? -1 : 1) * a.source.localeCompare(b.source))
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
  page = ['compare', 'library'].includes(id) ? id : 'lab'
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
  if (e.target.id === 'term') filterLibrary()
})
main.addEventListener('change', (e) => {
  const { id, value } = e.target
  if (id === 'sample') sample = +value
  if (page === 'library') {
    if (id !== 'term') filterLibrary()
    return
  }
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
  if (e.metaKey || e.ctrlKey || e.altKey || $('#guide').open) return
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
