import { t } from './language.js'
import { fmt, vec, recurrent, kvCount } from './math.js'
import { icon } from './icons.js'
import { architecture } from './architecture.js'

export const steps = () => [
  t('전체 흐름', 'Overview'),
  'Q · K · V',
  t('점수 계산', 'Scores'),
  t('가중치', 'Weights'),
  t('출력', 'Output'),
]
const list = [0, 1, 2, 3, 4, 5]
const percent = (x) => (100 * x).toFixed(1) + '%'
export function pairValue(model, row, j, score = false) {
  if (!row.visible[j]) return '-'
  if (score) return fmt(row.scores[j])
  return model.coefficient ? fmt(row.weights[j]) : percent(row.weights[j])
}
const excluded = () => t('참조 안 함', 'Excluded')
const maskLegend = (rows) =>
  rows.some((r) => r.visible.includes(false)) ? `<span class="mask-key"><b>-</b> ${excluded()}</span>` : ''
function lines(model, query, focus) {
  const pos = (j) => (j + 0.5) * 100
  const path = (i, j) => `M${pos(i)} 0 C${pos(i)} 92 ${pos(j)} 68 ${pos(j)} 160`
  const defs = list
    .map(
      (j) => `<linearGradient id="flow${j}" x1="0" y1="0" x2="0" y2="160" gradientUnits="userSpaceOnUse">
    <stop stop-color="var(--purple)"/><stop offset="1" stop-color="var(--c${j})"/></linearGradient>`,
    )
    .join('')
  let base = '',
    active = ''
  const peak = Math.max(...model.rows[query].weights.map(Math.abs), 0.001)
  model.rows.forEach((row, i) =>
    row.weights.forEach((w, j) => {
      if (!model.rows[query].visible[j] || !w) return
      const line = path(i, j)
      if (i !== query) {
        base += `<path d="${line}" stroke="var(--c${j})" stroke-opacity="${0.11 + Math.min(Math.abs(w), 1) * 0.27}" stroke-width="1.2"/>`
        return
      }
      const size = Math.abs(w) / peak
      const opacity = focus !== null && focus !== j ? 0.2 : 1
      const width = 1.6 + size * 10
      active += `<g opacity="${opacity}">
      <path d="${line}" stroke="url(#flow${j})" stroke-opacity=".13" stroke-width="${width + 6}"/>
      <path d="${line}" stroke="url(#flow${j})" stroke-width="${width}" ${w < 0 ? 'stroke-dasharray="6 5"' : ''}/>
      <circle r="${1.3 + size}" fill="white" opacity=".9"><animateMotion dur="${2.4 + j * 0.13}s" begin="-${0.93 + j * 0.42}s" repeatCount="indefinite" path="${line}"/></circle></g>`
    }),
  )
  return `<svg class="wires" viewBox="0 0 600 160" preserveAspectRatio="none" aria-hidden="true"><defs>${defs}</defs>${base}${active}</svg>`
}
function network(model, query, focus) {
  const { targets, labels, rows } = model
  const row = rows[query]
  const name = model.coefficient ? t('기여 계수', 'Coefficient') : t('가중치', 'Weights')
  const first = targets
    .map(
      (word, i) =>
        `<button data-query="${i}" aria-label="${t(`${i + 1}번 ${word} 쿼리`, `Query ${i + 1}, ${word}`)}" aria-pressed="${i === query}" class="token ${i === query ? 'chosen' : ''}">${word}</button>`,
    )
    .join('')
  const last = labels
    .map((word, j) => {
      const blocked = !row.visible[j]
      return `<div style="--color:var(--c${j})" class="target ${blocked ? 'masked' : ''} ${focus === j ? 'focused' : ''}">
      <button data-key="${j}" aria-pressed="${focus === j}" class="token" aria-label="${j + 1}${t('번', '')} ${word} ${blocked ? excluded() : pairValue(model, row, j)} ${t('상세 계산', 'details')}">${word}</button>
      <span class="num">${pairValue(model, row, j)}</span></div>`
    })
    .join('')
  return `<div class="net">
    <div class="caption"><strong>Query${t(' <span>· 질문</span>', '')}</strong><span>${icon('pointer', 14)} ${t('토큰을 선택해 보세요', 'Select a token')}</span></div>
    <div class="tokens queries">${first}</div>
    ${lines(model, query, focus)}
    <div class="tokens keys">${last}</div>
    <div class="caption bottom"><strong>Key${t(' <span>· 단서</span>', '')}</strong><span>${maskLegend([row])}${name}${row.weights.some((w) => w < 0) ? t(' · 점선은 음수', ' · dashed for negative') : ''}</span></div>
  </div>`
}

export function matrix(model, query, stage, focus, compact = false) {
  const { targets, labels, rows } = model
  const title =
    stage === 2
      ? t('점수', 'Score')
      : model.coefficient
        ? t('기여 계수', 'Coefficient')
        : t('가중치', 'Weights')
  const values = rows.flatMap((r) => (stage === 2 ? r.scores : r.weights).filter((_, j) => r.visible[j]))
  const peak = Math.max(0.001, ...values.map(Math.abs))
  const header = labels.map((word, j) => `<span style="color:var(--c${j})">${word}</span>`).join('')
  const body = targets
    .map(
      (word, i) =>
        `<button class="rowname ${i === query ? 'highlight' : ''}" aria-pressed="${i === query}" data-query="${i}">${word}</button>` +
        labels
          .map((key, j) => {
            const row = rows[i]
            const v = stage === 2 ? row.scores[j] : row.weights[j]
            const text = pairValue(model, row, j, stage === 2)
            const strength = row.visible[j] ? Math.min(1, Math.abs(v) / peak) : 0
            return `<button class="cell ${row.visible[j] ? '' : 'blocked'} ${i === query && (focus === null || focus === j) ? 'lit' : ''}" style="--intensity:${strength * 75 + 4}%;--ink:${v < 0 ? '#fc7f9e' : '#9574ff'}" aria-label="${word} → ${key} ${row.visible[j] ? text : excluded()}" aria-pressed="${i === query && j === focus}" data-pair="${i},${j}">${text}</button>`
          })
          .join(''),
    )
    .join('')
  return `<div class="matrix ${compact ? 'compact' : ''}"><span class="axis">Q ↓ K →</span>${header}${body}</div>
    <div class="legend">${maskLegend(rows)}${title}${t(' 크기', ' magnitude')} <span>${t('작음', 'low')}</span><i></i> ${t('큼', 'high')} ${values.some((v) => v < 0) ? t(' · 분홍은 음수', ' · pink for negative') : ''}</div>`
}

export function explanation(method, model, query, stage, focus) {
  const { q, weights, scores, rule, output, trace } = model.rows[query]
  const j = focus ?? weights.map(Math.abs).indexOf(Math.max(...weights.map(Math.abs)))
  const token = model.targets[query],
    key = model.labels[j]
  const weight = pairValue(model, model.rows[query], j)
  const blocked = !model.rows[query].visible[j]
  const basic = ['self', 'causal', 'mha', 'gqa', 'mqa', 'cross', 'window', 'flash', 'paged', 'ring'].includes(
    method.id,
  )
  const scoreText = !blocked
    ? basic
      ? vec(q) + ' · ' + vec(model.keys[j]) + ' / √2 = ' + fmt(scores[j])
      : rule + ' · ' + fmt(scores[j])
    : rule
  const probability =
    basic && !blocked
      ? 'exp(' + fmt(scores[j]) + ') / ' + fmt(scores.reduce((s, n) => s + Math.exp(n), 0)) + ' ≈ ' + weight
      : key + ' · ' + weight + t(' / 합계 ', ' / total ') + fmt(weights.reduce((x, y) => x + y, 0))
  const lead =
    method.id === 'self'
      ? t(
          `‘${token}’이 어떤 단어를 참고하는지 살펴봅니다. 굵은 선일수록 가중치가 큽니다. 출력에 더해지는 벡터는 가중치와 V를 곱한 결과입니다.`,
          `See which words “${token}” attends to. Thicker lines mean larger weights. Each term in the output is the weight times the value vector.`,
        )
      : method.detail
  const linear = recurrent(method.id)
  const info = [
    [t('전체 흐름', 'Overview'), lead, `${token} → ${key}  ·  ${weight}`],
    [
      t('질문과 단서, 내용 만들기', 'Build queries, keys and values'),
      model.note,
      `Q ${vec(q)}   K ${vec(model.keys[j])}   V ${vec(model.values[j])}`,
    ],
    [
      linear
        ? t('기억에 반영할 정보 찾기', 'Choose what to store')
        : t('점수와 참조 범위 정하기', 'Score and select positions'),
      `${t(`‘${token}’의 질문과 ‘${key}’의 단서를 비교합니다.`, `Compare the query for “${token}” with the key for “${key}”.`)} ${linear ? t('기억의 갱신과 읽기 과정을 분리해 보세요.', 'Separate the memory update from the read.') : basic ? t('두 성분의 곱을 더한 뒤 차원 수의 제곱근으로 나눕니다.', 'Sum the two component-wise products and divide by the square root of the dimension.') : t('아래는 개별 점수와 이 기법의 처리 규칙입니다.', 'The calculation below shows the score and the rule used here.')}`,
      scoreText,
    ],
    [
      model.coefficient
        ? t('기여 계수 구하기', 'Compute coefficients')
        : t('가중치 구하기', 'Compute weights'),
      model.coefficient
        ? t(
            '각 값이 출력에 반영되는 계수입니다. 확률과 달리 합이 1일 필요가 없습니다.',
            'These coefficients control each value’s contribution to the output. They need not sum to one.',
          )
        : basic
          ? t(
              '각 점수의 지수 값을 전체 지수 합으로 나눕니다. 큰 점수에는 더 많은 비중이 돌아갑니다.',
              'Divide each exponentiated score by their sum. Larger scores receive greater weight.',
            )
          : t(
              '각 입력이 결과에 기여한 비중을 보여 줍니다. 압축이 있는 경우 묶음의 비중을 원래 토큰에 나눕니다.',
              'Each weight shows how much an input contributes. For compressed groups, we distribute their weights over the original tokens.',
            ),
      probability,
    ],
    [
      t('출력 벡터 만들기', 'Build the output vector'),
      `${t(`각 토큰의 값 V에 계수를 곱하고 모두 더합니다. ‘${key}’의 기여는`, `Multiply each value V by its coefficient and sum the results. The contribution from “${key}” is`)} ${vec(model.values[j].map((v) => v * weights[j]))}${t('입니다.', '.')}${method.id === 'gated' ? t(' 마지막으로 게이트를 적용합니다.', ' Finally, apply the gate.') : ''}`,
      `${t('출력', 'Output')}(${token}) = ${vec(output)}`,
    ],
  ][stage]
  if (blocked && stage !== 1) {
    info[1] = `${t(`‘${token}’은 ‘${key}’의 값을 참조하지 않습니다.`, `“${token}” does not read the value of “${key}”.`)} ${rule}`
    if (stage !== 4) info[2] = `${token} → ${key}  ·  - (${excluded()})`
  }
  return `<div class="explain">
    <div class="stepnumber">STEP 0${stage + 1} <span>/ 05</span></div>
    <h2>${info[0]}</h2><p>${info[1]}</p>
    <div class="formula">${info[2]}</div>
    ${stage === 1 ? '<p>' + model.setup + '</p>' : ''}
    ${trace && stage >= 2 ? '<p>' + trace + '</p>' : ''}
  </div>`
}

export function mini(method, model) {
  const colors = ['#aa92ff', '#66beff', '#52d1bb', '#f6ac72', '#fb89b6', '#d49afe', '#8ca2fb', '#8fa8c1']
  const squares = model.rows
    .flatMap((row, i) =>
      row.weights.map((w, j) => {
        const alpha = row.visible[j] ? 0.24 + 0.76 * Math.min(1, Math.abs(w) * 2.8) : 0.07
        return `<rect x="${j * 4}" y="${i * 4}" width="3.1" height="3.1" rx=".65" opacity="${alpha}"/>`
      }),
    )
    .join('')
  return `<svg class="mini" width="19" height="19" viewBox="0 0 24 24" fill="${colors[method.group]}" aria-hidden="true">${squares}</svg>`
}

export function galleryCard(method, model) {
  const { id, rows } = model
  const count = rows.reduce((n, row) => n + row.visible.filter(Boolean).length, 0)
  const peak = Math.max(...rows.flatMap((r) => r.weights.map(Math.abs)), 0.001)
  const grid = rows
    .flatMap((r) =>
      r.weights.map((w, j) =>
        r.visible[j]
          ? `<i style="--ink:var(--c${w < 0 ? 4 : 2});--intensity:${24 + 76 * Math.sqrt(Math.abs(w) / peak)}%"></i>`
          : '<i class="blocked">-</i>',
      ),
    )
    .join('')
  return `<div class="gallery-tile">
    <a class="gallery-card" href="#${id}">
      <div class="card-title">${method.title} <small>${method.year}.${method.source.slice(2, 4)}</small></div>
      ${architecture(method, model)}
      <div class="thumbnail" aria-hidden="true">${grid}</div>
      <p>${method.summary}</p>
      <div class="card-bottom">${id === 'attnres' ? t('층', 'Layer') : t('토큰', 'Token')} ${t('참조', 'pairs')} ${count} / 36
        <span>${t('계산 살펴보기', 'Explore')} ${icon('arrow', 14)}</span></div>
    </a>
    <button class="icon" data-pin="${id}" aria-label="${t(`${method.title} 비교 선택`, `Compare ${method.title}`)}" title="${t('기법 비교', 'Compare methods')}" aria-pressed="false">${icon('compare', 16)}</button>
    <button class="icon" data-diagram="${id}" aria-label="${t(`${method.title} 구조도 확대`, `Enlarge ${method.title} diagram`)}" title="${t('구조도 확대', 'Enlarge diagram')}">${icon('expand', 16)}</button>
  </div>`
}

// Four linked views of the same selected row. Keep a stable token order so
// changes in the mask or in a coefficient can be followed across steps.
function headDiagram(model, head) {
  const { id, layer } = model
  const count = kvCount[id] ?? 1
  const to = (h) => Math.floor((h * count) / 4)
  const wires = [0, 1, 2, 3]
    .map((h) => {
      const x = 50 + h * 100,
        end = ((to(h) + 0.5) * 400) / count
      return `<path d="M${x} 0 C${x} 58 ${end} 48 ${end} 106" fill="none" stroke="var(--c${to(h) + 1})" stroke-width="${head === h ? 5 : 2}" opacity="${head === h ? 1 : 0.42}"/>`
    })
    .join('')
  return `<div class="diagram">
    <h3>${id === 'mla' ? t('여러 헤드가 압축 벡터 하나를 공유합니다', 'Heads share one compressed vector') : layer ? t('층 사이의 KV 공유', 'KV sharing across layers') : t(`질문 헤드 4개 · KV ${count}벌`, `4 query heads · ${count} KV ${count === 1 ? 'set' : 'sets'}`)}</h3>
    <div class="heads">${[0, 1, 2, 3].map((h) => `<button class="token ${h === head ? 'chosen' : ''}" data-head="${h}">${layer ? t('층', 'Layer') : 'Q'} ${h + 1}</button>`).join('')}</div>
    <svg width="100%" height="106" preserveAspectRatio="none" viewBox="0 0 400 106">${wires}</svg>
    <div class="heads">${list
      .slice(0, count)
      .map(
        (n) =>
          `<div style="color:var(--c${n + 1})">${id === 'mla' ? t('잠재 벡터 c', 'Latent c') : 'KV ' + (n + 1)}</div>`,
      )
      .join('')}</div>
    <p>${model.setup} · ${model.note}</p>
  </div>`
}
function tileDiagram(model, row) {
  const pages = [4, 1, 7],
    devices = ['A', 'B', 'C']
  return `<div class="diagram"><h3>${row.rule}</h3>
    <div class="tiles">${row.tiles
      .map((tile, n) => {
        const b = tile.block[0] / 2
        const title =
          model.id === 'paged'
            ? t('페이지 ', 'Page ') + pages[b]
            : model.id === 'ring'
              ? t('장치 ', 'Device ') + devices[b]
              : t('타일 ', 'Tile ') + (n + 1)
        return `<div style="--color:var(--c${n * 2})"><strong>${title}</strong>
        <b>${tile.block.map((j) => model.labels[j]).join(' · ')}</b>
        <span>${t('최댓값', 'Max')} ${fmt(tile.max)}</span><span>${t('분모', 'Divisor')} ${fmt(tile.z)}</span><small>${t('부분 출력', 'Partial output')}</small>${vec(tile.output)}</div>`
      })
      .join('')}</div>
    <p>${t('왼쪽부터 두 토큰씩 읽습니다. 마지막 부분 출력이 전체 가중합과 같습니다.', 'Read pairs from left to right. The final partial output equals the full weighted sum.')}</p></div>`
}
export const parts = (v) =>
  `<div class="parts">${v.map((x) => `<span class="${x < 0 ? 'neg' : ''}" style="--value:${Math.min(100, Math.abs(x) * 55)}%">${fmt(x)}</span>`).join('')}</div>`

function stateUpdate(row) {
  const { before, decay, after, query } = row.memory
  const faded = before.map((r) => r.map((v) => decay * v))
  const change = after.map((r, i) => r.map((v, j) => v - faded[i][j]))
  const tensor = (name, rows) => `<div><strong>${name}</strong>${rows.map(parts).join('')}</div>`
  return `<div class="arithmetic">
    <h3>${t('이전 기억을 줄이고 예측 오차로 수정', 'Decay memory and correct the prediction error')}</h3>
    <div class="state-step">${tensor(t('이전 S', 'Prior S'), before)}<span>× ${fmt(decay)} →</span>${tensor(t('감쇠한 D', 'Decayed D'), faded)}</div>
    <div class="state-step">${tensor('D', faded)}<span>+</span>${tensor(t('수정량', 'Update'), change)}<span>=</span>${tensor(t('새 상태 S', 'New state S'), after)}</div>
    <p>${t('수정량 = 0.6 k (v − Dᵀk)ᵀ', 'Update = 0.6 k (v − Dᵀk)ᵀ')}</p>
    <p class="formula">${t('정규화한 q', 'Normalized q')} ${vec(query)} × S → ${vec(row.output)}</p></div>`
}

function blockSelection(row) {
  const { blocks, q } = row
  return `<div class="arithmetic">
    <h3>${t('두 칸씩 묶고 인덱스 점수가 높은 블록 선택', 'Group tokens in pairs and select the top blocks')}</h3>
    <div class="candidates">${blocks
      .map(
        (b) => `<div class="${b.selected ? 'kept' : ''}">
      <strong>${b.positions.map((j) => j + 1).join('·')}${t('번', '')}</strong>${t('평균 키₁', 'Mean k₁')} ${fmt(b.meanKey)}
      <span>↓</span>${t(`점수 ${fmt(b.score)}`, `Score ${fmt(b.score)}`)}<b>${b.selected ? t('선택', 'Kept') : t('제외', 'Skipped')}</b></div>`,
      )
      .join('')}</div>
    <p>${t(`점수 = 질문 첫 성분 ${fmt(q[0])} × 키 첫 성분의 평균`, `Score = first query component ${fmt(q[0])} × mean first key component`)}</p>
    <div class="kept-tokens">${row.visible.map((v, j) => `<span class="${v ? '' : 'blocked'}">${v ? j + 1 : '-'}</span>`).join('')}</div>
    <p>${t('상위 두 블록까지 골라 해당 토큰에 softmax를 적용합니다.', 'Apply softmax to the tokens in up to two top-ranked blocks.')}</p></div>`
}

export function walkthrough(model, query, stage, focus, head) {
  if (stage === 0) return network(model, query, focus)
  const row = model.rows[query]
  const choose = `<div class="choose-row">${model.targets.map((w, i) => `<button data-query="${i}" aria-pressed="${query === i}">${w}</button>`).join('')}</div>`
  if (stage === 2 && (row.memory || row.blocks))
    return `<div class="diagram">${choose}${row.memory ? stateUpdate(row) : blockSelection(row)}</div>`
  if (stage === 1 && ['mha', 'gqa', 'mqa', 'msa', 'cla', 'csa2', 'mla'].includes(model.id))
    return headDiagram(model, head)
  if (stage === 3 && row.tiles) return tileDiagram(model, row)
  const state = stage === 2 && recurrent(model.id) && model.id !== 'infini'
  const numbers = stage === 2 ? row.scores : row.weights
  const peak = Math.max(0.001, ...numbers.filter((_, j) => row.visible[j]).map(Math.abs))
  const col = (
    j,
    content,
  ) => `<div style="--color:var(--c${j})" class="work-col ${j === focus ? 'focused' : ''} ${row.visible[j] ? '' : 'masked'}">
    <button class="token" data-key="${j}" aria-pressed="${j === focus}">${model.labels[j]}</button>${content}</div>`
  let title, body, hint
  if (stage === 1) {
    title = `${t('질문 Q = ', 'Query Q = ')}${vec(row.q)}`
    body = list
      .map((j) =>
        col(
          j,
          t('<small>키 K</small>', '<small>Key K</small>') +
            parts(model.keys[j]) +
            t('<small>값 V</small>', '<small>Value V</small>') +
            parts(model.values[j]),
        ),
      )
      .join('')
    hint = model.setup + t(' · 파란색은 양수, 분홍색은 음수입니다.', ' · Blue is positive, pink is negative.')
  } else if (state) {
    title = t('한 단어씩 기억을 갱신하고 읽기', 'Update and read memory one word at a time')
    body = list
      .map(
        (
          j,
        ) => `<div class="work-col ${j > query ? 'masked' : ''}"><button class="token ${j === query ? 'chosen' : ''}" data-query="${j}">${model.labels[j]}</button>
      <div class="state-box">S${j + 1}</div>${j > query ? `<small>${excluded()}</small><b>-</b>` : t('<small>읽은 값</small>', '<small>Read</small>') + parts(model.rows[j].output)}</div>`,
      )
      .join('')
    hint =
      row.trace +
      t(' · 각 위치의 질문으로 계산한 출력입니다.', ' · Each output uses the query at that position.')
  } else if (stage === 4) {
    title = t(`‘${model.targets[query]}’에 모인 정보`, `Contributions to “${model.targets[query]}”`)
    body = list
      .map((j) =>
        col(
          j,
          !row.visible[j]
            ? `<small>${excluded()}</small><b>-</b>`
            : `<small>${t(`값 × ${pairValue(model, row, j)}`, `V × ${pairValue(model, row, j)}`)}</small>${parts(model.values[j].map((v) => v * row.weights[j]))}`,
        ),
      )
      .join('')
    hint =
      (model.id === 'gated' ? t('가중합 × 게이트', 'Weighted sum × gate') : t('가중합', 'Weighted sum')) +
      ' → ' +
      vec(row.output)
  } else {
    title =
      stage === 2
        ? t('점수 계산', 'Scores')
        : model.coefficient
          ? t('기여 계수', 'Coefficient')
          : t('가중치 분포', 'Weight distribution')
    body = list
      .map((j) => {
        const x = numbers[j]
        const amount = row.visible[j] ? Math.abs(x) / peak : 0
        return col(
          j,
          `<div class="bar ${x < 0 ? 'negative' : ''}"><i style="height:${amount * 100}%"></i></div>
        <b>${pairValue(model, row, j, stage === 2)}</b>`,
        )
      })
      .join('')
    hint =
      stage === 2
        ? row.rule
        : row.trace ||
          t(
            '각 막대의 길이는 계수의 절댓값에 비례합니다.',
            'Bar length is proportional to the absolute coefficient.',
          )
  }
  return `<div class="diagram"><h3>${title}</h3>
    ${state ? '' : choose}
    <div class="work-grid">${body}</div><p>${state ? '' : maskLegend([row])}${hint}</p></div>`
}
