import { t } from './language.js'
import { icon } from './icons.js'
import { fmt, round, vec } from './math.js'

// Three 6 × 2 results, visited in row-major order.
const names = ['Q', 'K', 'V']
export const cellCount = names.length * 12
export function cellIndex(name, query, key, col) {
  return names.indexOf(name) * 12 + (name === 'Q' ? query : key) * 2 + col
}
export function cellAddress(index) {
  return { name: names[Math.floor(index / 12)], row: Math.floor((index % 12) / 2), col: index % 2 }
}

const number = (x) => String(round(x, 5))

export function products({ input, weights }, row, col) {
  let sum = 0
  return input[row].map((x, k) => {
    const w = weights[k][col]
    const product = x * w
    sum += product
    return { x, w, product, sum }
  })
}

// For these examples, the linear projection Z is only part of the calculation.
function afterProjection(model, name, row, col) {
  const { id, head } = model
  const z = model.projections[name].result
  const value = z[row][col]
  if (id === 'cca')
    return col === 1
      ? '0'
      : `0.7 × ${number(value)} + 0.3 × ${number(z[Math.max(0, row - 1)][1])}`
  if (id === 'tpa')
    return `${number(value)} × (1 + 0.2 × ${head} × ${number(model.source[row][name === 'K' ? 0 : 3])})`
  if (id === 'sage') {
    const mean = name === 'K' ? z.reduce((s, v) => s + v[col], 0) / z.length : 0
    return `round((${number(value)} − ${number(mean)}) × 50) / 50`
  }
  if (id === 'kivi') {
    if (row >= 4) return `Z[${row}, ${col}]`
    const group = name === 'K' ? z.slice(0, 4).map((v) => v[col]) : z[row]
    const min = Math.min(...group)
    const step = (Math.max(...group) - min) / 3
    return `${number(min)} + ${number(step)} × round((${number(value)} − ${number(min)}) / ${number(step)})`
  }
  if (id === 'attnres' || (id === 'kvshare' && name === 'V'))
    return `${number(value)} / ‖${vec(z[row])}‖`
  const v = id === 'kvshare' && name === 'K' ? '1.3 × ' + vec(model.values[row]) : vec(z[row])
  return `${t('회전', 'Rotate')}(${v}, ${row * 0.5} rad)[${col}]`
}

function weightNote(model, name, row, col, k, symbol) {
  const { input, weights, base, angle } = model.projections[name]
  if (model.id === 'attnres' && name === 'Q')
    return t('층별로 [1, 0.3]을 회전합니다.', 'Rotate [1, 0.3] for each layer.') +
      ` P[${row}] = [cos(${row * 0.5}), sin(${row * 0.5})]`
  if (k === null)
    return t(
      '같은 색의 두 수를 곱해 모두 더합니다. W의 칸을 누르면 그 가중치의 학습 예시가 나옵니다.',
      'Multiply matching colors, then add the products. Select a cell in W to see how that weight could be learned.',
    )
  const w = weights[k][col]
  const [a, b] = base[k]
  const formula = col === 0
    ? `${a} × cos(${angle}) − ${b} × sin(${angle})`
    : `${a} × sin(${angle}) + ${b} × cos(${angle})`
  return `${t('입력', 'Input')}[${row}, ${k}] = ${number(input[row][k])} · ${symbol}[${k}, ${col}] = ${angle ? formula + ' ≈ ' : ''}${number(w)}`
}

// One illustrative SGD update, isolated from the attention forward pass.
function trainingStep({ input, weights, result }, row, col, k, w) {
  const x = input[row][k]
  const z = result[row][col]
  const old = weights[k][col]
  const error = z - 1
  const gradient = x * error
  return `<section class="training">
    <h3>${w}[${k}, ${col}] · ${t('한 번의 학습 예시', 'One training step')}</h3>
    <p>${t(
      '선택한 투영값 z 하나의 목표를 1로 둔 예시입니다. 손실은 L = (z − 1)² / 2, 학습률은 0.1입니다. 이 갱신은 위 계산에 적용하지 않습니다.',
      'For this example only, the selected projection z has target 1, loss L = (z − 1)² / 2 and learning rate 0.1. The calculation above keeps its original weights.',
    )}</p>
    <ol>
      <li>${t('오차', 'Error')}<b>${number(z)} − 1 ≈ ${number(error)}</b></li>
      <li>${t('기울기', 'Gradient')} ∂L/∂W<b>${number(x)} × ${number(error)} ≈ ${number(gradient)}</b></li>
      <li>${t('새 가중치', 'New weight')}<b>${number(old)} − 0.1 × ${number(gradient)} ≈ ${number(old - 0.1 * gradient)}</b></li>
    </ol>
  </section>`
}

export function projectionView(model, index, factor, query, key, playing) {
  const { name, row, col } = cellAddress(index)
  const { input, weights, result } = model.projections[name]
  const vectors = { Q: model.queries, K: model.keys, V: model.values }
  const final = vectors[name]
  const labels = name === 'Q' ? model.targets : model.labels
  const layerQuery = model.id === 'attnres' && name === 'Q'
  const cross = model.source !== model.inputs
  const x = layerQuery ? 'P' : cross && name !== 'Q' ? 'Y' : 'X'
  const shared = names.filter((n) => model.projections[n] === model.projections[name]).join('')
  const w = layerQuery ? 'R' : `W<sub>${shared}</sub>`
  const y = result === final ? name : 'Z'
  const start = index - row * 2 - col
  const title = { Q: t('질문', 'Query'), K: t('키', 'Key'), V: t('값', 'Value') }
  const choices = names.map((n) => {
    const i = n === 'Q' ? query : key
    const token = n === 'Q' ? model.targets[i] : model.labels[i]
    return `<button data-cell="${cellIndex(n, query, key, col)}" aria-pressed="${n === name}">
      <span>${n} · ${title[n]}</span><b>${token}</b><span>${vec(vectors[n][i])}</span></button>`
  }).join('')
  const control = (n, symbol, label) =>
    `<button class="icon" data-cell="${n}" title="${label}" aria-label="${label}" ${n < 0 || n >= cellCount ? 'disabled' : ''}>${icon(symbol, 16)}</button>`
  const grid = (symbol, description, values, tokens, role) => {
    const cells = values.map((line, i) => {
      const label = tokens ? `<span class="${i === row ? 'active' : ''}">${labels[i]}</span>` : ''
      return label + line.map((v, j) => {
        const r = role === 'w' ? row : i
        const c = role === 'x' ? col : j
        const k = role === 'x' ? j : role === 'w' ? i : null
        const lit = r === row && c === col
        const selected = lit && (k === null || k === factor)
        const text = `${tokens ? labels[i] + ' · ' : ''}${symbol.replace(/<\/?sub>/g, '')}[${i}, ${j}] ≈ ${number(v)}`
        return `<button data-cell="${start + r * 2 + c}" ${k === null ? '' : `data-factor="${k}"`}
          aria-pressed="${selected}" aria-label="${text}" title="${text}"
          ${lit ? `style="--term:var(--c${k ?? 5})"` : ''}>${fmt(v)}</button>`
      }).join('')
    }).join('')
    return `<div class="operand ${role}"><h3><b>${symbol}</b> ${description} <small>${values.length} × ${values[0].length}</small></h3>
      <div class="numbers" style="grid-template-columns:${tokens ? '1.3fr ' : ''}repeat(${values[0].length}, minmax(0, 1fr))">${cells}</div></div>`
  }
  const terms = products(model.projections[name], row, col).map(({ x, w, product, sum }, k) =>
    `<button data-cell="${index}" data-factor="${k}" aria-pressed="${k === factor}" style="--term:var(--c${k})">
      <span>${number(x)} × ${number(w)}</span><b>= ${number(product)}</b>
      <small>${t('누적합', 'Sum')} ${number(sum)}</small></button>`,
  ).join('')
  return `<div class="projection">
    <div class="view-header">
      <h2 class="view-title" id="projectionTitle">${icon('layers')}X → QKV</h2>
      <div class="cell-controls">
        <span>${index + 1} / ${cellCount}</span>
        ${control(0, 'reset', t('첫 칸으로', 'First cell'))}
        ${control(index - 1, 'prev', t('이전 칸', 'Previous cell'))}
        <button id="playCells">${icon(playing ? 'pause' : 'play', 15)}${playing ? t('일시 정지', 'Pause cells') : t('칸별 재생', 'Play cells')}</button>
        ${control(index + 1, 'next', t('다음 칸', 'Next cell'))}
      </div>
    </div>
    <div class="seg">${choices}</div>
    <div class="multiplication">
      ${grid(x, cross ? (name === 'Q' ? t('디코더', 'Decoder') : t('인코더', 'Encoder')) : layerQuery ? t('위치', 'Position') : t('입력', 'Input'), input, true, 'x')}
      <strong>×</strong>${grid(w, layerQuery ? t('회전', 'Rotation') : t('가중치', 'Weights'), weights, false, 'w')}
      <strong>=</strong>${grid(y, y === 'Z' ? t('투영', 'Projection') : title[name], result, true, 'y')}
    </div>
    <div class="cell-math">
      <h3 aria-live="polite">${labels[row]} · ${y}[${row}, ${col}] = ${x}[${row}, :] · ${w}[:, ${col}] ≈ ${number(result[row][col])}</h3>
      <p>${weightNote(model, name, row, col, factor, w)}</p>
      <div class="terms">${terms}</div>
      ${result === final ? '' : `<p class="transform">${name}[${row}, ${col}] = ${afterProjection(model, name, row, col)} ≈ ${number(final[row][col])}</p>`}
      ${factor !== null && !layerQuery ? trainingStep(model.projections[name], row, col, factor, w) : ''}
    </div>
    <p>${t(
      '토큰 벡터와 가중치는 예제용입니다. 실제 모델은 학습 중 W를 갱신하고 추론할 때 모든 토큰에 같은 W를 씁니다. 표시는 반올림합니다.',
      'These vectors and weights are illustrative. Models update W during training and reuse it across tokens at inference. Displayed numbers are rounded.',
    )}</p>
  </div>`
}
