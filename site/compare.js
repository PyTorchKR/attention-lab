import { t } from './language.js'
import { architecture } from './architecture.js'
import { vec, kvCount } from './math.js'
import { matrix, pairValue, parts, walkthrough } from './visual.js'

export const compareSteps = () => [
  t('구조', 'Structure'),
  'Q · K · V',
  t('핵심 연산', 'Operation'),
  t('행렬', 'Matrix'),
  t('출력', 'Output'),
]
export const qwenLayers = Array.from({ length: 40 }, (_, i) => (i % 4 === 3 ? 'qsa' : 'gdn'))

export function layerMap(source) {
  const names = { gdn: 'Gated DeltaNet', qsa: 'Qwen Sparse Attention' }
  return `<section class="layer-map" aria-label="${t('Qwen4-35B-A3B 어텐션 배치', 'Qwen4-35B-A3B attention layers')}">
    <div><strong>Qwen4-35B-A3B</strong><span class="gdn">${t('GDN 30층', '30 GDN layers')}</span><span class="qsa">${t('QSA 10층', '10 QSA layers')}</span>${source}</div>
    <div class="layer-strip">${qwenLayers
      .map((id, i) => {
        const label = `${t(`${i + 1}층`, `Layer ${i + 1}`)} · ${names[id]}`
        return `<button data-layer="${i}" class="${id}" title="${label}" aria-label="${t(`${label} 연산 보기`, `Show operation for ${label}`)}" aria-pressed="false">${i + 1}</button>`
      })
      .join('')}</div>
    <p><span id="layerLabel">${t('층을 선택하면 해당 기법의 핵심 연산을 강조합니다.', 'Select a layer to highlight its operation.')}</span> ${t('아래 계산은 여섯 토큰으로 줄인 예제입니다.', 'This example uses six tokens.')}</p>
  </section>`
}

function tokens(model, query, focus, output) {
  const row = model.rows[query]
  const header = output
    ? [
        t('참조', 'Key'),
        model.coefficient ? t('계수', 'Coeff.') : t('가중치', 'Weight'),
        t('값 V', 'Value V'),
        t('기여 벡터', 'Contribution'),
      ]
    : [t('위치', 'Position'), t('질문 Q', 'Query Q'), t('키 K', 'Key K'), t('값 V', 'Value V')]
  const lines = model.labels
    .map((word, j) => {
      const values = output
        ? `<span>${pairValue(model, row, j)}</span>${parts(model.values[j])}${row.visible[j] ? parts(model.values[j].map((v) => v * row.weights[j])) : '<span class="blocked">-</span>'}`
        : parts(model.queries[j]) + parts(model.keys[j]) + parts(model.values[j])
      return `<button class="tensor-line" ${output ? `data-pair="${query},${j}"` : `data-query="${j}"`}
       aria-pressed="${j === (output ? focus : query)}"><span>${output ? word : j + 1}</span>${values}</button>`
    })
    .join('')
  const title = output
    ? `${model.id === 'gated' ? t('기여 벡터 합 × 게이트', 'Sum of contributions × gate') : t('기여 벡터 합', 'Sum of contributions')} → ${vec(row.output)}`
    : t('투영 결과 · 각 행렬 6 × 2', 'Projections · 6 × 2 each')
  return `<div class="tensor-table"><h3>${title}</h3><div class="tensor-line">${header.map((h) => `<b>${h}</b>`).join('')}</div>${lines}
    <p>${output ? t('각 값에 계수를 곱해 더합니다.', 'Multiply each value by its coefficient and sum.') : model.setup} · ${t('파랑은 양수, 분홍은 음수', 'Blue is positive, pink is negative')}</p></div>`
}

export function compareFigure(m, model, side, stage, query, key, head) {
  const row = model.rows[query]
  switch (stage) {
    case 0:
      return architecture(m, model, 'side' + side)
    case 1:
    case 4:
      return tokens(model, query, key, stage === 4)
    case 2: {
      const heads = kvCount[m.id] || ['cla', 'csa2', 'mla'].includes(m.id)
      return walkthrough(model, query, row.tiles ? 3 : heads ? 1 : 2, key, head)
    }
    case 3:
      return matrix(model, query, stage, key, true)
  }
}

export function compareNote(m, model, stage, query, key) {
  const row = model.rows[query]
  if (stage === 0) return m.detail
  if (stage === 1) return model.note
  if (stage === 2) {
    if (row.memory)
      return t(
        '정규화한 키로 예측한 값과 실제 값의 차이를 2×2 상태에 기록합니다.',
        'The 2×2 state stores a correction based on the difference between the value predicted by the normalized key and the actual value.',
      )
    if (row.blocks)
      return t(
        '인덱서로 블록을 고른 뒤, 선택된 토큰의 전체 키로 어텐션 점수를 다시 계산합니다.',
        'The indexer selects blocks. Attention then scores their tokens again using the full keys.',
      )
    return row.trace || row.rule
  }
  if (key !== null) {
    const value = row.visible[key] ? pairValue(model, row, key) : t('참조 안 함', 'Excluded')
    return `${model.targets[query]} → ${model.labels[key]} · ${value}`
  }
  if (stage === 3) return row.trace || row.rule
  return m.limit
}

export function pairedMask(models, query, qwen) {
  return models
    .map((model, i) => {
      const cells = model.rows[query].visible
        .map((seen, j) => `<span class="${seen ? '' : 'blocked'}">${seen ? j + 1 : '-'}</span>`)
        .join('')
      return `<div class="${qwen ? model.id : ''}"><b>${i ? 'B' : 'A'}</b>${cells}</div>`
    })
    .join('')
}

// Compare reachability separately from the numbers. A small or cancelling
// contribution is still a reachable path, even when displayed as zero.
export function contrast([left, right], stage, query, key) {
  if ((left.id === 'attnres') !== (right.id === 'attnres'))
    return t(
      '층과 토큰은 서로 다른 축입니다. 같은 번호가 가리키는 대상이 다릅니다.',
      'These axes represent layers and tokens. The same index refers to different things.',
    )
  if (left.targets.join(' ') !== right.targets.join(' '))
    return t(
      '질문의 원문이 서로 다릅니다. 같은 위치 번호를 기준으로 경로를 비교하세요.',
      'The queries come from different sentences. Compare paths at the same position.',
    )
  if (stage === 0) {
    let changes = 0
    let equal = true
    left.rows.forEach((row, i) =>
      row.visible.forEach((visible, j) => {
        if (visible !== right.rows[i].visible[j]) changes++
        if (Math.abs(row.weights[j] - right.rows[i].weights[j]) > 1e-9) equal = false
      }),
    )
    if (changes)
      return t(
        `36개 위치 쌍 중 ${changes}쌍에서 참조 여부가 다릅니다.`,
        `Access differs for ${changes} of 36 position pairs.`,
      )
    if (kvCount[left.id] && kvCount[right.id] && kvCount[left.id] !== kvCount[right.id])
      return t(
        `참조 범위는 같습니다. 질문 헤드 4개가 A에서는 KV ${kvCount[left.id]}벌, B에서는 ${kvCount[right.id]}벌을 씁니다.`,
        `Same positions and 4 query heads. KV sets · A ${kvCount[left.id]} / B ${kvCount[right.id]}`,
      )
    return equal
      ? t(
          '이 예제의 참조 범위와 계수가 같습니다. 구조와 연산 순서를 비교하세요.',
          'Both methods use the same positions and coefficients here. Compare their structure and order of operations.',
        )
      : t(
          '참조 범위는 같지만 각 위치의 계수가 다릅니다.',
          'Both methods read the same positions with different coefficients.',
        )
  }
  const a = left.rows[query],
    b = right.rows[query]
  if (stage === 4)
    return `${t(`${query + 1}번 출력 차이`, `Output difference at ${query + 1}`)} · B − A = ${vec(b.output.map((v, i) => v - a.output[i]))}`
  if (key !== null) {
    const value = (m, r) => (r.visible[key] ? pairValue(m, r, key) : t('참조 안 함', 'Excluded'))
    return `${query + 1} → ${key + 1}${t('번', '')} · A ${value(left, a)} / B ${value(right, b)}`
  }
  const both = a.visible.filter((v, j) => v && b.visible[j]).length
  const onlyA = a.visible.filter(Boolean).length - both
  const onlyB = b.visible.filter(Boolean).length - both
  return t(
    `${query + 1}번 질문의 참조 · 공통 ${both}곳 · A만 ${onlyA}곳 · B만 ${onlyB}곳`,
    `Query ${query + 1} · Shared ${both} · A only ${onlyA} · B only ${onlyB}`,
  )
}
