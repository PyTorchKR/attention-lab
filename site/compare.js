import { architecture } from './architecture.js'
import { vec, kvCount } from './math.js'
import { matrix, pairValue, parts, walkthrough } from './visual.js'

export const compareSteps = ['구조', 'Q · K · V', '핵심 연산', '행렬', '출력']
export const qwenLayers = Array.from({ length: 40 }, (_, i) => (i % 4 === 3 ? 'qsa' : 'gdn'))

export function layerMap(source) {
  const names = { gdn: 'Gated DeltaNet', qsa: 'Qwen Sparse Attention' }
  return `<section class="layer-map" aria-label="Qwen4-35B-A3B 어텐션 배치">
    <div><strong>Qwen4-35B-A3B</strong><span class="gdn">GDN 30층</span><span class="qsa">QSA 10층</span>${source}</div>
    <div class="layer-strip">${qwenLayers
      .map((id, i) => {
        const label = `${i + 1}층 · ${names[id]}`
        return `<button data-layer="${i}" class="${id}" title="${label}" aria-label="${label} 연산 보기" aria-pressed="false">${i + 1}</button>`
      })
      .join('')}</div>
    <p><span id="layerLabel">층을 선택하면 해당 기법의 핵심 연산을 강조합니다.</span> 아래 계산은 여섯 토큰으로 줄인 예제입니다.</p>
  </section>`
}

function tokens(model, query, focus, output) {
  const row = model.rows[query]
  const header = output
    ? ['참조', model.coefficient ? '계수' : '가중치', '값 V', '기여 벡터']
    : ['위치', '질문 Q', '키 K', '값 V']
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
    ? `${model.id === 'gated' ? '기여 벡터 합 × 게이트' : '기여 벡터 합'} → ${vec(row.output)}`
    : '투영 결과 · 각 행렬 6 × 2'
  return `<div class="tensor-table"><h3>${title}</h3><div class="tensor-line">${header.map((h) => `<b>${h}</b>`).join('')}</div>${lines}
    <p>${output ? '각 값에 계수를 곱해 더합니다.' : model.setup} · 파랑은 양수, 분홍은 음수</p></div>`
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
    if (row.memory) return '정규화한 키로 예측한 값과 실제 값의 차이를 2×2 상태에 기록합니다.'
    if (row.blocks) return '인덱서로 블록을 고른 뒤, 선택된 토큰의 전체 키로 어텐션 점수를 다시 계산합니다.'
    return row.trace || row.rule
  }
  if (key !== null) {
    const value = row.visible[key] ? pairValue(model, row, key) : '참조 안 함'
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
    return '층과 토큰은 서로 다른 축입니다. 같은 번호가 가리키는 대상이 다릅니다.'
  if (left.targets.join(' ') !== right.targets.join(' '))
    return '질문의 원문이 서로 다릅니다. 같은 위치 번호를 기준으로 경로를 비교하세요.'
  if (stage === 0) {
    let changes = 0
    let equal = true
    left.rows.forEach((row, i) =>
      row.visible.forEach((visible, j) => {
        if (visible !== right.rows[i].visible[j]) changes++
        if (Math.abs(row.weights[j] - right.rows[i].weights[j]) > 1e-9) equal = false
      }),
    )
    if (changes) return `36개 위치 쌍 중 ${changes}쌍에서 참조 여부가 다릅니다.`
    if (kvCount[left.id] && kvCount[right.id] && kvCount[left.id] !== kvCount[right.id])
      return `참조 범위는 같습니다. 질문 헤드 4개가 A에서는 KV ${kvCount[left.id]}벌, B에서는 ${kvCount[right.id]}벌을 씁니다.`
    return equal
      ? '이 예제의 참조 범위와 계수가 같습니다. 구조와 연산 순서를 비교하세요.'
      : '참조 범위는 같지만 각 위치의 계수가 다릅니다.'
  }
  const a = left.rows[query],
    b = right.rows[query]
  if (stage === 4) return `${query + 1}번 출력 차이 · B − A = ${vec(b.output.map((v, i) => v - a.output[i]))}`
  if (key !== null) {
    const value = (m, r) => (r.visible[key] ? pairValue(m, r, key) : '참조 안 함')
    return `${query + 1} → ${key + 1}번 · A ${value(left, a)} / B ${value(right, b)}`
  }
  const both = a.visible.filter((v, j) => v && b.visible[j]).length
  return `${query + 1}번 질문의 참조 · 공통 ${both}곳 · A만 ${a.visible.filter(Boolean).length - both}곳 · B만 ${b.visible.filter(Boolean).length - both}곳`
}
