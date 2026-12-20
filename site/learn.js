import { t } from './language.js'
import { methods } from './catalog.js'
import { paperReference } from './paper-view.js'
import { icon } from './icons.js'
import { calculate, dot, fmt, kvCount, softmax, vec } from './math.js'
import { cacheBytes, changeVectors, combine, decode, joinHeads, maskTrial, tiledRow } from './experiments.js'

const layouts = ['mha', 'gqa', 'mqa']
export const topics = [
  {
    id: 'qkv', name: ['Q · K · V', 'Q · K · V'], methods: ['self'], view: vectors,
    question: ['Q, K, V 중 하나만 바꾸면 무엇이 달라질까요?', 'What changes if we edit only Q, K or V?'],
  },
  {
    id: 'scale', name: ['점수와 확률', 'Scaling'], methods: ['self'], view: scaling,
    question: ['소프트맥스 전에 왜 √dₖ로 나눌까요?', 'Why divide by √dₖ before softmax?'],
  },
  {
    id: 'mask', name: ['마스크', 'Masks'], methods: ['causal', 'self'], view: masks,
    question: ['인과 마스크와 패딩 마스크는 무엇을 가릴까요?', 'What do causal and padding masks hide?'],
  },
  {
    id: 'cross', name: ['교차 어텐션', 'Cross-attention'], methods: ['cross'], view: translation,
    question: ['번역문과 원문의 길이가 달라도 될까요?', 'Can the target and source have different lengths?'],
  },
  {
    id: 'heads', name: ['헤드 결합', 'Joining heads'], methods: layouts, view: heads,
    question: ['KV를 공유하면 헤드 출력도 같을까요? 네 출력을 어떻게 합칠까요?', 'Do shared keys and values give identical heads? How do we combine their outputs?'],
  },
  {
    id: 'cache', name: ['KV 캐시', 'KV cache'], methods: ['gqa', 'mha', 'mqa'], view: cache,
    question: ['이전 Q는 왜 캐시하지 않을까요? KV 캐시는 얼마나 클까요?', 'Why skip past queries? How large is the KV cache?'],
  },
  {
    id: 'cost', name: ['계산 비용', 'Efficiency'], methods: ['causal', 'flash', 'window', 'linear'], view: efficiency,
    question: ['FlashAttention, 슬라이딩 윈도우, 선형 어텐션은 각각 무엇을 줄일까요?', 'What do FlashAttention, sliding windows and linear attention save?'],
  },
  {
    id: 'signs', name: ['음수 계수', 'Signed weights'], methods: ['diff', 'gdn', 'linear', 'causal'], view: coefficients,
    question: ['음수도 가중치일까요? 한 행의 합은 항상 1일까요?', 'Can weights be negative? Must each row sum to one?'],
  },
  {
    id: 'combine', name: ['구조 조합', 'Composition'], methods: [...layouts, 'rope', 'window', 'flash'], view: composition,
    question: ['GQA, RoPE, 윈도우와 타일 계산을 한 층에 함께 쓸 수 있을까요?', 'Can one layer use GQA, RoPE, a local window and tiling together?'],
  },
]

export const topicsFor = (id) => topics.filter((topic) => topic.methods.includes(id))
export function initialTrial(topic, method, query, key) {
  const matched = topic.methods.includes(method)
  return {
    i: matched ? query : ['qkv', 'scale', 'mask', 'cross'].includes(topic.id) ? 2 : 5,
    key: matched ? key ?? 1 : 1,
    layout: matched && layouts.includes(method) ? layouts.indexOf(method) : 1,
    causal: 1, pad: 0, length: 1, component: 0, rope: 1, local: 1,
  }
}
const sum = (a) => a.reduce((total, x) => total + x, 0)
const formula = (text) => `<div class="trial-math">${text}</div>`
const note = (title, text) => `<h3>${title}</h3><p>${text}</p>`
const external = (url, label) => `<a href="${url}" target="_blank" rel="noopener">${label} ${icon('external', 13)}</a>`
const choices = (name, label, options, selected) =>
  `<div class="trial-options" role="group" aria-label="${label}"><strong>${label}</strong>${options.map((word, n) =>
    `<button data-trial="${name}" value="${n}" aria-pressed="${n === selected}">${word}</button>`).join('')}</div>`
const table = (caption, columns, rows) =>
  `<table class="trial-table"><caption>${caption}</caption>
    <thead><tr>${columns.map((label) => `<th scope="col">${label}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(([label, ...cells]) =>
      `<tr><th scope="row">${label}</th>${cells.map((x) => `<td>${x}</td>`).join('')}</tr>`).join('')}</tbody></table>`

// Use the same scale across all rows. A missing path differs from a zero coefficient.
function weightsTable(labels, rows, key, caption = t('행별 가중치', 'Weights by row')) {
  const columns = labels.map((label, j) => key === undefined ? label :
    `<button data-trial="key" value="${j}" aria-pressed="${j === key}">${label}</button>`)
  return table(caption, [t('조건', 'Case'), ...columns], rows.map(([title, row]) => [
    title + (row.output ? `<small>${vec(row.output)}</small>` : ''),
    ...labels.map((_, j) => {
      const w = row.weights?.[j]
      if (w === undefined || row.visible?.[j] === false) return '<span class="blocked">–</span>'
      const text = w && Math.abs(w) < 0.005 ? w.toFixed(3) : fmt(w)
      return `<span class="trial-weight" style="--ink:var(--c${w < 0 ? 4 : 1});--fill:${Math.abs(w) * 100}%">${text}</span>`
    }),
  ]))
}

function vectors({ model, i, key: j }) {
  const row = model.rows[i]
  const { query, key, value } = changeVectors(model, i, j)
  const name = model.labels[j]
  const delta = value.output.map((x, d) => x - row.output[d])
  return `<p>${t(
    '자기 어텐션에서는 같은 입력 X에 서로 다른 행렬을 곱해 질문 Q, 단서 K, 내용 V를 만듭니다. 질문 i와 각 단서 j를 비교해 가중치 aᵢⱼ를 정하고 그 비율로 V를 섞습니다. 열 이름을 눌러 K와 V의 위치를 고르세요.',
    'Self-attention projects the same input X into queries Q, keys K and values V. Matching query i against each key j sets the weights aᵢⱼ for mixing V. Select a column heading to change the key and value position.',
  )}</p>
  ${formula(`Q(${model.targets[i]}) = ${vec(row.q)} · K(${name}) = ${vec(model.keys[j])} · V(${name}) = ${vec(model.values[j])}`)}
  ${weightsTable(model.labels, [
    [t('기준', 'Original'), row],
    ['Q₁ + 1', query],
    ['K₁ + 1', key],
    ['V = 0', value],
  ], j, t('조건 아래는 출력 벡터 · 열은 각 토큰의 가중치', 'Output below each case · columns show token weights'))}
  ${note(t('점수를 바꾸는 두 방법', 'Two ways to change scores'), t(
    `각 행은 투영 후의 원래 벡터에서 다시 시작합니다. 아래첨자 1은 첫 성분입니다. Q₁에 1을 더하면 각 점수가 해당 K₁/√2만큼 변합니다. ‘${name}’의 K₁에만 1을 더하면 그 열의 점수만 Q₁/√2 ≈ ${fmt(row.q[0] / Math.SQRT2)}만큼 변하지만, 소프트맥스 분모를 공유해 다른 열의 가중치도 변합니다.`,
    `Each trial starts from the original projected vectors. Subscript 1 means the first component. Adding 1 to Q₁ shifts each score by its own K₁/√2. Adding 1 only to K₁ of “${name}” shifts just that score by Q₁/√2 ≈ ${fmt(row.q[0] / Math.SQRT2)}. The shared softmax denominator also changes the weights of the other keys.`,
  ))}
  ${note(t('가중치와 기여 벡터', 'Weight versus contribution'), t(
    `‘${name}’의 V만 영벡터로 바꾸면 가중치 ${fmt(row.weights[j])}는 그대로입니다. 가중합에서 그 항만 빠집니다. 큰 가중치만으로 최종 예측에 대한 인과적 중요도를 판단할 수 없습니다.`,
    `Zeroing only V for “${name}” leaves its weight at ${fmt(row.weights[j])}. Just its term drops out of the sum. A large weight alone cannot establish causal importance to the final prediction.`,
  ))}
  ${formula(`Δy = −aᵢⱼ vⱼ ≈ [${delta.map((v) => v.toFixed(4)).join(', ')}]`)}`
}

function scaling({ model, i, key: j }) {
  const row = model.rows[i]
  const raw = model.keys.map((k) => dot(row.q, k))
  const m = Math.max(...row.scores)
  const denom = sum(row.scores.map((x) => Math.exp(x - m)))
  return `<p>${t(
    '내적 값 사이의 차가 크면 확률이 한곳에 몰려 소프트맥스의 기울기가 작아질 수 있습니다. dₖ가 1보다 클 때 √dₖ로 나누면 순위는 유지하면서 점수 차를 줄입니다. 이 예제의 키는 두 성분입니다.',
    'Large gaps between dot products can concentrate probability on one key and leave tiny softmax gradients. Dividing by a positive √dₖ preserves the ranking and reduces the gaps for dₖ > 1. Here each key has two components.',
  )}</p>
  ${weightsTable(model.labels, [['q·k', { weights: softmax(raw) }], ['q·k / √2', { weights: row.weights }]], j,
    t('점수 행마다 소프트맥스를 적용한 결과 · 열 이름을 선택하세요', 'Softmax probabilities for each scoring rule · select a column'))}
  ${note(t('한 칸의 분모 따라가기', 'Trace the denominator'), t(
    `‘${model.targets[i]}’ → ‘${model.labels[j]}’의 내적은 ${fmt(raw[j])}입니다. √2로 나눈 점수 s에서 행 최댓값 m을 빼면 분자와 분모에 같은 인수가 곱해져 비율이 유지됩니다. 지수가 모두 0 이하가 되어 오버플로를 피합니다.`,
    `The dot product for “${model.targets[i]}” → “${model.labels[j]}” is ${fmt(raw[j])}. After dividing by √2, subtracting the row maximum m from every score s scales numerator and denominator equally. All exponents are nonpositive, avoiding overflow.`,
  ))}
  ${formula(`aᵢⱼ = exp(sᵢⱼ − m) / Σₖ exp(sᵢₖ − m) ≈ exp(${fmt(row.scores[j] - m)}) / ${fmt(denom)} ≈ ${row.weights[j].toFixed(4)}`)}
  ${note(t('제곱근이 나오는 가정', 'Why a square root?'), t(
    'Q와 K의 모든 성분이 서로 독립이고 평균 0, 분산 1이면 각 곱의 분산은 1입니다. dₖ개를 더한 내적의 분산은 dₖ이므로 표준편차 √dₖ로 나누면 분산이 1이 됩니다. 학습된 벡터가 이 가정을 항상 만족하는 것은 아닙니다. dₖ는 한 헤드의 키 차원이며 토큰 수와 무관합니다.',
    'If all components of Q and K are independent with mean zero and unit variance, each product has variance one. Summing dₖ products gives variance dₖ. Dividing by the standard deviation √dₖ gives variance one. Learned vectors need not satisfy these assumptions. dₖ counts components per key in one head, independent of sequence length.',
  ))}`
}

function masks({ model, i, causal, pad }) {
  const padding = pad * 2
  const { scores, weights, after } = maskTrial(model.rows[i], i, causal, padding)
  const labels = model.labels.map((word, j) => j < padding ? 'PAD' : word)
  const next = labels[i + 1]
  return `<p>${t(
    '인과 마스크는 질문보다 뒤의 열을 가립니다. 키 패딩 마스크는 모든 질문에서 자리 채우기용 열을 가립니다. 두 조건을 모두 통과한 위치만 소프트맥스 분모에 들어갑니다.',
    'A causal mask hides columns after the query. A key padding mask hides filler columns for every query. Only positions passing both tests enter the softmax denominator.',
  )}</p>
  ${choices('causal', t('참조 범위', 'Access'), [t('양방향', 'Bidirectional'), t('인과', 'Causal')], causal)}
  ${choices('pad', t('왼쪽 패딩', 'Left padding'), [t('없음', 'None'), t('앞 두 칸', 'First two slots')], pad)}
  ${table(t('같은 점수에서 가리는 시점만 바꾼 결과', 'Same scores, different masking order'), [t('단계', 'Step'), ...labels], [
    [t('원점수', 'Scores'), ...model.rows[i].scores.map(fmt)],
    [t('가린 점수', 'Masked'), ...scores.map(fmt)],
    [t('정규화', 'Softmax'), ...scores.map((_, j) => weights ? fmt(weights[j]) : '–')],
    [t('사후 제거', 'Zero after'), ...after.map(fmt)],
  ])}
  ${weights ? formula(t(`먼저 가린 행의 합 = 1 · 정규화 뒤에 0으로 바꾼 행의 합 ≈ ${sum(after).toFixed(4)}`,
    `Mask first · sum = 1. Zero after softmax · sum ≈ ${sum(after).toFixed(4)}`)) :
    formula(t('허용된 키가 없습니다. 분모가 0이므로 이 행의 소프트맥스는 정의되지 않습니다.', 'No eligible keys. The denominator is zero, so this row has no defined softmax.'))}
  ${note(t('왜 먼저 가릴까요?', 'Why mask first?'), t(
    '가린 점수를 −∞로 두면 exp(−∞) = 0이어서 해당 항은 분모에서도 빠집니다. 마지막 행처럼 전체 소프트맥스를 구한 뒤 일부만 0으로 만들면 그만큼 질량이 사라집니다. 남은 합이 양수일 때만 다시 나눌 수 있습니다. 여기서는 패딩의 효과만 보려고 앞 두 칸의 벡터는 두고 표시와 마스크만 바꿉니다.',
    'Setting a score to −∞ makes exp(−∞) = 0 and removes the term from the denominator. The last row zeroes excluded weights after full softmax and loses their mass. Renormalization is possible only if the remaining sum is positive. To isolate masking, we relabel the first two positions as padding without changing their vectors.',
  ))}
  ${i < padding ? note(t('선택한 질문도 PAD입니다', 'This query is also padding'), t(
    '키 열을 가려도 패딩 질문의 출력까지 자동으로 0이 되지는 않습니다. 이 예에서는 패딩 질문의 출력을 버립니다. 첫 두 위치에서 인과 마스크를 켜고 끄며 차이를 보세요.',
    'Masking key columns does not automatically zero the output of a padded query. We discard padded query outputs here. Toggle causality at one of the first two positions to see the difference.',
  )) : note(t('자기 자신을 봐도 되는 이유', 'Why keep the diagonal?'), t(
    `‘${labels[i]}’까지 입력했을 때 예측할 대상은 ${next ? `다음 토큰 ‘${next}’` : '예문 다음의 토큰'}입니다. 입력과 정답이 한 칸 어긋나 있으므로 현재 위치까지 허용해도 됩니다. 양방향으로 두면 뒤의 정답을 볼 수 있어 이 학습 목적에 맞지 않습니다.`,
    `For next-token prediction the input through “${labels[i]}” predicts ${next ? `“${next}”` : 'the token beyond the example'}. The target is shifted by one, so the current input is safe to read. Bidirectional access can reveal future targets and is unsuitable for this objective.`,
  ))}`
}

function translation({ model, i }) {
  const m = i + 1
  const n = model.labels.length
  const rows = model.rows.slice(0, m)
  return `<p>${t(
    '가능합니다. 디코더에서 만든 Q는 행 수를, 인코더에서 만든 K는 열 수를 정합니다. 위에서 번역문을 어디까지 읽었는지 바꿔 보세요. 원문의 K와 V는 그대로입니다.',
    'Yes. Decoder queries determine the number of rows and encoder keys determine the number of columns. Change the target prefix above. The source K and V stay fixed.',
  )}</p>
  ${formula(`Q Kᵀ · (${m} × 2)(2 × ${n}) → ${m} × ${n} <br>A V · (${m} × ${n})(${n} × 2) → ${m} × 2`)}
  ${weightsTable(model.labels, rows.map((row, k) => [model.targets[k], { weights: row.weights }]), undefined,
    t('A = softmax(QKᵀ/√2) · 번역문 ↓ 원문 →', 'A = softmax(QKᵀ/√2) · target ↓ source →'))}
  ${formula(`y(${model.targets[i]}) ≈ ${vec(rows[i].output)}`)}
  ${note(t('길이와 차원을 구분하세요', 'Length versus width'), t(
    '내적을 하려면 q와 k의 차원 dₖ가 같아야 합니다. 각 키에는 값 하나가 대응하므로 K와 V의 행 수가 같습니다. 값의 차원 dᵥ는 달라도 되며 출력 폭은 dᵥ입니다. 여기서는 dₖ = dᵥ = 2입니다.',
    'The dot product requires q and k to share width dₖ. Each key has a value, so K and V have the same number of rows. The value width dᵥ can differ and sets the output width. Here dₖ = dᵥ = 2.',
  ))}
  ${note(t('어느 쪽에 인과 마스크를 쓸까요?', 'Where does causality apply?'), t(
    '원문이 모두 주어진 번역에서는 디코더의 자기 어텐션이 미래 번역문을 가립니다. 교차 어텐션은 원문의 모든 유효 위치를 봅니다. 이 표는 미리 정한 디코더 벡터의 앞부분을 잘라 계산한 예시입니다. 실제 생성 과정이나 학습된 단어 정렬을 보여 주지는 않습니다.',
    'In translation with a complete source, decoder self-attention hides future target positions. Cross-attention can read the entire valid source. This table takes a prefix of fixed decoder vectors. It does not run generation or show learned word alignments.',
  ))}`
}

function heads({ model, i, sample, layout, component }) {
  const id = layouts[layout]
  const { heads, joined, matrix, output } = joinHeads(id, sample, i)
  const column = matrix.map((r) => r[component])
  return `<p>${t(
    '같은 KV를 봐도 Q가 다르면 가중치가 달라질 수 있습니다. 네 질문 헤드는 각각 인과 마스크와 소프트맥스를 적용합니다. 한 위치의 출력 네 개를 특징 축으로 이어 붙이고 Wᴼ를 곱합니다.',
    'Even with shared KV, different queries can produce different weights. Each of four query heads applies a causal mask and its own softmax. Concatenate the four outputs at one position along the feature axis and multiply by Wᴼ.',
  )}</p>
  ${choices('layout', t('KV 공유', 'Sharing'), layouts.map((name) => name.toUpperCase()), layout)}
  ${weightsTable(model.labels, heads.map((row, h) => [`Q${h + 1} → KV${row.kv + 1}`, row]), undefined,
    t('헤드별 출력과 가중치 · – 는 미래 위치', 'Head outputs and weights · – marks future positions'))}
  ${formula(`Concat · (4 × 2) → z = ${vec(joined)}<br> y = z Wᴼ · (1 × 8)(8 × 4) → 1 × 4`)}
  ${choices('component', t('출력 성분', 'Output'), output.map((x, d) => `y${d + 1} ≈ ${fmt(x)}`), component)}
  ${table(t(`선택한 Wᴼ의 ${component + 1}열과 각 헤드의 내적`, `Dot products with segments of column ${component + 1} of Wᴼ`),
    [t('헤드', 'Head'), 'z', 'Wᴼ', t('부분합', 'Subtotal')], heads.map((h, n) => {
      const pair = column.slice(2 * n, 2 * n + 2)
      return [n + 1, vec(h.output), vec(pair), fmt(dot(h.output, pair))]
    }))}
  ${formula(`y${component + 1} = Σᵣ zᵣ Wᴼ[r, ${component + 1}] ≈ ${output[component].toFixed(4)}`)}
  ${note(t('헤드 수와 출력 폭은 별개입니다', 'Head count and output width are distinct'), t(
    '두 성분씩 네 헤드를 이어 8차원을 만들고, 예제용 8×4 행렬로 입력 폭 4에 맞춥니다. 가중치는 직접 정했고 편향은 생략했습니다. 원 Transformer 기본형은 8개 헤드 × 64차원에서 512차원으로 투영합니다. 이 뒤의 잔차 연결, 정규화, 다음 토큰 확률 계산은 생략했습니다.',
    'Four two-component heads give eight features. Our hand-picked, bias-free 8×4 projection returns to input width four. The original base Transformer projects eight 64-dimensional heads to width 512. The residual connection, normalization and next-token probabilities are outside this calculation.',
  ))}`
}

function cache({ model, sample, i, length }) {
  const gqa = calculate('gqa', sample, 1)
  const step = decode(gqa, i)
  const n = i + 1
  const lengths = [1024, 4096, 32768]
  const tokens = lengths[length]
  return `<p>${t(
    '한 번에 한 토큰씩 생성할 때는 새 질문 한 행만 처리합니다. 같은 층에서 이전 토큰의 K와 V를 다시 읽고 현재 토큰의 k와 v를 추가합니다. 새 행의 식에는 과거 Q가 없습니다.',
    'Generating one token at a time requires a single new query row. At each layer we reuse past K and V and append the current k and v. Past queries do not enter the new row.',
  )}</p>
  ${table(t('GQA · 한 층에서 질문 헤드 2가 읽는 KV 1', 'GQA · query head 2 reads KV set 1 in one layer'),
    ['KV', ...model.labels], [
      [t('저장', 'Store'), ...model.labels.map((_, j) => j < i ? t('재사용', 'Reuse') : j === i ? t('추가', 'Add') : '–')],
      ['Q2', ...model.labels.map((_, j) => j === i ? t('현재', 'Now') : '–')],
      [t('가중치', 'Weight'), ...model.labels.map((_, j) => j <= i ? fmt(step.weights[j]) : '–')],
    ])}
  ${formula(`Q (1 × 2) · Kᵀ (2 × ${n}) → softmax(QKᵀ/√2) (1 × ${n})<br>${t('현재 행만', 'Single row')} ≈ ${vec(step.output)} · ${t('전체 인과 계산의 같은 행', 'Same row in full causal attention')} ≈ ${vec(gqa.rows[i].output)}`)}
  ${note(t('프리필과 디코딩', 'Prefill and decoding'), t(
    `프리필은 입력 구간을 한꺼번에 처리하고 각 층의 KV를 남깁니다. 디코딩에서 현재까지 ${n}개 토큰이면 질문 헤드 4개는 새 행에서 총 4 × ${n} = ${4 * n}개 점수를 구합니다. KV를 공유해도 질문 수는 같습니다. 위에서는 고정된 벡터에서 접두부만 꺼내 다시 계산했습니다.`,
    `Prefill processes the prompt together and keeps KV for each layer. With ${n} positions including the current one, four query heads compute 4 × ${n} = ${4 * n} scores for this decode step. Sharing KV preserves the query count. Above we recompute from just the prefix of the fixed vectors.`,
  ))}
  ${formula(t('한 문장의 KV 바이트 = 2(K와 V) × 층 수 × 토큰 수 × KV 헤드 수 × 헤드 폭 × 원소당 바이트',
    'KV bytes per sequence = 2 (K and V) × layers × tokens × KV heads × head width × bytes per element'))}
  ${choices('length', t('가상 모델 토큰 수', 'Hypothetical length'), lengths, length)}
  ${table(t('두 크기의 예시 · 모든 원소를 2바이트로 가정', 'Two scales · two bytes per element'),
    [t('구조', 'Layout'), t('KV 헤드', 'KV heads'), t(`실험 · ${n}토큰`, `Lab · ${n} tokens`), t(`가상 · ${tokens}토큰`, `Model · ${tokens} tokens`)],
    layouts.map((id, index) => {
      const g = [32, 8, 1][index]
      return [id.toUpperCase(), `${kvCount[id]} / ${g}`,
        cacheBytes(n, kvCount[id], 1, 2, 2) + ' B',
        cacheBytes(tokens, g, 32, 128, 2) / 1024 ** 2 + ' MiB',
      ]
    }))}
  <p>${t(
    'KV 헤드 수는 실험 / 가상 모델 순입니다. 실험은 1층·Q 4헤드·폭 2, 가상 모델은 32층·Q 32헤드·폭 128입니다. 1 MiB = 2²⁰ 바이트입니다. 모든 층이 전체 이력을 보관한다고 가정한 KV 데이터만 셉니다. 모델 가중치, 임시 버퍼, 빈 페이지, 메타데이터는 제외하며 실제 메모리 사용량이나 속도를 뜻하지 않습니다.',
    'KV counts are lab / hypothetical model. The lab has one layer, four query heads and width two. The hypothetical model has 32 layers, 32 query heads and width 128. One MiB is 2²⁰ bytes. Only the KV payload for full history at every layer is counted. We exclude model weights, workspace, unused pages and metadata. These are not measurements of total memory or speed.',
  )}</p>`
}

function efficiency({ sample, i }) {
  const causal = calculate('causal', sample)
  const tiles = tiledRow(causal.rows[i].scores, causal.values)
  const window = calculate('window', sample).rows[i]
  const linear = calculate('linear', sample).rows[i]
  const n = i + 1
  const local = window.visible.filter(Boolean).length
  return `<p>${t(
    '타일 계산은 메모리 이동을 줄이고, 윈도우는 직접 읽는 위치를 제한합니다. 여기서 선형 어텐션은 유사도 함수를 바꿔 누적 상태를 재사용합니다. 모두 같은 인과 조건과 Q·K·V를 씁니다.',
    'Tiling reduces memory traffic. A window restricts direct reads. Here linear attention changes the similarity function to reuse a running state. All four rows share causality and the same Q, K and V.',
  )}</p>
  ${table(t('현재 질문 한 개 · 마지막 열은 길이 N 전체의 연산량 차수', 'One query · last column gives work over a full sequence of length N'),
    [t('방식', 'Method'), t('현재 읽기', 'Read now'), t('출력', 'Output'), t('전체', 'Full pass')], [
      [t('기본', 'Dense'), `${n} KV`, vec(causal.rows[i].output), 'O(N²)'],
      [t('타일', 'Tiled'), tiles.map((tile) => tile.block.length).join(' + '), vec(tiles.at(-1).output), 'O(N²)'],
      [t('윈도우', 'Window'), `${local} KV`, vec(window.output), 'O(NW)'],
      [t('선형', 'Linear'), 'S, Z', vec(linear.output), 'O(N)'],
    ])}
  ${note(t('같은 가중합을 다른 순서로', 'Same weighted sum, different order'), t(
    '기본 FlashAttention의 온라인 소프트맥스를 따라 현재까지의 키를 두 개씩 묶습니다. 각 묶음에서 최댓값을 갱신하고 이전 지수합과 분자를 새 기준으로 보정합니다. 모든 허용 위치를 처리하므로 마지막 출력은 반올림 오차 범위에서 기본과 같습니다. 실제 GPU 커널을 실행하지 않습니다.',
    'Following the online softmax in dense FlashAttention, we tile eligible keys in pairs. Each tile updates the maximum and rescales the earlier exponential sum and numerator. Processing all eligible keys preserves the dense result up to rounding. This does not run a GPU kernel.',
  ))}
  ${formula(tiles.map((tile) => `[${tile.block.map((j) => causal.labels[j]).join(' · ')}] → ${vec(tile.output)}`).join(' → '))}
  ${note(t('계산 자체가 바뀌는 경우', 'When the operation changes'), t(
    '여기서 W는 현재를 포함한 최대 칸 수 3입니다. 네 번째 질문부터 오래된 위치가 빠지고 남은 점수를 다시 정규화합니다. 선형 예제는 φ(x) = ELU(x) + 1로 바꾼 뒤 S = Σ φ(k)vᵀ와 Z = Σ φ(k)를 누적해 φ(q)ᵀS / (φ(q)ᵀZ)를 읽습니다. 두 방식 모두 기본 소프트맥스와 일반적으로 결과가 다릅니다.',
    'W here counts up to three slots including the current one. Starting at position four the window drops earlier keys and renormalizes. The linear example uses φ(x) = ELU(x) + 1, accumulates S = Σ φ(k)vᵀ and Z = Σ φ(k), then reads φ(q)ᵀS / (φ(q)ᵀZ). Both generally differ from dense softmax.',
  ))}
  <p>${t(
    '차수는 헤드 수와 특징 차원을 고정한 어텐션 연산 기준입니다. 윈도우는 허용한 쌍만 계산하고 선형 방식은 누적 상태를 쓸 때의 비용입니다. 화면에서는 설명을 위해 기여도를 펼칩니다. KV 공유, 참조 범위, 타일 실행은 서로 다른 선택이므로 함께 적용할 수도 있습니다.',
    'Orders assume fixed head count and feature widths for attention alone, skipping excluded window pairs and using the recurrent linear state. The lab expands coefficients for inspection. KV sharing, access patterns and tiled execution are separate choices that can be combined.',
  )}</p>`
}

function coefficients({ model, sample, i }) {
  const cases = [['Softmax', 'causal'], ['Linear', 'linear'], ['Diff', 'diff'], ['GDN', 'gdn']]
  const rows = cases.map(([label, id]) => {
    const row = calculate(id, sample).rows[i]
    return [`${label}<small>Σ ${fmt(sum(row.weights))}</small>`, { weights: row.weights, visible: row.visible }]
  })
  return `<p>${t(
    '허용된 키가 있는 소프트맥스 행은 음수가 없고 합이 1입니다. 분포를 빼거나 기억에서 읽은 결과를 원래 V의 선형 결합으로 풀어 쓰면 음수도 나올 수 있습니다.',
    'Softmax over at least one eligible key gives nonnegative weights summing to one. Subtracting distributions or expanding a memory read as a linear combination of the original values can yield negative coefficients.',
  )}</p>
  ${weightsTable(model.labels, rows, undefined, t('Σ는 반올림 전 행의 합 · 분홍은 음수 · – 는 제외', 'Σ uses unrounded terms · pink is negative · – is excluded'))}
  ${note(t('정규화하는 두 방법', 'Two normalizations'), t(
    '첫 행은 exp(점수)를 지수합으로 나눕니다. 두 번째 행은 양수 특징의 내적 φ(q)ᵀφ(k)를 그 합으로 나눕니다. 둘 다 합은 1이지만 같은 분포일 필요는 없습니다.',
    'The first row divides exponentiated scores by their sum. The second divides positive feature similarities φ(q)ᵀφ(k) by their sum. Both sum to one, though the distributions can differ.',
  ))}
  ${note(t('분포의 차와 기억의 읽기', 'Subtracting distributions and reading memory'), t(
    'Diff는 두 소프트맥스 분포 A와 B에 대해 A − 0.8 B를 씁니다. 이 예제에서는 같은 K에 회전한 두 번째 Q를 사용합니다. 어떤 열에서 A보다 0.8 B가 크면 그 값의 기여를 뺍니다. 원 논문의 λ는 학습으로 정합니다.',
    'Diff uses A − 0.8 B for two softmax distributions. This example rotates the second query and reuses K. When 0.8 B exceeds A in a column, its value is subtracted. The paper learns λ.',
  ))}
  ${formula('Σⱼ (Aᵢⱼ − 0.8 Bᵢⱼ) = 1 − 0.8 = 0.2')}
  <p>${t(
    'GDN은 기억을 감쇠하고 현재 키로 읽은 예측과 실제 값의 차이를 기록합니다. 표에는 이 과정을 거친 읽기 결과를 이전 값과 현재 값의 계수로 펼쳤습니다. 이 계수는 확률이 아니며 0으로 반올림되어도 읽기 경로가 있을 수 있습니다.',
    'GDN decays its memory and writes a correction from the difference between the value and its prediction at the current key. We expand the resulting read into coefficients on past and present values. They are not probabilities. A path can exist even if its coefficient rounds to zero.',
  )}</p>`
}

function composition({ sample, i, layout, rope, local }) {
  const id = layouts[layout]
  const model = calculate(id, sample, 3)
  const row = combine(model, i, rope, local)
  const tiled = row.tiles.at(-1).output
  const error = Math.max(...tiled.map((x, d) => Math.abs(x - row.output[d])))
  return `<p>${t(
    '네 가지 선택이 서로 다른 단계를 바꿉니다. 질문 헤드 4번을 고정하고 한 번에 한 조건만 바꿔 보세요. 아래 첫 행은 같은 KV 구성에서 위치 회전 없이 현재와 과거 전체를 읽은 기준입니다.',
    'These choices affect different steps. Keep query head 4 fixed and change one setting at a time. The first row uses the same KV layout with full causal access and no position rotation.',
  )}</p>
  ${choices('layout', t('① KV 공유', '① KV layout'), layouts.map((name) => name.toUpperCase()), layout)}
  ${choices('rope', t('② 위치', '② Position'), [t('회전 없음', 'No rotation'), 'RoPE'], rope)}
  ${choices('local', t('③ 인과 범위', '③ Causal range'), [t('현재와 과거 전체', 'Full prefix'), t('최근 3칸', 'Last 3')], local)}
  ${formula(`Q4 → KV${model.kv + 1} · ${rope ? 'Rᵢ q · Rⱼ k' : 'q · k'} / √2 → ${t('허용된 키', 'Eligible keys')} × ${row.visible.filter(Boolean).length} → softmax → Σⱼ aᵢⱼ vⱼ`)}
  ${weightsTable(model.labels, [[t('기준', 'Baseline'), model.rows[i]], [t('조합', 'Combined'), row]], undefined,
    t('헤드 4의 출력과 가중치 · – 는 제외', 'Output and weights of head 4 · – is excluded'))}
  ${note(t('값이 바뀌는 지점', 'What changes the result?'), t(
    '공유 방식을 바꾸면 이 질문이 읽는 K와 V의 투영이 달라집니다. 이 예제의 RoPE는 0부터 센 위치 p에 따라 Q와 K만 0.5p 라디안 회전시킵니다. 내적에서 회전 효과는 두 위치의 차이에만 의존하므로 같은 위치의 점수는 유지됩니다. 윈도우를 좁히면 허용된 키만으로 다시 정규화합니다.',
    'Switching layouts changes the K and V projections read by this query. Our RoPE rotates only Q and K by 0.5p radians at zero-based position p. Only the relative rotation remains in the dot product, so the diagonal score is unchanged. A narrower window renormalizes over the remaining keys.',
  ))}
  ${note(t('④ 같은 조합을 두 칸씩 계산', '④ Tile the same combination in pairs'), t(
    '선택한 조합에서 허용된 토큰을 아래 순서로 누적합니다. 타일 경계는 정규화 범위를 나누지 않습니다. 마지막 줄은 두 출력 벡터에서 성분별 절대 오차 중 가장 큰 값입니다.',
    'Accumulate the eligible tokens in the order shown. All tiles share one normalization. The last line shows the largest absolute difference across the two output components.',
  ))}
  ${formula(row.tiles.map((tile) => `[${tile.block.map((j) => model.labels[j]).join(' · ')}] → ${vec(tile.output)}`).join('<br>') +
    `<br>max |y − y<sub>tile</sub>| ${error === 0 ? '= 0' : '≈ ' + error.toExponential(2)}`)}
  <p>${t('개별 시각화의 FlashAttention 예제는 전체 문장을 봅니다. 여기서는 선택한 인과 마스크로 범위를 맞춰 직접 계산과 비교합니다.',
    'The standalone FlashAttention lab reads the full sentence. Here both implementations use the selected causal mask for a like-for-like comparison.')}</p>`
}

export const lessonTitle = ['어텐션 기본 개념', 'Attention basics']

export function lessonPage(topic, samplePicker) {
  return `<div class="heading"><h1>${t(...lessonTitle)}</h1>${samplePicker}</div>
    <div class="lessons">${topics.map((item, index) =>
      `<a href="#learn/${item.id}" ${item === topic ? 'aria-current="page"' : ''} title="${t(...item.question)}">
        <span>0${index + 1}</span>${t(...item.name)}</a>`).join('')}</div>
    <section id="lesson" aria-labelledby="questionTitle"></section>`
}

export function lessonView(topic, sample, state) {
  const model = calculate(topic.id === 'cross' ? 'cross' : 'self', sample)
  const names = model.targets.map((word, j) => topic.id === 'mask' && state.pad && j < 2 ? 'PAD ' + (j + 1) : word)
  const label = topic.id === 'cross' ? t('번역문 끝', 'Target prefix ends at') :
    topic.id === 'cache' ? t('현재 토큰', 'Current token') : t('질문 위치', 'Query position')
  const related = topic.methods.map((id) => methods.find((m) => m.id === id))
  const papers = related.map((m) => external(paperReference(m).url, m.title))
  if (topic.id === 'qkv') papers.push(external('https://aclanthology.org/2020.emnlp-main.574/', 'Kobayashi et al. (2020)'))
  if (topic.id === 'cache') papers.push(external('https://arxiv.org/pdf/1911.02150v1#page=6', 'Shazeer (2019) · p. 6'))
  return `<h2 id="questionTitle">${t(...topic.question)}</h2>
    ${choices('i', label, names, state.i)}
    ${topic.view({ ...state, sample, model })}
    <p class="trial-scope">${t('직접 지정한 벡터로 계산한 예시입니다. 계산 후 표시할 때만 반올림합니다.',
      'These examples use hand-picked vectors. Numbers are rounded only for display.')}</p>
    <div class="presets"><strong>${t('단계별 계산', 'Step by step')}</strong>
      ${related.map((m) => `<a href="#${m.id}">${m.title} ${icon('arrow', 14)}</a>`).join('')}</div>
    <div class="trial-papers"><strong>${t('더 알아보기', 'Learn more')}</strong>${papers.join('')}</div>`
}
