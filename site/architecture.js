import { t } from './language.js'
import { kvCount } from './math.js'

// Positions denote node centers in a 320 × 224 frame. Keep paths separate
// from shapes so arrowheads and the enlarged view share the same geometry.
const box = (x, y, w, label, role = '') =>
  `<g class="${role}"><rect x="${x - w / 2}" y="${y - 14}" width="${w}" height="28" rx="6"/>
  <text x="${x}" y="${y}">${label}</text></g>`
const wire = (d, dashed = false) => `<path d="${d}"${dashed ? ' stroke-dasharray="4 3"' : ''}/>`
const down = (x, from, to) => wire(`M${x} ${from + 14}V${to - 16}`)
const across = (x, y, end) => wire(`M${x} ${y}H${end - 2}`)
const input = (label) => ({ label, role: 'input' })
const memory = (label) => ({ label, role: 'memory' })
const keyOp = (label) => ({ label, role: 'key-op' })
const output = (label) => ({ label, role: 'output' })
const slots = (n, make) => Array.from({ length: n }, (_, i) => make(i))
const center = (n, i) => 160 + (i - (n - 1) / 2) * (300 / n)
const tier = (y, nodes) =>
  nodes
    .map((node, i) => box(center(nodes.length, i), y, 300 / nodes.length - 12, node.label ?? node, node.role))
    .join('')

// Each column is a parallel path. A wider node splits or joins the paths
// on the adjacent tier. Bypasses, feedback and device routes are drawn below.
function stack(...rows) {
  const gap = 184 / (rows.length - 1)
  let previous = 0
  return rows
    .map((row, i) => {
      const y = 20 + gap * i
      const nodes = Array.isArray(row) ? row : [row]
      const n = Math.max(previous, nodes.length)
      const links = i ? slots(n, (j) => down(center(n, j), y - gap, y)).join('') : ''
      previous = nodes.length
      return links + tier(y, nodes)
    })
    .join('')
}

function projections({ id, rows }) {
  const cross = ['cross', 'additive', 'luong'].includes(id)
  const source = cross
    ? box(60, 20, 88, t('디코더', 'Decoder'), 'input') +
      box(210, 20, 188, t('인코더 출력', 'Encoder output'), 'input')
    : box(160, 20, 288, t('같은 입력 X', 'Same input X'), 'input')
  const score = {
    additive: 'wᵀ tanh(Wq + Uk)',
    luong: t('내적  qᵀk', 'Dot product qᵀk'),
    causal: t('Q₃ Kᵀ / √d · 미래 차단', 'Q₃ Kᵀ / √d · mask future'),
  }[id]
  const mask =
    id === 'causal'
      ? keep(rows[2])
          .map(({ role, label }, j) => {
            const x = 30 + 32 * j
            const links = role === 'skip' ? '' : down(x, 112, 158) + down(x, 158, 204)
            return links + box(x, 158, 27, label, role)
          })
          .join('')
      : down(110, 112, 158) +
        box(110, 158, 188, t('softmax · 가중치', 'softmax · weights')) +
        down(110, 158, 204)
  return (
    source +
    tier(66, [input('Q'), memory('K'), memory('V')]) +
    [60, 160, 260].map((x) => down(x, 20, 66)).join('') +
    down(60, 66, 112) +
    down(160, 66, 112) +
    box(110, 112, 188, score ?? 'QKᵀ / √d', 'key-op') +
    mask +
    down(260, 66, 204) +
    box(
      160,
      204,
      288,
      id === 'causal'
        ? t('남은 점수에 softmax · V 가중합', 'softmax on visible scores · weighted V')
        : t('가중치 × V  ·  출력', 'Weights × V · output'),
      'output',
    )
  )
}

function heads(id) {
  const count = kvCount[id]
  const groups = slots(count, (i) => memory('KV ' + (i + 1)))
  const lanes = slots(4, (i) => {
    const x = center(4, i)
    return (
      box(x - 14, 76, 36, 'Q' + (i + 1), 'input') +
      down(x - 14, 76, 136) +
      down(x + 14, 20, 136) +
      box(x, 136, 64, t('헤드 ', 'Head ') + (i + 1), 'key-op') +
      down(x, 136, 204)
    )
  })
  return (
    tier(20, groups) +
    lanes.join('') +
    box(160, 204, 288, t('헤드 연결 · 출력 투영', 'Concatenate heads · project output'), 'output')
  )
}

const keep = (row) => row.visible.map((v, j) => (v ? memory(j + 1) : { label: '-', role: 'skip' }))
const fixed = {
  window: [6, ['최근 3칸 · 창 이동', 'Last 3 · sliding window']],
  global: [4, ['전역 1번 + 좌우 한 칸', 'Global 1 + one on each side']],
  stride: [6, ['최근 2칸 + 세 칸 간격', 'Last 2 + stride of 3']],
  bigbird: [5, ['전역 1번 + 이웃 + 표본 3번', 'Global 1 + neighbors + sample 3']],
  dilated: [6, ['최근 2칸 + 두 칸 간격', 'Last 2 + stride of 2']],
  sinks: [6, ['시작 토큰 1번 + 최근 2칸', 'First token + last 2']],
}
const selectors = {
  lsh: [
    ['공유 Q · K', 'Shared Q and K'],
    ['같은 해시 버킷', 'Same hash bucket'],
  ],
  routing: [
    ['Q · K와 각 중심 간 거리', 'Distances from Q and K to centroids'],
    ['가장 가까운 중심이 같은 키', 'Keys with the same nearest centroid'],
  ],
  moba: [
    ['블록별 평균 키', 'Mean key per block'],
    ['과거 상위 1블록 + 현재 블록', 'Top past block + current block'],
  ],
  dsa: [
    ['축소 인덱서', 'Small indexer'],
    ['토큰 점수 상위 3개', 'Top 3 tokens by score'],
  ],
  msa: [
    ['KV 그룹별 대표 Q', 'One query per KV group'],
    ['그룹별 상위 2블록', 'Top 2 blocks per group'],
  ],
  qsa: [
    ['미세 블록 압축', 'Compress micro-blocks'],
    ['첫 성분 점수 상위 2블록', 'Top 2 blocks by first component'],
  ],
  lsa: [
    ['키 부호로 군집화', 'Cluster by key sign'],
    ['최상위 군집 안에서 키 2개', '2 keys in the top cluster'],
  ],
  xattn: [
    ['역대각선 표본', 'Sample the antidiagonal'],
    ['점수 합 상위 2블록', 'Top 2 blocks by score sum'],
  ],
  h2o: [
    ['모든 질문의 가중치 누적', 'Sum weights across queries'],
    ['누적 상위 1칸 + 최근 2칸', 'Top cumulative weight + last 2'],
  ],
  snapkv: [
    ['관찰 창의 가중치 합산', 'Sum weights in observation window'],
    ['관찰 창 상위 1칸 + 최근 2칸', 'Top observed weight + last 2'],
  ],
  quest: [
    ['페이지별 최솟값 · 최댓값', 'Min and max per page'],
    ['내적 상한 상위 2페이지', 'Top 2 pages by dot product bound'],
  ],
  minference: [
    ['헤드별 패턴 선택', 'Pick a pattern per head'],
    ['기둥 1칸 + 최근 2칸', 'One column + last 2'],
  ],
}

function selection(model) {
  const { id, rows } = model
  const [query, rule] = fixed[id] ?? [6, selectors[id][1]]
  const blocks = ['moba', 'qsa', 'xattn', 'quest'].includes(id)
  const source =
    {
      h2o: slots(6, (i) => input('Q' + (i + 1))),
      snapkv: [input(t('질문 Q5', 'Query Q5')), input(t('질문 Q6', 'Query Q6'))],
      minference: [input(t('기둥 + 창', 'Column + window')), input(t('시작 + 창', 'Start + window'))],
      routing: [memory(t('중심 (1, 0)', 'Center (1, 0)')), memory(t('중심 (0, 1)', 'Center (0, 1)'))],
      msa: [
        input(t('헤드 1', 'Head 1')),
        input(t('헤드 2', 'Head 2')),
        memory(t('공유 KV 1', 'Shared KV 1')),
      ],
    }[id] ?? (blocks ? ['KV 1·2', 'KV 3·4', 'KV 5·6'].map(memory) : slots(6, (i) => memory(i + 1)))
  const selected = keep(rows[query - 1])
  const paths = selected
    .map((node, j) => {
      const x = center(6, j)
      return node.role === 'skip' ? '' : down(x, 112, 158) + down(x, 158, 204)
    })
    .join('')
  const first = fixed[id]
    ? input(t('질문 Q', 'Query Q') + query + t(' · 위치 마스크', ' · position mask'))
    : input(t(...selectors[id][0]))
  return (
    tier(20, source) +
    source.map((_, i) => down(center(source.length, i), 20, 66)).join('') +
    tier(66, [first]) +
    down(160, 66, 112) +
    tier(112, [keyOp(t(...rule))]) +
    paths +
    tier(158, selected) +
    tier(204, [output('Q' + query + t(' · 선택한 값의 가중합', ' · weighted sum of selected values'))])
  )
}

// Parallel reads use independent score normalizations before they merge.
function branches(sources, operations, reads, merge) {
  return stack(sources.map(memory), operations.map(keyOp), reads, output(merge))
}

function updateState(id) {
  const gates = id === 'gdn' ? [t('헤드 전체 × α → D', 'Whole head × α → D')] : ['× g₁ → D₁', '× g₂ → D₂']
  const decay = gates
    .map((label, i) => {
      const x = gates.length === 1 ? 112 : 62 + 100 * i
      return down(x, 20, 66) + box(x, 66, gates.length === 1 ? 188 : 90, label, 'key-op') + down(x, 66, 112)
    })
    .join('')
  return (
    box(112, 20, 190, t('이전 상태 Sₜ₋₁', 'Previous state Sₜ₋₁'), 'memory') +
    decay +
    box(260, 66, 88, 'kₜ · vₜ', 'input') +
    down(260, 66, 112) +
    box(
      160,
      112,
      288,
      id === 'gla'
        ? t('외적 누적  D + kₜ vₜᵀ', 'Outer product  D + kₜ vₜᵀ')
        : t('오차 수정  D + β kₜ (vₜ − Dᵀkₜ)ᵀ', 'Correct error  D + β kₜ (vₜ − Dᵀkₜ)ᵀ'),
      'key-op',
    ) +
    down(112, 112, 158) +
    box(112, 158, 190, t('갱신한 상태 Sₜ', 'Updated state Sₜ'), 'memory') +
    wire('M17 158H6V20H15', true) +
    box(260, 158, 88, t('질문 qₜ', 'Query qₜ'), 'input') +
    down(260, 158, 204) +
    down(112, 158, 204) +
    tier(204, [output(t('qₜᵀ Sₜ  ·  상태 읽기', 'qₜᵀ Sₜ · read state'))])
  )
}

function adjustScore(position, change, operation) {
  return stack(
    [input('Q · K'), input(position)],
    [t('내용 점수', 'Content score'), keyOp(change)],
    operation,
    output(t('softmax · V 가중합', 'softmax · weighted sum of V')),
  )
}

function distanceBias(bucket) {
  const plot = bucket ? 'M179 60H199V68H219V76H259V92H291' : 'M179 60L291 100'
  return (
    tier(20, [
      input('Q · K'),
      input(bucket ? t('거리 |i − j|', 'Distance |i − j|') : t('과거 거리 i − j', 'Distance i − j')),
    ]) +
    down(85, 20, 80) +
    box(85, 80, 138, t('내용 점수', 'Content score')) +
    down(85, 80, 148) +
    wire('M235 34V49') +
    `<g><path class="axis" d="M174 50V108H296" fill="none"/>
    <path class="bias" d="${plot}"/></g>` +
    wire('M235 108V132') +
    tier(148, [
      keyOp(
        bucket
          ? t('내용 점수 + 구간마다 같은 편향', 'Content score + bucket bias')
          : t('내용 점수 − 헤드별 기울기 × 거리', 'Content score − head slope × distance'),
      ),
    ]) +
    down(160, 148, 204) +
    tier(204, [output(t('softmax · V 가중합', 'softmax · weighted sum of V'))])
  )
}

function rotateVectors() {
  const rotors = [85, 235]
    .map((x, i) => {
      const end = i ? 'l-16 -14' : 'l16 -14'
      return (
        down(x, 20, 72) +
        `<g transform="translate(${x} 82)">
      <circle r="26" class="rotation"/><path class="axis" d="M-22 0H22 M0 22V-22"/>
      <path d="M0 0${end}" class="vector"/><circle r="3" class="pivot"/></g>` +
        down(x, 96, 144)
      )
    })
    .join('')
  return (
    tier(20, [input(t('Q · 위치 i', 'Q · position i')), memory(t('K · 위치 j', 'K · position j'))]) +
    rotors +
    tier(144, [keyOp(t('위치별 회전 · 각도 차이 (j − i)θ', 'Rotate by position · offset (j − i)θ'))]) +
    down(160, 144, 204) +
    tier(204, [output(t('회전한 Q와 K의 내적 → 가중합', 'Rotated dot product → weighted sum'))])
  )
}

function tiled(id) {
  if (id === 'paged')
    return stack(
      [t('블록 1', 'Block 1'), t('블록 2', 'Block 2'), t('블록 3', 'Block 3')].map(input),
      keyOp(t('페이지 표로 주소 변환', 'Map addresses via page table')),
      [4, 1, 7].map((n) => memory(t('페이지 ', 'Page ') + n)),
      output(t('논리 순서로 KV 읽기 · 가중합', 'Read KV in logical order · weighted sum')),
    )
  if (id === 'ring')
    return (
      tier(48, [t('장치 C', 'Device C'), t('장치 B', 'Device B'), t('장치 A', 'Device A')].map(memory)) +
      across(104, 48, 116) +
      across(204, 48, 216) +
      wire('M260 34V20Q260 12 252 12H68Q60 12 60 20V32', true) +
      [60, 160, 260].map((x) => down(x, 48, 100) + down(x, 100, 152)).join('') +
      tier(100, [t('고정 Qc', 'Fixed Qc'), t('고정 Qb', 'Fixed Qb'), t('고정 Qa', 'Fixed Qa')].map(input)) +
      box(
        160,
        152,
        288,
        t('KV 순환 · 장치마다 도착한 블록 누적', 'Rotate KV · accumulate on each device'),
        'key-op',
      ) +
      down(160, 152, 204) +
      box(160, 204, 288, t('한 바퀴 후 전체 출력', 'Full output after one rotation'), 'output')
    )
  return (
    tier(20, [input(t('질문 Q는 유지 · KV는 한 타일씩', 'Hold Q fixed · stream KV tiles'))]) +
    slots(3, (i) => {
      const y = 66 + 46 * i
      return (
        box(60, y, 88, t('KV 타일 ', 'KV tile ') + (i + 1), 'memory') +
        across(104, y, 124) +
        down(214, y - 46, y) +
        box(
          214,
          y,
          180,
          [
            t('부분 최댓값 · 분모 · 합', 'Tile max · divisor · sum'),
            t('이전 값 재조정 후 누적', 'Rescale and accumulate'),
            t('다시 재조정 후 누적', 'Rescale and add again'),
          ][i],
          'key-op',
        )
      )
    }).join('') +
    down(214, 158, 204) +
    tier(204, [output(t('누적 가중합 ÷ 누적 분모', 'Running sum ÷ running denominator'))])
  )
}

function layout(model) {
  const { id } = model
  if (fixed[id] || selectors[id]) return selection(model)
  switch (id) {
    case 'self':
    case 'cross':
    case 'causal':
    case 'additive':
    case 'luong':
      return projections(model)
    case 'mha':
    case 'mqa':
    case 'gqa':
      return heads(id)
    case 'prefix':
      return stack(
        [input(t('입력 1~3', 'Input 1–3')), input(t('생성 4~6', 'Generate 4–6'))],
        [keyOp(t('서로 양방향', 'Bidirectional')), keyOp(t('현재와 과거', 'Past and present'))],
        ['Q2 → 1·2·3', 'Q5 → 1·2·3·4·5'],
        output(t('같은 모델로 문맥 이해와 생성', 'Understand and generate in one model')),
      )
    case 'mla':
      return (
        box(160, 20, 288, t('입력 X', 'Input X'), 'input') +
        down(60, 20, 158) +
        box(60, 158, 88, 'Qₕ', 'input') +
        down(210, 20, 66) +
        box(210, 66, 188, t('저랭크 압축', 'Low-rank compression'), 'key-op') +
        down(210, 66, 112) +
        box(210, 112, 188, t('공유 잠재 벡터 c', 'Shared latent vector c'), 'memory') +
        [160, 260]
          .map(
            (x, i) =>
              down(x, 112, 158) +
              box(x, 158, 88, i ? t('Vₕ 복원', 'Recover Vₕ') : t('Kₕ 복원', 'Recover Kₕ'), 'memory'),
          )
          .join('') +
        [60, 160, 260].map((x) => down(x, 158, 204)).join('') +
        tier(204, [output(t('헤드별 어텐션', 'Attention per head'))])
      )
    case 'cla':
      return (
        tier(20, [memory(t('첫 층에서 만든 KV 한 벌', 'One KV set from the first layer'))]) +
        slots(4, (i) => {
          const x = center(4, i)
          return (
            down(x + 14, 20, 128) +
            box(x - 14, 72, 36, 'Q' + (i + 1), 'input') +
            down(x - 14, 72, 128) +
            box(x, 128, 64, t('층 ', 'Layer ') + (i + 1), 'key-op') +
            down(x, 128, 196) +
            box(x, 196, 64, t('출력 ', 'Out ') + (i + 1), 'output')
          )
        }).join('')
      )
    case 'tpa':
      return stack(
        input(t('토큰 x', 'Token x')),
        [memory(t('헤드별 계수 aₕ', 'Head factor aₕ')), memory(t('공통 방향 b', 'Shared direction b'))],
        keyOp(t('텐서곱  aₕ × b', 'Tensor product aₕ × b')),
        ['KV₁', 'KV₂', 'KV₃', 'KV₄'],
        output(t('각 Q와 결합 · 헤드별 출력', 'Combine with each Q · head outputs')),
      )
    case 'cca':
      return stack(
        [input(t('직전 위치', 'Previous position')), input(t('현재 위치', 'Current position'))],
        [t('0.3 × 이전 성분', '0.3 × previous'), t('0.7 × 현재 성분', '0.7 × current')],
        keyOp(t('이웃 합성곱 · 차원 축소', 'Local convolution · reduce dimension')),
        [input('Q′'), memory('K′'), memory('V′')],
        output(t('압축 공간에서 내적 · 가중합', 'Score and sum in compressed space')),
      )
    case 'kvshare':
      return stack(
        input(t('키 투영', 'Key projection')),
        memory(t('정규화한 V 한 벌 저장', 'Store one set of normalized V')),
        [keyOp(t('배율 적용 · 회전', 'Scale and rotate')), t('그대로 사용', 'Use directly')],
        [t('키 K', 'Key K'), t('값 V', 'Value V')],
        output(t('Q로 조회 · V 가중합', 'Look up with Q · weighted sum of V')),
      )
    case 'alternating':
      return stack(
        input(t('입력', 'Input')),
        keyOp(t('1층 · 지역 창  5·6', 'Layer 1 · local window 5·6')),
        memory(t('2층 · 전체 과거  1~6', 'Layer 2 · full history 1–6')),
        keyOp(t('3층 · 지역 창  5·6', 'Layer 3 · local window 5·6')),
        output(t('4층 · 전체 과거  1~6', 'Layer 4 · full history 1–6')),
      )
    case 'duo':
      return stack(
        input(t('질문 Q6', 'Query Q6')),
        [keyOp(t('스트리밍 헤드', 'Streaming head')), keyOp(t('검색 헤드', 'Retrieval head'))],
        [memory(t('시작 + 창  1·5·6', 'Start + window 1·5·6')), memory(t('전체 KV  1~6', 'All KV 1–6'))],
        output(t('헤드 출력 결합', 'Combine head outputs')),
      )
    case 'shift':
      return stack(
        input(t('두 칸씩 묶은 KV', 'Group KV into pairs')),
        ['12  |  34  |  56', '1  |  23  |  45  |  6'],
        [keyOp(t('원래 경계', 'Original bounds')), keyOp(t('한 칸 이동', 'Shift by one'))],
        [memory('Q5 → 5'), memory('Q5 → 4·5')],
        output(t('이웃 구간 정보 결합', 'Combine neighboring segments')),
      )
    case 'landmark':
      return stack(
        [t('표지 1·2', 'Marker 1·2'), t('표지 3·4', 'Marker 3·4'), t('표지 5·6', 'Marker 5·6')].map(memory),
        keyOp(t('Q와 표지 비교 · 블록별 비중', 'Score markers with Q · block weights')),
        [t('블록 1 내부', 'In block 1'), t('블록 2 내부', 'In block 2'), t('블록 3 내부', 'In block 3')],
        output(t('블록 비중 × 내부 가중합', 'Block weight × sum within block')),
      )
    case 'nsa':
      return branches(
        [t('전체 KV', 'All KV'), t('상위 블록', 'Top blocks'), t('최근 창', 'Window')],
        [t('압축', 'Compress'), t('선택', 'Select'), t('지역', 'Local')],
        ['× 0.2', '× 0.5', '× 0.3'],
        t('세 경로의 출력을 더함', 'Sum the three outputs'),
      )
    case 'csa2':
      return stack(
        [memory(t('과거 KV 1·2', 'Past KV 1·2')), memory(t('과거 KV 3·4', 'Past KV 3·4'))],
        keyOp(t('두 칸씩 압축 · 층간 공유', 'Pool pairs · share across layers')),
        [input(t('첫 층 Q', 'First layer Q')), input(t('다음 층 Q', 'Next layer Q'))],
        [t('요약 1개 + 최근 창', '1 summary + window'), t('요약 1개 + 최근 창', '1 summary + window')],
        [output(t('첫 층 가중합', 'First layer sum')), output(t('다음 층 가중합', 'Next layer sum'))],
      )
    case 'csa':
    case 'hca': {
      const dense = id === 'hca'
      const past = keep(model.rows[5])
        .slice(0, 4)
        .map((n) => n.label)
        .join(' ')
      return stack(
        [memory(t('과거 KV  1~4', 'Past KV 1–4')), memory(t('최근 KV  5·6', 'Recent KV 5·6'))],
        [
          keyOp(dense ? t('세 칸씩 압축', 'Pool triples') : t('두 칸씩 압축', 'Pool pairs')),
          t('원본 유지', 'Keep intact'),
        ],
        [
          dense ? t('모든 요약 조회', 'Read all summaries') : t('Q로 요약 1개 선택', 'Q picks 1 summary'),
          t('지역 창', 'Local window'),
        ],
        [memory(past), memory('5   6')],
        output(t('요약과 최근 값으로 가중합', 'Weight summaries and recent values')),
      )
    }
    case 'nca':
      return stack(
        input(t('블록별 키 중요도', 'Key importance within each block')),
        [keyOp(t('상위 기준 토큰', 'Top anchors')), t('나머지 토큰', 'Other tokens')],
        [memory(t('원본 유지', 'Keep intact')), memory(t('묶음별 평균', 'Group means'))],
        output(t('비균일하게 압축한 KV 조회', 'Read nonuniformly compressed KV')),
      )
    case 'linear':
    case 'performer':
      return (
        tier(20, [input(t('질문 Q', 'Query Q')), memory(t('키 K', 'Key K')), memory(t('값 V', 'Value V'))]) +
        down(60, 20, 66) +
        down(160, 20, 66) +
        down(260, 20, 112) +
        box(
          110,
          66,
          188,
          id === 'performer' ? t('φ · 직교 투영 후 지수', 'φ · exp of orthogonal proj.') : 'φ · ELU + 1',
          'key-op',
        ) +
        down(60, 66, 158) +
        box(60, 158, 88, 'φ(q)', 'input') +
        down(160, 66, 112) +
        box(210, 112, 188, t('φ(k)와 v로 누적', 'Accumulate φ(k) and v'), 'key-op') +
        down(160, 112, 158) +
        down(260, 112, 158) +
        box(160, 158, 88, 'Σ φ(k)vᵀ', 'memory') +
        box(260, 158, 88, 'Σ φ(k)', 'memory') +
        [60, 160, 260].map((x) => down(x, 158, 204)).join('') +
        tier(204, [output(t('질문으로 상태 읽기 · 분모로 정규화', 'Read with query · normalize by key sum'))])
      )
    case 'retention':
      return stack(
        memory(t('이전 상태 · 헤드별 감쇠', 'Previous state · decay per head')),
        ['× 0.55', '× 0.70', '× 0.85', '× 0.96'].map(keyOp),
        t('새 키와 값의 외적 추가', 'Add the new key-value outer product'),
        output(t('서로 다른 시간 범위에서 읽기', 'Read across different time scales')),
      )
    case 'lightning':
      return branches(
        [t('직전 타일 상태', 'Prior tile state'), t('현재 타일 Q·K·V', 'Tile Q·K·V')],
        [t('감쇠 후 전달', 'Decay and pass on'), t('타일 안 병렬 계산', 'Parallel tile work')],
        [t('과거 기여', 'Past signal'), t('현재 기여', 'Current signal')],
        t('두 기여를 더하고 상태 전달', 'Add both signals and pass on state'),
      )
    case 'delta':
      return stack(
        [memory(t('이전 상태 S', 'Previous state S')), input(t('키 kₜ', 'Key kₜ'))],
        t('예측값  Sᵀ kₜ', 'Prediction Sᵀ kₜ'),
        keyOp(t('오차 e = vₜ − 예측값', 'Error e = vₜ − prediction')),
        memory('S + β kₜ eᵀ'),
        output(t('질문 qₜ로 수정한 상태 읽기', 'Read updated state with qₜ')),
      )
    case 'gla':
    case 'gdn':
    case 'kda':
      return updateState(id)
    case 'product':
      return stack(
        memory(t('감쇠한 기억', 'Decayed memory')),
        keyOp(t('첫 키 k₁로 오차 수정', 'Correct error with first key k₁')),
        memory(t('중간 상태 D₁', 'Intermediate state D₁')),
        keyOp(t('둘째 키 k₂로 오차 수정', 'Correct error with second key k₂')),
        output(t('질문으로 최종 상태 D₂ 읽기', 'Read final state D₂ with query')),
      )
    case 'gdn2':
      return stack(
        [memory(t('감쇠한 상태 D', 'Decayed state D')), input(t('현재 값 vₜ', 'New value vₜ'))],
        [keyOp(t('지우기 게이트 b', 'Erase gate b')), keyOp(t('쓰기 게이트 w', 'Write gate w'))],
        [t('기존 예측 빼기', 'Subtract prediction'), t('새 값 더하기', 'Add new value')],
        output(t('수정된 기억에서 qₜ로 읽기', 'Read updated memory with qₜ')),
      )
    case 'sda':
      return stack(
        memory(t('키 채널을 그룹으로 분할', 'Group key channels')),
        [keyOp(t('1·2번 × 0.60', '1·2 × 0.60')), keyOp(t('3·4번 × 0.92', '3·4 × 0.92'))],
        t('감쇠한 기억의 예측 오차 계산', 'Prediction error of decayed memory'),
        memory(t('델타 규칙으로 기억 수정', 'Correct memory with the delta rule')),
        output(t('네 채널에 걸쳐 읽기', 'Read across four channels')),
      )
    case 'infini':
      return branches(
        [t('이전 구간', 'Prior segment'), t('현재 구간', 'Current segment')],
        [t('선형 기억 조회', 'Read linear memory'), t('지역 softmax', 'Local softmax')],
        ['× 0.4', '× 0.6'],
        t('장기 기억과 현재 출력 결합', 'Mix long-term memory and local output'),
      )
    case 'xl':
      return stack(
        [memory(t('이전 구간 상태', 'Prior state')), input(t('현재 구간', 'Current segment'))],
        [t('기울기 차단', 'Stop gradient'), t('현재까지 유지', 'Keep through now')],
        keyOp(t('구간 연결 · 상대 거리 반영', 'Join segments · add relative distance')),
        output(t('경계를 넘어 이전 구간 참조', 'Read across the segment boundary')),
      )
    case 'compressive':
      return stack(
        [
          memory(t('오래된 1·2', 'Old 1·2')),
          memory(t('오래된 3·4', 'Old 3·4')),
          memory(t('최근 5·6', 'Recent 5·6')),
        ],
        [keyOp(t('요약 1', 'Summary 1')), keyOp(t('요약 2', 'Summary 2')), t('원본 유지', 'Keep intact')],
        t('두 기억을 하나의 KV로 연결', 'Join both memories into one KV set'),
        output(t('현재 질문으로 조회', 'Read with current query')),
      )
    case 'knn':
      return branches(
        [t('외부 기억', 'External memory'), t('최근 두 칸', 'Last two tokens')],
        [t('Q와 가까운 키 1개', 'Nearest key to Q'), t('지역 어텐션', 'Local attention')],
        ['× 0.4', '× 0.6'],
        t('검색 결과와 최근 출력 결합', 'Mix retrieval and local output'),
      )
    case 'loglinear':
      return stack(
        input(t('Q6에서 거리에 따라 분할', 'Group by distance from Q6')),
        ['1·2·3', '4·5', '6'].map(memory),
        [t('먼 기억', 'Distant'), t('중간 기억', 'Midrange'), t('현재 기억', 'Current')],
        keyOp(t('구간별 읽기 게이트', 'Read gate per segment')),
        output(t('여러 크기의 기억을 가중합', 'Weight memories of different sizes')),
      )
    case 'sdm':
      return stack(
        input(t('키 kₜ의 주소', 'Address of key kₜ')),
        keyOp(t('첫 성분의 부호로 분기', 'Branch on sign of first component')),
        [memory(t('양수 쪽 기억', 'Positive bank')), memory(t('음수 쪽 기억', 'Negative bank'))],
        t('선택한 주소만 오차 수정', 'Correct only the selected address'),
        output(t('qₜ와 같은 주소의 기억 읽기', 'Read memory at the address of qₜ')),
      )
    case 'relative':
      return adjustScore(
        t('상대 거리 j − i', 'Offset j − i'),
        t('상대 위치 벡터 r', 'Relative vector r'),
        t('내용 점수 + Q와 r의 내적', 'Content score + dot product of Q and r'),
      )
    case 'disentangled':
      return stack(
        [
          input(t('내용 ↔ 내용', 'Word↔word')),
          input(t('내용 ↔ 위치', 'Word↔pos')),
          input(t('위치 ↔ 내용', 'Pos↔word')),
        ],
        ['Qᵀ K', 'Qᵀ r', 'r′ᵀ K'],
        keyOp(t('세 점수의 합', 'Sum all three scores')),
        output(t('softmax · V 가중합', 'softmax · weighted sum of V')),
      )
    case 'rope':
      return rotateVectors()
    case 'bucket':
    case 'alibi':
      return distanceBias(id === 'bucket')
    case 'qknorm':
      return stack(
        [input('Q'), memory('K')],
        [keyOp('Q / ‖Q‖'), keyOp('K / ‖K‖')],
        t('단위 벡터 내적 × 학습 배율', 'Unit vector dot product × learned scale'),
        output(t('softmax · V 가중합', 'softmax · weighted sum of V')),
      )
    case 'fox':
      return adjustScore(
        t('지나온 위치들', 'Past positions'),
        t('log 망각 게이트 합', 'Σ log forget gates'),
        t('내용 점수 + 누적 망각 항', 'Content score + cumulative log gate'),
      )
    case 'topk':
      return stack(
        input(t('여섯 점수', 'Six scores')),
        keyOp(t('상위 두 위치 선택', 'Select the two highest positions')),
        t('두 점수에 softmax', 'Softmax over two scores'),
        output(t('선택한 두 값의 가중합', 'Weighted sum of two values')),
      )
    case 'sparsemax':
    case 'entmax':
      return stack(
        input(id === 'sparsemax' ? 's' : 's / 2'),
        keyOp(t('합이 1이 되는 문턱값 t 찾기', 'Find t so weights sum to one')),
        id === 'sparsemax' ? 'max(s - t, 0)' : 'max(s / 2 - t, 0)^2',
        output(t('V 가중합', 'Weighted sum of V')),
      )
    case 'sigmoid':
      return stack(
        input('QKᵀ / √d − log n'),
        [t('점수 1', 'Score 1'), t('점수 2', 'Score 2'), '…', t('점수 n', 'Score n')],
        ['σ', 'σ', '…', 'σ'].map(keyOp),
        output(t('독립적인 계수로 V 가중합', 'Weight V with independent coefficients')),
      )
    case 'diff':
      return stack(
        [input('Q₁ · K₁'), input('Q₂ · K₂')],
        ['softmax A', 'softmax B'],
        keyOp(t('차분  A − λB', 'Difference A − λB')),
        output(t('부호가 있는 계수 × V', 'Signed coefficients × V')),
      )
    case 'gated':
      return stack(
        input(t('입력 X', 'Input X')),
        [memory('Q · K · V'), t('게이트 투영', 'Gate projection')],
        [t('어텐션 출력', 'Attention output'), keyOp(t('시그모이드 σ', 'Sigmoid σ'))],
        output(t('출력 ⊙ 게이트', 'Output ⊙ gate')),
      )
    case 'sinklogit':
      return stack(
        [input(t('토큰 점수', 'Token scores')), keyOp(t('학습된 싱크 점수', 'Learned sink score'))],
        t('함께 softmax', 'Joint softmax'),
        [memory(t('토큰 비중 × V', 'Token weights × V')), t('싱크 비중 × 0', 'Sink weight × 0')],
        output(t('일부 비중을 남긴 가중합', 'Weighted sum with unused mass')),
      )
    case 'talking':
      return stack(
        [input(t('헤드 A 점수', 'Head A scores')), input(t('헤드 B 점수', 'Head B scores'))],
        keyOp(t('헤드 간 점수 혼합', 'Mix scores across heads')),
        ['softmax A', 'softmax B'],
        keyOp(t('헤드 간 가중치 혼합', 'Mix weights across heads')),
        output(t('헤드별 V 가중합', 'Weighted sum of V per head')),
      )
    case 'moh':
      return (
        tier(20, [input(t('토큰별 라우터 · 질문 Q6', 'Per-token router · query Q6'))]) +
        tier(80, [
          memory(t('공통 1', 'Shared 1')),
          { label: t('제외 2', 'Skip 2'), role: 'skip' },
          { label: t('제외 3', 'Skip 3'), role: 'skip' },
          keyOp(t('선택 4', 'Pick 4')),
        ]) +
        [0, 3]
          .map((i) => {
            const x = center(4, i)
            return down(x, 20, 80) + down(x, 80, 142) + box(x, 142, 63, '× 0.5') + down(x, 142, 204)
          })
          .join('') +
        tier(204, [output(t('활성 헤드 1과 4의 가중합', 'Weighted sum of active heads 1 and 4'))])
      )
    case 'attnres':
      return stack(
        [t('층 1', 'Layer 1'), t('층 2', 'Layer 2'), '…', t('층 6', 'Layer 6')].map(memory),
        t('같은 위치의 층별 상태 정규화', 'Normalize layer states at one position'),
        keyOp(t('층 7의 질문 · 깊이 축 softmax', 'Layer 7 query · softmax across depth')),
        output(t('이전 층 출력을 가중합', 'Weighted sum of earlier layer outputs')),
      )
    case 'linformer':
      return stack(
        [memory(t('키 K · 6칸', '6 keys K')), memory(t('값 V · 6칸', '6 values V'))],
        [keyOp(t('투영 E', 'Projection E')), keyOp(t('투영 F', 'Projection F'))],
        [t('대표 키 2개', '2 projected keys'), t('대표 값 2개', '2 projected values')],
        output(t('Q가 두 대표 위치를 조회', 'Q reads two projected positions')),
      )
    case 'nystrom':
      return stack(
        [input(t('질문 Q', 'Query Q')), memory(t('키 K', 'Key K'))],
        keyOp(t('구간별 대표점 Q̃ · K̃', 'Segment landmarks Q̃ and K̃')),
        [t('A · Q와 K̃', 'A · Q and K̃'), t('B · Q̃와 K̃', 'B · Q̃ and K̃'), t('C · Q̃와 K', 'C · Q̃ and K')],
        output(t('A × B⁺ × C × V  ·  근사 출력', 'A × B⁺ × C × V · approximate output')),
      )
    case 'flash':
    case 'paged':
    case 'ring':
      return tiled(id)
    case 'kivi':
      return stack(
        [memory(t('과거 K', 'Past K')), memory(t('과거 V', 'Past V')), memory(t('최근 KV', 'Recent KV'))],
        [keyOp(t('채널별', 'By channel')), keyOp(t('토큰별', 'By token')), t('유지', 'Keep')],
        [t('2비트', '2 bits'), t('2비트', '2 bits'), t('원래 정밀도', 'Original')],
        output(t('복원한 KV와 최근 KV 조회', 'Read restored and recent KV')),
      )
    case 'sage':
      return stack(
        [input('Q'), memory('K')],
        [t('질문 유지', 'Keep query'), keyOp(t('키 평균 빼기', 'Subtract key mean'))],
        [t('Q 양자화', 'Quantize Q'), t('K 양자화', 'Quantize K')],
        t('낮은 정밀도로 내적', 'Low-precision dot product'),
        output(t('softmax · V 가중합', 'softmax · weighted sum of V')),
      )
    case 'async':
      return stack(
        input(t('시점 t · 질문 전송', 'Step t · send query')),
        [keyOp(t('긴 KV 캐시 조회', 'Read long KV cache')), t('후속 층 실행', 'Run later layers')],
        [memory(t('결과 대기열', 'Result queue')), t('다음 시점으로', 'Next step')],
        output(t('시점 t + 1 · 이전 결과 사용', 'Step t + 1 · use previous result')),
      )
  }
}

export function architecture(method, model, prefix = method.id) {
  const body = layout(model)
  if (!body) throw new Error('Missing attention diagram: ' + method.id)
  return `<svg class="architecture" viewBox="0 0 320 224" role="img" aria-labelledby="${prefix}-title ${prefix}-desc">
    <title id="${prefix}-title">${method.title} ${t('구조도', 'diagram')}</title><desc id="${prefix}-desc">${method.detail}</desc>
    <defs><marker id="${prefix}-arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
      <path d="M0 0L5 3L0 6Z" fill="var(--muted)"/></marker></defs>
    <g class="routes" marker-end="url(#${prefix}-arrow)">${body}</g>
  </svg>`
}
