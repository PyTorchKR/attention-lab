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
    ? box(60, 20, 88, '디코더', 'input') + box(210, 20, 188, '인코더 출력', 'input')
    : box(160, 20, 288, '같은 입력 X', 'input')
  const score = { additive: 'wᵀ tanh(Wq + Uk)', luong: '내적  qᵀk', causal: 'Q₃ Kᵀ / √d · 미래 차단' }[id]
  const mask =
    id === 'causal'
      ? keep(rows[2])
          .map(({ role, label }, j) => {
            const x = 30 + 32 * j
            const links = role === 'skip' ? '' : down(x, 112, 158) + down(x, 158, 204)
            return links + box(x, 158, 27, label, role)
          })
          .join('')
      : down(110, 112, 158) + box(110, 158, 188, 'softmax · 가중치') + down(110, 158, 204)
  return (
    source +
    tier(66, [input('Q'), memory('K'), memory('V')]) +
    [60, 160, 260].map((x) => down(x, 20, 66)).join('') +
    down(60, 66, 112) +
    down(160, 66, 112) +
    box(110, 112, 188, score ?? 'QKᵀ / √d', 'key-op') +
    mask +
    down(260, 66, 204) +
    box(160, 204, 288, id === 'causal' ? '남은 점수에 softmax · V 가중합' : '가중치 × V  ·  출력', 'output')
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
      box(x, 136, 64, '헤드 ' + (i + 1), 'key-op') +
      down(x, 136, 204)
    )
  })
  return tier(20, groups) + lanes.join('') + box(160, 204, 288, '헤드 연결 · 출력 투영', 'output')
}

const keep = (row) => row.visible.map((v, j) => (v ? memory(j + 1) : { label: '-', role: 'skip' }))
const fixed = {
  window: [6, '최근 3칸 · 창 이동'],
  global: [4, '전역 1번 + 좌우 한 칸'],
  stride: [6, '최근 2칸 + 세 칸 간격'],
  bigbird: [5, '전역 1번 + 이웃 + 표본 3번'],
  dilated: [6, '최근 2칸 + 두 칸 간격'],
  sinks: [6, '시작 토큰 1번 + 최근 2칸'],
}
const selectors = {
  lsh: ['공유 Q · K', '같은 해시 버킷'],
  routing: ['Q · K와 각 중심 간 거리', '가장 가까운 중심이 같은 키'],
  moba: ['블록별 평균 키', '과거 상위 1블록 + 현재 블록'],
  dsa: ['축소 인덱서', '토큰 점수 상위 3개'],
  msa: ['KV 그룹별 대표 Q', '그룹별 상위 2블록'],
  qsa: ['미세 블록 압축', '첫 성분 점수 상위 2블록'],
  lsa: ['키 부호로 군집화', '최상위 군집 안에서 키 2개'],
  xattn: ['역대각선 표본', '점수 합 상위 2블록'],
  h2o: ['모든 질문의 가중치 누적', '누적 상위 1칸 + 최근 2칸'],
  snapkv: ['관찰 창의 가중치 합산', '관찰 창 상위 1칸 + 최근 2칸'],
  quest: ['페이지별 최솟값 · 최댓값', '내적 상한 상위 2페이지'],
  minference: ['헤드별 패턴 선택', '기둥 1칸 + 최근 2칸'],
}

function selection(model) {
  const { id, rows } = model
  const [query, rule] = fixed[id] ?? [6, selectors[id][1]]
  const blocks = ['moba', 'qsa', 'xattn', 'quest'].includes(id)
  const source =
    {
      h2o: slots(6, (i) => input('Q' + (i + 1))),
      snapkv: [input('질문 Q5'), input('질문 Q6')],
      minference: [input('기둥 + 창'), input('시작 + 창')],
      routing: [memory('중심 (1, 0)'), memory('중심 (0, 1)')],
      msa: [input('헤드 1'), input('헤드 2'), memory('공유 KV 1')],
    }[id] ?? (blocks ? ['KV 1·2', 'KV 3·4', 'KV 5·6'].map(memory) : slots(6, (i) => memory(i + 1)))
  const selected = keep(rows[query - 1])
  const paths = selected
    .map((node, j) => {
      const x = center(6, j)
      return node.role === 'skip' ? '' : down(x, 112, 158) + down(x, 158, 204)
    })
    .join('')
  const first = fixed[id] ? input('질문 Q' + query + ' · 위치 마스크') : input(selectors[id][0])
  return (
    tier(20, source) +
    source.map((_, i) => down(center(source.length, i), 20, 66)).join('') +
    tier(66, [first]) +
    down(160, 66, 112) +
    tier(112, [keyOp(rule)]) +
    paths +
    tier(158, selected) +
    tier(204, [output('Q' + query + ' · 선택한 값의 가중합')])
  )
}

// Parallel reads use independent score normalizations before they merge.
function branches(sources, operations, reads, merge) {
  return stack(sources.map(memory), operations.map(keyOp), reads, output(merge))
}

function updateState(id) {
  const gates = id === 'gdn' ? ['헤드 전체 × α → D'] : ['× g₁ → D₁', '× g₂ → D₂']
  const decay = gates
    .map((label, i) => {
      const x = gates.length === 1 ? 112 : 62 + 100 * i
      return down(x, 20, 66) + box(x, 66, gates.length === 1 ? 188 : 90, label, 'key-op') + down(x, 66, 112)
    })
    .join('')
  return (
    box(112, 20, 190, '이전 상태 Sₜ₋₁', 'memory') +
    decay +
    box(260, 66, 88, 'kₜ · vₜ', 'input') +
    down(260, 66, 112) +
    box(
      160,
      112,
      288,
      id === 'gla' ? '외적 누적  D + kₜ vₜᵀ' : '오차 수정  D + β kₜ (vₜ − Dᵀkₜ)ᵀ',
      'key-op',
    ) +
    down(112, 112, 158) +
    box(112, 158, 190, '갱신한 상태 Sₜ', 'memory') +
    wire('M17 158H6V20H15', true) +
    box(260, 158, 88, '질문 qₜ', 'input') +
    down(260, 158, 204) +
    down(112, 158, 204) +
    tier(204, [output('qₜᵀ Sₜ  ·  상태 읽기')])
  )
}

function adjustScore(position, change, operation) {
  return stack(
    [input('Q · K'), input(position)],
    ['내용 점수', keyOp(change)],
    operation,
    output('softmax · V 가중합'),
  )
}

function distanceBias(bucket) {
  const plot = bucket ? 'M179 60H199V68H219V76H259V92H291' : 'M179 60L291 100'
  return (
    tier(20, [input('Q · K'), input(bucket ? '거리 |i − j|' : '과거 거리 i − j')]) +
    down(85, 20, 80) +
    box(85, 80, 138, '내용 점수') +
    down(85, 80, 148) +
    wire('M235 34V49') +
    `<g><path class="axis" d="M174 50V108H296" fill="none"/>
    <path class="bias" d="${plot}"/></g>` +
    wire('M235 108V132') +
    tier(148, [keyOp(bucket ? '내용 점수 + 구간마다 같은 편향' : '내용 점수 − 헤드별 기울기 × 거리')]) +
    down(160, 148, 204) +
    tier(204, [output('softmax · V 가중합')])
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
    tier(20, [input('Q · 위치 i'), memory('K · 위치 j')]) +
    rotors +
    tier(144, [keyOp('위치별 회전 · 각도 차이 (j − i)θ')]) +
    down(160, 144, 204) +
    tier(204, [output('회전한 Q와 K의 내적 → 가중합')])
  )
}

function tiled(id) {
  if (id === 'paged')
    return stack(
      ['블록 1', '블록 2', '블록 3'].map(input),
      keyOp('페이지 표로 주소 변환'),
      [4, 1, 7].map((n) => memory('페이지 ' + n)),
      output('논리 순서로 KV 읽기 · 가중합'),
    )
  if (id === 'ring')
    return (
      tier(48, ['장치 C', '장치 B', '장치 A'].map(memory)) +
      across(104, 48, 116) +
      across(204, 48, 216) +
      wire('M260 34V20Q260 12 252 12H68Q60 12 60 20V32', true) +
      [60, 160, 260].map((x) => down(x, 48, 100) + down(x, 100, 152)).join('') +
      tier(100, ['고정 Qc', '고정 Qb', '고정 Qa'].map(input)) +
      box(160, 152, 288, 'KV 순환 · 장치마다 도착한 블록 누적', 'key-op') +
      down(160, 152, 204) +
      box(160, 204, 288, '한 바퀴 후 전체 출력', 'output')
    )
  return (
    tier(20, [input('질문 Q는 유지 · KV는 한 타일씩')]) +
    slots(3, (i) => {
      const y = 66 + 46 * i
      return (
        box(60, y, 88, 'KV 타일 ' + (i + 1), 'memory') +
        across(104, y, 124) +
        down(214, y - 46, y) +
        box(
          214,
          y,
          180,
          ['부분 최댓값 · 분모 · 합', '이전 값 재조정 후 누적', '다시 재조정 후 누적'][i],
          'key-op',
        )
      )
    }).join('') +
    down(214, 158, 204) +
    tier(204, [output('누적 가중합 ÷ 누적 분모')])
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
        [input('입력 1~3'), input('생성 4~6')],
        [keyOp('서로 양방향'), keyOp('현재와 과거')],
        ['Q2 → 1·2·3', 'Q5 → 1·2·3·4·5'],
        output('같은 모델로 문맥 이해와 생성'),
      )
    case 'mla':
      return (
        box(160, 20, 288, '입력 X', 'input') +
        down(60, 20, 158) +
        box(60, 158, 88, 'Qₕ', 'input') +
        down(210, 20, 66) +
        box(210, 66, 188, '저랭크 압축', 'key-op') +
        down(210, 66, 112) +
        box(210, 112, 188, '공유 잠재 벡터 c', 'memory') +
        [160, 260]
          .map((x, i) => down(x, 112, 158) + box(x, 158, 88, i ? 'Vₕ 복원' : 'Kₕ 복원', 'memory'))
          .join('') +
        [60, 160, 260].map((x) => down(x, 158, 204)).join('') +
        tier(204, [output('헤드별 어텐션')])
      )
    case 'cla':
      return (
        tier(20, [memory('첫 층에서 만든 KV 한 벌')]) +
        slots(4, (i) => {
          const x = center(4, i)
          return (
            down(x + 14, 20, 128) +
            box(x - 14, 72, 36, 'Q' + (i + 1), 'input') +
            down(x - 14, 72, 128) +
            box(x, 128, 64, '층 ' + (i + 1), 'key-op') +
            down(x, 128, 196) +
            box(x, 196, 64, '출력 ' + (i + 1), 'output')
          )
        }).join('')
      )
    case 'tpa':
      return stack(
        input('토큰 x'),
        [memory('헤드별 계수 aₕ'), memory('공통 방향 b')],
        keyOp('텐서곱  aₕ × b'),
        ['KV₁', 'KV₂', 'KV₃', 'KV₄'],
        output('각 Q와 결합 · 헤드별 출력'),
      )
    case 'cca':
      return stack(
        [input('직전 위치'), input('현재 위치')],
        ['0.3 × 이전 성분', '0.7 × 현재 성분'],
        keyOp('이웃 합성곱 · 차원 축소'),
        [input('Q′'), memory('K′'), memory('V′')],
        output('압축 공간에서 내적 · 가중합'),
      )
    case 'kvshare':
      return stack(
        input('키 투영'),
        memory('정규화한 V 한 벌 저장'),
        [keyOp('배율 적용 · 회전'), '그대로 사용'],
        ['키 K', '값 V'],
        output('Q로 조회 · V 가중합'),
      )
    case 'alternating':
      return stack(
        input('입력'),
        keyOp('1층 · 지역 창  5·6'),
        memory('2층 · 전체 과거  1~6'),
        keyOp('3층 · 지역 창  5·6'),
        output('4층 · 전체 과거  1~6'),
      )
    case 'duo':
      return stack(
        input('질문 Q6'),
        [keyOp('스트리밍 헤드'), keyOp('검색 헤드')],
        [memory('시작 + 창  1·5·6'), memory('전체 KV  1~6')],
        output('헤드 출력 결합'),
      )
    case 'shift':
      return stack(
        input('두 칸씩 묶은 KV'),
        ['12  |  34  |  56', '1  |  23  |  45  |  6'],
        [keyOp('원래 경계'), keyOp('한 칸 이동')],
        [memory('Q5 → 5'), memory('Q5 → 4·5')],
        output('이웃 구간 정보 결합'),
      )
    case 'landmark':
      return stack(
        ['표지 1·2', '표지 3·4', '표지 5·6'].map(memory),
        keyOp('Q와 표지 비교 · 블록별 비중'),
        ['블록 1 내부', '블록 2 내부', '블록 3 내부'],
        output('블록 비중 × 내부 가중합'),
      )
    case 'nsa':
      return branches(
        ['전체 KV', '상위 블록', '최근 창'],
        ['압축', '선택', '지역'],
        ['× 0.2', '× 0.5', '× 0.3'],
        '세 경로의 출력을 더함',
      )
    case 'csa2':
      return stack(
        [memory('과거 KV 1·2'), memory('과거 KV 3·4')],
        keyOp('두 칸씩 압축 · 층간 공유'),
        [input('첫 층 Q'), input('다음 층 Q')],
        ['요약 1개 + 최근 창', '요약 1개 + 최근 창'],
        [output('첫 층 가중합'), output('다음 층 가중합')],
      )
    case 'csa':
    case 'hca': {
      const dense = id === 'hca'
      const past = keep(model.rows[5])
        .slice(0, 4)
        .map((n) => n.label)
        .join(' ')
      return stack(
        [memory('과거 KV  1~4'), memory('최근 KV  5·6')],
        [keyOp(dense ? '세 칸씩 압축' : '두 칸씩 압축'), '원본 유지'],
        [dense ? '모든 요약 조회' : 'Q로 요약 1개 선택', '지역 창'],
        [memory(past), memory('5   6')],
        output('요약과 최근 값으로 가중합'),
      )
    }
    case 'nca':
      return stack(
        input('블록별 키 중요도'),
        [keyOp('상위 기준 토큰'), '나머지 토큰'],
        [memory('원본 유지'), memory('묶음별 평균')],
        output('비균일하게 압축한 KV 조회'),
      )
    case 'linear':
    case 'performer':
      return (
        tier(20, [input('질문 Q'), memory('키 K'), memory('값 V')]) +
        down(60, 20, 66) +
        down(160, 20, 66) +
        down(260, 20, 112) +
        box(110, 66, 188, id === 'performer' ? 'φ · 직교 투영 후 지수' : 'φ · ELU + 1', 'key-op') +
        down(60, 66, 158) +
        box(60, 158, 88, 'φ(q)', 'input') +
        down(160, 66, 112) +
        box(210, 112, 188, 'φ(k)와 v로 누적', 'key-op') +
        down(160, 112, 158) +
        down(260, 112, 158) +
        box(160, 158, 88, 'Σ φ(k)vᵀ', 'memory') +
        box(260, 158, 88, 'Σ φ(k)', 'memory') +
        [60, 160, 260].map((x) => down(x, 158, 204)).join('') +
        tier(204, [output('질문으로 상태 읽기 · 분모로 정규화')])
      )
    case 'retention':
      return stack(
        memory('이전 상태 · 헤드별 감쇠'),
        ['× 0.55', '× 0.70', '× 0.85', '× 0.96'].map(keyOp),
        '새 키와 값의 외적 추가',
        output('서로 다른 시간 범위에서 읽기'),
      )
    case 'lightning':
      return branches(
        ['직전 타일 상태', '현재 타일 Q·K·V'],
        ['감쇠 후 전달', '타일 안 병렬 계산'],
        ['과거 기여', '현재 기여'],
        '두 기여를 더하고 상태 전달',
      )
    case 'delta':
      return stack(
        [memory('이전 상태 S'), input('키 kₜ')],
        '예측값  Sᵀ kₜ',
        keyOp('오차 e = vₜ − 예측값'),
        memory('S + β kₜ eᵀ'),
        output('질문 qₜ로 수정한 상태 읽기'),
      )
    case 'gla':
    case 'gdn':
    case 'kda':
      return updateState(id)
    case 'product':
      return stack(
        memory('감쇠한 기억'),
        keyOp('첫 키 k₁로 오차 수정'),
        memory('중간 상태 D₁'),
        keyOp('둘째 키 k₂로 오차 수정'),
        output('질문으로 최종 상태 D₂ 읽기'),
      )
    case 'gdn2':
      return stack(
        [memory('감쇠한 상태 D'), input('현재 값 vₜ')],
        [keyOp('지우기 게이트 b'), keyOp('쓰기 게이트 w')],
        ['기존 예측 빼기', '새 값 더하기'],
        output('수정된 기억에서 qₜ로 읽기'),
      )
    case 'sda':
      return stack(
        memory('키 채널을 그룹으로 분할'),
        [keyOp('1·2번 × 0.60'), keyOp('3·4번 × 0.92')],
        '감쇠한 기억의 예측 오차 계산',
        memory('델타 규칙으로 기억 수정'),
        output('네 채널에 걸쳐 읽기'),
      )
    case 'infini':
      return branches(
        ['이전 구간', '현재 구간'],
        ['선형 기억 조회', '지역 softmax'],
        ['× 0.4', '× 0.6'],
        '장기 기억과 현재 출력 결합',
      )
    case 'xl':
      return stack(
        [memory('이전 구간 상태'), input('현재 구간')],
        ['기울기 차단', '현재까지 유지'],
        keyOp('구간 연결 · 상대 거리 반영'),
        output('경계를 넘어 이전 구간 참조'),
      )
    case 'compressive':
      return stack(
        [memory('오래된 1·2'), memory('오래된 3·4'), memory('최근 5·6')],
        [keyOp('요약 1'), keyOp('요약 2'), '원본 유지'],
        '두 기억을 하나의 KV로 연결',
        output('현재 질문으로 조회'),
      )
    case 'knn':
      return branches(
        ['외부 기억', '최근 두 칸'],
        ['Q와 가까운 키 1개', '지역 어텐션'],
        ['× 0.4', '× 0.6'],
        '검색 결과와 최근 출력 결합',
      )
    case 'loglinear':
      return stack(
        input('Q6에서 거리에 따라 분할'),
        ['1·2·3', '4·5', '6'].map(memory),
        ['먼 기억', '중간 기억', '현재 기억'],
        keyOp('구간별 읽기 게이트'),
        output('여러 크기의 기억을 가중합'),
      )
    case 'sdm':
      return stack(
        input('키 kₜ의 주소'),
        keyOp('첫 성분의 부호로 분기'),
        [memory('양수 쪽 기억'), memory('음수 쪽 기억')],
        '선택한 주소만 오차 수정',
        output('qₜ와 같은 주소의 기억 읽기'),
      )
    case 'relative':
      return adjustScore('상대 거리 j − i', '상대 위치 벡터 r', '내용 점수 + Q와 r의 내적')
    case 'disentangled':
      return stack(
        [input('내용 ↔ 내용'), input('내용 ↔ 위치'), input('위치 ↔ 내용')],
        ['Qᵀ K', 'Qᵀ r', 'r′ᵀ K'],
        keyOp('세 점수의 합'),
        output('softmax · V 가중합'),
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
        '단위 벡터 내적 × 학습 배율',
        output('softmax · V 가중합'),
      )
    case 'fox':
      return adjustScore('지나온 위치들', 'log 망각 게이트 합', '내용 점수 + 누적 망각 항')
    case 'sigmoid':
      return stack(
        input('QKᵀ / √d − log n'),
        ['점수 1', '점수 2', '…', '점수 n'],
        ['σ', 'σ', '…', 'σ'].map(keyOp),
        output('독립적인 계수로 V 가중합'),
      )
    case 'diff':
      return stack(
        [input('Q₁ · K₁'), input('Q₂ · K₂')],
        ['softmax A', 'softmax B'],
        keyOp('차분  A − λB'),
        output('부호가 있는 계수 × V'),
      )
    case 'gated':
      return stack(
        input('입력 X'),
        [memory('Q · K · V'), '게이트 투영'],
        ['어텐션 출력', keyOp('시그모이드 σ')],
        output('출력 ⊙ 게이트'),
      )
    case 'sinklogit':
      return stack(
        [input('토큰 점수'), keyOp('학습된 싱크 점수')],
        '함께 softmax',
        [memory('토큰 비중 × V'), '싱크 비중 × 0'],
        output('일부 비중을 남긴 가중합'),
      )
    case 'talking':
      return stack(
        [input('헤드 A 점수'), input('헤드 B 점수')],
        keyOp('헤드 간 점수 혼합'),
        ['softmax A', 'softmax B'],
        keyOp('헤드 간 가중치 혼합'),
        output('헤드별 V 가중합'),
      )
    case 'moh':
      return (
        tier(20, [input('토큰별 라우터 · 질문 Q6')]) +
        tier(80, [
          memory('공통 1'),
          { label: '제외 2', role: 'skip' },
          { label: '제외 3', role: 'skip' },
          keyOp('선택 4'),
        ]) +
        [0, 3]
          .map((i) => {
            const x = center(4, i)
            return down(x, 20, 80) + down(x, 80, 142) + box(x, 142, 63, '× 0.5') + down(x, 142, 204)
          })
          .join('') +
        tier(204, [output('활성 헤드 1과 4의 가중합')])
      )
    case 'attnres':
      return stack(
        ['층 1', '층 2', '…', '층 6'].map(memory),
        '같은 위치의 층별 상태 정규화',
        keyOp('층 7의 질문 · 깊이 축 softmax'),
        output('이전 층 출력을 가중합'),
      )
    case 'linformer':
      return stack(
        [memory('키 K · 6칸'), memory('값 V · 6칸')],
        [keyOp('투영 E'), keyOp('투영 F')],
        ['대표 키 2개', '대표 값 2개'],
        output('Q가 두 대표 위치를 조회'),
      )
    case 'nystrom':
      return stack(
        [input('질문 Q'), memory('키 K')],
        keyOp('구간별 대표점 Q̃ · K̃'),
        ['A · Q와 K̃', 'B · Q̃와 K̃', 'C · Q̃와 K'],
        output('A × B⁺ × C × V  ·  근사 출력'),
      )
    case 'flash':
    case 'paged':
    case 'ring':
      return tiled(id)
    case 'kivi':
      return stack(
        [memory('과거 K'), memory('과거 V'), memory('최근 KV')],
        [keyOp('채널별'), keyOp('토큰별'), '유지'],
        ['2비트', '2비트', '원래 정밀도'],
        output('복원한 KV와 최근 KV 조회'),
      )
    case 'sage':
      return stack(
        [input('Q'), memory('K')],
        ['질문 유지', keyOp('키 평균 빼기')],
        ['Q 양자화', 'K 양자화'],
        '낮은 정밀도로 내적',
        output('softmax · V 가중합'),
      )
    case 'async':
      return stack(
        input('시점 t · 질문 전송'),
        [keyOp('긴 KV 캐시 조회'), '후속 층 실행'],
        [memory('결과 대기열'), '다음 시점으로'],
        output('시점 t + 1 · 이전 결과 사용'),
      )
  }
}

export function architecture(method, model, prefix = method.id) {
  const body = layout(model)
  if (!body) throw new Error('Missing attention diagram: ' + method.id)
  return `<svg class="architecture" viewBox="0 0 320 224" role="img" aria-labelledby="${prefix}-title ${prefix}-desc">
    <title id="${prefix}-title">${method.title} 구조도</title><desc id="${prefix}-desc">${method.detail}</desc>
    <defs><marker id="${prefix}-arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
      <path d="M0 0L5 3L0 6Z" fill="var(--muted)"/></marker></defs>
    <g class="routes" marker-end="url(#${prefix}-arrow)">${body}</g>
  </svg>`
}
