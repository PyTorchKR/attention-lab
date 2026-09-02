export type AttentionFamily =
  | '기초 구조'
  | 'KV 효율화'
  | '희소 패턴'
  | '선형·근사'
  | '실행 최적화'
  | '신흥 구조';

export type AttentionTechnique = {
  id: string;
  name: string;
  koreanName: string;
  shortName: string;
  year: number;
  family: AttentionFamily;
  status: '표준' | '실전 채택' | '연구 단계' | '서빙 기술';
  kind: 'architecture' | 'pattern' | 'approximation' | 'system';
  summary: string;
  intuition: string;
  formula: string;
  formulaNote: string;
  complexity: string;
  memory: string;
  exactness: string;
  kvCache: string;
  comparedWithSelfAttention: string;
  strengths: string[];
  tradeoffs: string[];
  paper: {
    title: string;
    venue: string;
    url: string;
  };
  models: Array<{
    name: string;
    note: string;
    url: string;
  }>;
  communityArticles?: Array<{
    title: string;
    url: string;
  }>;
  simulator: string;
  pattern: 'full' | 'causal' | 'sliding' | 'local-global' | 'block' | 'dynamic';
  tags: string[];
};

export const families: AttentionFamily[] = [
  '기초 구조',
  'KV 효율화',
  '희소 패턴',
  '선형·근사',
  '실행 최적화',
  '신흥 구조'
];

export const techniques: AttentionTechnique[] = ([
  {
    id: 'self-attention',
    name: 'Scaled Dot-Product Self-Attention',
    koreanName: '셀프 어텐션',
    shortName: 'Self-Attention',
    year: 2017,
    family: '기초 구조',
    status: '표준',
    kind: 'architecture',
    summary: '같은 시퀀스에서 만든 Q, K, V로 모든 토큰 쌍의 관련도를 계산하는 Transformer의 기본 연산입니다.',
    intuition: '각 토큰이 “내가 찾는 정보(Q)”와 “내가 가진 표지(K)”를 비교하고, 맞는 토큰의 내용(V)을 비율대로 가져옵니다.',
    formula: String.raw`\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V`,
    formulaNote: '√dₖ로 나누면 차원이 커질 때 내적값이 과도하게 커져 softmax가 포화되는 현상을 줄입니다.',
    complexity: 'O(n²d)',
    memory: 'O(n²)',
    exactness: '정확한 softmax',
    kvCache: 'MHA 기준 100%',
    comparedWithSelfAttention: '비교의 기준점입니다. 모든 토큰 쌍을 직접 비교하므로 표현력은 높지만 길이가 늘면 비용이 제곱으로 증가합니다.',
    strengths: ['모든 토큰 사이의 직접 상호작용', 'GPU에서 병렬 계산하기 쉬움', '구조가 단순하고 범용적'],
    tradeoffs: ['긴 문맥에서 n² 점수 행렬이 병목', '오토리그레시브 디코딩에서는 KV 캐시가 큼'],
    paper: {
      title: 'Attention Is All You Need',
      venue: 'NeurIPS 2017',
      url: 'https://arxiv.org/abs/1706.03762'
    },
    models: [
      { name: 'Transformer', note: '인코더·디코더에 MHA로 도입', url: 'https://arxiv.org/abs/1706.03762' },
      { name: 'GPT-2', note: '마스크드 셀프 어텐션 기반 디코더', url: 'https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf' },
      { name: 'LLaMA', note: 'RoPE를 결합한 MHA 기반', url: 'https://arxiv.org/abs/2302.13971' }
    ],
    simulator: 'dense',
    pattern: 'full',
    tags: ['QKV', 'dense', 'softmax']
  },
  {
    id: 'causal-attention',
    name: 'Causal Self-Attention',
    koreanName: '인과적 셀프 어텐션',
    shortName: 'Causal',
    year: 2018,
    family: '기초 구조',
    status: '표준',
    kind: 'pattern',
    summary: '미래 토큰의 점수를 −∞로 마스킹해 현재 토큰이 앞선 토큰만 보도록 만든 생성형 LLM의 기본 패턴입니다.',
    intuition: '답을 미리 보지 못하게 가림막을 칩니다. t번째 토큰은 0…t 위치만 읽을 수 있습니다.',
    formula: String.raw`A=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M_{\mathrm{causal}}\right),\quad M_{ij}=\begin{cases}0&j\le i\\-\infty&j>i\end{cases}`,
    formulaNote: '마스크 뒤 softmax를 적용하면 미래 위치의 확률은 정확히 0이 됩니다.',
    complexity: '학습 O(n²d)',
    memory: '학습 O(n²)',
    exactness: '허용 영역에서 정확',
    kvCache: 'MHA 기준 100%',
    comparedWithSelfAttention: '수식은 같지만 상삼각 영역을 차단합니다. 정보 흐름의 방향이 생겨 다음 토큰 예측이 가능해집니다.',
    strengths: ['오토리그레시브 생성에 필수', '학습 시 전체 위치를 병렬 처리 가능'],
    tradeoffs: ['먼 과거까지 모두 보면 여전히 제곱 비용', '토큰을 순차 생성해야 해 디코딩 병렬화가 제한됨'],
    paper: {
      title: 'Improving Language Understanding by Generative Pre-Training',
      venue: 'OpenAI 2018',
      url: 'https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf'
    },
    models: [
      { name: 'GPT 계열', note: 'decoder-only 언어 모델의 기본 마스크', url: 'https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf' },
      { name: 'Llama 2', note: '오토리그레시브 Transformer', url: 'https://arxiv.org/abs/2307.09288' },
      { name: 'Mistral 7B', note: 'causal + sliding window', url: 'https://arxiv.org/abs/2310.06825' }
    ],
    simulator: 'causal',
    pattern: 'causal',
    tags: ['mask', 'decoder', 'autoregressive']
  },
  {
    id: 'multi-head-attention',
    name: 'Multi-Head Attention',
    koreanName: '멀티헤드 어텐션',
    shortName: 'MHA',
    year: 2017,
    family: '기초 구조',
    status: '표준',
    kind: 'architecture',
    summary: 'Q, K, V를 여러 표현 부분공간으로 나눠 서로 다른 관계를 동시에 학습하고 결과를 이어 붙입니다.',
    intuition: '한 명의 관찰자가 모든 관계를 보는 대신, 여러 관찰자가 문법·지시·거리 같은 서로 다른 단서를 병렬로 봅니다.',
    formula: String.raw`\operatorname{MHA}(Q,K,V)=\operatorname{Concat}(h_1,\dots,h_H)W^O,\quad h_i=\operatorname{Attention}(QW_i^Q,KW_i^K,VW_i^V)`,
    formulaNote: '각 헤드는 독립적인 Q/K/V 투영을 가지며, 출력 투영 Wᴼ가 헤드 정보를 다시 섞습니다.',
    complexity: 'O(n²d)',
    memory: 'O(n² + nHdₕ)',
    exactness: '정확한 softmax',
    kvCache: 'H개의 K/V 헤드',
    comparedWithSelfAttention: '단일 헤드 셀프 어텐션을 H개 병렬 실행합니다. 계산 차수는 같지만 KV 캐시가 모든 헤드만큼 필요합니다.',
    strengths: ['다양한 관계를 서로 다른 헤드에서 포착', '검증된 기본 구조'],
    tradeoffs: ['헤드 수만큼 K/V 캐시를 읽어 디코딩 대역폭이 큼', '일부 헤드는 중복되거나 활용도가 낮을 수 있음'],
    paper: {
      title: 'Attention Is All You Need',
      venue: 'NeurIPS 2017',
      url: 'https://arxiv.org/abs/1706.03762'
    },
    models: [
      { name: 'GPT-3', note: '96개 어텐션 헤드(175B)', url: 'https://arxiv.org/abs/2005.14165' },
      { name: 'LLaMA 1', note: '규모별 MHA 구성', url: 'https://arxiv.org/abs/2302.13971' }
    ],
    simulator: 'mha',
    pattern: 'causal',
    tags: ['heads', 'parallel', 'baseline']
  },
  {
    id: 'multi-query-attention',
    name: 'Multi-Query Attention',
    koreanName: '멀티쿼리 어텐션',
    shortName: 'MQA',
    year: 2019,
    family: 'KV 효율화',
    status: '실전 채택',
    kind: 'architecture',
    summary: '여러 Q 헤드는 유지하되 모든 헤드가 K와 V 한 세트를 공유해 디코딩 KV 캐시와 메모리 대역폭을 크게 줄입니다.',
    intuition: '질문하는 관점은 여러 개지만, 모두 같은 색인(K)과 내용 창고(V)를 함께 사용합니다.',
    formula: String.raw`h_i=\operatorname{Attention}(QW_i^Q,\,KW^K,\,VW^V)`,
    formulaNote: 'MHA와 달리 Wᴷ, Wⱽ에 헤드 인덱스 i가 없습니다.',
    complexity: 'O(n²d)',
    memory: '점수 O(n²)',
    exactness: '정확한 softmax',
    kvCache: 'K/V 1세트 · 약 1/H',
    comparedWithSelfAttention: '연결 패턴과 softmax는 그대로지만 K/V 헤드를 하나로 묶습니다. 디코딩은 빨라지지만 표현력 손실 가능성이 있습니다.',
    strengths: ['KV 캐시와 읽기 대역폭 대폭 감소', '대규모 배치 디코딩에 유리'],
    tradeoffs: ['모든 Q 헤드가 같은 K/V를 공유', 'MHA 대비 품질 저하 가능성'],
    paper: {
      title: 'Fast Transformer Decoding: One Write-Head is All You Need',
      venue: 'arXiv 2019',
      url: 'https://arxiv.org/abs/1911.02150'
    },
    models: [
      { name: 'StarCoder', note: '8K 문맥의 빠른 대규모 배치 추론', url: 'https://arxiv.org/abs/2305.06161' },
      { name: 'PaLM', note: '대규모 디코딩 효율을 위한 MQA 사용', url: 'https://arxiv.org/abs/2204.02311' }
    ],
    simulator: 'mqa',
    pattern: 'causal',
    tags: ['KV cache', 'decode', 'shared KV']
  },
  {
    id: 'grouped-query-attention',
    name: 'Grouped-Query Attention',
    koreanName: '그룹드 쿼리 어텐션',
    shortName: 'GQA',
    year: 2023,
    family: 'KV 효율화',
    status: '실전 채택',
    kind: 'architecture',
    summary: 'Q 헤드를 여러 그룹으로 묶고 그룹마다 K/V 헤드 하나를 공유해 MHA 품질과 MQA 속도 사이의 균형을 잡습니다.',
    intuition: '여러 질문자를 팀으로 나누고, 각 팀이 자기 팀의 색인과 내용 창고를 공유합니다.',
    formula: String.raw`h_i=\operatorname{Attention}(QW_i^Q,\,KW_{g(i)}^K,\,VW_{g(i)}^V),\quad 1<G<H`,
    formulaNote: 'g(i)는 Q 헤드 i가 속한 KV 그룹입니다. G=H면 MHA, G=1이면 MQA가 됩니다.',
    complexity: 'O(n²d)',
    memory: '점수 O(n²)',
    exactness: '정확한 softmax',
    kvCache: 'G개의 K/V · 약 G/H',
    comparedWithSelfAttention: 'MHA의 K/V 헤드 수만 줄입니다. 연결 범위는 동일하고 KV 캐시만 중간 크기로 절충합니다.',
    strengths: ['MHA에 가까운 품질', 'MQA에 가까운 디코딩 속도', '기존 MHA 체크포인트 업트레이닝 가능'],
    tradeoffs: ['그룹 수 선택이 새 설계 변수', '헤드별 독립 K/V 표현은 줄어듦'],
    paper: {
      title: 'GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints',
      venue: 'EMNLP 2023',
      url: 'https://arxiv.org/abs/2305.13245'
    },
    models: [
      { name: 'Llama 2 70B', note: '대형 모델에서 GQA 채택', url: 'https://arxiv.org/abs/2307.09288' },
      { name: 'Mistral 7B', note: 'GQA + Sliding Window Attention', url: 'https://arxiv.org/abs/2310.06825' },
      { name: 'Gemma 2', note: 'GQA + 교대 local/global attention', url: 'https://arxiv.org/abs/2408.00118' }
    ],
    communityArticles: [
      { title: 'rvLLM의 GQA·PagedAttention·FlashAttention-3 소개', url: 'https://discuss.pytorch.kr/t/rvllm-rust-llm-vllm/9465' }
    ],
    simulator: 'gqa',
    pattern: 'causal',
    tags: ['KV cache', 'grouping', 'Llama', 'Mistral']
  },
  {
    id: 'multi-head-latent-attention',
    name: 'Multi-head Latent Attention',
    koreanName: '멀티헤드 잠재 어텐션',
    shortName: 'MLA',
    year: 2024,
    family: 'KV 효율화',
    status: '실전 채택',
    kind: 'architecture',
    summary: 'K/V를 저차원 잠재 벡터로 압축해 캐시하고 필요할 때 각 헤드 표현으로 복원하는 DeepSeek 계열의 어텐션입니다.',
    intuition: '각 헤드의 K/V 완제품을 보관하지 않고, 다시 만들어낼 수 있는 압축 원재료만 저장합니다.',
    formula: String.raw`c_t^{KV}=W^{DKV}h_t,\quad k_{t,i}=W_i^{UK}c_t^{KV},\quad v_{t,i}=W_i^{UV}c_t^{KV}`,
    formulaNote: '실제 MLA는 RoPE에 필요한 분리 경로도 둡니다. 핵심은 디코딩 중 cᴷⱽ만 캐시하는 것입니다.',
    complexity: '어텐션 O(n²d)',
    memory: '저차원 latent 캐시',
    exactness: '학습된 압축 표현',
    kvCache: '논문 기준 MHA 대비 크게 감소',
    comparedWithSelfAttention: '점수 계산 자체보다 K/V 표현 방식을 바꿉니다. 공유만 하는 MQA/GQA와 달리 저차원 잠재공간으로 압축합니다.',
    strengths: ['아주 작은 KV 캐시', '헤드별 표현력을 복원 행렬로 유지', '긴 문맥 디코딩 효율'],
    tradeoffs: ['투영·흡수 방식이 복잡', 'RoPE 결합을 위한 별도 경로 필요', '일반 MHA 구현과 호환성이 낮음'],
    paper: {
      title: 'DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model',
      venue: 'arXiv 2024',
      url: 'https://arxiv.org/abs/2405.04434'
    },
    models: [
      { name: 'DeepSeek-V2', note: 'MLA 최초 실전 적용', url: 'https://arxiv.org/abs/2405.04434' },
      { name: 'DeepSeek-V3', note: 'MLA를 계승한 671B MoE', url: 'https://arxiv.org/abs/2412.19437' },
      { name: 'DeepSeek-R1', note: 'DeepSeek-V3-Base 기반 추론 모델', url: 'https://arxiv.org/abs/2501.12948' }
    ],
    communityArticles: [
      { title: 'DeepSeek-V3/R1 추론 시스템 개요', url: 'https://discuss.pytorch.kr/t/deepseek-v3-r1-feat-deepseek-openinfra/6262' },
      { title: '최신 오픈웨이트 LLM 아키텍처 갤러리', url: 'https://discuss.pytorch.kr/t/llm-llm-architecture-gallery-sebastian-raschka-gpt-2-llm/9241' }
    ],
    simulator: 'mla',
    pattern: 'causal',
    tags: ['latent', 'compression', 'DeepSeek']
  },
  {
    id: 'sliding-window-attention',
    name: 'Sliding Window Attention',
    koreanName: '슬라이딩 윈도 어텐션',
    shortName: 'SWA',
    year: 2020,
    family: '희소 패턴',
    status: '실전 채택',
    kind: 'pattern',
    summary: '각 토큰이 주변의 고정 크기 창 안에서만 어텐션하도록 제한해 시퀀스 길이에 대해 선형 비용을 만듭니다.',
    intuition: '모든 과거를 한 번에 훑지 않고 현재 위치 주변의 최근 메모만 읽습니다. 여러 층을 지나며 정보가 더 멀리 전파됩니다.',
    formula: String.raw`A_{ij}=0\quad\text{if}\quad j<i-w+1\;\text{or}\;j>i`,
    formulaNote: 'causal 창 크기 w라면 각 query가 최대 w개의 key만 봅니다.',
    complexity: 'O(nwd)',
    memory: 'O(nw)',
    exactness: '창 내부에서 정확',
    kvCache: '활성 창 기준 O(w)',
    comparedWithSelfAttention: '전체 n개 토큰 대신 가까운 w개만 연결합니다. 비용은 줄지만 창 밖의 직접 참조가 사라집니다.',
    strengths: ['긴 시퀀스에서 선형 확장', '최근 문맥 중심 생성에 효율적', '규칙적 패턴이라 커널 최적화가 쉬움'],
    tradeoffs: ['아주 먼 정보의 직접 검색이 어려움', '층 수와 창 크기에 따라 유효 수용영역이 결정됨'],
    paper: {
      title: 'Longformer: The Long-Document Transformer',
      venue: 'arXiv 2020',
      url: 'https://arxiv.org/abs/2004.05150'
    },
    models: [
      { name: 'Mistral 7B', note: 'GQA와 함께 SWA 채택', url: 'https://arxiv.org/abs/2310.06825' },
      { name: 'Gemma 2', note: 'local/global 층을 교대로 배치', url: 'https://arxiv.org/abs/2408.00118' }
    ],
    communityArticles: [
      { title: '최신 오픈웨이트 LLM 아키텍처 갤러리', url: 'https://discuss.pytorch.kr/t/llm-llm-architecture-gallery-sebastian-raschka-gpt-2-llm/9241' }
    ],
    simulator: 'sliding',
    pattern: 'sliding',
    tags: ['local', 'long context', 'Mistral']
  },
  {
    id: 'local-global-attention',
    name: 'Local + Global Attention',
    koreanName: '로컬·글로벌 혼합 어텐션',
    shortName: 'Local+Global',
    year: 2020,
    family: '희소 패턴',
    status: '실전 채택',
    kind: 'pattern',
    summary: '대부분은 로컬 창만 보되 일부 글로벌 토큰이나 글로벌 층이 전체 문맥을 연결하도록 설계합니다.',
    intuition: '동네 도로는 촘촘히 두고, 소수의 환승역이나 고속도로가 먼 구간을 이어 줍니다.',
    formula: String.raw`\mathcal N(i)=\{j:|i-j|\le w\}\cup\mathcal G`,
    formulaNote: '𝒢는 모든 위치와 연결되는 글로벌 토큰 집합입니다. Gemma 2는 글로벌 토큰 대신 글로벌 층을 교대로 사용합니다.',
    complexity: 'O(nw + n|𝒢|)',
    memory: '희소 O(nw)',
    exactness: '선택 연결에서 정확',
    kvCache: '패턴에 따라 감소',
    comparedWithSelfAttention: '로컬 희소성으로 비용을 줄이면서 소수의 글로벌 경로로 장거리 연결을 보완합니다.',
    strengths: ['로컬·장거리 정보의 균형', '문서·질의 중심 태스크에 적합'],
    tradeoffs: ['글로벌 토큰/층 설계가 필요', '전체 dense attention과 정보 경로가 다름'],
    paper: {
      title: 'Longformer: The Long-Document Transformer',
      venue: 'arXiv 2020',
      url: 'https://arxiv.org/abs/2004.05150'
    },
    models: [
      { name: 'Longformer / LED', note: '로컬 창 + 태스크 지정 글로벌 토큰', url: 'https://arxiv.org/abs/2004.05150' },
      { name: 'BigBird', note: '로컬·글로벌·랜덤 연결', url: 'https://arxiv.org/abs/2007.14062' },
      { name: 'Gemma 2', note: '로컬/글로벌 어텐션 층 교대', url: 'https://arxiv.org/abs/2408.00118' }
    ],
    simulator: 'local-global',
    pattern: 'local-global',
    tags: ['sparse', 'global token', 'Longformer']
  },
  {
    id: 'lsh-attention',
    name: 'Locality-Sensitive Hashing Attention',
    koreanName: 'LSH 어텐션',
    shortName: 'LSH',
    year: 2020,
    family: '희소 패턴',
    status: '연구 단계',
    kind: 'approximation',
    summary: '비슷한 Q/K 벡터를 해시 버킷으로 모은 뒤 같은 버킷 안에서만 어텐션해 전체 쌍 비교를 피합니다.',
    intuition: '내용이 비슷할 가능성이 높은 토큰을 먼저 같은 방으로 분류하고, 방 안에서만 서로 비교합니다.',
    formula: String.raw`h(x)=\arg\max([xR;\,-xR]),\quad A_{ij}\ne0\;\text{only if}\;h(q_i)=h(k_j)`,
    formulaNote: 'Reformer는 Q와 K를 공유하고 여러 해시 라운드로 충돌 누락을 줄입니다.',
    complexity: 'O(n log n)',
    memory: 'O(n log n)',
    exactness: '해시 기반 근사',
    kvCache: '구현 의존',
    comparedWithSelfAttention: '위치가 아니라 벡터 유사도로 후보를 동적으로 고릅니다. 모든 쌍을 보장하지는 않습니다.',
    strengths: ['내용 기반 동적 희소성', '긴 시퀀스의 이론적 비용 절감'],
    tradeoffs: ['해시·정렬 오버헤드', 'GPU에서 불규칙한 접근', '주류 생성 LLM 채택은 제한적'],
    paper: {
      title: 'Reformer: The Efficient Transformer',
      venue: 'ICLR 2020',
      url: 'https://arxiv.org/abs/2001.04451'
    },
    models: [
      { name: 'Reformer', note: 'LSH attention을 포함한 연구 모델', url: 'https://arxiv.org/abs/2001.04451' }
    ],
    simulator: 'lsh',
    pattern: 'dynamic',
    tags: ['hash', 'dynamic sparse', 'Reformer']
  },
  {
    id: 'performer',
    name: 'Performer / FAVOR+',
    koreanName: '퍼포머',
    shortName: 'Performer',
    year: 2020,
    family: '선형·근사',
    status: '연구 단계',
    kind: 'approximation',
    summary: 'softmax 커널을 양의 직교 랜덤 특성으로 근사하고 계산 순서를 바꿔 시간과 메모리를 선형으로 낮춥니다.',
    intuition: 'n×n 점수표를 만들지 않고 Q와 K를 작은 특징 공간으로 옮겨 KᵀV를 먼저 요약합니다.',
    formula: String.raw`\operatorname{Att}(Q,K,V)\approx D^{-1}\phi(Q)\bigl(\phi(K)^\top V\bigr)`,
    formulaNote: '결합 순서를 바꾸면 n×n 행렬을 만들지 않습니다. φ는 FAVOR+ 랜덤 특징 맵입니다.',
    complexity: 'O(nd²)',
    memory: 'O(nd)',
    exactness: 'softmax 커널 근사',
    kvCache: '상태 요약 가능',
    comparedWithSelfAttention: '모든 점수 항을 명시적으로 저장하지 않습니다. 선형 확장 대신 근사 오차와 특징 수 선택이 생깁니다.',
    strengths: ['시퀀스 길이에 선형 확장', '희소성 가정 없이 softmax 근사'],
    tradeoffs: ['랜덤 특징 근사 오차', '정확한 토큰 검색에서 dense attention보다 불리할 수 있음'],
    paper: {
      title: 'Rethinking Attention with Performers',
      venue: 'ICLR 2021',
      url: 'https://arxiv.org/abs/2009.14794'
    },
    models: [
      { name: 'Performer', note: '텍스트·단백질·이미지 실험 모델', url: 'https://arxiv.org/abs/2009.14794' }
    ],
    simulator: 'performer',
    pattern: 'full',
    tags: ['linear', 'kernel', 'approximation']
  },
  {
    id: 'flash-attention',
    name: 'FlashAttention',
    koreanName: '플래시어텐션',
    shortName: 'FlashAttention',
    year: 2022,
    family: '실행 최적화',
    status: '실전 채택',
    kind: 'system',
    summary: '어텐션 수식은 바꾸지 않고 GPU SRAM 타일링과 online softmax로 HBM 왕복을 줄이는 정확한 실행 알고리즘입니다.',
    intuition: '거대한 점수표를 창고(HBM)에 쓰지 않고, 작은 타일을 작업대(SRAM)에서 계산해 즉시 누적합니다.',
    formula: String.raw`\text{same }\operatorname{softmax}(QK^\top/\sqrt{d_k})V\quad\text{without materializing }n\times n`,
    formulaNote: '결과는 표준 attention과 같으며, 달라지는 것은 계산 순서와 메모리 이동입니다.',
    complexity: '산술 O(n²d)',
    memory: '추가 메모리 O(n)',
    exactness: '정확한 attention',
    kvCache: '구조 자체는 동일',
    comparedWithSelfAttention: '어텐션 종류가 아닙니다. 같은 dense attention을 IO-aware하게 계산해 실제 속도와 메모리를 개선합니다.',
    strengths: ['근사 없이 빠른 학습·prefill', 'n×n 점수 행렬 저장 회피', '널리 쓰이는 커널 기반'],
    tradeoffs: ['산술 복잡도 n²는 유지', '하드웨어·커널 구현 의존'],
    paper: {
      title: 'FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness',
      venue: 'NeurIPS 2022',
      url: 'https://arxiv.org/abs/2205.14135'
    },
    models: [
      { name: 'GPT-2 실험', note: '논문에서 정확한 attention의 학습 가속 검증', url: 'https://arxiv.org/abs/2205.14135' },
      { name: '현대 LLM 런타임', note: '모델 구조와 독립적으로 커널 교체 가능', url: 'https://github.com/Dao-AILab/flash-attention' }
    ],
    communityArticles: [
      { title: 'rvLLM의 PagedAttention과 FlashAttention-3', url: 'https://discuss.pytorch.kr/t/rvllm-rust-llm-vllm/9465' }
    ],
    simulator: 'flash',
    pattern: 'causal',
    tags: ['kernel', 'IO-aware', 'exact']
  },
  {
    id: 'ring-attention',
    name: 'Ring Attention',
    koreanName: '링 어텐션',
    shortName: 'Ring',
    year: 2023,
    family: '실행 최적화',
    status: '연구 단계',
    kind: 'system',
    summary: '시퀀스를 여러 장치에 나누고 K/V 블록을 링으로 순환시키며 블록별 정확한 attention을 계산합니다.',
    intuition: '각 GPU가 자기 Q를 들고 있고, K/V 묶음이 원형 컨베이어 벨트를 돌며 모든 Q와 한 번씩 만납니다.',
    formula: String.raw`O_i=\operatorname{online\_softmax\_merge}_{b=1}^{p}\left(Q_iK_b^\top,V_b\right)`,
    formulaNote: 'online softmax 통계를 병합해 블록 순회 후에도 전체 softmax와 같은 결과를 만듭니다.',
    complexity: '전체 O(n²d)',
    memory: '장치당 약 O(n/p)',
    exactness: '정확한 attention',
    kvCache: '장치 분산',
    comparedWithSelfAttention: '연결이나 수식은 그대로 두고 시퀀스와 계산을 여러 장치에 분산합니다.',
    strengths: ['장치 수에 비례해 더 긴 문맥', '통신과 계산을 겹침', '근사 없음'],
    tradeoffs: ['다중 장치 통신 필요', '단일 GPU 지연 개선 기법은 아님'],
    paper: {
      title: 'Ring Attention with Blockwise Transformers for Near-Infinite Context',
      venue: 'ICLR 2024',
      url: 'https://arxiv.org/abs/2310.01889'
    },
    models: [
      { name: 'Blockwise Transformer 실험', note: '언어 모델·강화학습 장문 실험', url: 'https://arxiv.org/abs/2310.01889' }
    ],
    simulator: 'ring',
    pattern: 'full',
    tags: ['distributed', 'sequence parallel', 'exact']
  },
  {
    id: 'paged-attention',
    name: 'PagedAttention',
    koreanName: '페이지드어텐션',
    shortName: 'PagedAttention',
    year: 2023,
    family: '실행 최적화',
    status: '서빙 기술',
    kind: 'system',
    summary: '운영체제의 가상 메모리처럼 KV 캐시를 고정 크기 블록으로 나눠 비연속적으로 배치하고 낭비와 복제를 줄입니다.',
    intuition: '긴 연속 서랍을 미리 예약하지 않고 작은 페이지를 필요한 만큼만 연결해 KV 캐시를 보관합니다.',
    formula: String.raw`\mathrm{KV}_{\mathrm{logical}}[b]\mapsto\mathrm{KV}_{\mathrm{physical}}[\mathrm{blockTable}[b]]`,
    formulaNote: '어텐션 점수 공식이 아니라 KV 캐시 주소 변환과 메모리 관리 방식입니다.',
    complexity: '수식은 모델과 동일',
    memory: '파편화·중복 감소',
    exactness: '모델 결과 동일',
    kvCache: '페이지 단위 관리·공유',
    comparedWithSelfAttention: '모델의 학습 구조를 바꾸지 않습니다. 서빙 시 KV 캐시가 실제 GPU 메모리에 놓이는 방식을 바꿉니다.',
    strengths: ['KV 캐시 외부 파편화 감소', '요청 간 블록 공유', '더 큰 연속 배치'],
    tradeoffs: ['서빙 엔진 복잡도', '모델 자체의 n² 연산을 줄이지 않음'],
    paper: {
      title: 'Efficient Memory Management for Large Language Model Serving with PagedAttention',
      venue: 'SOSP 2023',
      url: 'https://arxiv.org/abs/2309.06180'
    },
    models: [
      { name: 'vLLM', note: 'PagedAttention을 구현한 LLM 서빙 시스템', url: 'https://github.com/vllm-project/vllm' }
    ],
    communityArticles: [
      { title: 'tiny-vLLM으로 살펴보는 PagedAttention', url: 'https://discuss.pytorch.kr/t/tiny-vllm-c-cuda-vllm-llm/10455' }
    ],
    simulator: 'paged',
    pattern: 'causal',
    tags: ['serving', 'KV cache', 'vLLM']
  },
  {
    id: 'differential-attention',
    name: 'Differential Attention',
    koreanName: '차분 어텐션',
    shortName: 'Diff Attention',
    year: 2024,
    family: '신흥 구조',
    status: '연구 단계',
    kind: 'architecture',
    summary: '두 softmax 어텐션 맵의 차이를 사용해 공통 노이즈를 상쇄하고 관련 문맥 신호를 강조합니다.',
    intuition: '두 장의 비슷한 사진을 빼서 공통 배경은 지우고 차이가 나는 대상만 남깁니다.',
    formula: String.raw`\operatorname{DiffAttn}(X)=\left(\operatorname{softmax}(Q_1K_1^\top)-\lambda\operatorname{softmax}(Q_2K_2^\top)\right)V`,
    formulaNote: 'λ는 학습되는 스칼라 조합으로 두 맵의 상쇄 강도를 조절합니다.',
    complexity: 'O(n²d)',
    memory: 'dense 기반',
    exactness: '새로운 정확 연산',
    kvCache: '구현상 추가 Q/K 경로',
    comparedWithSelfAttention: '하나의 확률 맵 대신 두 맵의 차이를 쓰므로 가중치가 단순 확률분포가 아니며 음수가 될 수 있습니다.',
    strengths: ['무관 문맥 노이즈 억제', '희소한 주의 패턴 유도', '긴 문맥 검색·환각 완화 가능성'],
    tradeoffs: ['두 attention 맵 계산 비용', '대규모 공개 제품 모델 채택은 아직 확인 제한'],
    paper: {
      title: 'Differential Transformer',
      venue: 'ICLR 2025',
      url: 'https://arxiv.org/abs/2410.05258'
    },
    models: [
      { name: 'Diff Transformer', note: '논문 내 언어 모델 스케일링 실험', url: 'https://arxiv.org/abs/2410.05258' }
    ],
    simulator: 'differential',
    pattern: 'causal',
    tags: ['noise canceling', 'dual softmax', 'emerging']
  },
  {
    id: 'native-sparse-attention',
    name: 'Native Sparse Attention',
    koreanName: '네이티브 희소 어텐션',
    shortName: 'NSA',
    year: 2025,
    family: '신흥 구조',
    status: '연구 단계',
    kind: 'pattern',
    summary: '압축된 전역 문맥, 선택된 중요 블록, 최근 로컬 창의 세 경로를 학습 단계부터 함께 최적화하는 하드웨어 친화적 희소 어텐션입니다.',
    intuition: '전체 문서는 요약본으로 보고, 중요한 원문 블록은 골라 읽고, 방금 전 문장은 그대로 읽습니다.',
    formula: String.raw`o_t=\sum_{c\in\{\mathrm{cmp},\mathrm{sel},\mathrm{win}\}}g_{t,c}\,\operatorname{Attn}_c(q_t,K_c,V_c)`,
    formulaNote: '세 경로의 출력은 학습된 게이트로 결합됩니다: 압축(compression), 선택(selection), 슬라이딩 창(window).',
    complexity: '선택 예산에 따라 선형',
    memory: '희소 블록 기반',
    exactness: '학습된 희소 패턴',
    kvCache: '선택·압축 경로',
    comparedWithSelfAttention: '사후에 dense attention을 잘라내지 않고 처음부터 희소 패턴으로 학습합니다. 하드웨어 효율까지 설계 목표에 포함합니다.',
    strengths: ['전역 요약·정밀 선택·로컬 보존의 결합', '학습과 추론 모두 희소화', '현대 GPU 블록 연산 고려'],
    tradeoffs: ['구현 복잡도와 전용 커널', '대표 논문 발표 시점 기준 광범위한 모델 채택은 초기 단계'],
    paper: {
      title: 'Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention',
      venue: 'ACL 2025',
      url: 'https://arxiv.org/abs/2502.11089'
    },
    models: [
      { name: 'NSA 연구 모델', note: '64K 문맥의 사전학습·추론 실험', url: 'https://arxiv.org/abs/2502.11089' }
    ],
    communityArticles: [
      { title: 'Native Sparse Attention 논문 소개', url: 'https://discuss.pytorch.kr/t/2025-02-17-02-23-ml-top-ml-papers-of-the-week/6201' }
    ],
    simulator: 'nsa',
    pattern: 'dynamic',
    tags: ['sparse', 'selection', 'compression', 'window']
  },
  {
    id: 'kimi-linear',
    name: 'Kimi Linear / KDA',
    koreanName: '키미 리니어',
    shortName: 'Kimi Linear',
    year: 2025,
    family: '선형·근사',
    status: '연구 단계',
    kind: 'architecture',
    summary: 'Gated DeltaNet을 세밀한 게이팅으로 확장한 KDA와 MLA를 층별로 섞어 긴 문맥의 유한 상태 메모리와 전체 attention을 결합합니다.',
    intuition: '과거 토큰을 모두 보관하는 대신 작은 상태를 계속 고쳐 쓰고, 일부 층에서 전체 문맥을 다시 확인합니다.',
    formula: String.raw`S_t=(I-\beta_t k_tk_t^\top)S_{t-1}+\beta_t k_tv_t^\top,\quad o_t=S_t^\top q_t`,
    formulaNote: '개념식은 delta-rule 상태 업데이트를 나타냅니다. KDA는 채널별 게이팅과 하드웨어 효율적 전이 구조를 추가합니다.',
    complexity: '토큰당 선형 상태 갱신',
    memory: '고정 크기 recurrent state',
    exactness: '상태 기반 대체 구조',
    kvCache: '논문 실험에서 MLA 대비 감소',
    comparedWithSelfAttention: 'n×n 점수표 대신 과거를 고정 크기 상태에 누적합니다. 전체 attention/MLA 층과 혼합해 회상 성능을 보완합니다.',
    strengths: ['긴 문맥에서 작은 캐시', '병렬 학습과 recurrent 디코딩', 'MLA와 혼합 가능'],
    tradeoffs: ['모든 과거 토큰을 개별적으로 다시 읽을 수 없음', '최신 연구 구조라 독립 재현과 생태계가 성숙 중'],
    paper: {
      title: 'Kimi Linear: An Expressive, Efficient Attention Architecture',
      venue: 'arXiv 2025',
      url: 'https://arxiv.org/abs/2510.26692'
    },
    models: [
      { name: 'Kimi Linear 48B-A3B', note: 'KDA + MLA 하이브리드 공개 체크포인트', url: 'https://arxiv.org/abs/2510.26692' }
    ],
    communityArticles: [
      { title: 'FlashKDA: Kimi Delta Attention CUDA 커널', url: 'https://discuss.pytorch.kr/t/flashkda-moonshotai-kimi-delta-attention-cuda/9881' },
      { title: '최신 오픈웨이트 LLM 아키텍처 갤러리', url: 'https://discuss.pytorch.kr/t/llm-llm-architecture-gallery-sebastian-raschka-gpt-2-llm/9241' }
    ],
    simulator: 'linear',
    pattern: 'dynamic',
    tags: ['linear attention', 'delta rule', 'hybrid']
  },
  {
    id: 'attention-sinks',
    name: 'Attention Sinks / StreamingLLM',
    koreanName: '어텐션 싱크',
    shortName: 'Attention Sink',
    year: 2023,
    family: '희소 패턴',
    status: '실전 채택',
    kind: 'pattern',
    summary: '초기 몇 개 sink 토큰의 KV와 최근 로컬 창만 유지해, 기존 LLM을 재학습하지 않고도 지속적인 스트리밍 입력에 안정적으로 사용합니다.',
    intuition: '오래된 대화는 비우되 모델이 기준점으로 쓰는 첫 토큰 몇 개와 가장 최근 대화만 캐시에 남겨 둡니다.',
    formula: String.raw`\mathcal N(t)=\{0,\ldots,s-1\}\cup\{t-w+1,\ldots,t\}`,
    formulaNote: 's개의 초기 sink와 w개의 최근 토큰만 캐시합니다. sink는 의미보다 softmax의 남는 주의를 받아 주는 기준점 역할을 합니다.',
    complexity: '디코딩 O((s+w)d)',
    memory: '고정 KV O(s+w)',
    exactness: '보존된 캐시에서 정확',
    kvCache: '초기 sink + 최근 창',
    comparedWithSelfAttention: '전체 과거 KV를 유지하지 않습니다. 단순 창만 남길 때 발생하는 품질 붕괴를 초기 sink KV가 완화하지만, 제거된 중간 문맥은 다시 검색할 수 없습니다.',
    strengths: ['재학습 없이 기존 LLM에 적용', '입력 길이와 무관한 고정 캐시', '장시간 대화·스트리밍에 적합'],
    tradeoffs: ['오래된 세부 정보는 망각', '문맥 길이를 실제로 확장하는 방법은 아님', 'sink 개수와 창 크기 선택 필요'],
    paper: {
      title: 'Efficient Streaming Language Models with Attention Sinks',
      venue: 'ICLR 2024',
      url: 'https://arxiv.org/abs/2309.17453'
    },
    models: [
      { name: 'Llama-2 / MPT / Falcon / Pythia', note: '재학습 없이 최대 4M 토큰 스트리밍 실험', url: 'https://arxiv.org/abs/2309.17453' }
    ],
    communityArticles: [
      { title: 'StreamingLLM과 어텐션 싱크 소개', url: 'https://discuss.pytorch.kr/t/streaming-llm-attention-sink-efficient-streaming-language-models-with-attention-sinks/2596' }
    ],
    simulator: 'local-global',
    pattern: 'local-global',
    tags: ['streaming', 'attention sink', 'fixed cache', 'StreamingLLM']
  },
  {
    id: 'infini-attention',
    name: 'Infini-attention',
    koreanName: '인피니 어텐션',
    shortName: 'Infini',
    year: 2024,
    family: '신흥 구조',
    status: '연구 단계',
    kind: 'architecture',
    summary: '세그먼트 내부의 정확한 causal attention과 과거 세그먼트를 누적한 압축 선형 메모리를 한 블록에서 결합해 제한된 메모리로 매우 긴 입력을 처리합니다.',
    intuition: '최근 페이지는 원문으로 읽고, 앞서 읽은 페이지는 계속 갱신되는 압축 노트에서 찾아봅니다.',
    formula: String.raw`M_s=M_{s-1}+\phi(K_s)^\top V_s,\quad o_s=\sigma(\beta)A_{\mathrm{local}}+(1-\sigma(\beta))A_{\mathrm{memory}}`,
    formulaNote: '압축 메모리 M은 세그먼트가 넘어가도 고정 크기로 갱신되며, 학습된 게이트가 로컬 attention과 메모리 조회를 섞습니다.',
    complexity: '고정 세그먼트에서 O(nwd)',
    memory: '고정 압축 메모리 + 로컬 창',
    exactness: '로컬 정확 + 장기 압축',
    kvCache: '세그먼트 로컬 KV',
    comparedWithSelfAttention: '모든 과거 토큰을 개별 KV로 보관하지 않고 세그먼트별 정보를 고정 크기 메모리에 누적합니다. 장기 문맥은 압축되므로 직접 dense 재조회와는 다릅니다.',
    strengths: ['입력 길이와 무관한 장기 메모리', '로컬 정확도와 장기 요약 결합', '스트리밍 추론 가능'],
    tradeoffs: ['압축 과정에서 세부 정보 손실 가능', '대규모 공개 제품 모델 채택은 확인되지 않음', '세그먼트·메모리 구현이 복잡'],
    paper: {
      title: 'Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention',
      venue: 'arXiv 2024',
      url: 'https://arxiv.org/abs/2404.07143'
    },
    models: [
      { name: 'Infini-Transformer 1B / 8B', note: '1M passkey와 500K 책 요약 연구 실험', url: 'https://arxiv.org/abs/2404.07143' }
    ],
    communityArticles: [
      { title: 'Infini-attention 논문 소개', url: 'https://discuss.pytorch.kr/t/2024-04-08-04-14-ml-top-ml-papers-of-the-week/4079' }
    ],
    simulator: 'performer',
    pattern: 'local-global',
    tags: ['compressive memory', 'infinite context', 'linear memory', 'Google']
  },
  {
    id: 'gated-deltanet',
    name: 'Gated DeltaNet',
    koreanName: '게이티드 델타넷',
    shortName: 'Gated DeltaNet',
    year: 2024,
    family: '선형·근사',
    status: '실전 채택',
    kind: 'architecture',
    summary: '행렬 상태에서 불필요한 기억은 게이트로 지우고, delta rule로 현재 key에 해당하는 예측 오차만 수정하는 선형 어텐션 구조입니다.',
    intuition: '고정 크기 메모장에서 오래된 내용을 선택적으로 지우고, 새 정보가 기존 예측과 다른 부분만 정정합니다.',
    formula: String.raw`S_t=G_t\odot S_{t-1}+\beta_t k_t\left(v_t-S_{t-1}^{\top}k_t\right)^\top,\quad o_t=S_t^\top q_t`,
    formulaNote: '게이트 Gₜ는 빠른 망각을, delta 항은 특정 key에 대한 표적 수정을 담당합니다. 병렬 청크 알고리즘으로 학습할 수 있습니다.',
    complexity: '토큰당 선형 상태 갱신',
    memory: '고정 크기 행렬 상태',
    exactness: '상태 기반 대체 구조',
    kvCache: '전체 KV 대신 recurrent state',
    comparedWithSelfAttention: '과거 토큰별 점수와 KV를 만들지 않고 하나의 행렬 상태에 누적합니다. 선형 비용을 얻는 대신 임의의 과거 토큰을 독립적으로 다시 읽을 수는 없습니다.',
    strengths: ['고정 메모리와 선형 디코딩', '게이트와 delta rule의 선택적 기억', '현대 하이브리드 LLM에서 실제 채택'],
    tradeoffs: ['정확한 장거리 검색은 full attention보다 불리할 수 있음', '전용 recurrent·chunk 커널 필요', '상태 차원이 새 설계 변수'],
    paper: {
      title: 'Gated Delta Networks: Improving Mamba2 with Delta Rule',
      venue: 'ICLR 2025',
      url: 'https://arxiv.org/abs/2412.06464'
    },
    models: [
      { name: 'Qwen3-Next 80B-A3B', note: '전체 층의 75%에 Gated DeltaNet 사용', url: 'https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct' },
      { name: 'Qwen3.5 397B-A17B', note: 'GDN과 gated full attention의 3:1 하이브리드', url: 'https://huggingface.co/Qwen/Qwen3.5-397B-A17B' }
    ],
    communityArticles: [
      { title: 'Qwen3-Next의 Gated DeltaNet 하이브리드', url: 'https://discuss.pytorch.kr/t/qwen3-next-qwen/7743' },
      { title: 'Qwen3.5 모델 아키텍처 소개', url: 'https://discuss.pytorch.kr/t/qwen3-5-native-multimodal-agent-model/9013' }
    ],
    simulator: 'linear',
    pattern: 'dynamic',
    tags: ['linear attention', 'delta rule', 'gating', 'Qwen']
  },
  {
    id: 'lightning-attention',
    name: 'Lightning Attention',
    koreanName: '라이트닝 어텐션',
    shortName: 'Lightning',
    year: 2024,
    family: '선형·근사',
    status: '실전 채택',
    kind: 'architecture',
    summary: '선형 어텐션을 intra-block과 inter-block 계산으로 나누고 누적 상태를 블록 경계에서만 전달해, 문맥 길이가 늘어도 안정적인 학습 속도를 목표로 합니다.',
    intuition: '페이지 안에서는 토큰을 함께 계산하고, 페이지 사이에는 작은 요약 상태만 넘겨 긴 책을 처리합니다.',
    formula: String.raw`O_b=\phi(Q_b)\left(S_{b-1}+\phi(K_b)^\top V_b\right),\quad S_b=S_{b-1}+\phi(K_b)^\top V_b`,
    formulaNote: '실제 causal 구현은 블록 내부 마스크와 블록 간 누적을 분리합니다. 핵심은 토큰별 cumsum 병목을 블록 행렬곱으로 바꾸는 것입니다.',
    complexity: 'O(nd²), 길이에 선형',
    memory: '고정 상태 + 블록 버퍼',
    exactness: '선형 어텐션 대체',
    kvCache: '고정 recurrent state',
    comparedWithSelfAttention: 'n×n softmax 점수표 대신 블록별 선형 상태를 사용합니다. 이론적 선형성뿐 아니라 긴 길이에서 실제 GPU 처리량을 유지하도록 계산 순서를 설계합니다.',
    strengths: ['긴 문맥에서 일정한 학습 처리량 목표', '블록 GEMM으로 GPU 활용', '백만 토큰급 모델에 실제 적용'],
    tradeoffs: ['softmax attention과 동일한 연산은 아님', '긴 문맥 검색은 하이브리드 층에 의존', '전용 커널·병렬 전략 필요'],
    paper: {
      title: 'Various Lengths, Constant Speed: Efficient Language Modeling with Lightning Attention',
      venue: 'arXiv 2024',
      url: 'https://arxiv.org/abs/2405.17381'
    },
    models: [
      { name: 'MiniMax-Text-01', note: 'Lightning Attention 기반 456B MoE와 1M 학습 문맥', url: 'https://arxiv.org/abs/2501.08313' },
      { name: 'MiniMax-VL-01', note: '동일 백본을 확장한 비전·언어 모델', url: 'https://arxiv.org/abs/2501.08313' }
    ],
    communityArticles: [
      { title: 'MiniMax-01과 Lightning Attention 소개', url: 'https://discuss.pytorch.kr/t/2025-01-13-01-19-ml-top-ml-papers-of-the-week/5917' },
      { title: 'cuLA가 지원하는 최신 선형 어텐션', url: 'https://discuss.pytorch.kr/t/cula-cuda-linear-attention-nvidia-blackwell-hopper-gpu-cuda/9658' }
    ],
    simulator: 'performer',
    pattern: 'causal',
    tags: ['linear attention', 'blockwise', 'MiniMax', 'million context']
  },
  {
    id: 'mixture-of-block-attention',
    name: 'Mixture of Block Attention',
    koreanName: '블록 어텐션 혼합',
    shortName: 'MoBA',
    year: 2025,
    family: '희소 패턴',
    status: '실전 채택',
    kind: 'pattern',
    summary: '문맥을 KV 블록으로 나누고 각 query가 라우터 점수 상위 블록에만 어텐션하도록 하여, MoE의 동적 라우팅 원리를 긴 문맥 attention에 적용합니다.',
    intuition: '책 전체를 펼치지 않고 질문과 가장 관련 있는 몇 개 장을 먼저 고른 뒤 그 장의 원문만 자세히 읽습니다.',
    formula: String.raw`\mathcal B_i=\operatorname{TopK}_b\,q_i^\top\bar{k}_b,\quad o_i=\operatorname{Attn}\!\left(q_i,K_{\mathcal B_i},V_{\mathcal B_i}\right)`,
    formulaNote: '블록 대표 key로 라우팅한 뒤 선택된 블록 안에서는 정확한 causal attention을 계산합니다. 학습 초기는 full attention으로 자연스럽게 전환할 수 있습니다.',
    complexity: '선택 블록 수에 선형',
    memory: '동적 희소 블록',
    exactness: '선택 블록 안에서 정확',
    kvCache: '전체 KV + 선택적 읽기',
    comparedWithSelfAttention: '미리 정한 창 대신 query 내용에 따라 읽을 블록을 동적으로 선택합니다. 전체 KV는 남지만 실제 점수 계산과 읽기 대역폭을 희소화합니다.',
    strengths: ['내용 기반 블록 라우팅', 'full에서 sparse로 연속 전환', 'Kimi 장문 서비스에 실제 배포'],
    tradeoffs: ['라우터가 관련 블록을 놓칠 수 있음', 'KV 저장량 자체는 자동으로 줄지 않음', '효율적인 블록 커널 필요'],
    paper: {
      title: 'MoBA: Mixture of Block Attention for Long-Context LLMs',
      venue: 'arXiv 2025',
      url: 'https://arxiv.org/abs/2502.13189'
    },
    models: [
      { name: 'Kimi long-context service', note: '긴 문맥 요청 처리에 MoBA를 실서비스 배포', url: 'https://arxiv.org/abs/2502.13189' },
      { name: 'MoBA research checkpoints', note: 'full·sparse 전환과 최대 10M 문맥 실험', url: 'https://github.com/MoonshotAI/MoBA' }
    ],
    communityArticles: [
      { title: 'MoBA 블록 어텐션과 Kimi 적용 소개', url: 'https://discuss.pytorch.kr/t/moba-feat-moonshotai/11324' }
    ],
    simulator: 'nsa',
    pattern: 'block',
    tags: ['sparse attention', 'block routing', 'MoE', 'Kimi']
  },
  {
    id: 'deepseek-sparse-attention',
    name: 'DeepSeek Sparse Attention',
    koreanName: '딥시크 희소 어텐션',
    shortName: 'DSA',
    year: 2025,
    family: '희소 패턴',
    status: '실전 채택',
    kind: 'pattern',
    summary: '경량 lightning indexer가 query마다 중요한 과거 토큰을 점수화하고 top-k 토큰의 KV만 읽어, 긴 문맥의 세밀한 검색과 희소 계산을 결합합니다.',
    intuition: '작은 색인기가 먼저 전체 문서에서 관련 문장 후보를 고르고, 본 어텐션은 선택된 원문만 정밀하게 읽습니다.',
    formula: String.raw`I_t=\operatorname{TopK}_j\,s(q_t,k_j^{I}),\quad o_t=\operatorname{Attn}(q_t,K_{I_t},V_{I_t})`,
    formulaNote: '저차원 indexer 점수를 full attention 분포에 맞춰 학습한 뒤, 선택된 토큰에만 MLA 기반 core attention을 수행합니다.',
    complexity: 'core attention O(nkd)',
    memory: '전체 latent KV + top-k 읽기',
    exactness: '학습된 토큰 선택',
    kvCache: 'MLA latent + indexer key',
    comparedWithSelfAttention: '모든 과거 토큰에 비싼 core attention을 계산하지 않고 경량 인덱서가 토큰 단위 후보를 선택합니다. 선택 실패 가능성과 인덱서 비용이 새로 생깁니다.',
    strengths: ['토큰 단위 세밀한 희소 검색', 'MLA와 결합한 긴 문맥 효율', '공개 대형 모델에 실제 채택'],
    tradeoffs: ['인덱서 학습과 별도 캐시 필요', 'top-k 선택이 정보 병목이 될 수 있음', '전용 희소 커널 의존'],
    paper: {
      title: 'DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention',
      venue: 'DeepSeek 2025',
      url: 'https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf'
    },
    models: [
      { name: 'DeepSeek-V3.2 / V3.2-Exp', note: 'MLA 위에 DSA를 도입한 공개 추론 모델', url: 'https://github.com/deepseek-ai/DeepSeek-V3.2-Exp' },
      { name: 'GLM-5', note: '장문 추론 효율을 위해 DSA 채택', url: 'https://huggingface.co/zai-org/GLM-5' }
    ],
    communityArticles: [
      { title: 'GLM-5의 DeepSeek Sparse Attention 소개', url: 'https://discuss.pytorch.kr/t/zihpu-ai-glm-5/9003' },
      { title: '최신 LLM의 KV Sharing·Compressed Attention', url: 'https://discuss.pytorch.kr/t/llm-kv-sharing-mhc-compressed-attention-feat-sebastian-raschka/10256' }
    ],
    simulator: 'nsa',
    pattern: 'dynamic',
    tags: ['sparse attention', 'top-k', 'indexer', 'DeepSeek', 'GLM']
  },
  {
    id: 'qwen-sparse-attention',
    name: 'Qwen Sparse Attention',
    koreanName: '큐웬 희소 어텐션',
    shortName: 'QSA',
    year: 2026,
    family: '희소 패턴',
    status: '실전 채택',
    kind: 'pattern',
    summary: '경량 인덱서가 key를 마이크로 블록 단위로 먼저 압축하고 관련 블록을 선택해, 토큰 단위 인덱싱 자체의 제곱 비용까지 줄이는 Qwen의 최신 희소 어텐션입니다.',
    intuition: '문장 하나씩 전부 색인하지 않고 짧은 문단별 요약을 먼저 비교한 뒤, 선택된 문단의 토큰만 읽습니다.',
    formula: String.raw`\bar{k}_b=\operatorname{Pool}(K_{br:(b+1)r}),\quad \mathcal B_i=\operatorname{TopK}_b q_i^\top\bar{k}_b`,
    formulaNote: 'r개 토큰을 하나의 마이크로 블록으로 압축해 indexer 계산을 약 1/r로 줄이고, 선택 마스크를 원래 토큰 해상도로 확장합니다.',
    complexity: 'indexer O(n²/r) + sparse core',
    memory: '압축 indexer + 선택 블록',
    exactness: '학습된 블록 선택',
    kvCache: 'GDN 상태 + QSA 계층 KV',
    comparedWithSelfAttention: 'dense attention 층을 유지하되 어떤 영역을 읽을지 압축 블록 인덱서가 고릅니다. DSA의 토큰 단위 인덱서보다 후보 탐색 비용을 줄이는 데 초점을 둡니다.',
    strengths: ['인덱서 비용까지 압축', 'Gated DeltaNet과 역할 분담', '백만 토큰 prefill을 겨냥한 설계'],
    tradeoffs: ['아주 최신 구조로 커널 지원이 초기', '블록 풀링에서 세밀한 신호 손실 가능', 'Qwen 전용 하이브리드 설계 의존'],
    paper: {
      title: 'On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability',
      venue: 'Qwen Technical Report 2026',
      url: 'https://arxiv.org/abs/2608.30320'
    },
    models: [
      { name: 'Qwen3.8-Flash-Next 125B-A6B', note: '3개 GDN 층마다 1개 QSA 층을 배치', url: 'https://github.com/QwenLM/Qwen3.8-Flash-Next' }
    ],
    communityArticles: [
      { title: 'Qwen3.8-Flash-Next와 Qwen Sparse Attention', url: 'https://discuss.pytorch.kr/t/qwen3-8-flash-next-1-9-qwen3-7-plus-397b-a17b-125b-a6b/11730' }
    ],
    simulator: 'nsa',
    pattern: 'block',
    tags: ['sparse attention', 'micro-block', 'compressed indexer', 'Qwen']
  },
  {
    id: 'attention-residuals',
    name: 'Attention Residuals',
    koreanName: '어텐션 레지듀얼',
    shortName: 'AttnRes',
    year: 2026,
    family: '신흥 구조',
    status: '연구 단계',
    kind: 'architecture',
    summary: '각 층의 출력을 모두 같은 가중치로 더하는 표준 residual 대신, 현재 층이 이전 층·블록 표현을 내용에 따라 softmax로 선택해 읽도록 만든 깊이 방향 어텐션입니다.',
    intuition: '모든 이전 작업물을 무조건 쌓지 않고, 현재 단계에 필요한 중간 결과만 골라 다음 계산에 가져옵니다.',
    formula: String.raw`h_l=F_l\!\left(\sum_{j<l}\alpha_{l,j}v_j\right),\quad \alpha_{l,:}=\operatorname{softmax}(q_lK_{<l}^{\top})`,
    formulaNote: '이 수식의 Q/K/V는 토큰 위치가 아니라 이전 Transformer 층 또는 블록의 표현을 가리킵니다. Block AttnRes는 층을 묶어 메모리를 줄입니다.',
    complexity: 'Full O(L²d), Block O(LBd)',
    memory: '이전 층 또는 블록 표현',
    exactness: '학습된 depth-wise 선택',
    kvCache: '토큰 KV 구조는 별도',
    comparedWithSelfAttention: '토큰 간 어텐션을 대체하지 않고 residual stream의 층 간 정보 흐름을 바꿉니다. 따라서 기존 attention과 함께 쓰이는 직교적인 Transformer 구조 변경입니다.',
    strengths: ['층별 기여도 희석 완화', '입력 의존적인 깊이 방향 선택', '기존 attention 백본과 결합 가능'],
    tradeoffs: ['토큰 attention 비용은 줄이지 않음', '이전 층 표현 저장·통신 비용', '현재는 연구·사전학습 검증 단계'],
    paper: {
      title: 'Attention Residuals',
      venue: 'arXiv 2026',
      url: 'https://arxiv.org/abs/2603.15031'
    },
    models: [
      { name: 'Kimi Linear + AttnRes 48B-A3B', note: '1.4T 토큰 사전학습으로 Block AttnRes 검증', url: 'https://arxiv.org/abs/2603.15031' }
    ],
    communityArticles: [
      { title: 'MoonshotAI Attention Residuals 소개', url: 'https://discuss.pytorch.kr/t/attention-residuals-moonshotai/9362' }
    ],
    simulator: 'depth',
    pattern: 'full',
    tags: ['residual', 'depth attention', 'Kimi', 'cross-layer']
  },
  {
    id: 'cross-layer-attention',
    name: 'Cross-Layer Attention / KV Sharing',
    koreanName: '크로스 레이어 어텐션',
    shortName: 'CLA',
    year: 2024,
    family: 'KV 효율화',
    status: '실전 채택',
    kind: 'architecture',
    summary: '각 층의 Q는 독립적으로 유지하면서 인접한 여러 Transformer 층이 같은 K/V 투영과 캐시를 공유해 깊이 방향의 KV 중복을 줄입니다.',
    intuition: '층마다 질문은 새로 만들되, 여러 층이 같은 색인과 자료 창고를 공동으로 사용합니다.',
    formula: String.raw`Q^{(l)}=X^{(l)}W_Q^{(l)},\quad K^{(l)}=K^{(r(l))},\;V^{(l)}=V^{(r(l))}`,
    formulaNote: 'r(l)은 층 l이 K/V를 가져오는 대표 층입니다. 공유 비율이 높을수록 캐시는 줄지만 층별 K/V 표현력도 함께 줄어듭니다.',
    complexity: 'attention O(n²d)',
    memory: '공유 층 수에 반비례한 KV',
    exactness: '공유 K/V에서 정확',
    kvCache: '논문에서 MQA 대비 추가 2× 절감',
    comparedWithSelfAttention: 'MQA/GQA가 한 층 안의 헤드 사이에서 K/V를 공유한다면 CLA는 여러 층 사이에서도 K/V를 재사용합니다. 토큰 연결 범위는 그대로 유지됩니다.',
    strengths: ['헤드 공유와 중첩 가능한 KV 절감', '각 층의 Q 패턴은 독립 유지', '소형 공개 모델에서 실제 채택'],
    tradeoffs: ['층별 K/V 표현 용량 감소', '어떤 층끼리 공유할지 설계 필요', 'prefill 계산 절감은 제한적'],
    paper: {
      title: 'Reducing Transformer Key-Value Cache Size with Cross-Layer Attention',
      venue: 'NeurIPS 2024',
      url: 'https://arxiv.org/abs/2405.12981'
    },
    models: [
      { name: 'CLA 1B / 3B 연구 모델', note: 'MQA 대비 KV를 추가로 절반까지 줄이는 실험', url: 'https://arxiv.org/abs/2405.12981' },
      { name: 'Gemma 4 E2B / E4B', note: '일부 층이 같은 유형의 이전 층 KV를 재사용', url: 'https://arxiv.org/abs/2607.02770' }
    ],
    communityArticles: [
      { title: 'Gemma 4와 Cross-Layer KV Sharing', url: 'https://discuss.pytorch.kr/t/llm-kv-sharing-mhc-compressed-attention-feat-sebastian-raschka/10256' }
    ],
    simulator: 'cla',
    pattern: 'causal',
    tags: ['KV sharing', 'cross-layer', 'Gemma 4', 'cache']
  },
  {
    id: 'compressed-convolutional-attention',
    name: 'Compressed Convolutional Attention',
    koreanName: '압축 합성곱 어텐션',
    shortName: 'CCA',
    year: 2025,
    family: 'KV 효율화',
    status: '실전 채택',
    kind: 'architecture',
    summary: 'Q/K/V의 채널 차원을 작은 잠재공간으로 압축하고 Q/K에 저렴한 합성곱 시퀀스·채널 혼합을 더해, 캐시와 연산을 함께 줄이면서 표현력을 보완합니다.',
    intuition: '색인과 내용을 얇게 압축한 뒤, 이웃 토큰 정보를 작은 합성곱으로 보충하고 그 공간에서 어텐션합니다.',
    formula: String.raw`Q_c=\operatorname{Conv}(XW_Q^c),\;K_c=\operatorname{Conv}(XW_K^c),\;V_c=XW_V^c,\quad O=\operatorname{Attn}(Q_c,K_c,V_c)W_O`,
    formulaNote: 'MLA처럼 잠재 차원을 쓰지만 core attention 자체를 압축 공간에서 수행합니다. CCGQA는 여기에 GQA 헤드 공유를 함께 적용합니다.',
    complexity: 'O(n²d_c), d_c≪d',
    memory: '압축 KV O(nd_c)',
    exactness: '학습된 압축 공간 attention',
    kvCache: 'CCGQA 기준 MHA 대비 최대 8× 절감 보고',
    comparedWithSelfAttention: '토큰 수는 유지하되 Q/K/V 채널 폭을 줄여 점수 계산과 캐시를 동시에 압축합니다. 합성곱 혼합이 압축으로 잃는 국소 문맥을 보완합니다.',
    strengths: ['연산량과 KV 캐시를 함께 절감', 'GQA와 직교적으로 결합', '압축 Q/K의 국소 정보 보강'],
    tradeoffs: ['압축 차원 선택에 따른 품질 위험', '표준 SDPA 커널을 그대로 쓰기 어려움', '공개 채택 사례가 아직 적음'],
    paper: {
      title: 'Compressed Convolutional Attention: Efficient Attention in a Compressed Latent Space',
      venue: 'arXiv 2025',
      url: 'https://arxiv.org/abs/2510.04476'
    },
    models: [
      { name: 'ZAYA1-8B', note: 'CCA를 적용한 8B 오픈웨이트 추론 모델', url: 'https://huggingface.co/Zyphra/ZAYA1-8B' }
    ],
    communityArticles: [
      { title: 'ZAYA1-8B와 Compressed Convolutional Attention', url: 'https://discuss.pytorch.kr/t/llm-kv-sharing-mhc-compressed-attention-feat-sebastian-raschka/10256' }
    ],
    simulator: 'cca',
    pattern: 'causal',
    tags: ['compressed attention', 'convolution', 'latent', 'ZAYA1']
  },
  {
    id: 'hybrid-compressed-attention',
    name: 'Compressed Sparse + Heavily Compressed Attention',
    koreanName: '하이브리드 압축 어텐션',
    shortName: 'CSA + HCA',
    year: 2026,
    family: '신흥 구조',
    status: '실전 채택',
    kind: 'architecture',
    summary: '여러 과거 토큰을 하나의 KV 엔트리로 시퀀스 방향 압축한 뒤, 가벼운 압축+희소 선택 CSA와 강한 압축+dense 조회 HCA를 교대해 세밀한 검색과 전역 요약을 결합합니다.',
    intuition: '일부 층은 짧게 압축한 문단 중 관련 부분을 고르고, 다른 층은 훨씬 강하게 요약한 전체 책을 빠짐없이 읽습니다.',
    formula: String.raw`\widetilde{KV}_b=\operatorname{Compress}(KV_{bm:(b+1)m}),\quad O_{CSA}=\operatorname{Attn}(Q,\widetilde{KV}_{TopK}),\;O_{HCA}=\operatorname{Attn}(Q,\widetilde{KV}^{\,m'\gg m})`,
    formulaNote: 'CSA는 비교적 작은 압축률 뒤 DSA식 top-k를 쓰고, HCA는 큰 압축률로 짧아진 전체 캐시에 dense attention을 수행합니다. 최근 토큰은 별도 로컬 창으로 보존합니다.',
    complexity: '압축률·top-k에 따른 희소 비용',
    memory: '시퀀스 압축 KV + 로컬 창',
    exactness: '학습된 압축·희소 혼합',
    kvCache: 'DeepSeek-V3.2 대비 약 10% 보고',
    comparedWithSelfAttention: 'MLA가 토큰별 채널 차원을 줄이는 것과 달리 여러 토큰을 하나의 KV로 합쳐 캐시 길이 자체를 줄입니다. 압축 손실을 CSA/HCA 교대와 로컬 창으로 보완합니다.',
    strengths: ['KV 캐시 길이 자체를 압축', '희소 정밀 검색과 저렴한 전역 커버리지 결합', '백만 토큰 모델에 실제 채택'],
    tradeoffs: ['시퀀스 압축에서 세부 정보 손실 가능', '압축기·인덱서·전용 커널이 모두 필요', '아주 최신 구조로 독립 검증이 초기'],
    paper: {
      title: 'DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence',
      venue: 'DeepSeek 2026',
      url: 'https://fe-static.deepseek.com/chat/transparency/deepseek-V4-model-card-EN.pdf'
    },
    models: [
      { name: 'DeepSeek-V4-Pro', note: 'CSA/HCA 하이브리드로 1M 기본 문맥 지원', url: 'https://deepseek.com/en/news/v4-preview/' },
      { name: 'DeepSeek-V4-Flash', note: '동일 압축 어텐션을 사용한 경량 활성 모델', url: 'https://deepseek.com/en/news/v4-preview/' }
    ],
    communityArticles: [
      { title: 'DeepSeek V4의 CSA·HCA 구조 해설', url: 'https://discuss.pytorch.kr/t/llm-kv-sharing-mhc-compressed-attention-feat-sebastian-raschka/10256' },
      { title: 'DeepSeek V4-Pro·Flash 모델 소개', url: 'https://discuss.pytorch.kr/t/deepseek-100-moe-deepseek-v4-pro-deepseek-v4-flash/9890' }
    ],
    simulator: 'nsa',
    pattern: 'dynamic',
    tags: ['sequence compression', 'CSA', 'HCA', 'DeepSeek V4', 'million context']
  }
] satisfies AttentionTechnique[]).sort((left, right) => left.year - right.year);

export const sourceCount = new Set(techniques.map((technique) => technique.paper.url)).size;
