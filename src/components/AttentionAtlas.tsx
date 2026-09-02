import { createContext, lazy, Suspense, useContext, useEffect, useMemo, useState } from 'react';
import katex from 'katex';
import {
  families,
  sourceCount,
  techniques,
  type AttentionFamily,
  type AttentionTechnique
} from '../data/attentionTechniques';
import {
  defaultVectorScales,
  demoEmbeddings,
  demoTokens,
  formatNumber,
  patternIsActive,
  simulateAttention,
  type VectorScales
} from '../lib/attentionMath';
import { getPytorchSnippet } from '../data/pytorchSnippets';
import {
  familyNames,
  getTechniqueCopy,
  type Language
} from '../data/attentionTechniqueTranslations';

const VectorSpace3D = lazy(() => import('./VectorSpace3D'));

const familyColors: Record<AttentionFamily, string> = {
  '기초 구조': 'lime',
  'KV 효율화': 'cyan',
  '희소 패턴': 'orange',
  '선형·근사': 'violet',
  '실행 최적화': 'blue',
  '신흥 구조': 'rose'
};

const abbreviatedTechniqueIds = new Set([
  'multi-head-attention',
  'multi-query-attention',
  'grouped-query-attention',
  'multi-head-latent-attention',
  'sliding-window-attention',
  'lsh-attention',
  'native-sparse-attention',
  'mixture-of-block-attention',
  'deepseek-sparse-attention',
  'qwen-sparse-attention',
  'attention-residuals',
  'cross-layer-attention',
  'compressed-convolutional-attention',
  'hybrid-compressed-attention'
]);

const navigationSectionIds = ['top', 'atlas', 'compare', 'simulator', 'pytorch-code', 'models'] as const;
type NavigationSectionId = typeof navigationSectionIds[number];

const LanguageContext = createContext<Language>('ko');

const demoTokensByLanguage: Record<Language, string[]> = {
  ko: demoTokens,
  en: ['I', 'am', 'learning', 'attention']
};

function useLanguage() {
  return useContext(LanguageContext);
}

function tr(language: Language, korean: string, english: string) {
  return language === 'ko' ? korean : english;
}

function TechniqueShortName({ technique }: { technique: AttentionTechnique }) {
  if (!abbreviatedTechniqueIds.has(technique.id)) return <>{technique.shortName}</>;
  return (
    <abbr
      className="technique-abbr"
      title={technique.name}
      aria-label={`${technique.shortName}: ${technique.name}`}
    >
      {technique.shortName}
    </abbr>
  );
}

function getTechniqueOptionLabel(technique: AttentionTechnique) {
  return abbreviatedTechniqueIds.has(technique.id)
    ? `${technique.shortName} — ${technique.name}`
    : technique.shortName;
}

function getSteps(language: Language) {
  return language === 'ko'
    ? [
        { id: 0, title: '입력', label: '토큰 → 임베딩' },
        { id: 1, title: '투영', label: 'XWᑫ, XWᴷ, XWⱽ' },
        { id: 2, title: '점수', label: 'QKᵀ / √dₖ' },
        { id: 3, title: '정규화', label: 'Mask → Softmax' },
        { id: 4, title: '출력', label: '가중합 Σ αV' }
      ]
    : [
        { id: 0, title: 'Input', label: 'tokens → embeddings' },
        { id: 1, title: 'Projection', label: 'XWᑫ, XWᴷ, XWⱽ' },
        { id: 2, title: 'Scores', label: 'QKᵀ / √dₖ' },
        { id: 3, title: 'Normalize', label: 'mask → softmax' },
        { id: 4, title: 'Output', label: 'weighted sum Σ αV' }
      ];
}

function Formula({ latex, block = false }: { latex: string; block?: boolean }) {
  const html = useMemo(
    () => katex.renderToString(latex, { throwOnError: false, displayMode: block }),
    [latex, block]
  );
  return <span className={block ? 'formula formula--block' : 'formula'} dangerouslySetInnerHTML={{ __html: html }} />;
}

function ArrowIcon() {
  return <span aria-hidden="true">↗</span>;
}

function PatternGrid({ technique, size = 8 }: { technique: AttentionTechnique; size?: number }) {
  const language = useLanguage();
  return (
    <div
      className="pattern-grid"
      style={{ gridTemplateColumns: `repeat(${size}, 1fr)` }}
      role="img"
      aria-label={`${technique.shortName} ${tr(language, '연결 패턴', 'connection pattern')}`}
    >
      {Array.from({ length: size * size }, (_, index) => {
        const row = Math.floor(index / size);
        const column = index % size;
        const active = patternIsActive(technique.pattern, row, column, size);
        return <span key={index} className={active ? 'is-active' : ''} />;
      })}
    </div>
  );
}

function TechniqueCard({
  technique,
  active,
  onSelect
}: {
  technique: AttentionTechnique;
  active: boolean;
  onSelect: () => void;
}) {
  const language = useLanguage();
  const copy = getTechniqueCopy(technique, language);
  return (
    <button className={`tech-card ${active ? 'is-active' : ''}`} onClick={onSelect} type="button">
      <span className={`family-dot family-dot--${familyColors[technique.family]}`} />
      <span className="tech-card__copy">
        <span className="tech-card__topline">
          <span><TechniqueShortName technique={technique} /></span>
          <small>{technique.year}</small>
        </span>
        <span className="tech-card__name">{copy.listName}</span>
        <span className="tech-card__meta">{copy.family} · {copy.status}</span>
      </span>
      <PatternGrid technique={technique} size={5} />
    </button>
  );
}

type VectorTone = 'input' | 'q' | 'k' | 'v' | 'output';

function MiniVector({ values, tone, label }: { values: number[]; tone: VectorTone; label: string }) {
  return (
    <span className={`mini-vector mini-vector--${tone}`} role="img" aria-label={`${label}: ${values.map(formatNumber).join(', ')}`}>
      {values.map((value, index) => (
        <i key={index} className={value < 0 ? 'is-negative' : ''}>
          <b style={{ '--vector-fill': `${Math.min(Math.abs(value) / 2.4, 1) * 50}%` } as React.CSSProperties} />
        </i>
      ))}
    </span>
  );
}

function VectorBars({ values, tone, label }: { values: number[]; tone: VectorTone; label: string }) {
  return (
    <div className={`vector-bars vector-bars--${tone}`} role="img" aria-label={`${label}: ${values.map(formatNumber).join(', ')}`}>
      {values.map((value, index) => (
        <span key={index}>
          <small>d{index + 1}</small>
          <i><b className={value < 0 ? 'is-negative' : ''} style={{ '--vector-width': `${Math.min(Math.abs(value) / 2.4, 1) * 50}%` } as React.CSSProperties} /></i>
          <em>{formatNumber(value)}</em>
        </span>
      ))}
    </div>
  );
}

function DetailFlowPreview({ technique }: { technique: AttentionTechnique }) {
  const language = useLanguage();
  const tokens = demoTokensByLanguage[language];
  const queryIndex = tokens.length - 1;
  const simulation = simulateAttention(technique.simulator, 2);
  const weights = simulation.weights[queryIndex];

  return (
    <div className="detail-flow-preview">
      <div className="detail-flow-preview__header">
        <div>
          <span className="section-label">{tr(language, '한 토큰의 연산 경로', 'One-token computation')}</span>
          <strong>{tr(language, `“${tokens[queryIndex]}”가 문맥을 읽는 경로`, `How “${tokens[queryIndex]}” reads its context`)}</strong>
        </div>
        <a href="#simulator">{tr(language, '숫자를 바꿔 실험하기', 'Change the values')} <span aria-hidden="true">↓</span></a>
      </div>
      <div className="detail-flow-preview__track" aria-label={`${technique.shortName} ${tr(language, '축약 연산 흐름', 'condensed computation')}`}>
        <div className="detail-flow-node">
          <small>01 · INPUT</small>
          <b>{tokens[queryIndex]}</b>
          <MiniVector values={demoEmbeddings[queryIndex]} tone="input" label={tr(language, '입력 임베딩', 'input embedding')} />
        </div>
        <span className="detail-flow-arrow" aria-hidden="true">→</span>
        <div className="detail-flow-node detail-flow-node--kv">
          <small>02 · QUERY ↔ KV</small>
          <div className="detail-flow-query"><b>Q</b><MiniVector values={simulation.q[queryIndex]} tone="q" label={tr(language, 'Query 벡터', 'Query vector')} /></div>
          <div className="detail-kv-bank">
            {tokens.map((token, index) => (
              <span key={token}>
                <em>{token}</em>
                <MiniVector values={simulation.k[index]} tone="k" label={`${token} Key ${tr(language, '벡터', 'vector')}`} />
                <MiniVector values={simulation.v[index]} tone="v" label={`${token} Value ${tr(language, '벡터', 'vector')}`} />
              </span>
            ))}
          </div>
        </div>
        <span className="detail-flow-arrow" aria-hidden="true">→</span>
        <div className="detail-flow-node">
          <small>03 · ATTENTION α</small>
          <div className="detail-weight-stack">
            {weights.map((weight, index) => (
              <span key={tokens[index]}>
                <em>{tokens[index]}</em>
                <i><b className={weight < 0 ? 'is-negative' : ''} style={{ width: `${Math.min(Math.abs(weight) * 100, 100)}%` }} /></i>
                <strong>{formatNumber(weight)}</strong>
              </span>
            ))}
          </div>
        </div>
        <span className="detail-flow-arrow" aria-hidden="true">→</span>
        <div className="detail-flow-node detail-flow-node--output">
          <small>04 · Σ αV</small>
          <b>{tr(language, '문맥이 섞인 출력', 'Context-mixed output')}</b>
          <MiniVector values={simulation.output[queryIndex]} tone="output" label={tr(language, '어텐션 출력 벡터', 'attention output vector')} />
        </div>
      </div>
      <p>{tr(language, '청록은 Key, 주황은 Value입니다. Query가 각 Key에 매긴 비율만큼 대응하는 Value가 출력에 섞입니다.', 'Teal marks Keys and orange marks Values. Each Value enters the output in proportion to the weight assigned to its Key.')}</p>
    </div>
  );
}

function DetailPanel({ technique }: { technique: AttentionTechnique }) {
  const language = useLanguage();
  const copy = getTechniqueCopy(technique, language);
  return (
    <article className="detail-panel" key={technique.id}>
      <div className="detail-panel__header">
        <div>
          <div className="eyebrow-row">
            <span className={`badge badge--${familyColors[technique.family]}`}>{copy.family}</span>
            <span className="status-badge">{copy.status}</span>
            <span className="year-badge">{technique.year}</span>
          </div>
          <h3>{technique.name}</h3>
          {copy.secondaryName && <p className="korean-name">{copy.secondaryName}</p>}
        </div>
        <PatternGrid technique={technique} />
      </div>

      <p className="detail-summary">{copy.summary}</p>

      <div className="intuition-card">
        <span>{tr(language, '직관', 'Intuition')}</span>
        <p>{copy.intuition}</p>
      </div>

      <DetailFlowPreview technique={technique} />

      <div className="formula-card">
        <div className="section-label">{tr(language, '수식', 'Formula')}</div>
        <Formula latex={technique.formula} block />
        <p>{copy.formulaNote}</p>
      </div>

      <div className="metric-grid">
        <div><span>{tr(language, '연산량', 'Compute')}</span><strong>{copy.complexity}</strong></div>
        <div><span>{tr(language, '메모리', 'Memory')}</span><strong>{copy.memory}</strong></div>
        <div><span>{tr(language, '정확성', 'Exactness')}</span><strong>{copy.exactness}</strong></div>
        <div><span>{tr(language, 'KV 캐시', 'KV cache')}</span><strong>{copy.kvCache}</strong></div>
      </div>

      <div className="comparison-callout">
        <span>{tr(language, '기본 셀프 어텐션과의 차이', 'Difference from baseline self-attention')}</span>
        <p>{copy.comparedWithSelfAttention}</p>
      </div>

      <div className="pros-cons">
        <div>
          <h4><span>+</span> {tr(language, '강점', 'Strengths')}</h4>
          <ul>{copy.strengths.map((item) => <li key={item}>{item}</li>)}</ul>
        </div>
        <div>
          <h4><span>△</span> {tr(language, '트레이드오프', 'Tradeoffs')}</h4>
          <ul>{copy.tradeoffs.map((item) => <li key={item}>{item}</li>)}</ul>
        </div>
      </div>

      <div className="evidence-block">
        <div className="paper-row">
          <div>
            <span className="section-label">{tr(language, '기원 / 대표 논문', 'Origin / representative paper')}</span>
            <strong>{technique.paper.title}</strong>
            <small>{technique.paper.venue}</small>
          </div>
          <a href={technique.paper.url} target="_blank" rel="noreferrer" aria-label={`${technique.paper.title} ${tr(language, '원문 열기', 'open paper')}`}>
            {tr(language, '원문', 'Paper')} <ArrowIcon />
          </a>
        </div>
        <div className="model-list">
          <span className="section-label">{tr(language, '확인된 모델 적용', 'Verified model use')}</span>
          {technique.models.map((model, index) => (
            <a href={model.url} target="_blank" rel="noreferrer" key={model.name}>
              <strong>{model.name}</strong>
              <span>{copy.modelNotes[index]}</span>
              <ArrowIcon />
            </a>
          ))}
        </div>
        {technique.communityArticles && technique.communityArticles.length > 0 && (
          <div className="community-list">
            <span className="section-label">{tr(language, 'PyTorchKR 관련 글', 'Related articles on PyTorchKR')}</span>
            {technique.communityArticles.map((article) => (
              <a href={article.url} target="_blank" rel="noreferrer" key={article.url}>
                <span>{article.title}</span>
                <ArrowIcon />
              </a>
            ))}
          </div>
        )}
      </div>
    </article>
  );
}

function Matrix({
  values,
  queryIndex,
  labels = true,
  signed = false
}: {
  values: number[][];
  queryIndex: number;
  labels?: boolean;
  signed?: boolean;
}) {
  const language = useLanguage();
  const tokens = demoTokensByLanguage[language];
  const flatValues = values.flat().filter(Number.isFinite).map(Math.abs);
  const max = Math.max(...flatValues, 0.001);
  return (
    <div className="matrix-wrap">
      {labels && <div className="matrix-corner">Q＼K</div>}
      {labels && tokens.map((token) => <div className="matrix-col-label" key={token}>{token}</div>)}
      {values.map((row, rowIndex) => (
        <div className="matrix-row" key={rowIndex}>
          {labels && <div className={`matrix-row-label ${rowIndex === queryIndex ? 'is-query' : ''}`}>{tokens[rowIndex]}</div>}
          {row.map((value, columnIndex) => {
            const alpha = Number.isFinite(value) ? Math.max(0.08, Math.abs(value) / max) : 0.025;
            const negative = signed && value < 0;
            return (
              <div
                className={`matrix-cell ${rowIndex === queryIndex ? 'is-query-row' : ''} ${negative ? 'is-negative' : ''}`}
                key={columnIndex}
                style={{ '--cell-alpha': alpha } as React.CSSProperties}
                title={`${tokens[rowIndex]} → ${tokens[columnIndex]}: ${formatNumber(value)}`}
              >
                {formatNumber(value)}
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}

function Vector({ values }: { values: number[] }) {
  return <span className="vector">[{values.map(formatNumber).join(', ')}]</span>;
}

function HeadDiagram({ technique }: { technique: AttentionTechnique }) {
  const language = useLanguage();
  const mode = technique.simulator;
  const kvHeads = mode === 'mqa' ? 1 : mode === 'gqa' ? 2 : mode === 'mla' ? 1 : 4;
  const isRelevant = ['mha', 'mqa', 'gqa', 'mla'].includes(mode);
  if (!isRelevant) return null;

  return (
    <div className="head-diagram">
      <div className="head-diagram__label">{tr(language, '헤드 / KV 구조', 'Head / KV structure')}</div>
      <div className="head-row">
        <span>Q heads</span>
        {Array.from({ length: 4 }, (_, index) => <b key={index}>Q{index + 1}</b>)}
      </div>
      <div className="head-links" aria-hidden="true">
        {Array.from({ length: 4 }, (_, index) => <i key={index}>↓</i>)}
      </div>
      <div className="head-row head-row--kv">
        <span>{mode === 'mla' ? 'latent' : 'KV heads'}</span>
        {Array.from({ length: kvHeads }, (_, index) => (
          <b key={index}>{mode === 'mla' ? 'cᴷⱽ' : `KV${index + 1}`}</b>
        ))}
      </div>
      <small>
        {mode === 'mha' && tr(language, '각 Q 헤드가 독립 K/V 헤드를 사용합니다.', 'Each Q head uses an independent K/V head.')}
        {mode === 'mqa' && tr(language, '모든 Q 헤드가 K/V 한 세트를 공유합니다.', 'All Q heads share one K/V head.')}
        {mode === 'gqa' && tr(language, 'Q 헤드 그룹마다 K/V 한 세트를 공유합니다.', 'Each Q-head group shares one K/V head.')}
        {mode === 'mla' && tr(language, '저차원 latent를 캐시하고 헤드 표현을 복원합니다.', 'A low-dimensional latent cache reconstructs head representations.')}
      </small>
    </div>
  );
}

function AttentionJourney({
  simulation,
  queryIndex,
  step,
  onStepChange
}: {
  simulation: ReturnType<typeof simulateAttention>;
  queryIndex: number;
  step: number;
  onStepChange: (step: number) => void;
}) {
  const language = useLanguage();
  const tokens = demoTokensByLanguage[language];
  const steps = getSteps(language);
  const queryToken = tokens[queryIndex];
  return (
    <div className="attention-journey">
      <div className="attention-journey__header">
        <div>
          <span className="section-label">{tr(language, '연산 지도', 'Computation map')}</span>
          <strong>{tr(language, `“${queryToken}” 한 토큰의 전체 연산 경로`, `Complete path for the token “${queryToken}”`)}</strong>
        </div>
        <p aria-live="polite"><b>{tr(language, `현재 ${step + 1}단계`, `Step ${step + 1} of 5`)}</b> · {steps[step].label}</p>
      </div>
      <div className="attention-journey__track" role="tablist" aria-label={tr(language, '어텐션 계산 단계와 현재 값', 'Attention steps and current values')}>
        <button type="button" role="tab" aria-selected={step === 0} className={step === 0 ? 'is-active' : ''} onClick={() => onStepChange(0)}>
          <small>01 · INPUT</small>
          <strong>{queryToken}</strong>
          <MiniVector values={demoEmbeddings[queryIndex]} tone="input" label={`${queryToken} ${tr(language, '입력 임베딩', 'input embedding')}`} />
          <span>{tr(language, '토큰 → 벡터 X', 'token → vector X')}</span>
        </button>

        <button type="button" role="tab" aria-selected={step === 1} className={step === 1 ? 'is-active' : ''} onClick={() => onStepChange(1)}>
          <small>02 · PROJECT</small>
          <div className="journey-query"><b>Q</b><MiniVector values={simulation.q[queryIndex]} tone="q" label={`${queryToken} Query`} /></div>
          <div className="journey-kv-bank">
            {tokens.map((token, index) => (
              <span key={token}>
                <em>{index + 1}</em>
                <MiniVector values={simulation.k[index]} tone="k" label={`${token} Key`} />
                <MiniVector values={simulation.v[index]} tone="v" label={`${token} Value`} />
              </span>
            ))}
          </div>
          <span>{tr(language, 'Q로 K를 찾고 V를 가져옴', 'Q matches K; weights retrieve V')}</span>
        </button>

        <button type="button" role="tab" aria-selected={step === 2} className={step === 2 ? 'is-active' : ''} onClick={() => onStepChange(2)}>
          <small>03 · SCORE</small>
          <div className="journey-score-list">
            {simulation.rawScores[queryIndex].map((score, index) => (
              <span key={tokens[index]}><em>Q·K{index + 1}</em><b>{formatNumber(score)}</b></span>
            ))}
          </div>
          <span>QKᵀ / √dₖ</span>
        </button>

        <button type="button" role="tab" aria-selected={step === 3} className={step === 3 ? 'is-active' : ''} onClick={() => onStepChange(3)}>
          <small>04 · SOFTMAX</small>
          <div className="journey-weight-list">
            {simulation.weights[queryIndex].map((weight, index) => (
              <span key={tokens[index]}>
                <em>{tokens[index]}</em>
                <i><b className={weight < 0 ? 'is-negative' : ''} style={{ width: `${Math.min(Math.abs(weight) * 100, 100)}%` }} /></i>
                <strong>{formatNumber(weight)}</strong>
              </span>
            ))}
          </div>
          <span>{tr(language, '허용된 연결을 비율 α로', 'allowed edges → weights α')}</span>
        </button>

        <button type="button" role="tab" aria-selected={step === 4} className={step === 4 ? 'is-active' : ''} onClick={() => onStepChange(4)}>
          <small>05 · OUTPUT</small>
          <strong>Σ αV</strong>
          <MiniVector values={simulation.output[queryIndex]} tone="output" label={`${queryToken} ${tr(language, '어텐션 출력', 'attention output')}`} />
          <span>{tr(language, '문맥이 섞인 새 표현', 'new context-mixed representation')}</span>
        </button>
      </div>
      <div className="attention-journey__legend" aria-label={tr(language, '벡터 색상 범례', 'Vector color legend')}>
        <span><i className="legend-q" /> Query · {tr(language, '찾는 기준', 'search criterion')}</span>
        <span><i className="legend-k" /> Key · {tr(language, '비교할 표지', 'match index')}</span>
        <span><i className="legend-v" /> Value · {tr(language, '섞을 내용', 'content to mix')}</span>
      </div>
    </div>
  );
}

function Simulator({ technique, onTechniqueChange }: { technique: AttentionTechnique; onTechniqueChange: (id: string) => void }) {
  const language = useLanguage();
  const tokens = demoTokensByLanguage[language];
  const steps = getSteps(language);
  const copy = getTechniqueCopy(technique, language);
  const [step, setStep] = useState(0);
  const [queryIndex, setQueryIndex] = useState(3);
  const [windowSize, setWindowSize] = useState(2);
  const [vectorGroup, setVectorGroup] = useState<keyof VectorScales>('q');
  const [vectorScales, setVectorScales] = useState<VectorScales>(() => ({
    q: [...defaultVectorScales.q],
    k: [...defaultVectorScales.k],
    v: [...defaultVectorScales.v]
  }));
  const [copied, setCopied] = useState(false);
  const simulation = useMemo(
    () => simulateAttention(technique.simulator, windowSize, vectorScales),
    [technique.simulator, windowSize, vectorScales]
  );
  const pytorchSnippet = useMemo(() => getPytorchSnippet(technique, language), [technique, language]);
  const systemTechnique = technique.kind === 'system';

  const updateVectorScale = (group: keyof VectorScales, index: number, value: number) => {
    setVectorScales((current) => ({
      ...current,
      [group]: current[group].map((scale, scaleIndex) => scaleIndex === index ? value : scale)
    }));
  };

  const resetVectorScales = () => {
    setVectorScales({
      q: [...defaultVectorScales.q],
      k: [...defaultVectorScales.k],
      v: [...defaultVectorScales.v]
    });
  };

  const copyCode = async () => {
    await navigator.clipboard.writeText(pytorchSnippet);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1600);
  };

  return (
    <section className="simulator" id="simulator">
      <div className="section-heading section-heading--light">
        <div>
          <span className="kicker">03 · {tr(language, '단계별 연산', 'Step-by-step computation')}</span>
          <h2>{tr(language, 'Q·K·V 계산', 'Q·K·V computation')}</h2>
        </div>
        <p>{tr(language, '단계를 선택해 점수, 가중치, 출력이 어떻게 달라지는지 확인합니다.', 'Select a step to inspect how scores, weights, and outputs change.')}</p>
      </div>

      <div className="simulator-toolbar">
        <label>
          <span>{tr(language, '기법', 'Technique')}</span>
          <select value={technique.id} onChange={(event) => onTechniqueChange(event.target.value)}>
            {techniques.map((item) => <option key={item.id} value={item.id}>{getTechniqueOptionLabel(item)}</option>)}
          </select>
        </label>
        <label>
          <span>{tr(language, '관찰할 Query', 'Query to inspect')}</span>
          <select value={queryIndex} onChange={(event) => setQueryIndex(Number(event.target.value))}>
            {tokens.map((token, index) => <option value={index} key={token}>{index + 1}. {token}</option>)}
          </select>
        </label>
        {['sliding', 'local-global', 'nsa'].includes(technique.simulator) && (
          <label className="range-label">
            <span>{tr(language, '윈도우 크기', 'Window size')} <b>{windowSize}</b></span>
            <input type="range" min="1" max="4" value={windowSize} onChange={(event) => setWindowSize(Number(event.target.value))} />
            <small className="range-label__hint">{tr(language, `현재 토큰을 포함한 최근 ${windowSize}개`, `Latest ${windowSize} tokens, including the current token`)}</small>
          </label>
        )}
      </div>

      <div className="vector-controls">
        <div className="vector-controls__header">
          <div>
            <span className="section-label">{tr(language, '벡터 크기', 'Vector magnitude')}</span>
            <strong>{tr(language, '각 Q·K·V 벡터의 배율', 'Scale each Q, K, and V vector')}</strong>
          </div>
          <div className="vector-tabs" role="tablist" aria-label={tr(language, '조절할 벡터 종류', 'Vector type to scale')}>
            {(['q', 'k', 'v'] as const).map((group) => (
              <button
                type="button"
                key={group}
                className={vectorGroup === group ? 'is-active' : ''}
                onClick={() => setVectorGroup(group)}
                role="tab"
                aria-selected={vectorGroup === group}
              >
                {group.toUpperCase()}
              </button>
            ))}
          </div>
          <button type="button" className="vector-reset" onClick={resetVectorScales}>{tr(language, '1×로 초기화', 'Reset to 1×')}</button>
        </div>
        <div className="vector-sliders">
          {tokens.map((token, index) => (
            <label key={`${vectorGroup}-${token}`}>
              <span><b>{vectorGroup.toUpperCase()}{index + 1}</b> {token}</span>
              <input
                type="range"
                min="0.25"
                max="2"
                step="0.05"
                value={vectorScales[vectorGroup][index]}
                onChange={(event) => updateVectorScale(vectorGroup, index, Number(event.target.value))}
                aria-label={`${token} ${vectorGroup.toUpperCase()} ${tr(language, '벡터 크기', 'vector magnitude')}`}
              />
              <output>{vectorScales[vectorGroup][index].toFixed(2)}×</output>
            </label>
          ))}
        </div>
        <p>{tr(language, '방향은 유지하고 norm만 바꿉니다. Q·K 배율은 내적과 softmax에, V 배율은 최종 가중합에 반영됩니다.', 'Scaling preserves direction and changes only the norm. Q/K scales affect dot products and softmax; V scales affect the weighted sum.')}</p>
      </div>

      {systemTechnique && (
        <div className="system-note">
          <strong>{tr(language, `${technique.name}은 어텐션 수식을 바꾸지 않습니다.`, `${technique.name} does not change the attention equation.`)}</strong>
          {tr(language, ' 아래 계산은 기반 어텐션을 사용하며, 실행 메모에서 메모리 배치의 차이를 설명합니다.', ' The calculation below uses the underlying attention; the execution note explains the memory-layout difference.')}
        </div>
      )}

      <AttentionJourney simulation={simulation} queryIndex={queryIndex} step={step} onStepChange={setStep} />

      <div className="lab-stage">
        <div className="lab-stage__main">
          {step === 0 && (
            <div className="token-stage stage-enter">
              <div className="stage-caption"><span>INPUT</span><h3>{tr(language, '토큰을 숫자 벡터로 변환', 'Convert tokens to numeric vectors')}</h3></div>
              <div className="token-flow">
                {tokens.map((token, index) => (
                  <button type="button" key={token} className={index === queryIndex ? 'is-query' : ''} onClick={() => setQueryIndex(index)}>
                    <small>x{index + 1}</small>
                    <strong>{token}</strong>
                    <MiniVector values={demoEmbeddings[index]} tone="input" label={`${token} ${tr(language, '입력 임베딩', 'input embedding')}`} />
                    <Vector values={demoEmbeddings[index]} />
                  </button>
                ))}
              </div>
              <div className="selected-vector-detail">
                <span><small>{tr(language, '현재 Query 경로', 'Current Query path')}</small><strong>{tr(language, `${tokens[queryIndex]}의 입력 X`, `Input X for ${tokens[queryIndex]}`)}</strong></span>
                <VectorBars values={demoEmbeddings[queryIndex]} tone="input" label={`${tokens[queryIndex]} ${tr(language, '입력 임베딩', 'input embedding')}`} />
              </div>
              <div className="stage-explain">
                <Formula latex={String.raw`X\in\mathbb{R}^{n\times d_{model}}`} />
                <p>{tr(language, '이 데모는 토큰당 3차원 임베딩을 사용합니다. 실제 LLM의 차원은 훨씬 큽니다.', 'This demo uses three dimensions per token. Production LLM embeddings are much larger.')}</p>
              </div>
            </div>
          )}

          {step === 1 && (
            <div className="projection-stage stage-enter">
              <div className="stage-caption"><span>PROJECTION</span><h3>{tr(language, '한 입력에서 Q, K, V를 생성', 'Project one input into Q, K, and V')}</h3></div>
              <div className="projection-grid">
                {(['q', 'k', 'v'] as const).map((key) => (
                  <div className={`projection-card projection-card--${key}`} key={key}>
                    <div><b>{key.toUpperCase()}</b><span>{key === 'q' ? tr(language, '찾을 정보', 'search request') : key === 'k' ? tr(language, '비교 표지', 'match index') : tr(language, '전달할 내용', 'content')}</span></div>
                    {simulation[key].map((vector, index) => (
                      <p className={index === queryIndex ? 'is-query' : ''} key={index}>
                        <span>{tokens[index]}</span>
                        <MiniVector values={vector} tone={key} label={`${tokens[index]} ${key.toUpperCase()} ${tr(language, '벡터', 'vector')}`} />
                        <Vector values={vector} />
                      </p>
                    ))}
                  </div>
                ))}
              </div>
              <HeadDiagram technique={technique} />
            </div>
          )}

          {step === 2 && (
            <div className="score-stage stage-enter">
              <div className="stage-caption"><span>SCORE</span><h3>{tr(language, 'Query와 모든 Key의 유사도', 'Compare the Query with every Key')}</h3></div>
              <div className="score-views">
                <Suspense fallback={<div className="vector-space-fallback">{tr(language, '3D 벡터 공간을 불러오는 중입니다…', 'Loading the 3D vector view…')}</div>}>
                  <VectorSpace3D q={simulation.q} k={simulation.k} v={simulation.v} weights={simulation.weights} queryIndex={queryIndex} tokens={tokens} language={language} />
                </Suspense>
                <div className="score-matrix-view">
                  <span className="matrix-title">{tr(language, 'QKᵀ / √dₖ 수치', 'Numeric QKᵀ / √dₖ')}</span>
                  <Matrix values={simulation.rawScores} queryIndex={queryIndex} />
                </div>
              </div>
              <div className="key-match-ledger">
                <div className="key-match-ledger__header">
                  <span>{tr(language, 'Key 비교표', 'Key match table')}</span>
                  <p>{tr(language, `Q · ${tokens[queryIndex]}가 각 Key를 비교하고 대응하는 Value의 비중을 정합니다.`, `Q · ${tokens[queryIndex]} compares every Key and sets the share of its corresponding Value.`)}</p>
                </div>
                <div className="key-match-ledger__rows">
                  {tokens.map((token, index) => {
                    const allowed = Number.isFinite(simulation.maskedScores[queryIndex][index]);
                    const weight = simulation.weights[queryIndex][index];
                    return (
                      <div className={allowed ? '' : 'is-masked'} key={token}>
                        <strong>K{index + 1}<small>{token}</small></strong>
                        <MiniVector values={simulation.k[index]} tone="k" label={`${token} Key ${tr(language, '벡터', 'vector')}`} />
                        <span className="key-match-dot">Q·K <b>{formatNumber(simulation.rawScores[queryIndex][index])}</b></span>
                        <span className="key-match-weight"><i><b style={{ width: `${Math.min(Math.abs(weight) * 100, 100)}%` }} /></i><em>α {formatNumber(weight)}</em></span>
                        <MiniVector values={simulation.v[index]} tone="v" label={`${token} Value ${tr(language, '벡터', 'vector')}`} />
                        <small>{allowed ? tr(language, 'V 후보', 'V candidate') : tr(language, '제외', 'Masked')}</small>
                      </div>
                    );
                  })}
                </div>
              </div>
              <div className="stage-explain">
                <Formula latex={String.raw`s_{ij}=\frac{q_i\cdot k_j}{\sqrt{d_k}}`} />
                <p>{tr(language, '밝기가 클수록 내적이 큽니다.', 'Brighter cells have larger dot products.')} <b>{tokens[queryIndex]}</b></p>
                <p>{tr(language, '3D의 주황색 αV는 가중 Value 기여를 같은 데모 좌표에 표시한 것입니다.', 'Orange αV arrows place weighted Value contributions in the same demo coordinate system.')}</p>
              </div>
            </div>
          )}

          {step === 3 && (
            <div className="softmax-stage stage-enter">
              <div className="stage-caption"><span>MASK + SOFTMAX</span><h3>{tr(language, '허용된 연결을 가중치로 변환', 'Convert allowed connections into weights')}</h3></div>
              <div className="matrix-pair">
                <div><span className="matrix-title">{tr(language, '마스크 적용 점수', 'Masked scores')}</span><Matrix values={simulation.maskedScores} queryIndex={queryIndex} /></div>
                <div><span className="matrix-title">{tr(language, '최종 어텐션 가중치', 'Attention weights')}</span><Matrix values={simulation.weights} queryIndex={queryIndex} signed={technique.simulator === 'differential'} /></div>
              </div>
              <div className="weight-bars">
                {simulation.weights[queryIndex].map((weight, index) => (
                  <div key={index}>
                    <span>{tokens[index]}</span>
                    <i><b style={{ width: `${Math.min(Math.abs(weight) * 100, 100)}%` }} className={weight < 0 ? 'is-negative' : ''} /></i>
                    <strong>{formatNumber(weight)}</strong>
                  </div>
                ))}
              </div>
            </div>
          )}

          {step === 4 && (
            <div className="output-stage stage-enter">
              <div className="stage-caption"><span>WEIGHTED SUM</span><h3>{tr(language, 'Value의 가중합으로 출력 생성', 'Build the output from weighted Values')}</h3></div>
              <div className="blend-equation">
                {simulation.weights[queryIndex].map((weight, index) => (
                  <div className="blend-term" key={index} style={{ opacity: Math.max(0.28, Math.abs(weight) * 1.8) }}>
                    <div><b>α {formatNumber(weight)}</b><span>× V{index + 1}</span><small>{tokens[index]}</small></div>
                    <VectorBars values={simulation.v[index]} tone="v" label={`${tokens[index]} Value ${tr(language, '벡터', 'vector')}`} />
                    <span className="blend-contribution">{tr(language, '기여 벡터', 'Contribution')}</span>
                    <VectorBars values={simulation.v[index].map((value) => value * weight)} tone="output" label={`${tokens[index]} ${tr(language, '가중 Value 기여', 'weighted Value contribution')}`} />
                  </div>
                ))}
                <span className="blend-equals">=</span>
                <div className="output-vector">
                  <small>{tr(language, `새 ${tokens[queryIndex]} 표현`, `New representation for ${tokens[queryIndex]}`)}</small>
                  <VectorBars values={simulation.output[queryIndex]} tone="output" label={`${tokens[queryIndex]} ${tr(language, '어텐션 출력', 'attention output')}`} />
                  <Vector values={simulation.output[queryIndex]} />
                </div>
              </div>
              <div className="stage-explain">
                <Formula latex={String.raw`o_i=\sum_j \alpha_{ij}v_j`} />
                <p>{tr(language, '출력은 residual 연결과 MLP를 거쳐 다음 Transformer 블록으로 전달됩니다.', 'The output continues through the residual path and MLP into the next Transformer block.')}</p>
              </div>
            </div>
          )}
        </div>

        <aside className="lab-stage__aside">
          <span className={`badge badge--${familyColors[technique.family]}`}><TechniqueShortName technique={technique} /></span>
          <h3>{tr(language, `${steps[step].title} 단계의 차이`, `What changes at ${steps[step].title}`)}</h3>
          <p>{
            step === 0 ? tr(language, '대부분의 기법은 같은 입력 임베딩을 받습니다. 차이는 연결과 저장 방식에서 생깁니다.', 'Most techniques receive the same embeddings. Their differences begin with connectivity and storage.') :
            step === 1 ? copy.formulaNote :
            step === 2 ? copy.comparedWithSelfAttention :
            step === 3 ? tr(language, `연결 패턴은 “${technique.pattern}”이며 ${copy.exactness} 방식으로 가중치를 만듭니다.`, `The “${technique.pattern}” pattern produces weights using ${copy.exactness.toLowerCase()}.`) :
            tr(language, `출력은 문맥을 섞은 새 토큰 표현입니다. ${copy.kvCache} KV 전략이 디코딩 비용에 영향을 줍니다.`, `The output is a context-mixed token representation. The ${copy.kvCache} strategy affects decode cost.`)
          }</p>
          <PatternGrid technique={technique} />
          <div className="aside-metrics">
            <span><small>{tr(language, '연산량', 'Compute')}</small>{copy.complexity}</span>
            <span><small>{tr(language, '메모리', 'Memory')}</small>{copy.memory}</span>
          </div>
          <button type="button" onClick={() => setStep((step + 1) % steps.length)}>
            {step === 4 ? tr(language, '처음부터', 'Start over') : tr(language, '다음 단계', 'Next step')} <span>→</span>
          </button>
        </aside>
      </div>

      <div className="code-lab" id="pytorch-code">
        <div className="code-lab__intro">
          <span className="kicker">{tr(language, 'PyTorch 예제', 'PyTorch example')}</span>
          <h3><TechniqueShortName technique={technique} /> {tr(language, '구현', 'implementation')}</h3>
          <p>{tr(language, '선택한 기법의 핵심 계산만 보여주는 최소 예제입니다. 전용 커널이 필요한 경우에는 코드 주석에 범위를 명시합니다.', 'This minimal example isolates the selected technique’s core computation. Comments mark where a production implementation needs custom kernels.')}</p>
          <a href="https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html" target="_blank" rel="noreferrer">{tr(language, 'PyTorch SDPA 공식 문서', 'Official PyTorch SDPA documentation')} <ArrowIcon /></a>
        </div>
        <div className="code-window">
          <div className="code-window__bar">
            <span><i /> PyTorch · <TechniqueShortName technique={technique} /></span>
            <button type="button" onClick={copyCode}>{copied ? tr(language, '복사됨', 'Copied') : tr(language, '코드 복사', 'Copy code')}</button>
          </div>
          <pre aria-label={`${technique.shortName} PyTorch ${tr(language, '예제', 'example')}`}><code>
            {pytorchSnippet.split('\n').map((line, index) => (
              <span className="code-line" key={index}><i>{String(index + 1).padStart(2, '0')}</i>{line || ' '}</span>
            ))}
          </code></pre>
        </div>
      </div>
    </section>
  );
}

function ComparePanel() {
  const language = useLanguage();
  const [leftId, setLeftId] = useState('multi-head-attention');
  const [rightId, setRightId] = useState('grouped-query-attention');
  const left = techniques.find((item) => item.id === leftId) ?? techniques[0];
  const right = techniques.find((item) => item.id === rightId) ?? techniques[1];
  const leftCopy = getTechniqueCopy(left, language);
  const rightCopy = getTechniqueCopy(right, language);
  const rows = [
    [tr(language, '분류', 'Family'), leftCopy.family, rightCopy.family],
    [tr(language, '연산량', 'Compute'), leftCopy.complexity, rightCopy.complexity],
    [tr(language, '메모리', 'Memory'), leftCopy.memory, rightCopy.memory],
    [tr(language, '정확성', 'Exactness'), leftCopy.exactness, rightCopy.exactness],
    [tr(language, 'KV 캐시', 'KV cache'), leftCopy.kvCache, rightCopy.kvCache],
    [tr(language, '채택 단계', 'Status'), leftCopy.status, rightCopy.status]
  ];

  return (
    <section className="compare-section" id="compare">
      <div className="section-heading">
        <div><span className="kicker">02 · {tr(language, '비교', 'Comparison')}</span><h2>{tr(language, '두 기법 비교', 'Compare two techniques')}</h2></div>
        <p>{tr(language, '계산량, 메모리, 연결 패턴, 채택 상태를 같은 기준으로 봅니다.', 'Review compute, memory, connectivity, and adoption on the same axes.')}</p>
      </div>
      <div className="compare-picker">
        <select value={leftId} onChange={(event) => setLeftId(event.target.value)}>
          {techniques.map((item) => <option value={item.id} key={item.id}>{getTechniqueOptionLabel(item)}</option>)}
        </select>
        <span>VS</span>
        <select value={rightId} onChange={(event) => setRightId(event.target.value)}>
          {techniques.map((item) => <option value={item.id} key={item.id}>{getTechniqueOptionLabel(item)}</option>)}
        </select>
      </div>
      <div className="compare-table">
        <div className="compare-table__head"><span>{tr(language, '비교 항목', 'Axis')}</span><strong><TechniqueShortName technique={left} /></strong><strong><TechniqueShortName technique={right} /></strong></div>
        {rows.map(([label, leftValue, rightValue]) => (
          <div className="compare-table__row" key={label}><span>{label}</span><b>{leftValue}</b><b>{rightValue}</b></div>
        ))}
      </div>
      <div className="compare-patterns">
        {[left, right].map((item) => (
          <div key={item.id}>
            <PatternGrid technique={item} />
            <p><strong><TechniqueShortName technique={item} /></strong>{getTechniqueCopy(item, language).comparedWithSelfAttention}</p>
          </div>
        ))}
      </div>
    </section>
  );
}

function ModelMap() {
  const language = useLanguage();
  return (
    <section className="model-map" id="models">
      <div className="section-heading">
        <div><span className="kicker">04 · {tr(language, '논문과 모델', 'Papers and models')}</span><h2>{tr(language, '논문과 적용 사례', 'Papers and documented use')}</h2></div>
        <p>{tr(language, '논문에서 제안된 기법과 공개 모델에서 확인된 적용 사례를 구분합니다.', 'Proposals in papers are separated from documented use in public models and systems.')}</p>
      </div>
      <div className="model-map__table">
        <div className="model-map__header"><span>{tr(language, '기법 / 연도', 'Technique / year')}</span><span>{tr(language, '대표 논문', 'Representative paper')}</span><span>{tr(language, '확인된 모델·시스템', 'Documented models / systems')}</span><span>{tr(language, '상태', 'Status')}</span></div>
        {techniques.map((technique) => {
          const copy = getTechniqueCopy(technique, language);
          return (
          <div className="model-map__row" key={technique.id}>
            <div><i className={`family-dot family-dot--${familyColors[technique.family]}`} /><strong><TechniqueShortName technique={technique} /></strong><small>{technique.year} · {copy.family}</small></div>
            <a href={technique.paper.url} target="_blank" rel="noreferrer">{technique.paper.title}<ArrowIcon /></a>
            <div className="model-chips">{technique.models.map((model) => <a key={model.name} href={model.url} target="_blank" rel="noreferrer">{model.name}</a>)}</div>
            <span className="status-badge">{copy.status}</span>
          </div>
        )})}
      </div>
    </section>
  );
}

export default function AttentionAtlas() {
  const [language, setLanguage] = useState<Language>('ko');
  const [selectedId, setSelectedId] = useState('self-attention');
  const [family, setFamily] = useState<AttentionFamily | 'all'>('all');
  const [query, setQuery] = useState('');
  const [activeSection, setActiveSection] = useState<NavigationSectionId>('top');
  const selected = techniques.find((item) => item.id === selectedId) ?? techniques[0];
  const navigationItems: Array<{ id: NavigationSectionId; index: string; label: string }> = [
    { id: 'top', index: '00', label: tr(language, '개요', 'Overview') },
    { id: 'atlas', index: '01', label: tr(language, '기법', 'Techniques') },
    { id: 'compare', index: '02', label: tr(language, '비교', 'Compare') },
    { id: 'simulator', index: '03', label: tr(language, '계산', 'Computation') },
    { id: 'pytorch-code', index: '04', label: 'PyTorch' },
    { id: 'models', index: '05', label: tr(language, '논문·모델', 'Papers·models') }
  ];

  useEffect(() => {
    document.documentElement.lang = language;
  }, [language]);

  useEffect(() => {
    let frame = 0;
    const updateActiveSection = () => {
      window.cancelAnimationFrame(frame);
      frame = window.requestAnimationFrame(() => {
        const marker = Math.min(160, window.innerHeight * 0.22);
        let current: NavigationSectionId = 'top';
        for (const id of navigationSectionIds) {
          const section = document.getElementById(id);
          if (section && section.getBoundingClientRect().top <= marker) current = id;
        }
        setActiveSection((previous) => previous === current ? previous : current);
      });
    };

    updateActiveSection();
    window.addEventListener('scroll', updateActiveSection, { passive: true });
    window.addEventListener('resize', updateActiveSection);
    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener('scroll', updateActiveSection);
      window.removeEventListener('resize', updateActiveSection);
    };
  }, []);

  const filtered = useMemo(() => {
    const normalizedQuery = query.trim().toLowerCase();
    return techniques.filter((item) => {
      const localized = getTechniqueCopy(item, language);
      const matchesFamily = family === 'all' || item.family === family;
      const haystack = [item.name, item.koreanName, item.shortName, item.family, localized.family, localized.summary, ...localized.modelNotes, ...item.tags].join(' ').toLowerCase();
      return matchesFamily && (!normalizedQuery || haystack.includes(normalizedQuery));
    });
  }, [family, language, query]);

  const selectTechnique = (id: string) => {
    setSelectedId(id);
  };

  return (
    <LanguageContext.Provider value={language}>
      <main className="atlas-shell pytorchkr-page get-started" data-language={language}>
        <section className="atlas-jumbotron" id="top">
          <div className="container">
            <section className="atlas-intro">
              <div>
                <p className="intro-overline">Transformer attention · 2017—2026</p>
                <h1>{tr(language, 'LLM 어텐션 기법 안내서', 'A guide to attention in LLMs')}</h1>
                <p>{tr(language, '트랜스포머 이후 사용된 어텐션 기법을 수식, 원 논문, 공개 모델 적용 사례, 단계별 계산으로 정리했습니다.', 'A reference to attention techniques used since the Transformer, organized by equations, original papers, documented model use, and step-by-step computation.')}</p>
              </div>
              <dl>
                <div><dt>{techniques.length}</dt><dd>{tr(language, '기법', 'techniques')}</dd></div>
                <div><dt>{sourceCount}</dt><dd>{tr(language, '원 논문', 'sources')}</dd></div>
                <div><dt>5</dt><dd>{tr(language, '계산 단계', 'calculation steps')}</dd></div>
              </dl>
            </section>
          </div>
        </section>

        <section className="atlas-navigation" aria-label={tr(language, '페이지 메뉴', 'Page menu')}>
          <div className="container">
            <aside className="get-started-locally-sidebar atlas-sidebar">
              <strong className="atlas-sidebar__title">Attention Atlas</strong>
              <nav>
                {navigationItems.map((item) => (
                  <a
                    href={`#${item.id}`}
                    className={activeSection === item.id ? 'is-active' : ''}
                    aria-current={activeSection === item.id ? 'location' : undefined}
                    onClick={() => setActiveSection(item.id)}
                    key={item.id}
                  >
                    <span>{item.index}</span>{item.label}
                  </a>
                ))}
              </nav>
              <div className="language-switch" role="group" aria-label={tr(language, '언어 선택', 'Language selection')}>
                <button type="button" className={language === 'ko' ? 'is-active' : ''} aria-pressed={language === 'ko'} onClick={() => setLanguage('ko')}>한국어</button>
                <button type="button" className={language === 'en' ? 'is-active' : ''} aria-pressed={language === 'en'} onClick={() => setLanguage('en')}>English</button>
              </div>
            </aside>
          </div>
        </section>

        <div className="main-content-wrapper">
          <div className="main-content">
            <div className="container">
              <article className="pytorch-article atlas-article">

            <section className="scope-note" aria-labelledby="scope-title">
              <div>
                <h2 id="scope-title">{tr(language, '분류 기준', 'Classification')}</h2>
                <p>{tr(language, '모델의 연결 구조, KV 저장 방식, 실행·서빙 최적화를 구분합니다. FlashAttention과 PagedAttention은 새 연결 구조가 아니라 기존 어텐션을 계산하거나 저장하는 방식입니다.', 'Model connectivity, KV storage, and execution or serving optimizations are separated. FlashAttention and PagedAttention change how existing attention is computed or stored, not its connectivity.')}</p>
              </div>
              <ul>
                <li><i className="family-dot family-dot--lime" />{tr(language, '구조·연결', 'Architecture')}</li>
                <li><i className="family-dot family-dot--cyan" />{tr(language, 'KV 저장', 'KV storage')}</li>
                <li><i className="family-dot family-dot--blue" />{tr(language, '실행·서빙', 'Execution')}</li>
              </ul>
            </section>

            <section className="atlas-section" id="atlas">
        <div className="section-heading">
          <div><span className="kicker">01 · {tr(language, '기법', 'Techniques')}</span><h2>{tr(language, '어텐션 기법', 'Attention techniques')}</h2></div>
          <p>{tr(language, '기법을 선택하면 설명, 수식, 비용, 원 논문, 적용 사례를 확인할 수 있습니다.', 'Select a technique to review its explanation, equation, cost, source paper, and documented use.')}</p>
        </div>

        <div className="timeline">
          {techniques.map((technique) => (
            <button
              type="button"
              key={technique.id}
              className={selected.id === technique.id ? 'is-active' : ''}
              onClick={() => selectTechnique(technique.id)}
            >
              <small>{technique.year}</small>
              <i className={`family-dot family-dot--${familyColors[technique.family]}`} />
              <span><TechniqueShortName technique={technique} /></span>
            </button>
          ))}
        </div>

        <div className="atlas-controls">
          <div className="family-filters">
            <button type="button" className={family === 'all' ? 'is-active' : ''} onClick={() => setFamily('all')}>{tr(language, '전체', 'All')}</button>
            {families.map((item) => (
              <button type="button" className={family === item ? 'is-active' : ''} onClick={() => setFamily(item)} key={item}>{familyNames[language][item]}</button>
            ))}
          </div>
          <label className="search-box">
            <span aria-hidden="true">⌕</span>
            <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder={tr(language, '기법·모델 검색', 'Search techniques or models')} aria-label={tr(language, '어텐션 기법 검색', 'Search attention techniques')} />
          </label>
        </div>

        <div className="atlas-browser">
          <aside className="tech-list" aria-label={tr(language, '어텐션 기법 목록', 'Attention technique list')}>
            <div className="tech-list__count"><span>{filtered.length.toString().padStart(2, '0')} {tr(language, '개 기법', 'techniques')}</span><small>{tr(language, '선택하여 상세 보기', 'Select for details')}</small></div>
            {filtered.map((technique) => (
              <TechniqueCard
                key={technique.id}
                technique={technique}
                active={selected.id === technique.id}
                onSelect={() => selectTechnique(technique.id)}
              />
            ))}
            {filtered.length === 0 && <p className="empty-state">{tr(language, '조건에 맞는 기법이 없습니다.', 'No techniques match the current filters.')}</p>}
          </aside>
          <DetailPanel technique={selected} />
        </div>
            </section>

            <ComparePanel />
            <Simulator technique={selected} onTechniqueChange={selectTechnique} />
            <ModelMap />

              </article>
            </div>
          </div>
        </div>

        <footer className="atlas-footer">
          <div><img src={`${import.meta.env.BASE_URL}favicon.svg`} alt="" /><strong>Attention Atlas</strong></div>
          <p>{tr(language, '원 논문과 공개 기술 보고서를 기준으로 정리했습니다. · 2026', 'Based on original papers and public technical reports. · 2026')}</p>
          <a href="https://github.com/9bow/attention-visualizer" target="_blank" rel="noreferrer">GitHub <ArrowIcon /></a>
        </footer>
      </main>
    </LanguageContext.Provider>
  );
}
