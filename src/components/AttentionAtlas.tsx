import { lazy, Suspense, useMemo, useState } from 'react';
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

const VectorSpace3D = lazy(() => import('./VectorSpace3D'));

const familyLabels: Record<AttentionFamily, string> = {
  '기초 구조': 'FOUNDATION',
  'KV 효율화': 'KV EFFICIENCY',
  '희소 패턴': 'SPARSE PATTERN',
  '선형·근사': 'LINEAR / APPROX',
  '실행 최적화': 'SYSTEM',
  '신흥 구조': 'EMERGING'
};

const familyColors: Record<AttentionFamily, string> = {
  '기초 구조': 'lime',
  'KV 효율화': 'cyan',
  '희소 패턴': 'orange',
  '선형·근사': 'violet',
  '실행 최적화': 'blue',
  '신흥 구조': 'rose'
};

const steps = [
  { id: 0, title: '입력', label: '토큰 → 임베딩' },
  { id: 1, title: '투영', label: 'XWᑫ, XWᴷ, XWⱽ' },
  { id: 2, title: '점수', label: 'QKᵀ / √dₖ' },
  { id: 3, title: '정규화', label: 'Mask → Softmax' },
  { id: 4, title: '출력', label: '가중합 Σ αV' }
];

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
  return (
    <div
      className="pattern-grid"
      style={{ gridTemplateColumns: `repeat(${size}, 1fr)` }}
      role="img"
      aria-label={`${technique.shortName} 연결 패턴`}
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
  return (
    <button className={`tech-card ${active ? 'is-active' : ''}`} onClick={onSelect} type="button">
      <span className={`family-dot family-dot--${familyColors[technique.family]}`} />
      <span className="tech-card__copy">
        <span className="tech-card__topline">
          <span>{technique.shortName}</span>
          <small>{technique.year}</small>
        </span>
        <span className="tech-card__name">{technique.koreanName}</span>
        <span className="tech-card__meta">{technique.family} · {technique.status}</span>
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
  const queryIndex = demoTokens.length - 1;
  const simulation = simulateAttention(technique.simulator, 2);
  const weights = simulation.weights[queryIndex];

  return (
    <div className="detail-flow-preview">
      <div className="detail-flow-preview__header">
        <div>
          <span className="section-label">ONE TOKEN · FULL ATTENTION PATH</span>
          <strong>“{demoTokens[queryIndex]}”가 문맥을 읽는 경로</strong>
        </div>
        <a href="#simulator">숫자를 바꿔 실험하기 <span aria-hidden="true">↓</span></a>
      </div>
      <div className="detail-flow-preview__track" aria-label={`${technique.shortName} 축약 연산 흐름`}>
        <div className="detail-flow-node">
          <small>01 · INPUT</small>
          <b>{demoTokens[queryIndex]}</b>
          <MiniVector values={demoEmbeddings[queryIndex]} tone="input" label="입력 임베딩" />
        </div>
        <span className="detail-flow-arrow" aria-hidden="true">→</span>
        <div className="detail-flow-node detail-flow-node--kv">
          <small>02 · QUERY ↔ KV</small>
          <div className="detail-flow-query"><b>Q</b><MiniVector values={simulation.q[queryIndex]} tone="q" label="Query 벡터" /></div>
          <div className="detail-kv-bank">
            {demoTokens.map((token, index) => (
              <span key={token}>
                <em>{token}</em>
                <MiniVector values={simulation.k[index]} tone="k" label={`${token} Key 벡터`} />
                <MiniVector values={simulation.v[index]} tone="v" label={`${token} Value 벡터`} />
              </span>
            ))}
          </div>
        </div>
        <span className="detail-flow-arrow" aria-hidden="true">→</span>
        <div className="detail-flow-node">
          <small>03 · ATTENTION α</small>
          <div className="detail-weight-stack">
            {weights.map((weight, index) => (
              <span key={demoTokens[index]}>
                <em>{demoTokens[index]}</em>
                <i><b className={weight < 0 ? 'is-negative' : ''} style={{ width: `${Math.min(Math.abs(weight) * 100, 100)}%` }} /></i>
                <strong>{formatNumber(weight)}</strong>
              </span>
            ))}
          </div>
        </div>
        <span className="detail-flow-arrow" aria-hidden="true">→</span>
        <div className="detail-flow-node detail-flow-node--output">
          <small>04 · Σ αV</small>
          <b>문맥이 섞인 출력</b>
          <MiniVector values={simulation.output[queryIndex]} tone="output" label="어텐션 출력 벡터" />
        </div>
      </div>
      <p>청록은 Key, 주황은 Value입니다. 현재 Query가 각 Key에 매긴 비율만큼 대응하는 Value가 최종 출력에 섞입니다.</p>
    </div>
  );
}

function DetailPanel({ technique }: { technique: AttentionTechnique }) {
  return (
    <article className="detail-panel" key={technique.id}>
      <div className="detail-panel__header">
        <div>
          <div className="eyebrow-row">
            <span className={`badge badge--${familyColors[technique.family]}`}>{familyLabels[technique.family]}</span>
            <span className="status-badge">{technique.status}</span>
            <span className="year-badge">{technique.year}</span>
          </div>
          <h3>{technique.name}</h3>
          <p className="korean-name">{technique.koreanName}</p>
        </div>
        <PatternGrid technique={technique} />
      </div>

      <p className="detail-summary">{technique.summary}</p>

      <div className="intuition-card">
        <span>직관</span>
        <p>{technique.intuition}</p>
      </div>

      <DetailFlowPreview technique={technique} />

      <div className="formula-card">
        <div className="section-label">FORMULA</div>
        <Formula latex={technique.formula} block />
        <p>{technique.formulaNote}</p>
      </div>

      <div className="metric-grid">
        <div><span>연산량</span><strong>{technique.complexity}</strong></div>
        <div><span>메모리</span><strong>{technique.memory}</strong></div>
        <div><span>정확성</span><strong>{technique.exactness}</strong></div>
        <div><span>KV 캐시</span><strong>{technique.kvCache}</strong></div>
      </div>

      <div className="comparison-callout">
        <span>기본 셀프 어텐션과 무엇이 다른가?</span>
        <p>{technique.comparedWithSelfAttention}</p>
      </div>

      <div className="pros-cons">
        <div>
          <h4><span>+</span> 강점</h4>
          <ul>{technique.strengths.map((item) => <li key={item}>{item}</li>)}</ul>
        </div>
        <div>
          <h4><span>△</span> 트레이드오프</h4>
          <ul>{technique.tradeoffs.map((item) => <li key={item}>{item}</li>)}</ul>
        </div>
      </div>

      <div className="evidence-block">
        <div className="paper-row">
          <div>
            <span className="section-label">ORIGIN / REPRESENTATIVE PAPER</span>
            <strong>{technique.paper.title}</strong>
            <small>{technique.paper.venue}</small>
          </div>
          <a href={technique.paper.url} target="_blank" rel="noreferrer" aria-label={`${technique.paper.title} 원문 열기`}>
            원문 <ArrowIcon />
          </a>
        </div>
        <div className="model-list">
          <span className="section-label">VERIFIED MODEL USE</span>
          {technique.models.map((model) => (
            <a href={model.url} target="_blank" rel="noreferrer" key={model.name}>
              <strong>{model.name}</strong>
              <span>{model.note}</span>
              <ArrowIcon />
            </a>
          ))}
        </div>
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
  const flatValues = values.flat().filter(Number.isFinite).map(Math.abs);
  const max = Math.max(...flatValues, 0.001);
  return (
    <div className="matrix-wrap">
      {labels && <div className="matrix-corner">Q＼K</div>}
      {labels && demoTokens.map((token) => <div className="matrix-col-label" key={token}>{token}</div>)}
      {values.map((row, rowIndex) => (
        <div className="matrix-row" key={rowIndex}>
          {labels && <div className={`matrix-row-label ${rowIndex === queryIndex ? 'is-query' : ''}`}>{demoTokens[rowIndex]}</div>}
          {row.map((value, columnIndex) => {
            const alpha = Number.isFinite(value) ? Math.max(0.08, Math.abs(value) / max) : 0.025;
            const negative = signed && value < 0;
            return (
              <div
                className={`matrix-cell ${rowIndex === queryIndex ? 'is-query-row' : ''} ${negative ? 'is-negative' : ''}`}
                key={columnIndex}
                style={{ '--cell-alpha': alpha } as React.CSSProperties}
                title={`${demoTokens[rowIndex]} → ${demoTokens[columnIndex]}: ${formatNumber(value)}`}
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
  const mode = technique.simulator;
  const kvHeads = mode === 'mqa' ? 1 : mode === 'gqa' ? 2 : mode === 'mla' ? 1 : 4;
  const isRelevant = ['mha', 'mqa', 'gqa', 'mla'].includes(mode);
  if (!isRelevant) return null;

  return (
    <div className="head-diagram">
      <div className="head-diagram__label">HEAD / KV 구조</div>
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
        {mode === 'mha' && '각 Q 헤드가 독립 K/V 헤드를 사용합니다.'}
        {mode === 'mqa' && '모든 Q 헤드가 K/V 한 세트를 공유합니다.'}
        {mode === 'gqa' && 'Q 헤드 그룹마다 K/V 한 세트를 공유합니다.'}
        {mode === 'mla' && '저차원 latent를 캐시하고 헤드 표현을 복원합니다.'}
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
  const queryToken = demoTokens[queryIndex];
  return (
    <div className="attention-journey">
      <div className="attention-journey__header">
        <div>
          <span className="section-label">LIVE COMPUTATION MAP</span>
          <strong>“{queryToken}” 한 토큰의 전체 연산 경로</strong>
        </div>
        <p aria-live="polite"><b>현재 {step + 1}단계</b> · {steps[step].label}</p>
      </div>
      <div className="attention-journey__track" role="tablist" aria-label="어텐션 계산 단계와 현재 값">
        <button type="button" role="tab" aria-selected={step === 0} className={step === 0 ? 'is-active' : ''} onClick={() => onStepChange(0)}>
          <small>01 · INPUT</small>
          <strong>{queryToken}</strong>
          <MiniVector values={demoEmbeddings[queryIndex]} tone="input" label={`${queryToken} 입력 임베딩`} />
          <span>토큰 → 벡터 X</span>
        </button>

        <button type="button" role="tab" aria-selected={step === 1} className={step === 1 ? 'is-active' : ''} onClick={() => onStepChange(1)}>
          <small>02 · PROJECT</small>
          <div className="journey-query"><b>Q</b><MiniVector values={simulation.q[queryIndex]} tone="q" label={`${queryToken} Query`} /></div>
          <div className="journey-kv-bank">
            {demoTokens.map((token, index) => (
              <span key={token}>
                <em>{index + 1}</em>
                <MiniVector values={simulation.k[index]} tone="k" label={`${token} Key`} />
                <MiniVector values={simulation.v[index]} tone="v" label={`${token} Value`} />
              </span>
            ))}
          </div>
          <span>Q로 K를 찾고 V를 가져옴</span>
        </button>

        <button type="button" role="tab" aria-selected={step === 2} className={step === 2 ? 'is-active' : ''} onClick={() => onStepChange(2)}>
          <small>03 · SCORE</small>
          <div className="journey-score-list">
            {simulation.rawScores[queryIndex].map((score, index) => (
              <span key={demoTokens[index]}><em>Q·K{index + 1}</em><b>{formatNumber(score)}</b></span>
            ))}
          </div>
          <span>QKᵀ / √dₖ</span>
        </button>

        <button type="button" role="tab" aria-selected={step === 3} className={step === 3 ? 'is-active' : ''} onClick={() => onStepChange(3)}>
          <small>04 · SOFTMAX</small>
          <div className="journey-weight-list">
            {simulation.weights[queryIndex].map((weight, index) => (
              <span key={demoTokens[index]}>
                <em>{demoTokens[index]}</em>
                <i><b className={weight < 0 ? 'is-negative' : ''} style={{ width: `${Math.min(Math.abs(weight) * 100, 100)}%` }} /></i>
                <strong>{formatNumber(weight)}</strong>
              </span>
            ))}
          </div>
          <span>허용된 연결을 비율 α로</span>
        </button>

        <button type="button" role="tab" aria-selected={step === 4} className={step === 4 ? 'is-active' : ''} onClick={() => onStepChange(4)}>
          <small>05 · OUTPUT</small>
          <strong>Σ αV</strong>
          <MiniVector values={simulation.output[queryIndex]} tone="output" label={`${queryToken} 어텐션 출력`} />
          <span>문맥이 섞인 새 표현</span>
        </button>
      </div>
      <div className="attention-journey__legend" aria-label="벡터 색상 범례">
        <span><i className="legend-q" /> Query · 찾는 기준</span>
        <span><i className="legend-k" /> Key · 비교할 표지</span>
        <span><i className="legend-v" /> Value · 섞을 내용</span>
      </div>
    </div>
  );
}

function Simulator({ technique, onTechniqueChange }: { technique: AttentionTechnique; onTechniqueChange: (id: string) => void }) {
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
  const pytorchSnippet = useMemo(() => getPytorchSnippet(technique), [technique]);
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
          <span className="kicker">03 · STEP-BY-STEP LAB</span>
          <h2>Q · K · V가 답이 되는 순간</h2>
        </div>
        <p>한 단계를 눌러 실제 숫자가 어떻게 변하는지 추적해 보세요.</p>
      </div>

      <div className="simulator-toolbar">
        <label>
          <span>기법</span>
          <select value={technique.id} onChange={(event) => onTechniqueChange(event.target.value)}>
            {techniques.map((item) => <option key={item.id} value={item.id}>{item.shortName}</option>)}
          </select>
        </label>
        <label>
          <span>관찰할 Query</span>
          <select value={queryIndex} onChange={(event) => setQueryIndex(Number(event.target.value))}>
            {demoTokens.map((token, index) => <option value={index} key={token}>{index + 1}. {token}</option>)}
          </select>
        </label>
        {['sliding', 'local-global', 'nsa'].includes(technique.simulator) && (
          <label className="range-label">
            <span>윈도 크기 <b>{windowSize}</b></span>
            <input type="range" min="1" max="4" value={windowSize} onChange={(event) => setWindowSize(Number(event.target.value))} />
          </label>
        )}
      </div>

      <div className="vector-controls">
        <div className="vector-controls__header">
          <div>
            <span className="section-label">VECTOR MAGNITUDE</span>
            <strong>각 Q · K · V 벡터 크기</strong>
          </div>
          <div className="vector-tabs" role="tablist" aria-label="조절할 벡터 종류">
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
          <button type="button" className="vector-reset" onClick={resetVectorScales}>1×로 초기화</button>
        </div>
        <div className="vector-sliders">
          {demoTokens.map((token, index) => (
            <label key={`${vectorGroup}-${token}`}>
              <span><b>{vectorGroup.toUpperCase()}{index + 1}</b> {token}</span>
              <input
                type="range"
                min="0.25"
                max="2"
                step="0.05"
                value={vectorScales[vectorGroup][index]}
                onChange={(event) => updateVectorScale(vectorGroup, index, Number(event.target.value))}
                aria-label={`${token} ${vectorGroup.toUpperCase()} 벡터 크기`}
              />
              <output>{vectorScales[vectorGroup][index].toFixed(2)}×</output>
            </label>
          ))}
        </div>
        <p>벡터 방향은 유지하고 norm만 배율로 바꿉니다. Q·K 크기는 내적과 softmax 집중도에, V 크기는 최종 가중합에 직접 반영됩니다.</p>
      </div>

      {systemTechnique && (
        <div className="system-note">
          <strong>{technique.shortName}은 수식을 바꾸는 구조가 아닙니다.</strong>
          아래 숫자는 기반 attention의 의미를 유지하고, 옆의 실행 메모가 계산·메모리 배치의 차이를 설명합니다.
        </div>
      )}

      <AttentionJourney simulation={simulation} queryIndex={queryIndex} step={step} onStepChange={setStep} />

      <div className="lab-stage">
        <div className="lab-stage__main">
          {step === 0 && (
            <div className="token-stage stage-enter">
              <div className="stage-caption"><span>INPUT</span><h3>토큰을 숫자 벡터로 바꿉니다</h3></div>
              <div className="token-flow">
                {demoTokens.map((token, index) => (
                  <button type="button" key={token} className={index === queryIndex ? 'is-query' : ''} onClick={() => setQueryIndex(index)}>
                    <small>x{index + 1}</small>
                    <strong>{token}</strong>
                    <MiniVector values={demoEmbeddings[index]} tone="input" label={`${token} 입력 임베딩`} />
                    <Vector values={demoEmbeddings[index]} />
                  </button>
                ))}
              </div>
              <div className="selected-vector-detail">
                <span><small>현재 Query 경로</small><strong>{demoTokens[queryIndex]}의 입력 X</strong></span>
                <VectorBars values={demoEmbeddings[queryIndex]} tone="input" label={`${demoTokens[queryIndex]} 입력 임베딩`} />
              </div>
              <div className="stage-explain">
                <Formula latex={String.raw`X\in\mathbb{R}^{n\times d_{model}}`} />
                <p>데모에서는 흐름을 읽기 쉽도록 토큰당 3차원 임베딩을 사용합니다. 실제 LLM은 보통 훨씬 큰 차원을 사용합니다.</p>
              </div>
            </div>
          )}

          {step === 1 && (
            <div className="projection-stage stage-enter">
              <div className="stage-caption"><span>PROJECTION</span><h3>같은 입력에서 세 가지 역할을 만듭니다</h3></div>
              <div className="projection-grid">
                {(['q', 'k', 'v'] as const).map((key) => (
                  <div className={`projection-card projection-card--${key}`} key={key}>
                    <div><b>{key.toUpperCase()}</b><span>{key === 'q' ? '무엇을 찾나' : key === 'k' ? '어떤 표지인가' : '무슨 내용인가'}</span></div>
                    {simulation[key].map((vector, index) => (
                      <p className={index === queryIndex ? 'is-query' : ''} key={index}>
                        <span>{demoTokens[index]}</span>
                        <MiniVector values={vector} tone={key} label={`${demoTokens[index]} ${key.toUpperCase()} 벡터`} />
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
              <div className="stage-caption"><span>SCORE</span><h3>Query와 모든 Key의 유사도를 잽니다</h3></div>
              <div className="score-views">
                <Suspense fallback={<div className="vector-space-fallback">3D 벡터 공간을 불러오는 중입니다…</div>}>
                  <VectorSpace3D q={simulation.q} k={simulation.k} v={simulation.v} weights={simulation.weights} queryIndex={queryIndex} />
                </Suspense>
                <div className="score-matrix-view">
                  <span className="matrix-title">수치로 보는 QKᵀ / √dₖ</span>
                  <Matrix values={simulation.rawScores} queryIndex={queryIndex} />
                </div>
              </div>
              <div className="key-match-ledger">
                <div className="key-match-ledger__header">
                  <span>KEY MATCH LEDGER</span>
                  <p><b>Q · {demoTokens[queryIndex]}</b>가 각 Key를 비교한 뒤, 같은 토큰의 Value를 얼마나 가져올지 결정합니다.</p>
                </div>
                <div className="key-match-ledger__rows">
                  {demoTokens.map((token, index) => {
                    const allowed = Number.isFinite(simulation.maskedScores[queryIndex][index]);
                    const weight = simulation.weights[queryIndex][index];
                    return (
                      <div className={allowed ? '' : 'is-masked'} key={token}>
                        <strong>K{index + 1}<small>{token}</small></strong>
                        <MiniVector values={simulation.k[index]} tone="k" label={`${token} Key 벡터`} />
                        <span className="key-match-dot">Q·K <b>{formatNumber(simulation.rawScores[queryIndex][index])}</b></span>
                        <span className="key-match-weight"><i><b style={{ width: `${Math.min(Math.abs(weight) * 100, 100)}%` }} /></i><em>α {formatNumber(weight)}</em></span>
                        <MiniVector values={simulation.v[index]} tone="v" label={`${token} Value 벡터`} />
                        <small>{allowed ? 'V 후보' : 'MASKED'}</small>
                      </div>
                    );
                  })}
                </div>
              </div>
              <div className="stage-explain">
                <Formula latex={String.raw`s_{ij}=\frac{q_i\cdot k_j}{\sqrt{d_k}}`} />
                <p>밝을수록 내적이 큽니다. 현재 선택한 <b>{demoTokens[queryIndex]}</b> 행을 따라가 보세요.</p>
                <p>3D 장면의 주황색 αV는 최종 혼합 기여를 같은 데모 좌표에 겹쳐 보여주는 교육용 표현입니다.</p>
              </div>
            </div>
          )}

          {step === 3 && (
            <div className="softmax-stage stage-enter">
              <div className="stage-caption"><span>MASK + SOFTMAX</span><h3>볼 수 없는 연결을 지우고 비율로 바꿉니다</h3></div>
              <div className="matrix-pair">
                <div><span className="matrix-title">마스크 적용 점수</span><Matrix values={simulation.maskedScores} queryIndex={queryIndex} /></div>
                <div><span className="matrix-title">최종 어텐션 가중치</span><Matrix values={simulation.weights} queryIndex={queryIndex} signed={technique.simulator === 'differential'} /></div>
              </div>
              <div className="weight-bars">
                {simulation.weights[queryIndex].map((weight, index) => (
                  <div key={index}>
                    <span>{demoTokens[index]}</span>
                    <i><b style={{ width: `${Math.min(Math.abs(weight) * 100, 100)}%` }} className={weight < 0 ? 'is-negative' : ''} /></i>
                    <strong>{formatNumber(weight)}</strong>
                  </div>
                ))}
              </div>
            </div>
          )}

          {step === 4 && (
            <div className="output-stage stage-enter">
              <div className="stage-caption"><span>WEIGHTED SUM</span><h3>Value를 가중합해 새 표현을 만듭니다</h3></div>
              <div className="blend-equation">
                {simulation.weights[queryIndex].map((weight, index) => (
                  <div className="blend-term" key={index} style={{ opacity: Math.max(0.28, Math.abs(weight) * 1.8) }}>
                    <div><b>α {formatNumber(weight)}</b><span>× V{index + 1}</span><small>{demoTokens[index]}</small></div>
                    <VectorBars values={simulation.v[index]} tone="v" label={`${demoTokens[index]} Value 벡터`} />
                    <span className="blend-contribution">기여 벡터</span>
                    <VectorBars values={simulation.v[index].map((value) => value * weight)} tone="output" label={`${demoTokens[index]}의 가중 Value 기여`} />
                  </div>
                ))}
                <span className="blend-equals">=</span>
                <div className="output-vector">
                  <small>새 {demoTokens[queryIndex]} 표현</small>
                  <VectorBars values={simulation.output[queryIndex]} tone="output" label={`${demoTokens[queryIndex]} 어텐션 출력`} />
                  <Vector values={simulation.output[queryIndex]} />
                </div>
              </div>
              <div className="stage-explain">
                <Formula latex={String.raw`o_i=\sum_j \alpha_{ij}v_j`} />
                <p>이 출력은 residual 연결과 MLP를 거쳐 다음 Transformer 블록으로 전달됩니다.</p>
              </div>
            </div>
          )}
        </div>

        <aside className="lab-stage__aside">
          <span className={`badge badge--${familyColors[technique.family]}`}>{technique.shortName}</span>
          <h3>{steps[step].title} 단계에서의 차이</h3>
          <p>{
            step === 0 ? '대부분의 기법은 입력 임베딩을 그대로 받습니다. 차이는 그 다음 연결과 저장 방식에서 생깁니다.' :
            step === 1 ? technique.formulaNote :
            step === 2 ? technique.comparedWithSelfAttention :
            step === 3 ? `이 기법의 연결 패턴은 “${technique.pattern}”입니다. ${technique.exactness} 방식으로 가중치를 만듭니다.` :
            `최종 출력의 의미는 문맥을 섞은 새 토큰 표현입니다. ${technique.kvCache} KV 전략이 디코딩 비용에 영향을 줍니다.`
          }</p>
          <PatternGrid technique={technique} />
          <div className="aside-metrics">
            <span><small>COMPUTE</small>{technique.complexity}</span>
            <span><small>MEMORY</small>{technique.memory}</span>
          </div>
          <button type="button" onClick={() => setStep((step + 1) % steps.length)}>
            {step === 4 ? '처음부터 다시 보기' : '다음 단계 보기'} <span>→</span>
          </button>
        </aside>
      </div>

      <div className="code-lab" id="pytorch-code">
        <div className="code-lab__intro">
          <span className="kicker">PYTORCH REFERENCE</span>
          <h3>{technique.shortName}을 코드로 옮기기</h3>
          <p>현재 선택한 기법에 맞춰 예제가 바뀝니다. 구조의 핵심을 드러내는 최소 예제이며, NSA·MLA처럼 전용 커널이 필요한 기법은 교육용 골격임을 코드 주석에 명시했습니다.</p>
          <a href="https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html" target="_blank" rel="noreferrer">PyTorch SDPA 공식 문서 <ArrowIcon /></a>
        </div>
        <div className="code-window">
          <div className="code-window__bar">
            <span><i /> PyTorch · {technique.shortName}</span>
            <button type="button" onClick={copyCode}>{copied ? '복사됨 ✓' : '코드 복사'}</button>
          </div>
          <pre aria-label={`${technique.shortName} PyTorch 예제`}><code>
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
  const [leftId, setLeftId] = useState('multi-head-attention');
  const [rightId, setRightId] = useState('grouped-query-attention');
  const left = techniques.find((item) => item.id === leftId) ?? techniques[0];
  const right = techniques.find((item) => item.id === rightId) ?? techniques[1];
  const rows = [
    ['분류', left.family, right.family],
    ['연산량', left.complexity, right.complexity],
    ['메모리', left.memory, right.memory],
    ['정확성', left.exactness, right.exactness],
    ['KV 캐시', left.kvCache, right.kvCache],
    ['채택 단계', left.status, right.status]
  ];

  return (
    <section className="compare-section" id="compare">
      <div className="section-heading">
        <div><span className="kicker">02 · SIDE BY SIDE</span><h2>두 기법을 같은 축으로 비교</h2></div>
        <p>“더 좋다”보다 무엇을 줄이고 무엇을 포기하는지 확인하세요.</p>
      </div>
      <div className="compare-picker">
        <select value={leftId} onChange={(event) => setLeftId(event.target.value)}>
          {techniques.map((item) => <option value={item.id} key={item.id}>{item.shortName}</option>)}
        </select>
        <span>VS</span>
        <select value={rightId} onChange={(event) => setRightId(event.target.value)}>
          {techniques.map((item) => <option value={item.id} key={item.id}>{item.shortName}</option>)}
        </select>
      </div>
      <div className="compare-table">
        <div className="compare-table__head"><span>비교 축</span><strong>{left.shortName}</strong><strong>{right.shortName}</strong></div>
        {rows.map(([label, leftValue, rightValue]) => (
          <div className="compare-table__row" key={label}><span>{label}</span><b>{leftValue}</b><b>{rightValue}</b></div>
        ))}
      </div>
      <div className="compare-patterns">
        {[left, right].map((item) => (
          <div key={item.id}>
            <PatternGrid technique={item} />
            <p><strong>{item.shortName}</strong>{item.comparedWithSelfAttention}</p>
          </div>
        ))}
      </div>
    </section>
  );
}

function ModelMap() {
  return (
    <section className="model-map" id="models">
      <div className="section-heading">
        <div><span className="kicker">04 · PAPER → MODEL</span><h2>논문에서 실제 모델까지</h2></div>
        <p>“제안됨”과 “실제 채택됨”을 같은 뜻으로 표시하지 않았습니다.</p>
      </div>
      <div className="model-map__table">
        <div className="model-map__header"><span>기법 / 연도</span><span>대표 논문</span><span>확인된 모델·시스템</span><span>상태</span></div>
        {techniques.map((technique) => (
          <div className="model-map__row" key={technique.id}>
            <div><i className={`family-dot family-dot--${familyColors[technique.family]}`} /><strong>{technique.shortName}</strong><small>{technique.year} · {technique.family}</small></div>
            <a href={technique.paper.url} target="_blank" rel="noreferrer">{technique.paper.title}<ArrowIcon /></a>
            <div className="model-chips">{technique.models.map((model) => <a key={model.name} href={model.url} target="_blank" rel="noreferrer">{model.name}</a>)}</div>
            <span className="status-badge">{technique.status}</span>
          </div>
        ))}
      </div>
    </section>
  );
}

export default function AttentionAtlas() {
  const [selectedId, setSelectedId] = useState('self-attention');
  const [family, setFamily] = useState<AttentionFamily | '전체'>('전체');
  const [query, setQuery] = useState('');
  const selected = techniques.find((item) => item.id === selectedId) ?? techniques[0];
  const filtered = useMemo(() => {
    const normalizedQuery = query.trim().toLowerCase();
    return techniques.filter((item) => {
      const matchesFamily = family === '전체' || item.family === family;
      const haystack = [item.name, item.koreanName, item.shortName, item.family, ...item.tags].join(' ').toLowerCase();
      return matchesFamily && (!normalizedQuery || haystack.includes(normalizedQuery));
    });
  }, [family, query]);

  const selectTechnique = (id: string) => {
    setSelectedId(id);
  };

  return (
    <main className="atlas-shell">
      <header className="atlas-header">
        <a className="atlas-header__brand" href="#top" aria-label="Attention Atlas 처음으로">
          <i aria-hidden="true" />
          <span><strong>Attention Atlas</strong><small>PyTorchKR Learning Lab</small></span>
        </a>
        <nav aria-label="주요 섹션">
          <a href="#atlas">기법</a>
          <a href="#compare">비교</a>
          <a href="#simulator">연산 시각화</a>
          <a href="#pytorch-code">PyTorch 코드</a>
          <a href="#models">논문 · 모델</a>
        </nav>
      </header>

      <section className="atlas-hero" id="top">
        <div className="hero-grid" aria-hidden="true" />
        <div className="hero-orbit hero-orbit--one" aria-hidden="true" />
        <div className="hero-orbit hero-orbit--two" aria-hidden="true" />
        <div className="atlas-hero__content">
          <div className="hero-kicker"><span>INTERACTIVE FIELD GUIDE</span><b>2017 — 2025</b></div>
          <h1>어텐션을<br /><em>눈으로</em> 이해하다.</h1>
          <p>Self-Attention에서 MLA와 Native Sparse Attention까지. 수식, 논문, 실제 LLM, 그리고 움직이는 Q·K·V를 한곳에서 탐색하세요.</p>
          <div className="hero-actions">
            <a href="#atlas">기법 탐색하기 <span>↓</span></a>
            <a href="#simulator">Q·K·V 실험실 <span>→</span></a>
          </div>
        </div>
        <div className="hero-network" aria-hidden="true">
          <div className="network-node network-node--q"><b>Q</b><span>query</span></div>
          <div className="network-node network-node--k"><b>K</b><span>key</span></div>
          <div className="network-node network-node--v"><b>V</b><span>value</span></div>
          <div className="network-core"><small>softmax</small><strong>Σ αV</strong></div>
          <svg viewBox="0 0 520 420" focusable="false">
            <path d="M90 80 C210 30 250 170 310 195" />
            <path d="M430 90 C320 40 340 160 310 195" />
            <path d="M100 345 C210 390 250 250 310 215" />
            <path className="dash" d="M325 205 C405 215 445 290 475 345" />
          </svg>
        </div>
        <div className="hero-stats">
          <div><strong>{techniques.length}</strong><span>대표 기법</span></div>
          <div><strong>{sourceCount}</strong><span>원 논문</span></div>
          <div><strong>5</strong><span>계산 단계</span></div>
          <div><strong>100%</strong><span>인터랙티브</span></div>
        </div>
      </section>

      <section className="scope-strip">
        <strong>같은 “어텐션”이지만 역할은 다릅니다.</strong>
        <span><i className="family-dot family-dot--lime" /> 구조 · 연결</span>
        <span><i className="family-dot family-dot--cyan" /> KV 저장</span>
        <span><i className="family-dot family-dot--blue" /> 실행 · 서빙</span>
        <p>FlashAttention과 PagedAttention은 새 모델 구조가 아니라 기존 attention을 더 효율적으로 실행·저장하는 기술로 분리했습니다.</p>
      </section>

      <section className="atlas-section" id="atlas">
        <div className="section-heading">
          <div><span className="kicker">01 · ATTENTION ATLAS</span><h2>한 계보, 서로 다른 병목</h2></div>
          <p>카드를 선택하면 설명·수식·복잡도·논문·모델 사례가 함께 바뀝니다.</p>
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
              <span>{technique.shortName}</span>
            </button>
          ))}
        </div>

        <div className="atlas-controls">
          <div className="family-filters">
            {(['전체', ...families] as const).map((item) => (
              <button type="button" className={family === item ? 'is-active' : ''} onClick={() => setFamily(item)} key={item}>{item}</button>
            ))}
          </div>
          <label className="search-box">
            <span aria-hidden="true">⌕</span>
            <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="기법·모델 검색" aria-label="어텐션 기법 검색" />
          </label>
        </div>

        <div className="atlas-browser">
          <aside className="tech-list" aria-label="어텐션 기법 목록">
            <div className="tech-list__count"><span>{filtered.length.toString().padStart(2, '0')} techniques</span><small>선택하여 상세 보기</small></div>
            {filtered.map((technique) => (
              <TechniqueCard
                key={technique.id}
                technique={technique}
                active={selected.id === technique.id}
                onSelect={() => selectTechnique(technique.id)}
              />
            ))}
            {filtered.length === 0 && <p className="empty-state">조건에 맞는 기법이 없습니다.</p>}
          </aside>
          <DetailPanel technique={selected} />
        </div>
      </section>

      <ComparePanel />
      <Simulator technique={selected} onTechniqueChange={selectTechnique} />
      <ModelMap />

      <section className="methodology">
        <div>
          <span className="kicker">READING NOTE</span>
          <h2>비교표는 지도가 아니라 나침반입니다.</h2>
        </div>
        <div>
          <p>복잡도 표기는 대표적인 이론값이며 실제 속도는 시퀀스 길이, 배치, 헤드 차원, 하드웨어와 커널에 따라 달라집니다. “실전 채택”은 연결한 모델 논문·기술 보고서에서 사용이 확인되는 경우에만 표시했습니다.</p>
          <p>FlashAttention·Ring Attention·PagedAttention은 모델이 학습하는 attention 의미를 직접 바꾸지 않습니다. 반대로 Performer·LSH·NSA·Kimi Linear는 연결 또는 상태 표현을 바꾸므로 품질과 효율의 트레이드오프를 함께 봐야 합니다.</p>
        </div>
      </section>

      <footer className="atlas-footer">
        <div><img src={`${import.meta.env.BASE_URL}favicon.svg`} alt="" /><strong>Attention Atlas</strong></div>
        <p>원 논문과 공개 기술 보고서를 기준으로 만든 인터랙티브 프로토타입 · 2026</p>
        <a href="https://github.com/9bow/attention-visualizer" target="_blank" rel="noreferrer">GitHub <ArrowIcon /></a>
      </footer>
    </main>
  );
}
