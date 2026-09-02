export const demoTokens = ['나는', '오늘', '어텐션을', '배운다'];

export const demoEmbeddings = [
  [1, 0.1, 0.3],
  [0.7, 0.5, -0.1],
  [0.2, 1, 0.6],
  [0.6, 0.9, 0.8]
];

const WQ = [
  [0.8, 0.2, 0.1],
  [0.1, 0.9, -0.2],
  [0.2, 0.1, 0.7]
];
const WK = [
  [0.9, -0.1, 0.2],
  [0.2, 0.8, 0.1],
  [-0.1, 0.3, 0.8]
];
const WV = [
  [0.6, 0.4, 0.1],
  [-0.2, 1, 0.3],
  [0.2, 0.2, 0.9]
];

export type Simulation = {
  q: number[][];
  k: number[][];
  v: number[][];
  rawScores: number[][];
  maskedScores: number[][];
  weights: number[][];
  output: number[][];
};

export type VectorScales = {
  q: number[];
  k: number[];
  v: number[];
};

export const defaultVectorScales: VectorScales = {
  q: demoTokens.map(() => 1),
  k: demoTokens.map(() => 1),
  v: demoTokens.map(() => 1)
};

function multiplyRows(rows: number[][], matrix: number[][]) {
  return rows.map((row) =>
    matrix[0].map((_, column) =>
      row.reduce((sum, value, index) => sum + value * matrix[index][column], 0)
    )
  );
}

function dot(a: number[], b: number[]) {
  return a.reduce((sum, value, index) => sum + value * b[index], 0);
}

export function softmax(values: number[]) {
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0) return values.map(() => 0);
  const max = Math.max(...finite);
  const exps = values.map((value) => (Number.isFinite(value) ? Math.exp(value - max) : 0));
  const sum = exps.reduce((total, value) => total + value, 0);
  return exps.map((value) => value / sum);
}

export function projectQKV(embeddings = demoEmbeddings) {
  return {
    q: multiplyRows(embeddings, WQ),
    k: multiplyRows(embeddings, WK),
    v: multiplyRows(embeddings, WV)
  };
}

export function scaledDotScores(q: number[][], k: number[][]) {
  const scale = Math.sqrt(q[0].length);
  return q.map((query) => k.map((key) => dot(query, key) / scale));
}

function isAllowed(
  simulator: string,
  queryIndex: number,
  keyIndex: number,
  scores: number[][],
  windowSize: number
) {
  if (simulator === 'dense' || simulator === 'flash' || simulator === 'ring' || simulator === 'performer') {
    return true;
  }

  if (keyIndex > queryIndex) return false;

  if (simulator === 'sliding') return keyIndex >= queryIndex - windowSize + 1;
  if (simulator === 'local-global') {
    return keyIndex === 0 || keyIndex >= queryIndex - windowSize + 1;
  }
  if (simulator === 'lsh') {
    const queryBucket = queryIndex % 2;
    return keyIndex % 2 === queryBucket || keyIndex === queryIndex;
  }
  if (simulator === 'nsa') {
    const older = Array.from({ length: queryIndex + 1 }, (_, index) => index).filter(
      (index) => index < queryIndex - windowSize + 1 && index !== 0
    );
    const selected = older.sort((a, b) => scores[queryIndex][b] - scores[queryIndex][a])[0];
    return keyIndex === 0 || keyIndex === selected || keyIndex >= queryIndex - windowSize + 1;
  }

  return true;
}

function performerWeights(q: number[][], k: number[][]) {
  const phi = (row: number[]) => row.map((value) => Math.exp(value / 2));
  return q.map((query) => {
    const similarities = k.map((key) => dot(phi(query), phi(key)));
    const sum = similarities.reduce((total, value) => total + value, 0);
    return similarities.map((value) => value / sum);
  });
}

function differentialWeights(scores: number[][]) {
  return scores.map((row, rowIndex) => {
    const primary = softmax(row.map((value, column) => (column <= rowIndex ? value : -Infinity)));
    const secondary = softmax(
      row.map((value, column) => (column <= rowIndex ? value * 0.72 + (column % 2 ? 0.12 : -0.08) : -Infinity))
    );
    return primary.map((value, index) => value - 0.45 * secondary[index]);
  });
}

function weightedValues(weights: number[][], values: number[][]) {
  return weights.map((row) =>
    values[0].map((_, dimension) =>
      row.reduce((sum, weight, index) => sum + weight * values[index][dimension], 0)
    )
  );
}

export function simulateAttention(
  simulator = 'causal',
  windowSize = 2,
  scales: VectorScales = defaultVectorScales
): Simulation {
  const projected = projectQKV();
  const q = projected.q.map((row, index) => row.map((value) => value * scales.q[index]));
  const k = projected.k.map((row, index) => row.map((value) => value * scales.k[index]));
  const v = projected.v.map((row, index) => row.map((value) => value * scales.v[index]));
  const rawScores = scaledDotScores(q, k);
  const maskedScores = rawScores.map((row, queryIndex) =>
    row.map((score, keyIndex) =>
      isAllowed(simulator, queryIndex, keyIndex, rawScores, windowSize) ? score : -Infinity
    )
  );

  let weights = maskedScores.map(softmax);
  if (simulator === 'performer') weights = performerWeights(q, k);
  if (simulator === 'differential') weights = differentialWeights(rawScores);

  return {
    q,
    k,
    v,
    rawScores,
    maskedScores,
    weights,
    output: weightedValues(weights, v)
  };
}

export function patternIsActive(
  pattern: string,
  row: number,
  column: number,
  size = 8,
  windowSize = 3
) {
  if (pattern === 'full') return true;
  if (column > row) return false;
  if (pattern === 'causal') return true;
  if (pattern === 'sliding') return column >= row - windowSize + 1;
  if (pattern === 'local-global') return column === 0 || column >= row - windowSize + 1;
  if (pattern === 'block') return Math.floor(row / 2) === Math.floor(column / 2) || column === 0;
  if (pattern === 'dynamic') {
    return column === 0 || column >= row - 1 || (row * 3 + column * 5) % Math.max(size - 1, 2) === 0;
  }
  return false;
}

export function formatNumber(value: number) {
  if (!Number.isFinite(value)) return '−∞';
  const normalized = Math.abs(value) < 0.0005 ? 0 : value;
  return normalized.toFixed(2);
}
