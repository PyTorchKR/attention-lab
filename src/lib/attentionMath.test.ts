import { describe, expect, it } from 'vitest';
import {
  demoTokens,
  defaultVectorScales,
  patternIsActive,
  projectQKV,
  simulateAttention,
  softmax
} from './attentionMath';

describe('attention simulation', () => {
  it('projects one Q, K and V vector per token', () => {
    const { q, k, v } = projectQKV();
    expect(q).toHaveLength(demoTokens.length);
    expect(k).toHaveLength(demoTokens.length);
    expect(v).toHaveLength(demoTokens.length);
    expect(q[0]).toHaveLength(3);
  });

  it('normalizes finite softmax values', () => {
    const result = softmax([1, 2, -Infinity]);
    expect(result.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1);
    expect(result[2]).toBe(0);
  });

  it('prevents causal attention from looking into the future', () => {
    const simulation = simulateAttention('causal');
    expect(simulation.weights[0].slice(1)).toEqual([0, 0, 0]);
    expect(simulation.weights[2][3]).toBe(0);
  });

  it('limits sliding-window attention to the selected window', () => {
    const simulation = simulateAttention('sliding', 2);
    expect(simulation.weights[3][0]).toBe(0);
    expect(simulation.weights[3][1]).toBe(0);
    expect(simulation.weights[3][2]).toBeGreaterThan(0);
  });

  it('produces a weighted output for every token', () => {
    const simulation = simulateAttention('gqa');
    expect(simulation.output).toHaveLength(demoTokens.length);
    simulation.output.forEach((vector) => expect(vector).toHaveLength(3));
  });

  it('builds each output component from the displayed attention weights and Value vectors', () => {
    const simulation = simulateAttention('causal');
    const queryIndex = 3;
    simulation.output[queryIndex].forEach((component, dimension) => {
      const expected = simulation.weights[queryIndex].reduce(
        (sum, weight, valueIndex) => sum + weight * simulation.v[valueIndex][dimension],
        0
      );
      expect(component).toBeCloseTo(expected);
    });
  });

  it('recomputes scores when an individual Q or K magnitude changes', () => {
    const baseline = simulateAttention('causal');
    const scaledKey = simulateAttention('causal', 2, {
      ...defaultVectorScales,
      k: [2, 1, 1, 1]
    });
    const scaledQuery = simulateAttention('causal', 2, {
      ...defaultVectorScales,
      q: [1, 1, 1, 2]
    });
    expect(scaledKey.rawScores[3][0]).toBeCloseTo(baseline.rawScores[3][0] * 2);
    expect(scaledKey.weights[3][0]).not.toBeCloseTo(baseline.weights[3][0]);
    baseline.rawScores[3].forEach((score, index) => {
      expect(scaledQuery.rawScores[3][index]).toBeCloseTo(score * 2);
    });
  });

  it('changes the weighted output, but not attention weights, when only V magnitude changes', () => {
    const baseline = simulateAttention('causal');
    const scaledValue = simulateAttention('causal', 2, {
      ...defaultVectorScales,
      v: [2, 1, 1, 1]
    });
    expect(scaledValue.weights).toEqual(baseline.weights);
    expect(scaledValue.output[3]).not.toEqual(baseline.output[3]);
  });

  it('keeps the global token active in local-global patterns', () => {
    expect(patternIsActive('local-global', 7, 0)).toBe(true);
    expect(patternIsActive('local-global', 7, 2)).toBe(false);
  });
});
