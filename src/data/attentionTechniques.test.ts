import { describe, expect, it } from 'vitest';
import { sourceCount, techniques } from './attentionTechniques';

describe('attention research dataset', () => {
  it('covers the requested attention timeline with representative breadth', () => {
    expect(techniques.length).toBeGreaterThanOrEqual(15);
    expect(Math.min(...techniques.map((item) => item.year))).toBe(2017);
    expect(Math.max(...techniques.map((item) => item.year))).toBeGreaterThanOrEqual(2025);
    expect(sourceCount).toBeGreaterThanOrEqual(14);
  });

  it('links every technique to a primary paper and at least one model or system', () => {
    for (const technique of techniques) {
      expect(technique.paper.url, technique.id).toMatch(/^https:\/\//);
      expect(technique.paper.title, technique.id).not.toHaveLength(0);
      expect(technique.models.length, technique.id).toBeGreaterThan(0);
      for (const model of technique.models) expect(model.url, model.name).toMatch(/^https:\/\//);
    }
  });

  it('distinguishes execution systems from learned attention architectures', () => {
    for (const id of ['flash-attention', 'ring-attention', 'paged-attention']) {
      expect(techniques.find((item) => item.id === id)?.kind).toBe('system');
    }
    expect(techniques.find((item) => item.id === 'grouped-query-attention')?.kind).toBe('architecture');
  });

  it('keeps paper and model claims explanatory rather than empty labels', () => {
    for (const technique of techniques) {
      expect(technique.summary.length, technique.id).toBeGreaterThan(35);
      expect(technique.comparedWithSelfAttention.length, technique.id).toBeGreaterThan(35);
      for (const model of technique.models) expect(model.note.length, model.name).toBeGreaterThan(8);
    }
  });
});
