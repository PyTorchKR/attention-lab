import { describe, expect, it } from 'vitest';
import { sourceCount, techniques } from './attentionTechniques';

describe('attention research dataset', () => {
  it('covers the requested attention timeline with representative breadth', () => {
    expect(techniques.length).toBeGreaterThanOrEqual(27);
    expect(Math.min(...techniques.map((item) => item.year))).toBe(2017);
    expect(Math.max(...techniques.map((item) => item.year))).toBeGreaterThanOrEqual(2026);
    expect(sourceCount).toBeGreaterThanOrEqual(25);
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

  it('covers the latest audited architecture families', () => {
    const ids = new Set(techniques.map((technique) => technique.id));
    for (const id of [
      'attention-sinks',
      'infini-attention',
      'gated-deltanet',
      'lightning-attention',
      'mixture-of-block-attention',
      'deepseek-sparse-attention',
      'qwen-sparse-attention',
      'attention-residuals',
      'cross-layer-attention',
      'compressed-convolutional-attention',
      'hybrid-compressed-attention'
    ]) expect(ids.has(id), id).toBe(true);
  });

  it('keeps PyTorchKR articles separate from primary evidence', () => {
    const articles = techniques.flatMap((technique) => technique.communityArticles ?? []);
    expect(articles.length).toBeGreaterThanOrEqual(15);
    for (const article of articles) {
      expect(article.title.trim().length).toBeGreaterThan(8);
      expect(article.url).toMatch(/^https:\/\/discuss\.pytorch\.kr\/t\//);
    }
  });
});
