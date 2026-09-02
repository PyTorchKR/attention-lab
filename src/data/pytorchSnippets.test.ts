import { execFileSync } from 'node:child_process';
import { describe, expect, it } from 'vitest';
import { techniques } from './attentionTechniques';
import { getPytorchSnippet } from './pytorchSnippets';

describe('PyTorch examples', () => {
  it('provides a non-empty snippet for every technique', () => {
    for (const technique of techniques) {
      expect(getPytorchSnippet(technique).length, technique.id).toBeGreaterThan(180);
    }
  });

  it('keeps every snippet valid Python syntax', () => {
    for (const technique of techniques) {
      expect(() => execFileSync('python3', ['-c', 'import ast,sys; ast.parse(sys.stdin.read())'], {
        input: getPytorchSnippet(technique)
      }), technique.id).not.toThrow();
    }
  });

  it('uses PyTorch GQA for MQA and GQA examples', () => {
    for (const id of ['multi-query-attention', 'grouped-query-attention']) {
      const technique = techniques.find((item) => item.id === id);
      expect(technique).toBeDefined();
      expect(getPytorchSnippet(technique!)).toContain('enable_gqa=True');
    }
  });
});
