import { describe, expect, it } from 'vitest';
import { techniques } from './attentionTechniques';
import { englishTechniqueCopy, getTechniqueCopy } from './attentionTechniqueTranslations';

describe('attention technique translations', () => {
  it('has English copy for every technique', () => {
    expect(Object.keys(englishTechniqueCopy).sort()).toEqual(techniques.map((technique) => technique.id).sort());
    expect(JSON.stringify(englishTechniqueCopy)).not.toMatch(/[가-힣]/);
  });

  it('keeps one English model note for every cited model', () => {
    techniques.forEach((technique) => {
      const copy = getTechniqueCopy(technique, 'en');
      expect(copy.modelNotes).toHaveLength(technique.models.length);
      expect(copy.modelNotes.every((note) => note.trim().length > 0)).toBe(true);
    });
  });

  it('provides complete Korean and English display fields', () => {
    techniques.forEach((technique) => {
      (['ko', 'en'] as const).forEach((language) => {
        const copy = getTechniqueCopy(technique, language);
        const fields = [
          copy.family,
          copy.status,
          copy.listName,
          copy.summary,
          copy.intuition,
          copy.formulaNote,
          copy.complexity,
          copy.memory,
          copy.exactness,
          copy.kvCache,
          copy.comparedWithSelfAttention
        ];
        expect(fields.every((field) => field.trim().length > 0)).toBe(true);
        expect(copy.strengths.length).toBeGreaterThan(0);
        expect(copy.tradeoffs.length).toBeGreaterThan(0);
      });
    });
  });
});
