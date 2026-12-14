export function resolveLanguage(preference, languages, fallback) {
  if (preference === 'ko' || preference === 'en') return preference
  for (const tag of languages?.length ? languages : [fallback]) {
    const base = tag?.split('-')[0].toLowerCase()
    if (base === 'ko' || base === 'en') return base
  }
  return 'en'
}

export let language = 'ko'
export function setLanguage(value) {
  language = value
}

export const t = (ko, en) => (language === 'en' ? en : ko)
