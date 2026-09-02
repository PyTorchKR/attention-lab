// @ts-check
import { defineConfig } from 'astro/config';
import react from '@astrojs/react';

export default defineConfig({
  site: 'https://9bow.github.io',
  base: '/attention-visualizer',
  trailingSlash: 'always',
  integrations: [react()]
});
