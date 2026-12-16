// Settings of i18next-cli, the tool that collects the texts from the code
// into src/locales/. Only scripts/update-translation-files.sh runs it, see
// "Translations" in DEVELOPERS.md.
import { defineConfig } from 'i18next-cli'
import languages from './src/locales/languages.json'

export default defineConfig({
  locales: Object.keys(languages),
  extract: {
    input: ['src/**/*.{ts,tsx}', '../electron/src/**/*.ts'],
    ignore: ['src/**/*.test.ts'],
    output: 'src/locales/{{language}}/{{namespace}}.json',
  },
})
