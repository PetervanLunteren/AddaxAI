import js from '@eslint/js'
import globals from 'globals'
import i18next from 'eslint-plugin-i18next'
import reactHooks from 'eslint-plugin-react-hooks'
import tseslint from 'typescript-eslint'
import { defineConfig, globalIgnores } from 'eslint/config'

// Text for people goes through the translate function. See "Translations" in
// DEVELOPERS.md.
//
// The plugin skips three places on purpose: a constant in capitals, such as
// STATUS_LABELS, the event handlers of a plain HTML element, and a default
// value, such as ({ label = 'Confirm' }). These selectors find the text in
// those: a word with a capital, or two words, not inside t() and not in a
// comparison (e.key === 'Enter').
const TEXT = '/^[A-Z][a-z]+$|[A-Za-z,.]+ [A-Za-z]+/'
const IN_T =
  ':not(CallExpression[callee.name=/^(t|cn)$/], Property[key.name=/^defaultValue/], BinaryExpression[operator="==="])'
const textThePluginSkips = [
  'VariableDeclarator[id.name=/^[A-Z][A-Z0-9_]*$/]',
  'AssignmentPattern',
  'JSXOpeningElement[name.name=/^[a-z]/] > JSXAttribute[name.name=/^(on[A-Z]|label$)/]',
].flatMap((place) =>
  [`Literal[value=${TEXT}]`, `TemplateElement[value.raw=${TEXT}]`].flatMap((text) => [
    { selector: `${place} > ${text}`, message: 'Text for people goes through t()' },
    { selector: `${place} ${IN_T} > ${text}`, message: 'Text for people goes through t()' },
  ]),
)

export default defineConfig([
  globalIgnores(['dist']),
  {
    files: ['**/*.{ts,tsx}'],
    extends: [
      js.configs.recommended,
      tseslint.configs.recommended,
      reactHooks.configs.flat.recommended,
    ],
    languageOptions: {
      ecmaVersion: 2020,
      globals: globals.browser,
    },
    // CI fails on a warning too (`npm run lint` passes --max-warnings 0),
    // so a rule is either on or off, never a pile nobody reads.
    linterOptions: {
      reportUnusedDisableDirectives: 'error',
    },
    rules: {
      // eslint-plugin-react-hooks 7 ships the React Compiler's rules in its
      // recommended set. The app does not use the compiler (vite.config.ts
      // runs a plain react()), so these judge the code against an optimiser
      // that never runs: "latest value" refs read in render, state reset in
      // an effect when a dialog opens, Date.now() in render to re-check on
      // each poll. Turn them back on together with the compiler, not before.
      'react-hooks/set-state-in-effect': 'off',
      'react-hooks/refs': 'off',
      'react-hooks/immutability': 'off',
      'react-hooks/purity': 'off',
      'react-hooks/incompatible-library': 'off',
      // Only protects hot reload in dev: a file that exports a helper next
      // to its component reloads the page instead of patching it. Not worth
      // splitting files for.
      'react-refresh/only-export-components': 'off',
      // `const { type: _t, ...rest } = x` is how a key is dropped.
      '@typescript-eslint/no-unused-vars': ['error', { ignoreRestSiblings: true }],
    },
  },
  {
    // The files whose texts go through t(). Becomes all of src.
    files: [
      'src/*.tsx',
      'src/{api,hooks,lib,utils}/**/*.{ts,tsx}',
      'src/components/{layout,map,sites,ui}/**/*.{ts,tsx}',
      'src/pages/SitesPage.tsx',
    ],
    ignores: ['src/**/*.test.ts'],
    plugins: { i18next },
    rules: {
      'i18next/no-literal-string': ['error', {
        // Every string, not only the text between tags: toasts, labels in
        // objects and template strings are text for people too.
        mode: 'all',
        'should-validate-template': true,
        words: {
          exclude: [
            // One word that starts with a small letter or a digit is code,
            // such as 'map', 'max-w-xs' or '&count_mode='. Text for people
            // starts with a capital or has more than one word.
            '[a-z0-9&?-][A-Za-z0-9_./:;=&?-]*',
            // A selector, a special value, a time zone, a time, and GeoJSON
            '\\[data-.*',
            '__[a-z]+__',
            'Etc/.*',
            '(UTC|T)[0-9:+Z]+',
            'Feature|Polygon',
            // The name of a component or an error class, such as 'CardTitle'
            '([A-Z][a-z]+){2,}',
            // A path, a package or a file extension, such as '/projects/4',
            // '@/lib/utils' or '.csv'
            '!?[./@].*',
            // A web address, and a size such as '0 B'
            'https?://.*',
            '\\d+ [KMGT]?B',
            // No letters at all
            '[^A-Za-z]*',
            // CSS: a colour or gradient, and a variable such as '--card'
            '.*(rgba?|hsl|linear-gradient|radial-gradient|var)\\(.*',
            '--[a-z-]+',
            // A colour code, and one word in capitals such as 'POST' or 'UTC'
            '#[0-9a-fA-F]+',
            '[A-Z]+',
            // Names that are never translated, see glossary.csv
            'AddaxAI|MegaDetector|SpeciesNet|Timelapse|Camtrap DP|Google Maps|OpenStreetMap|Viridis|GBIF',
          ],
        },
        // cn and cva take class names, the console, the log and a thrown
        // Error are for developers
        callees: { exclude: ['t', 'cn', 'cva', 'navigate', 'window.open', 'console\\..*', 'logger\\..*', 'Error'] },
      }],
      'no-restricted-syntax': ['error', ...textThePluginSkips],
    },
  },
])
