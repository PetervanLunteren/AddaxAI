/**
 * Renders the app. Imported by main.tsx once the language is loaded.
 */

import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { defaults as chartDefaults } from 'chart.js'
import { polyfillCountryFlagEmojis } from 'country-flag-emoji-polyfill'
import 'leaflet/dist/leaflet.css'
import 'react-day-picker/style.css'
import './index.css'
import App from './App.tsx'
import { formatLocale } from './lib/locale'
import { logger } from './lib/logger'
import { ThemeProvider } from './lib/ThemeProvider'

// The numbers on the axes of every chart, in the language of the app
chartDefaults.locale = formatLocale()

// Windows' Segoe UI Emoji ships without country flag glyphs by design,
// so 🇪🇺 / 🇳🇱 / etc. render as the letter pair (e.g. "EU"). The
// polyfill self-detects the missing-flag platforms and registers an
// @font-face for a flags-only Twemoji webfont. Two non-default
// arguments are critical:
//
// 1. The font name has to also appear in the body's font-family stack
//    (handled in index.css). The polyfill registers the @font-face
//    but doesn't apply it anywhere; without the CSS prefix the
//    unicode-range never kicks in and the polyfill silently no-ops.
//
// 2. We pass a local /TwemojiCountryFlags.woff2 path so the font
//    loads from the bundled frontend instead of cdn.jsdelivr.net.
//    Camera-trap testers often run with no internet and the CDN
//    fetch would fail silently, leaving flags broken even with the
//    polyfill installed. The woff2 is ~77 kB and lives in public/.
// eslint-disable-next-line i18next/no-literal-string -- a font name
polyfillCountryFlagEmojis("Twemoji Country Flags", "/TwemojiCountryFlags.woff2")

// React 19 hands an error that an error boundary catches to this option
// and never to window.onerror, so without it the diagnostics zip would
// lose the stack that found the blank dashboard of 2026-10-31.
createRoot(document.getElementById('root')!, {
  onCaughtError: (error, errorInfo) => {
    try {
      logger.error(
        'render error: ' + (error instanceof Error ? error.message : String(error)),
        {
          stack: error instanceof Error ? error.stack : undefined,
          componentStack: errorInfo.componentStack,
        },
      )
    } catch {
      /* ignore */
    }
  },
}).render(
  <StrictMode>
    <ThemeProvider>
      <App />
    </ThemeProvider>
  </StrictMode>,
)
