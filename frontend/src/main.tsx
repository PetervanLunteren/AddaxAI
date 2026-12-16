/**
 * Entry point: loads the language, then the app (render.tsx).
 *
 * The language is loaded before the app is imported, not only before it is
 * rendered. Texts at module level (column lists, option lists) call `t` when
 * their file is evaluated, and a normal import would evaluate them before
 * the language is there. So never import App or a page here.
 */

import { initI18n } from './lib/i18n'
import { logger } from './lib/logger'

// Catch escaped errors at the global level so they end up in
// backend.log instead of dying in DevTools where users never look.
// Both handlers are best-effort: failures forwarding to the logger
// must never themselves throw, so we swallow secondary errors.
window.addEventListener('error', (event) => {
  try {
    logger.error('window.error: ' + (event.message || 'unknown'), {
      filename: event.filename,
      lineno: event.lineno,
      colno: event.colno,
      stack: event.error?.stack,
    })
  } catch {
    /* ignore */
  }
})

window.addEventListener('unhandledrejection', (event) => {
  try {
    const reason = event.reason
    const message =
      reason instanceof Error
        ? reason.message
        : typeof reason === 'string'
          ? reason
          : JSON.stringify(reason)
    logger.error('unhandledrejection: ' + message, {
      stack: reason instanceof Error ? reason.stack : undefined,
    })
  } catch {
    /* ignore */
  }
})

initI18n().then(() => import('./render'))
