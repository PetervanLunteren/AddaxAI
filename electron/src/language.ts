/**
 * The language of the menu, the native dialogs, the splash and the startup
 * error page. See "Translations" in DEVELOPERS.md.
 *
 * The same files as the front end: `languages.json` and one
 * `translation.json` per language. English is written in the code and shows
 * when a text has no translation.
 *
 * This side never picks a language. The page does (frontend/src/lib/i18n.ts)
 * and reports it, and main.ts keeps a copy for the moments when there is no
 * page yet.
 */

import { app } from 'electron';
import i18next from 'i18next';
import * as fs from 'fs';
import * as path from 'path';

const LOCALES_DIR = app.isPackaged
  ? path.join(process.resourcesPath, 'locales')
  : path.join(__dirname, '..', '..', 'frontend', 'src', 'locales');

function readJson(file: string): Record<string, unknown> {
  return JSON.parse(fs.readFileSync(path.join(LOCALES_DIR, file), 'utf8'));
}

/** Tag to own name, such as "nl" to "Nederlands". */
export const LANGUAGES = readJson('languages.json') as Record<string, string>;

export const ENGLISH = 'en';

/** Show every text from now on in this language. Synchronous, so the splash
 *  of a launch is in the right one. */
export function setLanguage(language: string): void {
  const translation =
    language === ENGLISH ? {} : readJson(path.join(language, 'translation.json'));
  void i18next.init({
    lng: language,
    resources: { [language]: { translation } },
    fallbackLng: false,
    returnEmptyString: false,
    initAsync: false,
    interpolation: { escapeValue: false },
  });
}

export const currentLanguage = (): string => i18next.language;

/** Looked up at every call, because `setLanguage` replaces it. */
export const t: typeof i18next.t = ((...args: Parameters<typeof i18next.t>) =>
  i18next.t(...args)) as typeof i18next.t;
