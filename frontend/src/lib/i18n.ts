/**
 * The language of the app. See "Translations" in DEVELOPERS.md.
 *
 * English is written in the code, t("sites.empty.title", "No sites yet"),
 * and is what shows when a language has no translation for a text. So
 * English loads no file, and a missing translation is never an error.
 *
 * Only the chosen language is loaded, once, before the app itself is
 * imported (main.tsx). A text at module level can therefore call `t`
 * directly. Changing the language reloads the page, the same as the other
 * View preferences.
 */

import i18n, { type PostProcessorModule } from "i18next";
import { initReactI18next } from "react-i18next";

import { pickLanguage } from "./languages";
import { logger } from "./logger";

const STORAGE_KEY = "addaxai:language";

// locales/en is made for translators from the English in the code and is
// never loaded, so it stays out of the build.
const translationFiles = import.meta.glob<{ default: Record<string, unknown> }>([
  "../locales/*/translation.json",
  "!../locales/en/translation.json",
]);

// For checking, only in `npm run dev`: localStorage.setItem("fake-language", "1")
// shows every text that goes through t() in brackets and 40% longer. Text
// without brackets was forgotten, and a text that does not fit will not fit
// in German either.
const FAKE_LANGUAGE = "fake-language";

const fakeLanguage: PostProcessorModule = {
  type: "postProcessor",
  name: FAKE_LANGUAGE,
  // A space now and then, so a paragraph can still break over lines
  process: (text: string) => {
    const extra = "~".repeat(Math.ceil(text.length * 0.4)).replace(/~{8}(?=~)/g, "$& ");
    return `[${text}${extra}]`;
  },
};

function readStored(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    // localStorage can throw in locked-down contexts; fall back.
    return null;
  }
}

/** Load the language of this device. Call once, before the app is imported. */
export async function initI18n(): Promise<void> {
  const language = pickLanguage(readStored(STORAGE_KEY), navigator.languages);
  const resources: Record<string, { translation: Record<string, unknown> }> = {};
  const load = translationFiles[`../locales/${language}/translation.json`];
  if (load) {
    try {
      resources[language] = { translation: (await load()).default };
    } catch (error) {
      // English is better than no app.
      logger.error("Could not load the translations", { language, error: String(error) });
    }
  }
  const fake = import.meta.env.DEV && readStored(FAKE_LANGUAGE) === "1";
  await i18n.use(initReactI18next).use(fakeLanguage).init({
    lng: language,
    resources,
    // No second language to look in. A missing or empty translation shows
    // the English text that is written in the call.
    fallbackLng: false,
    returnEmptyString: false,
    postProcess: fake ? [FAKE_LANGUAGE] : false,
    // React escapes what it renders
    interpolation: { escapeValue: false },
  });
  document.documentElement.lang = language;
}

/** The language the app is shown in. */
export const currentLanguage = (): string => i18n.language;

/** Show the app in another language, now and at every start. Reloads. */
export function switchLanguage(language: string): void {
  try {
    localStorage.setItem(STORAGE_KEY, language);
  } catch {
    // Nothing to reload for when the choice cannot be kept.
    return;
  }
  window.location.reload();
}
