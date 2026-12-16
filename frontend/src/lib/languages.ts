/**
 * Which languages the app has, and which one fits this device.
 *
 * The list is `locales/languages.json`: BCP 47 tag and the language's own
 * name. It is a JSON file because Electron and the docs site read it too.
 */

import languages from "../locales/languages.json";

export const ENGLISH = "en";

export const LANGUAGES: Record<string, string> = languages;

/**
 * The saved choice, else the first language of the computer that we have,
 * else English.
 *
 * A computer names a language in its own way, "zh-CN" where we offer
 * "zh-Hans". So a tag is tried as it is, then as language and script, then
 * as the language alone. Intl knows the script of a tag: simplified for
 * "zh-CN", traditional for "zh-TW", which we do not offer. Portuguese is
 * offered for Brazil only, and any Portuguese reader is better off with it
 * than with English, so the language alone also matches a regional one.
 */
export function pickLanguage(
  saved: string | null,
  deviceLanguages: readonly string[],
): string {
  if (saved !== null && saved in LANGUAGES) return saved;
  for (const tag of deviceLanguages) {
    let device: Intl.Locale;
    try {
      device = new Intl.Locale(tag).maximize();
    } catch {
      // Linux can report "sr-RS@latin", which is not a valid tag
      continue;
    }
    const { language, script } = device;
    const offered =
      [tag, `${language}-${script}`, language].find((name) => name in LANGUAGES) ??
      Object.keys(LANGUAGES).find((name) => {
        const own = new Intl.Locale(name);
        return own.language === language && own.region !== undefined;
      });
    if (offered) return offered;
  }
  return ENGLISH;
}
