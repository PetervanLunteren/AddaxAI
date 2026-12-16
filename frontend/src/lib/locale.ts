/**
 * The locale every date and number on screen is formatted in, for Intl.
 *
 * The one place that decides it, so never pass a locale of your own to Intl
 * or `toLocaleString`, and never nothing.
 *
 * One rule: the language is the user's choice (lib/i18n.ts), the region is
 * the computer's. A Dutch laptop showing the app in English gets "en-NL":
 * English month names, but day before month and a 24 hour clock, as the rest
 * of that laptop writes them. A language Intl has no formats for is written
 * as English.
 */

import i18n from "i18next";

import { ENGLISH } from "./languages";

function isKnown(language: string): boolean {
  try {
    return Intl.DateTimeFormat.supportedLocalesOf(language).length > 0;
  } catch {
    return false; // not a valid tag
  }
}

export function resolveLocale(language: string, deviceLocale: string): string {
  const { region } = new Intl.Locale(deviceLocale);
  return new Intl.Locale(isKnown(language) ? language : ENGLISH, { region }).toString();
}

let locale: string | undefined;

// Worked out once: the language only changes with a page reload.
export const formatLocale = (): string =>
  (locale ??= resolveLocale(i18n.language, navigator.language));
