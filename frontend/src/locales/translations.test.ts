/**
 * The form of the translation files, never their completeness: an empty
 * text is fine, it shows in English.
 */

import { describe, expect, it } from "vitest";

import { ENGLISH, LANGUAGES } from "../lib/languages";

type Texts = { [key: string]: string | Texts };

const files = import.meta.glob<Texts>("./*/translation.json", {
  eager: true,
  import: "default",
});

function flatten(texts: Texts, prefix = ""): [string, string][] {
  return Object.entries(texts).flatMap(([key, value]) =>
    typeof value === "string"
      ? [[prefix + key, value] as [string, string]]
      : flatten(value, `${prefix}${key}.`),
  );
}

/** What a translation has to keep: `{{name}}`, `<tag>`, `</tag>`, `<tag/>`. */
const marks = (text: string): string[] =>
  (text.match(/\{\{[^}]+\}\}|<\/?\w+\s*\/?>/g) ?? []).sort();

const PLURAL = /_(zero|one|two|few|many|other)$/;

const english = new Map(flatten(files[`./${ENGLISH}/translation.json`]));

describe.each(Object.keys(LANGUAGES).filter((code) => code !== ENGLISH))("%s", (code) => {
  const texts = flatten(files[`./${code}/translation.json`]).filter(([, text]) => text);

  it("keeps the placeholders and tags of the English", () => {
    const wrong = texts.filter(([key, text]) => {
      const plural = PLURAL.test(key);
      const source = english.get(key) ?? english.get(key.replace(PLURAL, "_other"));
      if (source === undefined) return true;
      // "one file" may leave the number out
      const ignore = (mark: string) => !(plural && mark === "{{count}}");
      return (
        marks(text).filter(ignore).join() !== marks(source).filter(ignore).join()
      );
    });
    expect(wrong).toEqual([]);
  });
});
