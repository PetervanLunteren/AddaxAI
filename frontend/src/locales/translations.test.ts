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

it("has the English of every text", () => {
  // The collect tool writes the key itself when it cannot read the call, for
  // example a plural whose `count` is hidden in a spread.
  expect([...english].filter(([key, text]) => !text || text === key)).toEqual([]);
});

it("uses no tag that HTML closes by itself", () => {
  // <Trans> reads its text as HTML, so the words in "<link>this</link>" would
  // end up outside the link and nothing else would notice.
  const voidTag = /<(area|base|br|col|embed|hr|img|input|link|meta|param|source|track|wbr)\b/;
  expect([...english].filter(([, text]) => voidTag.test(text))).toEqual([]);
});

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
