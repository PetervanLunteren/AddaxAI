// Builds what the Languages page shows, one file per language, from the
// files the app itself uses: the glossary, the list of languages and the
// translation files. So the page never has to be updated by hand.
//
// They go into static/ and not into the page, so a reader downloads one
// language and not all of them.
//
// Runs automatically before `npm start` and `npm build` (via the prestart /
// prebuild npm hooks). The output is gitignored on purpose.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parse } from "csv-parse/sync";

const here = dirname(fileURLToPath(import.meta.url));
const repo = resolve(here, "../..");
const locales = resolve(repo, "frontend/src/locales");
const dest = resolve(here, "../static/translations");

const readJson = (path) => JSON.parse(readFileSync(path, "utf8"));
const texts = (code) => flatten(readJson(resolve(locales, code, "translation.json")));

function flatten(node, prefix = "") {
  return Object.entries(node).flatMap(([key, value]) =>
    typeof value === "string" ? [[prefix + key, value]] : flatten(value, `${prefix}${key}.`),
  );
}

const glossary = parse(readFileSync(resolve(repo, "glossary.csv"), "utf8"), { columns: true });
const english = new Map(texts("en"));
const { en: _english, ...languages } = readJson(resolve(locales, "languages.json"));

mkdirSync(dest, { recursive: true });
writeFileSync(resolve(dest, "languages.json"), JSON.stringify(languages));

for (const code of Object.keys(languages)) {
  const rows = glossary
    .filter((row) => row[code])
    .map((row) => ({ english: row.term, meaning: row.explanation, translation: row[code] }));
  // The same sentence can sit in several places of the app. One row each.
  const seen = new Set();
  const all = [];
  for (const [key, translation] of texts(code)) {
    // A language with more plural forms than English has no English of its own
    const source = english.get(key) ?? english.get(key.replace(/_[a-z]+$/, "_other"));
    const id = `${source}\n${translation}`;
    if (!source || !translation || seen.has(id)) continue;
    seen.add(id);
    all.push({ english: source, translation });
  }
  writeFileSync(
    resolve(dest, `${code}.json`),
    JSON.stringify({
      // The rows in brackets say how the app talks, the others are words
      style: rows.filter((row) => row.english.startsWith("(")),
      words: rows.filter((row) => !row.english.startsWith("(")),
      texts: all,
    }),
  );
}

console.log(`[sync-translations] wrote ${Object.keys(languages).length} languages to ${dest}`);
