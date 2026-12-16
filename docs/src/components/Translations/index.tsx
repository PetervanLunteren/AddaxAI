import useBaseUrl from "@docusaurus/useBaseUrl";
import IconCopy from "@theme/Icon/Copy";
import IconSuccess from "@theme/Icon/Success";
import { useEffect, useMemo, useState, type ReactElement } from "react";
import styles from "./styles.module.css";

// The words and texts of the app in one language, next to the English, for
// people who speak it and want to check them. The data comes from the app's
// own files, see scripts/sync-translations.mjs.

interface Row {
  english: string;
  translation: string;
  /** What the word means. Only in the glossary. */
  meaning?: string;
}

interface Language {
  style: Row[];
  words: Row[];
  texts: Row[];
}

type Tab = "words" | "texts";

/** How many rows to show before "Show more". All of them at once is slow. */
const STEP = 100;

/** A text as the app's files hold it has names and numbers in {{ }} and
 *  marks for links in < >. Show the first as a grey word, leave out the
 *  second. */
function Text({ children }: { children: string }): ReactElement {
  const parts = children.replace(/<\/?[^>]+>/g, "").split(/\{\{(.+?)\}\}/);
  return (
    <>
      {parts.map((part, i) =>
        i % 2 ? (
          <span key={i} className={styles.value}>
            {part}
          </span>
        ) : (
          part
        ),
      )}
    </>
  );
}

/** Puts a small form on the clipboard, to fill in and paste in an email. The
 *  {{ }} stay in, so the place where the app fills in a value is not lost. */
function CopyButton({ language, row }: { language: string; row: Row }): ReactElement {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    const form = [`Language: ${language}`, `English: ${row.english}`, `Now: ${row.translation}`, "Suggested: "];
    await navigator.clipboard.writeText(form.join("\n"));
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  const label = copied ? "Copied" : "Copy to suggest a better one";
  const Icon = copied ? IconSuccess : IconCopy;
  return (
    <button type="button" className={styles.copy} title={label} aria-label={label} onClick={copy}>
      <Icon width={18} height={18} />
    </button>
  );
}

/** The language in the link (?language=es), so a link can be sent to someone
 *  who speaks it. Else the reader's own when we have it, else the first one. */
function firstChoice(codes: string[]): string {
  const linked = new URLSearchParams(window.location.search).get("language");
  const own = (linked ?? navigator.language).toLowerCase();
  return (
    codes.find((code) => own === code.toLowerCase()) ??
    codes.find((code) => own.split("-")[0] === code.toLowerCase().split("-")[0]) ??
    codes[0]
  );
}

export default function Translations(): ReactElement {
  const base = useBaseUrl("/translations/");
  const [languages, setLanguages] = useState<Record<string, string>>({});
  const [code, setCode] = useState("");
  const [data, setData] = useState<Language | null>(null);
  const [failed, setFailed] = useState(false);
  const [tab, setTab] = useState<Tab>("words");
  const [query, setQuery] = useState("");
  const [limit, setLimit] = useState(STEP);

  useEffect(() => {
    fetch(`${base}languages.json`)
      .then((r) => r.json())
      .then((list: Record<string, string>) => {
        setLanguages(list);
        setCode(firstChoice(Object.keys(list)));
      })
      .catch(() => setFailed(true));
  }, [base]);

  useEffect(() => {
    if (!code) return;
    let current = true;
    fetch(`${base}${code}.json`)
      .then((r) => r.json())
      .then((loaded: Language) => current && setData(loaded))
      .catch(() => current && setFailed(true));
    return () => {
      current = false;
    };
  }, [base, code]);

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const all = data?.[tab] ?? [];
    if (!q) return all;
    // Shortest first, so a search for a button shows the button and not a
    // long sentence that mentions it
    return all
      .filter(
        (row) =>
          row.english.toLowerCase().includes(q) || row.translation.toLowerCase().includes(q),
      )
      .sort((a, b) => a.english.length - b.english.length);
  }, [data, tab, query]);

  if (failed) return <p>The translations could not be loaded. Reload the page to try again.</p>;

  const name = languages[code] ?? "";
  const show = (next: () => void) => {
    next();
    setLimit(STEP);
  };

  return (
    <div className={styles.root}>
      <div className={styles.controls}>
        <select
          className={styles.field}
          value={code}
          onChange={(e) => show(() => setCode(e.target.value))}
          aria-label="Language"
        >
          {Object.entries(languages).map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
        <div className={styles.tabs} role="group" aria-label="What to show">
          {(
            [
              ["words", "Glossary"],
              ["texts", "All texts"],
            ] as [Tab, string][]
          ).map(([value, label]) => (
            <button
              key={value}
              type="button"
              aria-pressed={tab === value}
              className={styles.tab}
              onClick={() => show(() => setTab(value))}
            >
              {label}
            </button>
          ))}
        </div>
        <input
          type="search"
          className={`${styles.field} ${styles.search}`}
          placeholder={`Search in English or ${name || "your language"}`}
          value={query}
          onChange={(e) => show(() => setQuery(e.target.value))}
          aria-label="Search"
        />
      </div>

      <div className={styles.count}>
        {rows.length} {rows.length === 1 ? "row" : "rows"}
      </div>

      <div className={styles.tableWrap}>
        <table className={`${styles.table} ${tab === "words" ? styles.words : ""}`}>
          <thead>
            <tr>
              <th>English</th>
              <th>{name}</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {rows.slice(0, limit).map((row) => (
              <tr key={`${row.english}\n${row.translation}`}>
                <td>
                  <Text>{row.english}</Text>
                  {row.meaning && <div className={styles.meaning}>{row.meaning}</div>}
                </td>
                <td lang={code}>
                  <Text>{row.translation}</Text>
                </td>
                <td>
                  <CopyButton language={name} row={row} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {rows.length > limit && (
        <button type="button" className={styles.more} onClick={() => setLimit(limit + STEP)}>
          Show more
        </button>
      )}

      {tab === "words" && data && (
        <details className={styles.style}>
          <summary>How the app talks in {name}</summary>
          <dl>
            {data.style.map((row) => (
              <div key={row.english}>
                <dt>{row.meaning}</dt>
                <dd lang={code}>{row.translation}</dd>
              </div>
            ))}
          </dl>
        </details>
      )}
    </div>
  );
}
