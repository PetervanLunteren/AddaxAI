# Multi-language support in AddaxAI: discussion and future plan

Status: discussion only, no code written. Nothing here is set in stone.
Date: 2026-12-11
Repo state at time of writing: `a04b4fa` on `main`

This document is the handoff from a conversation about how to make the AddaxAI interface
available in many languages. It holds what Peter asked for, what another project already
does and what is good and bad about it, what the wider practice is, what was agreed, what
is still open, and the sources. It is written so that a new session can start from it
without redoing the discussion.

It is a starting point for a design round, not a design. The direction in section 5 is what
Peter agreed to in conversation. The recommendations in section 6 are the assistant's and
were not confirmed. Any of it may change once someone looks closely at the AddaxAI code.

---

## 1. The original brief

The conversation started as a review of how Smart Parks Protect
(https://github.com/SmartParksOrg/smartparks-protect) does multiple languages, with the
question whether AddaxAI should do the same. Peter's messages were dictated, so some names
are spelled as heard ("AdXAI" is AddaxAI, "web late" is Weblate).

> Is there multi-language support in this repo? And if so, how? Is it easy to do? Is it done
> by the front end on runtime? Or is there a really duplicate languages in the strings? Is it
> simple? Is it complex? How well is this for the future? Maintainability? How is the UX, UI
> of this solution? Would you recommend doing this for AdXAI too? Long story short, how is
> multi-language implemented here, and do you agree with the implementation being a good
> implementation? Think about UX, UI, but also maintainability, code complexity, stuff like
> that. Best code principles, battle tested solutions, best practices compared to other major
> platforms. Do web queries, find out what people think is the best way.

After the review and a short explanation of Weblate:

> What I would like, preferably, is that people can switch during runtime, but it's okay if
> they have to download it. That's fine. It won't be a very frequently toggled selection, but
> I also want quite a lot of languages, so English, Dutch, Spanish, French, German, but also
> the possibility for example, Australian Aboriginal languages and stuff like that, you know.
> And also with a fallback to English, that is always good, so it doesn't hold up commits
> that forgot about it, and indeed it's very important that people can commit or push changes
> or something where volunteers, because I have quite a lot of volunteers that want to keep
> the language in track, and I don't speak all those languages, so it will just purely be AI
> translated in the beginning, or just some other translation, but like not human translated,
> I mean. And then perhaps an easy way for them to send me corrections to those sentences.

## 2. What Peter wants

- The interface in many languages: English, Dutch, Spanish, French and German to start, and
  room for small languages such as Australian Aboriginal languages.
- Switching language while the app runs. It will rarely be toggled, so a short wait or a
  reload on switching is acceptable.
- English as the fallback for anything not translated. A commit that adds new English text
  must never be held up because the other languages lack it.
- A first version of each language made by machine or AI, since Peter does not speak them.
- An easy way for volunteers to correct sentences and keep their language up to date,
  without Peter having to judge the language himself.

## 3. Where AddaxAI stands today

Read from the repo on 2026-12-11. These are quick counts to size the job, not an audit.

- There is no translation layer. Every text is written in English in the code.
- The interface is React 19 with Vite, in `frontend/`, about 274 `.tsx` files.
- Electron (`electron/src`) has its own texts: menus and dialogs, roughly 36 `label:` or
  `title:` entries.
- The Python backend sends texts the user reads: about 199 `detail=` messages in
  `backend/app`, plus progress messages and job errors.
- About 140 places format dates or numbers (`date-fns`, `Intl`, `toLocale...`).
- There is a pattern for a device-wide display preference already:
  `frontend/src/lib/species-name-mode.ts` keeps the choice in localStorage and reloads on
  change. A language preference can follow it.
- Species common names are a separate matter. The taxonomy files of some models carry
  `common_name_fr` and `common_name_nl` columns that the app ignores today (see "The file
  has more columns than the app reads" in `DEVELOPERS.md`). Showing species in the user's
  language would use those, not the interface catalogue.
- The user docs (`docs/`, Docusaurus) have their own translation mechanism and are not
  part of this plan.

## 4. What Smart Parks Protect does, and what to learn from it

Protect ships English and Dutch. It is a useful reference because it is a React frontend
with a Python backend, like AddaxAI.

### 4.1 How it works

- The frontend uses i18next with react-i18next (`services/frontend/src/i18n.ts`). Every
  text is written as `t("Some English text")`. The lookup happens while the app runs.
- The English sentence itself is the lookup key. Each language has one flat JSON file,
  `src/locales/<lang>/translation.json`, with 3913 entries. Dutch is complete.
- A dropdown calls `i18n.changeLanguage`, so the interface switches at once without a
  reload. The first visit follows the browser language, and the choice is kept in
  localStorage.
- An ESLint rule (`i18next/no-literal-string`) refuses hardcoded text in JSX.
  `npm run i18n:extract` rebuilds the English file from the code, and CI fails when that
  file is stale. A missing Dutch entry only warns, and English shows in its place.
- Plurals and variables use i18next's own way (`{{count}} visits_one`, `_other`), never
  string concatenation.
- The backend (`shared/shared/i18n/`) writes and stores its texts in English. On the way
  out the API reads the `Accept-Language` header and translates them with a Python dict.
  For sentences built from parts it turns the English template into a regex, matches the
  finished sentence, and fills a Dutch template with what it captured.

### 4.2 What is good

- Writing `t("Save changes")` is easy and the code stays readable.
- The lint rule plus the CI check make it hard to forget a text. This is better discipline
  than most projects have.
- A missing translation shows English, never a raw key.
- Switching is instant and remembered, and plural forms are correct.
- A new language is one file and two lines of code.

### 4.3 What not to copy

**English sentences as keys.** This is a known style, close to how gettext works, but it
has costs:

- Fixing a typo or rewording an English sentence changes the key. The translation for it
  is then lost and English shows again, without anyone being told.
- Near-duplicates pile up. Protect has 99 keys that differ only by a capital or a full
  stop, each translated separately.
- Keys get long, up to 450 characters.
- A translator gets no context. One English word with two meanings gets one translation.

**Translating finished sentences on the backend.** Matching an English sentence against
templates after it was built is fragile. Two templates can match the same text, and a
reworded English sentence stops matching. It was done because the events were already
stored as English text. The usual advice is that the backend sends a stable code plus the
values, and the interface builds the sentence
(https://www.canva.dev/docs/apps/localization/backend-responses/).

**Smaller points.**

- All languages are loaded at start (about 310 KB and 327 KB of JSON). Fine for two
  languages, wasteful for many. Loading a language when it is chosen is the standard fix
  (https://simplelocalize.io/blog/posts/lazy-loading-resources/).
- About 14 places format dates and numbers by the browser's language and not the chosen
  one, so a Dutch interface in an English browser shows mixed formats.

## 5. What was agreed

Agreed in conversation, at the level of direction. Not a design.

1. **Copy the pattern, not Protect's two weak choices.** One translate function, one
   catalogue per language, a check that refuses hardcoded text, and switching at runtime.
   No English sentences as keys without a remedy for rewording, and no matching of finished
   sentences on the backend.
2. **English is always the fallback.** A text without a translation shows in English. New
   English text never blocks a commit.
3. **Many languages, loaded one at a time.** Only the chosen language is loaded. A short
   wait or a reload on switching is fine.
4. **First pass by machine, corrections by volunteers.** Each language starts as an AI or
   machine translation, marked as not reviewed. Volunteers correct it.
5. **A translation website for the volunteers.** Weblate was discussed and Peter liked it
   (section 7). Volunteers work in a browser and never touch code or git.

## 6. Recommendations that are still open

The assistant's view, for the design round to confirm or reject.

### 6.1 Library

Two serious candidates for a React app:

- **react-i18next.** The most used option, works in React and in Node (so Electron's main
  process can use the same catalogues), loads languages on demand, and its JSON format is
  supported by Weblate and Crowdin. Peter knows it from Protect. Recommended.
- **Lingui.** Compiles at build time and uses gettext `.po` files, which translation
  websites handle best (fuzzy matching, translator comments). The English stays readable in
  the code. It adds a build step and macros.

react-intl (FormatJS) is the third known option and has no clear advantage here.
Comparisons: https://simplelocalize.io/blog/posts/the-most-popular-react-localization-libraries/
and https://www.pkgpulse.com/guides/next-intl-vs-react-i18next-vs-lingui-react-i18n-2026.
Most comparisons are written by companies that sell translation tools, so read them for
facts and not for rankings.

### 6.2 Keys

Short fixed keys such as `deployments.empty.title`, with the English file as the source of
truth that developers edit. Rewording English then keeps the key, and the translation
website marks the other languages as needing a look. Guidance on naming:
https://dev.to/adrai/the-art-of-the-key-a-definitive-guide-to-i18n-key-naming-for-longevity-and-sanity-1355.

The cost against Protect's style is that the code shows a key and not the sentence, and a
developer adds the English text to a file as a separate step. TypeScript can check that
every key used in the code exists in the English file, which replaces Protect's stale-file
check. That check concerns English only, so it does not hold up a commit for a missing
translation.

If readable English in the code matters more, Lingui gives that with `.po` files, and the
`.po` tooling softens the rewording problem.

### 6.3 Backend and Electron texts

- Backend messages should become a code plus values, built into a sentence by the
  interface. With about 199 messages this is real work, so a first version can leave
  backend errors in English and translate the interface only.
- Electron menus and dialogs read the same catalogues through the same library.
- Never translated: export column names, Camtrap DP vocabulary, detector categories, file
  names, log lines. These are data, not interface.

### 6.4 Languages ship with the app

Peter said downloading a language is acceptable. AddaxAI is a desktop app that people use
in the field without internet, and a language file is small, so the simpler choice is to
ship every language inside the installer and load the chosen one from disk. Corrections
then reach users with the next release. Fetching newer catalogues between releases, the
way the model catalog syncs, is a possible later step and not needed at the start (YAGNI).

### 6.5 Dates, numbers and layout

- Format dates and numbers by the chosen language, never by the system's, and fall back to
  English formats for a language the formatter does not know.
- German and French run about a third longer than English. Buttons, table headers and the
  sidebar need a check per language. A fake "long text" language is a cheap way to test.
- Right-to-left languages (Arabic, Hebrew) need layout work of their own and are out of
  scope until someone asks.

### 6.6 Small and Aboriginal languages

- They have standard language codes (Pitjantjatjara is `pjt`, Warlpiri is `wbp`), so the
  catalogue and the website handle them.
- Do not fill them by machine. Machine translation for these languages is poor or absent,
  and a wrong sentence is worse than an English one. Leave them empty until a speaker
  contributes.
- Check that plural rules and date formats degrade sensibly for a language the browser
  does not know. This was not tested.

### 6.7 The first machine pass

- Give the model a glossary per language for the domain words (deployment, detection,
  sequence, camera trap, trap-days), or the same word gets three translations.
- Mark every machine string as "needs editing", so volunteers see what nobody has read.
- Show the language's own name in the picker ("Nederlands", "Español"), and consider a
  "help translate" link in the app that opens the translation website.

## 7. Weblate

Weblate (https://weblate.org) is an open source website for translating software. It is
connected to the GitHub repo, reads the catalogue files, shows each English text beside a
box for the translation, and sends the results back as commits or a pull request.

How it meets the wishes in section 2:

- **Corrections.** Anyone with an account fixes a sentence or leaves a suggestion that
  another volunteer approves. Peter merges the pull request without having to judge the
  language.
- **Machine first pass.** It can fill a language by machine and mark those strings as
  "needs editing" (https://docs.weblate.org/en/latest/admin/machine.html). A first pass
  made outside Weblate and committed to the repo is picked up the same way.
- **Changed English.** When an English text changes, the translations are flagged for
  review and the translator sees the old text.
- **Many languages.** It knows about 600 languages and a missing one can be added
  (https://docs.weblate.org/en/latest/admin/languages.html).

Fallback to English and switching at runtime are the app's job, not Weblate's.

Open points:

- **Cost.** Weblate's hosted service has offered free hosting to open source projects. The
  current conditions were not confirmed on 2026-12-11 (https://weblate.org/en/hosting/).
- **Alternative.** Crowdin does the same job and also has a free offer for open source.
  Both read i18next JSON and gettext `.po`, so the choice does not decide the file format.
- **How it writes to the repo.** Pull requests are safer than direct commits to `main`,
  and the catalogue files of other languages should be written by the website only, or
  hand edits and website edits collide.

## 8. A possible order of work

A sketch to react to, not a plan.

1. Decide the library, the key style and the translation website (sections 6.1, 6.2, 7).
2. Add the translate layer and the language preference, with English only. Convert one
   page end to end, including a plural, a date and a toast, to find the problems early.
3. Add the lint rule that refuses hardcoded text, limited to converted folders, and
   convert the rest of the frontend page by page.
4. Electron menus and dialogs.
5. Connect the translation website. Add Dutch first, since Peter can judge it, then
   Spanish, French and German by machine pass.
6. Backend messages as codes, if still wanted by then.
7. Open the website to volunteers and add languages on request.

Converting about 274 component files is the bulk of the effort and is mechanical. It
touches nearly every frontend file, so it conflicts with any feature branch open at the
same time. Doing it page by page in small commits keeps that manageable.

## 9. Questions for the next session

1. react-i18next or Lingui?
2. Fixed keys, or English text in the code?
3. Weblate or Crowdin, and hosted or self-hosted?
4. Are backend messages in scope for the first version?
5. Should species common names follow the interface language, using the per-language
   columns the taxonomy files already carry?
6. Does the language preference live in localStorage like the species name mode, and does
   Electron's menu read it from there?
7. Which licence covers volunteer translations, and how are volunteers credited?
8. Is the first-run setup screen the place to ask for the language?

## 10. Sources

- Smart Parks Protect, the reviewed implementation: https://github.com/SmartParksOrg/smartparks-protect
  (`services/frontend/src/i18n.ts`, `services/frontend/i18next-parser.config.js`,
  `services/frontend/scripts/i18n-check.mjs`, `shared/shared/i18n/`)
- English text as key, pros and cons: https://www.locize.com/blog/i18n-without-translation-files
- i18next fallback and resolution: https://www.i18next.com/principles/translation-resolution
- i18next namespaces: https://www.i18next.com/principles/namespaces
- Key naming: https://dev.to/adrai/the-art-of-the-key-a-definitive-guide-to-i18n-key-naming-for-longevity-and-sanity-1355
- Loading languages on demand: https://simplelocalize.io/blog/posts/lazy-loading-resources/
- Library comparisons: https://simplelocalize.io/blog/posts/the-most-popular-react-localization-libraries/
  and https://www.pkgpulse.com/guides/next-intl-vs-react-i18next-vs-lingui-react-i18n-2026
- Backend texts as codes: https://www.canva.dev/docs/apps/localization/backend-responses/
- Weblate machine translation: https://docs.weblate.org/en/latest/admin/machine.html
- Weblate language definitions: https://docs.weblate.org/en/latest/admin/languages.html
- Weblate hosting: https://weblate.org/en/hosting/
