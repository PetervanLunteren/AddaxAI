# Conventions

The rules all code and text in this repo follow. Apply them with judgement, not as dogma. For design decisions that are not obvious, [programming principles](https://github.com/webpro/programming-principles) is the reference.

The checks that enforce the rules (linting, type checks, tests) are in [DEVELOPERS.md](DEVELOPERS.md). The front end has its own rules in [FRONTEND_CONVENTIONS.md](frontend/FRONTEND_CONVENTIONS.md).

## Code

- **Crash early and loudly.** Fail hard so bugs cannot hide. Never fail silently.
- **Type hints everywhere.** They make expectations clear and refactoring safe.
- **Keep it simple (KISS).** Use the straightforward approach. Avoid cleverness when simple works.
- **One rule, not many cases.** A simple rule that works everywhere beats special handling for every edge case. A minimal set that caters for all is good design.
- **Do not repeat yourself (DRY).** One source of truth for every piece of knowledge. Use the shared helpers: two copies drift apart, and a shared one is fixed once.
- **Build only what is needed (YAGNI).** No functionality until it is actually needed.
- **Separate concerns.** Each module, function and component does one job.
- **Use what exists first.** Check whether the language, the framework, a library already in the project or an established solution does the job before writing your own. If it comes close but does not fit, discuss it in the issue first.
- **Follow the existing structure.** A predictable codebase stays readable.
- **No quick fixes.** Simple is not the same as half done. A fix must hold for every user and every machine, not only the one where the bug showed.
- **No secrets.** The repo is public. Never commit keys, passwords or private data.

## Repo and docs

- **Short and clear documentation.** Concise without losing clarity.
- **Clean repo.** No redundant files, and no new markdown file when an existing one fits.

## Text

For UI text, docs and comments.

- **Text in the app goes through the translate function**, with the English written in the code. See "Translations" in [DEVELOPERS.md](DEVELOPERS.md).
- **No title case.** Capitalise only the first word of a sentence or heading, and proper nouns: "Species selection", "Detections per 100 trap-days", "MegaDetector".
- **No em dashes** and no double hyphens. Use a comma, a colon or a new sentence.

Before you send a pull request, read your change against this list. Look for complexity that is not needed, duplication, abstractions built too early and jobs that are mixed together.
