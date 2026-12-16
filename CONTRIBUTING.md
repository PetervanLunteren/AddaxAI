# Contributing

How to find something to work on and get it merged.

## Find something to work on

Issues labelled [help wanted](https://github.com/PetervanLunteren/AddaxAI/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22help%20wanted%22) are open for anyone. Each one explains the problem, when it is done, where to start in the code and a suggested plan.

- `size: small` is about an evening, `size: medium` a few days, `size: large` a week or more.

Your own idea is welcome too. Open an issue first, so we agree on it before you build it.

A better translation needs no issue first. Change the word in `glossary.csv`, or the text in `frontend/src/locales/`, and send a pull request. The [Languages page](https://docs.addaxai.com/docs/reference/languages) shows both next to the English. How it works is under "Translations" in [DEVELOPERS.md](DEVELOPERS.md).

## Take an issue

1. Check that the issue has no assignee and no open pull request. If it has one, somebody is already working on it.
2. Comment on the issue that you are working on it, so nobody else starts the same work. No need to wait for a reply.
3. The plan in the issue is a suggestion. Another route is fine, describe it in the issue first.
4. Questions go in the issue, not in an email, so the answers help the next person.

## Setup and house rules

- [README.md](README.md): what the project is.
- [DEVELOPERS.md](DEVELOPERS.md): setup, running, tests, linting and how the code works.
- [CONVENTIONS.md](CONVENTIONS.md): the rules all code and text follow.
- [FRONTEND_CONVENTIONS.md](frontend/FRONTEND_CONVENTIONS.md): the rules for the front end.

## Send a pull request

- One issue per pull request, as small as it can be.
- Write `Closes #123` in the description, with the number of the issue.
- Add or update tests for what you changed. The checks in DEVELOPERS.md run on every pull request and must pass.
- If AI helped, say so in the pull request and name the model used.
- I review every pull request. Expect questions and change requests.

## Licence

The project is MIT licensed. Your contribution falls under the same licence.
