#!/bin/bash
# Bring the translation files in line with the English texts in the code.
#
# Run by the translation-partner skill before a release, not during normal
# work: English lives in the code, so the app never needs fresh files in
# between, and the files then change in one commit per release. See
# "Translations" in DEVELOPERS.md.
#
# New texts come in empty, the translation of a text whose English changed
# is emptied, and a text that is gone from the code is removed.
#
# Usage: bash scripts/update-translation-files.sh   (Node 22 or newer)
set -euo pipefail

cd "$(dirname "$0")/../frontend"
npm run --silent translations
