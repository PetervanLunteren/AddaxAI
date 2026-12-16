/** Runs before every test file. Without it `t` returns an empty text. */

import i18n from "i18next";

await i18n.init({
  lng: "en",
  fallbackLng: false,
  returnEmptyString: false,
  interpolation: { escapeValue: false },
});
