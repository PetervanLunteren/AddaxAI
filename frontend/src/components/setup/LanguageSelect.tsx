/**
 * The language choice on the setup screen.
 *
 * The same preference as View -> Language. It is here as well because
 * someone who cannot read this screen cannot read that menu either, and it
 * is the first screen of a new install. So there is no label to read: an
 * icon, and every language in its own name.
 */

import { t } from "i18next";
import { Languages } from "lucide-react";

import { currentLanguage, switchLanguage } from "../../lib/i18n";
import { LANGUAGES } from "../../lib/languages";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "../ui/select";

/** `disabled` while an install runs, because a change reloads the page. */
export function LanguageSelect({ disabled }: { disabled: boolean }) {
  return (
    <Select value={currentLanguage()} onValueChange={switchLanguage} disabled={disabled}>
      <SelectTrigger
        className="w-auto gap-2"
        aria-label={t("setup.page.language", "Language")}
      >
        <Languages className="h-4 w-4 shrink-0" />
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        {Object.entries(LANGUAGES).map(([code, name]) => (
          <SelectItem key={code} value={code} lang={code}>
            {name}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}
