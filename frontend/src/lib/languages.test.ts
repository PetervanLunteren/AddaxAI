import { describe, expect, it } from "vitest";

import { pickLanguage } from "./languages";
import { resolveLocale } from "./locale";

describe("pickLanguage", () => {
  it("takes the saved choice over the computer's language", () => {
    expect(pickLanguage("fr", ["nl-NL"])).toBe("fr");
  });

  it("ignores a saved language the app does not have", () => {
    expect(pickLanguage("xx", ["nl-NL"])).toBe("nl");
  });

  it.each([
    [["nl-BE", "en-GB"], "nl"],
    [["zh-CN"], "zh-Hans"],
    [["pt-BR"], "pt-BR"],
    [["pt-PT"], "pt-BR"],
    // Traditional Chinese is not offered, so the next one counts
    [["zh-TW", "ja"], "ja"],
    [["sv-SE", "de-AT"], "de"],
    [["sv-SE"], "en"],
    // What Electron reports on Linux in Serbian with Latin script
    [["sr", "sr-RS@latin", "sr@latin", "sr-RS"], "en"],
    [["it", "it-IT@euro", "de"], "de"],
    [[], "en"],
  ])("finds the language for %j", (device, expected) => {
    expect(pickLanguage(null, device)).toBe(expected);
  });
});

describe("resolveLocale", () => {
  it("joins the user's language to the computer's region", () => {
    expect(resolveLocale("en", "nl-NL")).toBe("en-NL");
    expect(resolveLocale("zh-Hans", "en-US")).toBe("zh-Hans-US");
  });

  it("keeps the language alone when the computer names no region", () => {
    expect(resolveLocale("nl", "en")).toBe("nl");
  });

  it("formats a language Intl does not know as English", () => {
    expect(resolveLocale("not a tag", "en-GB")).toBe("en-GB");
  });
});
