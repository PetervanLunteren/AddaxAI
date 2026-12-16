/**
 * End-to-end test for View → Language.
 *
 * What this is here to catch: the page picks the language and the main
 * process follows it over IPC, with the menu, the native dialogs and the
 * startup error page reading the same files. The error page matters most:
 * it shows when there is no page at all, from the copy the main process
 * kept. Only running the app proves those line up.
 */

import { test, expect } from '@playwright/test';
import type { ElectronApplication, Page } from '@playwright/test';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { launch as launchApp, makeHealthyDb, appWindow, REPO } from './app-harness';

// Its own port, distinct from the other suites', so no two files can
// ever fight over a listener.
const PORT = '8974';
const LOCALES = path.join(REPO, 'frontend', 'src', 'locales');

const readJson = (file: string) =>
  JSON.parse(fs.readFileSync(path.join(LOCALES, file), 'utf8'));

const LANGUAGES: string[] = Object.keys(readJson('languages.json'));
// Read from the files, so a better translation does not break the test.
const dutch = readJson('nl/translation.json');

test.setTimeout(240_000);

let userDataDir = '';

test.beforeEach(() => {
  userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'addaxai-e2e-language-'));
});

test.afterEach(() => {
  fs.rmSync(userDataDir, { recursive: true, force: true });
});

async function tickedLanguage(app: ElectronApplication): Promise<string | undefined> {
  return app.evaluate(({ Menu }, codes) => {
    const menu = Menu.getApplicationMenu();
    return codes.find((code) => menu?.getMenuItemById(`language-${code}`)?.checked);
  }, LANGUAGES);
}

async function menuLabel(app: ElectronApplication, id: string): Promise<string | undefined> {
  return app.evaluate(
    ({ Menu }, itemId) => Menu.getApplicationMenu()?.getMenuItemById(itemId)?.label,
    id,
  );
}

async function chooseLanguage(app: ElectronApplication, win: Page, code: string) {
  // The page listens to the menu once it has drawn itself.
  await expect(win.locator('h1').first()).toBeVisible({ timeout: 30_000 });
  const reloaded = win.waitForEvent('load', { timeout: 30_000 });
  await app.evaluate(({ Menu }, itemId) => {
    Menu.getApplicationMenu()?.getMenuItemById(itemId)?.click();
  }, `language-${code}`);
  await reloaded;
}

test('the menu, the page and the startup error page follow the language', async () => {
  makeHealthyDb(userDataDir);
  let app = await launchApp({ userDataDir, port: PORT });
  let win = await appWindow(app);
  await expect.poll(() => win.url(), { timeout: 150_000 }).toContain(`localhost:${PORT}`);

  // Start from English, whatever this computer's language is.
  await chooseLanguage(app, win, 'en');
  await expect.poll(() => tickedLanguage(app), { timeout: 30_000 }).toBe('en');
  await expect.poll(() => menuLabel(app, 'theme'), { timeout: 30_000 }).toBe('Theme');

  await chooseLanguage(app, win, 'nl');
  // Wait for the label and not the tick: a radio item ticks itself on a
  // click, before the page has reloaded and the menu is rebuilt.
  await expect
    .poll(() => menuLabel(app, 'theme'), { timeout: 30_000 })
    .toBe(dutch.menu.view.theme);
  expect(await tickedLanguage(app)).toBe('nl');
  expect(await win.evaluate(() => localStorage.getItem('addaxai:language'))).toBe('nl');
  expect(await win.evaluate(() => document.documentElement.lang)).toBe('nl');

  // The rebuilt menu gets its other states back.
  await expect
    .poll(
      () =>
        app.evaluate(
          ({ Menu }) => Menu.getApplicationMenu()?.getMenuItemById('rate-unit-hundred')?.checked,
        ),
      { timeout: 30_000 },
    )
    .toBe(true);
  await app.close();

  // The next launch finds a database the backend refuses. There is no page,
  // so this text comes from what the main process remembered.
  fs.writeFileSync(path.join(userDataDir, 'addaxai.db'), 'not a database');
  app = await launchApp({ userDataDir, port: PORT });
  win = await appWindow(app);
  await expect(
    win.getByRole('button', { name: dutch.startup.button.quit, exact: true }),
  ).toBeVisible({ timeout: 150_000 });
  await expect(win.locator('h1')).toHaveText(dutch.startup.error.title);
  expect(await menuLabel(app, 'theme')).toBe(dutch.menu.view.theme);
  await app.close();
});
