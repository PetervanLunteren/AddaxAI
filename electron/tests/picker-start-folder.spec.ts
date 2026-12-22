/**
 * End-to-end test for where the native pickers start.
 *
 * Since Electron 43 a picker without a `defaultPath` opens in Downloads,
 * and the system no longer remembers the last folder. `pickPath` in
 * main.ts starts every picker in the folder of the last pick instead.
 * Native dialogs cannot be driven from Playwright, so
 * `dialog.showOpenDialog` is replaced with a recorder: what is under test
 * is the `defaultPath` the main process passes, and what it remembers.
 */

import { test, expect } from '@playwright/test';
import type { ElectronApplication, Page } from '@playwright/test';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { launch as launchApp, makeHealthyDb, appWindow } from './app-harness';

const PORT = '8976';

test.setTimeout(180_000);

let userDataDir = '';

test.beforeEach(() => {
  userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'addaxai-e2e-picker-'));
});

test.afterEach(() => {
  fs.rmSync(userDataDir, { recursive: true, force: true });
});

/**
 * Answer the next picker with `answer` (null is a cancel) and return the
 * `defaultPath` the main process opened it with.
 */
async function pick(
  app: ElectronApplication,
  win: Page,
  kind: 'selectFolder' | 'openFile',
  answer: string | null,
  defaultPath?: string,
): Promise<{ startedIn: string | null; returned: string | null }> {
  await app.evaluate(({ dialog }, reply) => {
    const g = globalThis as Record<string, unknown>;
    g.__startedIn = null;
    dialog.showOpenDialog = (async (...args: unknown[]) => {
      const options = args[args.length - 1] as { defaultPath?: string };
      g.__startedIn = options.defaultPath ?? null;
      return reply === null
        ? { canceled: true, filePaths: [] }
        : { canceled: false, filePaths: [reply] };
    }) as never;
  }, answer);
  const returned = await win.evaluate(
    ([k, p]) => {
      const api = (window as unknown as Record<string, Record<string, (o?: object) => Promise<string | null>>>)
        .electronAPI;
      return api[k as string](p ? { defaultPath: p } : undefined);
    },
    [kind, defaultPath ?? ''],
  );
  const startedIn = await app.evaluate(
    () => (globalThis as Record<string, unknown>).__startedIn as string | null,
  );
  return { startedIn, returned };
}

test('a picker starts in the folder of the last pick', async () => {
  makeHealthyDb(userDataDir);
  const drive = path.join(userDataDir, 'drive');
  const dep01 = path.join(drive, 'site-a', 'dep01');
  const backups = path.join(drive, 'backups');
  fs.mkdirSync(dep01, { recursive: true });
  fs.mkdirSync(backups, { recursive: true });
  const backupFile = path.join(backups, 'old.db');
  fs.writeFileSync(backupFile, '');

  const app = await launchApp({ userDataDir, port: PORT });
  const win = await appWindow(app);
  await expect
    .poll(() => win.url(), { timeout: 150_000 })
    .toContain(`localhost:${PORT}`);

  // Nothing picked yet: no start folder, so the system decides.
  expect(await pick(app, win, 'selectFolder', dep01)).toEqual({
    startedIn: null,
    returned: dep01,
  });

  // The next one starts in the parent, where the next deployment is.
  const siteA = path.dirname(dep01);
  expect((await pick(app, win, 'selectFolder', null)).startedIn).toBe(siteA);

  // A cancel remembers nothing.
  expect((await pick(app, win, 'openFile', backupFile)).startedIn).toBe(siteA);

  // One memory for every picker: the file pick moved it.
  expect((await pick(app, win, 'selectFolder', null)).startedIn).toBe(backups);

  // A caller's own start folder wins.
  expect((await pick(app, win, 'selectFolder', null, dep01)).startedIn).toBe(dep01);

  // A remembered folder that is gone is not offered (the drive was unplugged).
  fs.rmSync(backups, { recursive: true, force: true });
  expect((await pick(app, win, 'selectFolder', null)).startedIn).toBeNull();

  await app.close();
});
