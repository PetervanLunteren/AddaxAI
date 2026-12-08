/**
 * End-to-end tests for the question before a quit.
 *
 * Quitting stops the backend and whatever it is doing, so a quit while
 * it works is asked about first. The whole path lives in the main
 * process (a fresh read of the backend, a native dialog, the quit), so
 * only running the app proves it. So does the record of how a session
 * ended, which the next launch writes into backend.log. Nothing here
 * touches `~/AddaxAI`.
 */

import { test, expect } from '@playwright/test';
import { execFileSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import type { ElectronApplication } from '@playwright/test';
import { launch as launchApp, makeHealthyDb, appWindow } from './app-harness';

const PORT = '8974';

test.setTimeout(180_000);

let userDataDir = '';

test.beforeEach(() => {
  userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'addaxai-e2e-'));
});

test.afterEach(() => {
  fs.rmSync(userDataDir, { recursive: true, force: true });
});

async function launchLoaded(db: string): Promise<ElectronApplication> {
  const app = await launchApp({ userDataDir, port: PORT });
  const win = await appWindow(app);
  await expect
    .poll(() => win.url(), { timeout: 150_000 })
    .toContain(`localhost:${PORT}`);
  expect(fs.existsSync(db)).toBe(true);
  return app;
}

/** Answer the quit question with the button at `response`. */
async function answerQuitQuestion(
  app: ElectronApplication,
  response: number,
): Promise<void> {
  await app.evaluate(({ dialog }, r) => {
    dialog.showMessageBox = async () => ({ response: r }) as never;
  }, response);
}

function quit(app: ElectronApplication): Promise<void> {
  return app.evaluate(({ app: electronApp }) => electronApp.quit());
}

test('a quit while a job runs is asked about, and both answers hold', async () => {
  const db = makeHealthyDb(userDataDir);
  const app = await launchLoaded(db);

  // A running job, written after startup: the startup reconcile marks
  // any job it finds running as failed.
  execFileSync('sqlite3', [
    db,
    "INSERT INTO jobs (id, type, status, progress_current, created_at_utc) " +
      "VALUES ('quit-test', 'deployment_analysis', 'running', 0, datetime('now'))",
  ]);

  // "Keep running" (button 0): the app and its window stay.
  await answerQuitQuestion(app, 0);
  await quit(app);
  await expect
    .poll(
      () =>
        fs.readFileSync(path.join(userDataDir, 'logs', 'backend.log'), 'utf8'),
      { timeout: 15_000 },
    )
    .toContain('The user chose to keep running');
  expect(app.windows().length).toBeGreaterThan(0);

  // "Quit" (button 1): the app closes, and the log says who decided.
  await answerQuitQuestion(app, 1);
  const closed = app.waitForEvent('close');
  await quit(app).catch(() => undefined);
  await closed;
  const log = fs.readFileSync(
    path.join(userDataDir, 'logs', 'backend.log'),
    'utf8',
  );
  expect(log).toContain('The user chose to quit');
  expect(log).toContain('Quitting: stopping the backend');
});

test('a quit with nothing running asks nothing', async () => {
  const db = makeHealthyDb(userDataDir);
  const app = await launchLoaded(db);

  // If the question came up, this answer would keep the app open and
  // the wait below would time out.
  await answerQuitQuestion(app, 0);
  const closed = app.waitForEvent('close');
  await quit(app).catch(() => undefined);
  await closed;
});

function backendLog(): string {
  return fs.readFileSync(path.join(userDataDir, 'logs', 'backend.log'), 'utf8');
}

test('the next launch logs how the previous session ended', async () => {
  const db = makeHealthyDb(userDataDir);
  const sentinel = path.join(userDataDir, '.last-shutdown-clean');

  // Launched before, and no sentinel: the previous session just stopped.
  fs.writeFileSync(path.join(userDataDir, '.last-launch-status.json'), '{}');
  let app = await launchLoaded(db);
  await expect
    .poll(backendLog, { timeout: 15_000 })
    .toContain('Previous session ended without a clean shutdown');

  // Windows ending the session writes the sentinel itself, and then the
  // process is killed with no quit.
  await app.evaluate(({ BrowserWindow }) => {
    for (const win of BrowserWindow.getAllWindows()) win.emit('session-end');
  });
  expect(fs.readFileSync(sentinel, 'utf8')).toMatch(/^session-end /);
  const killed = new Promise((resolve) => app.process().once('exit', resolve));
  app.process().kill('SIGKILL');
  await killed;

  app = await launchLoaded(db);
  await expect
    .poll(backendLog, { timeout: 15_000 })
    .toContain('Previous session was ended by Windows');

  // A quit says so too.
  const closed = app.waitForEvent('close');
  await quit(app).catch(() => undefined);
  await closed;
  expect(fs.readFileSync(sentinel, 'utf8')).toMatch(/^quit /);
});
