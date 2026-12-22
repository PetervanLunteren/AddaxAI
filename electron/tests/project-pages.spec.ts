/**
 * End-to-end test for the route table in frontend/src/App.tsx.
 *
 * What this is here to catch: a router upgrade that changes how an
 * address is matched or resolved. React Router 7 resolves a link in a
 * "*" route from the unknown address itself, so the project fallback
 * `<Navigate to="dashboard">` redirected a mistyped address to another
 * unknown address, without end. Lint, typecheck and the unit tests were
 * green on that, because nothing rendered the routes. The app serves the
 * built frontend (frontend/dist), so run `npm run build` in frontend/
 * first.
 */

import { test, expect } from '@playwright/test';
import type { ElectronApplication, Page } from '@playwright/test';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { launch, makeDbBeforeSequences, appWindow, skipSetup } from './app-harness';

const PORT = '8977';
const ORIGIN = `http://localhost:${PORT}`;

// Every page of a project, as App.tsx lists them. `insights` and the
// bare project address redirect, so they are tested apart.
const PROJECT_PAGES = [
  'process',
  'labels',
  'counts',
  'dashboard',
  'dashboard/explore',
  'insights/map',
  'insights/trend',
  'insights/species-rates',
  'insights/timeline',
  'insights/activity-overlap',
  'insights/confusion-matrix',
  'insights/per-class-performance',
  'insights/calibration',
  'sites',
  'deployments',
  'export',
  'settings',
];

test.setTimeout(240_000);

let userDataDir = '';
let app: ElectronApplication;
let win: Page;
let projectId = '';

test.beforeEach(async () => {
  userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'addaxai-e2e-pages-'));
  projectId = makeDbBeforeSequences(userDataDir);
  app = await launch({ userDataDir, port: PORT });
  win = await appWindow(app);
  await skipSetup(win);
  await expect.poll(() => win.url(), { timeout: 150_000 }).toContain(ORIGIN);
});

test.afterEach(async () => {
  await app.close();
  fs.rmSync(userDataDir, { recursive: true, force: true });
});

/**
 * Close the "This model needs setup" dialog.
 *
 * The seeded project names a detection model and the throwaway data dir
 * has none, so the app asks to set it up on every fresh page load. The
 * dialog covers the page and swallows clicks and keys.
 */
async function closeModelSetup(page: Page): Promise<void> {
  const dialog = page.getByRole('dialog').filter({ hasText: 'This model needs setup' });
  await dialog.getByRole('button', { name: 'Cancel' }).click({ timeout: 30_000 });
  await expect(dialog).toHaveCount(0);
}

/** The address without the origin and the query. */
function pathOf(page: Page): string {
  return new URL(page.url()).pathname;
}

test('every page of a project opens', async () => {
  for (const page of PROJECT_PAGES) {
    await win.goto(`${ORIGIN}/projects/${projectId}/${page}`);
    // The page's own header, and not the error boundary in its place.
    await expect(win.locator('h1').first(), page).toBeVisible({ timeout: 30_000 });
    await expect(win.getByText('This page could not be shown'), page).toHaveCount(0);
    expect(pathOf(win), page).toBe(`/projects/${projectId}/${page}`);
  }
});

test('addresses that redirect land on a page that exists', async () => {
  const project = `/projects/${projectId}`;
  const cases: [string, string | RegExp][] = [
    // A mistyped or outdated project address, one and more levels deep.
    [`${project}/nope`, `${project}/dashboard`],
    [`${project}/old/deep/link`, `${project}/dashboard`],
    [`${project}/insights`, `${project}/insights/map`],
    // The bare project picks the dashboard or the process page.
    [project, new RegExp(`^${project}/(dashboard|process)$`)],
    // Outside a project the safety net is the home page.
    ['/nope', '/'],
  ];
  for (const [from, to] of cases) {
    await win.goto(`${ORIGIN}${from}`);
    await expect.poll(() => pathOf(win), { message: from, timeout: 15_000 }).toMatch(
      typeof to === 'string' ? new RegExp(`^${to}$`) : to,
    );
    await expect(win.locator('h1').first(), from).toBeVisible({ timeout: 30_000 });
  }
});

test('the sidebar, Back and Forward move between pages', async () => {
  const project = `/projects/${projectId}`;
  await win.goto(`${ORIGIN}${project}/sites`);
  await closeModelSetup(win);

  // A click in the sidebar is a client-side navigation, the path the
  // address tests above do not take.
  await win.locator(`a[href="${project}/deployments"]`).first().click();
  await expect.poll(() => pathOf(win)).toBe(`${project}/deployments`);
  await expect(win.locator('h1').first()).toBeVisible();

  await win.goBack();
  await expect.poll(() => pathOf(win)).toBe(`${project}/sites`);
  await win.goForward();
  await expect.poll(() => pathOf(win)).toBe(`${project}/deployments`);
});

test('a search field keeps every typed letter, and the address follows', async () => {
  // The search text of Sites lives in the address. The router is set
  // not to update it in a transition (useTransitions off in App.tsx),
  // which React warns can drop input in a text field.
  await win.goto(`${ORIGIN}/projects/${projectId}/sites`);
  await closeModelSetup(win);
  const search = win.getByPlaceholder('Search names, IDs, etc...').first();
  const typed = 'the quick brown fox jumps over the lazy dog';
  await search.pressSequentially(typed);
  await expect(search).toHaveValue(typed);
  await expect
    .poll(() => new URL(win.url()).searchParams.get('search'))
    .toBe(typed);
});
