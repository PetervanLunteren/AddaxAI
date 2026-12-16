# Front end conventions

The rules for the AddaxAI front end. The general rules are in [CONVENTIONS.md](../CONVENTIONS.md), and how to run, lint and test is in [DEVELOPERS.md](../DEVELOPERS.md). Older code may still break a rule on this page. Follow the rule, not the neighbour.

## Stack

React with TypeScript in strict mode, Vite, React Router, TanStack Query for server state, Zustand for client state where needed, React Hook Form with Zod, Tailwind CSS, shadcn/ui on Radix, Lucide icons and Chart.js. The versions are in `package.json`.

## Colours

The app has a light and a dark theme (`View → Theme`, default follows the OS). Every colour is defined once, in `src/index.css`. Changing a colour is one line in that file.

- **Components never carry a hex or a raw Tailwind colour.** No `bg-white`, `text-gray-500`, `bg-red-50` or `#0f6064`. Use the semantic classes: `bg-card`, `bg-background`, `text-foreground`, `text-muted-foreground`, `border-border`, `border-input`, `bg-muted`, `hover:bg-accent`.
- **No `dark:` variants for colours.** The token resolves per theme by itself. Two exceptions: asset swaps (the sidebar wordmark) and the `-900`-on-tint body texts inside Callout-style boxes, which keep their light shade with a `dark:text-*-ink` override.
- **Teal as text, link or icon is `text-primary-ink`**, or `var(--primary-ink)` in an inline style. Teal fills (buttons, badges) are `bg-primary`. Why: the brand teal as text is unreadable on dark.
- **A class that is not defined renders as nothing.** Tailwind does not warn about an unknown class such as `bg-card-background`. Use only classes that exist in `tailwind.config.js`.

| Use | Tokens |
|---|---|
| Good, middle, bad (active or inactive, pass or fail) | `text-good-ink`, `text-middle`, `text-bad-ink` |
| Messages (error, warning, info, success) | `bg-*-subtle` + `text-*-ink` + `border-*-border`, with `destructive`, `warning`, `info` or `success` |
| Up to four categories that are names, not magnitudes (sex, behaviour) | `var(--chart-1)` to `var(--chart-4)`, assigned by position |
| A scale (heatmaps, rates) | the ramps in `lib/heat-color-scale.ts`, teal by default |

- **Charts read their colours from `useChartColors()`** (`src/lib/theme.ts`) on every render. Set tick, grid and legend colours explicitly, never leave them to the Chart.js defaults. SVG charts may use `hsl(var(--...))` or `var(--chart-grid)` directly. A tint of a token goes through `withAlpha` or CSS `color-mix`, never by gluing hex strings together.
- **Scales.** A new ramp is one entry in `RATE_RAMPS`. A scale ends at the 95th percentile of its values (`calculateRateDomain`), and the legend prints that value with a "+" when values lie above it. The Deployment timeline ends at the 66th, because its file counts are too skewed for 95. The map backgrounds are one list too, `BASE_LAYERS` in `components/map/basemap-styles.ts`.
- **Species colours come from the backend**, per project. The front end only looks them up with `getSpeciesColor` (`src/utils/species-colors.ts`, fed by `useLabelColors`) and never computes one. Why: the annotated image export reads the same map, and one implementation keeps them equal. Always pair a species background with `getContrastTextColor(bg)`. See "Species colours" in DEVELOPERS.md.
- **Not themed, on purpose:** species pill colours, the drawing colours of the annotated export, map marker colours, and white over photos or video.

## Page layout

Every page inside a project has the same frame:

```tsx
<div className="min-h-screen">
  <PageHeader title="Page title" subtitle="Short description of the page" actions={...} />
  <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
    {/* add space-y-4 or space-y-6 for a stack of sections */}
  </main>
</div>
```

- The header is always `PageHeader` (`components/layout/PageHeader.tsx`). Do not write the header markup out.
- The outer `div` has no background. The app supplies it.
- `main` is always `max-w-7xl` with the padding above.
- Card padding is `p-6`, form spacing `space-y-4`, grid gaps `gap-6`.

## Components

Look in `src/components/ui/` before building anything. These are mandatory for their job:

| Job | Use | Never |
|---|---|---|
| A message in the flow of a page or dialog (info, warning, success, error) | `Callout` | a coloured `div` of your own |
| Confirming a delete or another heavy action | `TypeToConfirmDialog` | the browser `confirm()` |
| A page header | `PageHeader` | header markup of your own |
| Filters and display choices above a list, chart or map | `ControlBar` with a `ControlField` per control | a bar, a label wrapper or a chip row of your own |
| Help for a form field | an inline caption with `FieldHeader` | an (i) tooltip |
| A download on an Insights page | `DownloadMenu` | a bare download button |
| Selecting rows in a table, for an action on many rows | `useBulkSelection`, `SelectAllCheckbox` and `TableSelectionBar` | selection state or a bar of your own |
| A disabled button that says why | `WhyOff` around it | a `title` on the button, which never shows |

`Callout` is not for field validation (`FormMessage`), short-lived toasts (sonner) or status badges.

- **Control bar.** `ControlBar` (`components/ui/control-bar.tsx`) owns the layout: the card, the grid, the labels, the More popover and the chip row. The page owns the controls, their state and their data.
  - The bar is one row of at most five cells, and More counts as one. In a window narrower than 1280 px it has three columns, so the row wraps. The rest goes under More (`more`). The page decides what goes where, the bar never works it out from the screen width.
  - Labels never go under More: the field opens a dialog, and a dialog inside a popover closes with it.
  - A filter has a chip, built with the helpers in `lib/filter-chips.ts`. A filter under More keeps its chip and counts on the More button (`moreActiveCount`). A display choice (view mode, sort, colours) has no chip and no count, and "Clear all" leaves it alone.
  - A page with only plain fields (search, select, dates) can describe them as a list for `FilterBar` (`components/ui/filter-bar.tsx`), which draws them in a `ControlBar`. Sites and Deployments do.
- **Card help.** Every dashboard and insights card has a short subtitle that says what it shows. A card gets an (i) popover (`DashboardAboutPopover`) only when its numbers rest on a method the reader needs to trust them, such as what an observation is or what "verified" counts. Never add an (i) that repeats the subtitle.
- **Actions on selected rows** run on the rows they apply to and skip the rest, so a user can select freely. The button says how many it will run, "Estimate distances (3)". A selection holds visible rows only: a row that a filter hides leaves it (`useBulkSelection`), so an action never runs on a row the user cannot see. With none to run it is off, with the reason in `WhyOff`. An action on one row goes in that row's menu, disabled and not hidden when it does not apply. The selection is cleared once the action has started.
- **Forms** use React Hook Form with a Zod schema. Turn an empty string into `undefined` for optional fields, because the backend expects a missing value, not an empty one.
- **Icons** are Lucide: `h-4 w-4` in buttons, `h-6 w-6` in headers.
- **New primitives** are copied from [ui.shadcn.com](https://ui.shadcn.com) and adapted.

## Where a control lives

Two questions decide where a new setting goes. Does it change the results, or only how they are shown? And if it is display only, does it apply everywhere or on one page?

| Place | What lives there | Stored in | Examples |
|---|---|---|---|
| Settings page | Belongs to one project and changes what the app computes or stores | Database, `Project` table | Models, species selection, thresholds, independence interval |
| View menu | Display only, belongs to this device, applies to every project | localStorage | Species names, theme, rate unit |
| On the page itself | Display only, for one page, remembered per device | localStorage, through `lib/local-settings.ts` | Map style, tile size, panel heights |

- A control that belongs to a map or chart goes inside it: the Map's background is chosen with the layers button on the map, not in the filter bar.
- A View menu preference follows `lib/species-name-mode.ts`: one module owns the stored value, and changing it reloads the page so every screen flips at once.
- Data type (camera trap or underwater) sits in the View menu although it is more than display. That is a deliberate exception, explained under "What a file is about" in DEVELOPERS.md.

## Downloads on Insights pages

A download icon at the right of the page header saves what the view shows. It always opens a small menu, also for one item, because the same icon saves data on one page and a picture on another.

| Page | Data (CSV) | Image (PNG) |
|---|---|---|
| Trend | yes | yes |
| Activity overlap | no | yes |
| Map, Species rates, Confusion matrix, Class performance | yes | no |
| Deployment timeline, Calibration | no icon | no icon |

- **Where:** the `actions` of `PageHeader`, with `DownloadMenu` (`components/plots/DownloadMenu.tsx`). An empty item list disables the icon.
- **Data (CSV):** exactly the numbers on screen and the filters that produced them. One pure builder per view in `lib/insights-csv.ts`: one row per thing on screen, long format, values as numbers (fractions rounded to 4 decimals, rates in the user's unit), and the filters as columns on every row (`viewCsv`).
- **Image (PNG):** only where the view is one Chart.js chart, as on screen, on the card colour (`saveChartPng` and `useDrawnChart` in `lib/chart-image.ts`). Maps, SVG charts, tables and pages of several small charts are left to a screenshot.
- **File names** come from `downloadFileName`, with the dates when the view has them. What the filter bar cannot say goes in the name through `fileSlug`.
- **Not raw data.** That is the Export page.

## Text

Every text a person reads goes through `t()`, with the key and the English together: `t("sites.empty.noMatch", "No sites match your search.")`. The full rules are in "Translations" in DEVELOPERS.md. In short:

- Keys are `page.area.text`, fixed names, never built from a variable.
- One sentence is one text. Values go in with `{{name}}`, never by gluing pieces together.
- A plural uses `count` with `defaultValue_one` and `defaultValue_other`.
- A sentence with a link or a bold part is a `<Trans>` with `defaults`.
- Never edit a file in `src/locales/`.

A text is longer in the next language, a short one up to twice as long. So a box that holds text has a minimum and a maximum, never a fixed size: no fixed height or `whitespace-nowrap` on a button, and a row of buttons wraps.

## Data and types

- Dates and numbers for people go through `lib/datetime.ts` and `lib/numbers.ts`. Anything else that needs `Intl` or `toLocaleString` passes `formatLocale()`, never a locale of its own and never nothing.
- Server state goes through TanStack Query. After a change, invalidate the query keys it touches.
- API calls live in `src/api/`, one file per resource. The types are in `src/api/types.ts` and match the backend schemas.
