# 07 | Product design & frontend specification

## Direction
Marine research operations console: restrained editorial/scientific feel, navy and sea teal, clear data density, no generic neon AI gradients or fake gauges. Source DOCX rendered page 5 shows sidebar, KPI cards, reef map, forecast chart, composition and alerts; adapt the visual hierarchy, not its fictional numeric values. Prioritize legibility, data provenance and trustworthy uncertainty. Build real controls rather than design-only screens.

## Design system
| Token | Value / usage |
|---|---|
| app background | #F4F7FA |
| panel | #FFFFFF; thin #DCE5EB borders |
| sidebar | #102D43, text #E0ECF2 |
| primary | #087F83, hover #05686D |
| text | #172D3B; secondary #526879 |
| healthy | #16734B (label + icon) |
| bleaching/attention | #A65B13, pale warm background |
| alert | #AD3737 (use only genuine source alert/critical errors) |
| unknown | #64748B, dashed or neutral state |
| typography | system sans or local Inter; 14–16 body, 24–28 headings, tabular numbers |
| spacing | 4/8/12/16/24/32, radius 8–12px, minimal shadows |

Ensure WCAG AA contrast for text; do not rely on color only, provide status words and legends. Keyboard-accessible tabs/dialogs, visible focus, labelled controls, image alt text, map accessible station list. Respect reduced motion. Mobile drawer/sidebar, no horizontal overflow except data tables with scroll affordance. Loading skeleton for bounded regions, not random values. All charts include units, dates, source and accessible tabular data.

## Routes and screens
### `/` Overview
Desktop: 224px sidebar; top header product name, status chip (Local prototype), region switcher. Main 12-col grid; header shows active region and as-of date. Four cards: saved surveys, latest regional SST statistic, DHW, NOAA alert category. No aggregate health score. Map 7-col, 30/90-day temperature or DHW trend 5-col. Recent survey table below; classification distribution only if saved valid analyses, label counts and denominators. Empty DB shows CTA “New survey” and “No surveys yet.” Data provenance link in each chart.

### `/analysis/new` Survey workspace (main P0)
Step 1: image upload/drop, preview, size/format, actual source notes, captured date optional, image origin unknown default. Region selector separate; contextual date optional. Step 2: crop tool with normalized ROI, minimum pixel validation, zoom/pan optional. Hard coral confirmation checkbox; example guidance with actual permitted images. Optional automatic segmentation only when ready, no placeholder masks. Step 3: run analysis; status stage (upload/ROI/inference/climate/save) tied to real state; show error/retry. No fake progress percentages. Disable repeated submit while busy. Step 4: results: original + crop, predicted supported label, class scores, confidence caveat, model name/revision. NOAA panel shows region/date, status/alert/metrics; warning if region and photo not matched. Recommendations from evidence rules, links to detail/export. Save on server; show record ID. Don't call source model score “accuracy.”

### `/map` Reef map
Leaflet markers from verified station headers; map legend says “Regional virtual station markers, not reef health polygons.” Markers colored by exact source alert category only after code mapping verified; otherwise neutral. Popup has name, observed date, SST/DHW, cached status; selection syncs with station list and detail panel. If tiles fail, display accessible coordinates and region list, no misleading map placeholder. Attribution visible. No location inference from image. Distinguish actual survey coordinates from regional markers if enabled.

### `/climate` Climate Monitor
Region selector, date range (30/90/365 days), refresh button, latest values with separate actual observation and retrieval timestamps. Separate SST, anomaly and DHW charts (units distinct), gaps as null not zero, alert code legend from verified metadata. Source footnote and raw snapshot metadata. Forecast P1: dedicated external NOAA outlook card with issue and validity and explicit external provenance; P0 link-only labelled external source. Never graph invented future numbers.

### `/history` Survey records
Paginated table: ID, thumbnail, created date, image origin, environmental region, model label, review/status. Filter by region/status; search by ID/notes if implemented. Click row opens `/history/:id`; show immutable result and timestamp. Empty state with new survey CTA; error and retry. Refresh does not rerun model. PDF optional action only when implemented.

### `/about` Methodology & sources
Scope, model cards/licenses, data source URLs, model revision, limitations, dataset provenance, experiment sample count/results only if actual. Distinguish external vs local metrics. Credits and team contribution/disclosure section, no implied NOAA endorsement. No personal source files exposed.

## Navigation and interaction
Sidebar: Overview, New survey, Reef map, Climate, History, Methodology. Reports route not necessary; use per-survey download P1. Auth routes hidden until working. Deferred features belong in methodology roadmap, not dead buttons. Shared station selection sync via URL params or context; no separate contradictory hardcoded region lists. Use API typed client, request cancellation, explicit stale state. Buttons show busy state, errors inline, keyboard friendly. Use browser-native file input and a tested crop library or accessible numeric ROI controls; verify displayed crop matches backend.

## Required visual states
| State | UI treatment |
|---|---|
| model loading | “Loading local model” only if actual status; disable analyze until ready |
| prediction uncertain | Amber “Review required”; preserve real scores and caveat |
| unsupported image | Explain domain limitation, choose another photo/crop |
| climate cached | Timestamp and “Cached snapshot”; delayed warning if old |
| climate unavailable | Dash + explicit unavailable; still allow partial survey |
| image origin unknown | “Image location not verified; region is independent context” |
| no segmentation | Manual crop; don't render blank mask legend |
| empty history | Helpful CTA; no pre-seeded fake observations |
| source errors | Retry and user-readable message; request ID in details |

## Frontend acceptance
Test desktop 1440px, 1024px and mobile 390px. Use actual backend; remove demo arrays and mock fetch from runtime. Inspect screenshots for clipping, map layout, contrast, chart labels, focus. Ensure every control changes state or navigates. User can complete survey without console errors. Map/AI/NOAA failure states do not crash entire page. Show honest data status even if this makes cards less visually full.
