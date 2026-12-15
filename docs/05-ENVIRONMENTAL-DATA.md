# 05 | Environmental data engineering

## P0 strategy: NOAA regional virtual stations
Use three allowlisted official text URLs from docs/03. One small regional text file contains history, marker location and several daily fields, avoiding four separate grid calls. Initial region choices: Gulf of Kutch, Lakshadweep, Gulf of Mannar. Expand only after source verification. No arbitrary remote URLs supplied by users. Region marker is polygon middle coordinate, not a reef colony or a sampling point. Source product is experimental; display source, timestamp, region and methodology.

Verified Kutch example header (schema, not a current measurement):
```
Name:
Gulf of Kutch, India
Polygon Middle Longitude:
69.5750
Polygon Middle Latitude:
22.2250
...
YYYY MM DD SST_MIN SST_MAX SST@90th_HS SSTA@90th_HS 90th_HS>0 DHW_from_90th_HS>1 BAA_7day_max
```
Header is a schema example from [official text](https://www.coralreefwatch.noaa.gov/product/vs/data/gulf_of_kutch.txt). The included parser is an initial candidate, with synthetic unit tests; run live smoke before shipping. Validate actual headers for all stations; fail closed on schema drift. Parse data only after recognized header; dates UTC calendar date; preserve raw values and source fields. Inspect upstream missing-value conventions and first-valid DHW/BAA dates (metadata dates appear YYYY DD MM; confirm before use). Never convert fill/sentinel to zero. For P0 restrict published observations to recent dates and mark missing fields null. Do not claim exact 1985 historical values are valid prior to indicated start dates. Sort, check duplicate dates, preserve gaps; filter historical results by requested date.

| Raw field | Normalized field | UI label / unit |
|---|---|---|
| SST_MIN | sst_min_c | Regional SST minimum, °C |
| SST_MAX | sst_max_c | Regional SST maximum, °C |
| SST@90th_HS | sst_c | SST at regional 90th-percentile HotSpot, °C |
| SSTA@90th_HS | anomaly_c | SST anomaly at corresponding HotSpot, °C |
| 90th_HS>0 | hotspot_c | 90th-percentile HotSpot statistic, °C |
| DHW_from_90th_HS>1 | dhw_c_weeks | Regional accumulated thermal stress, °C-weeks |
| BAA_7day_max | alert_code | 7-day maximum bleaching alert, source category |

Verify exact statistic interpretation against NOAA methodology rather than calling SST a region-wide average. Avoid confusing SST anomaly with HotSpot relative to bleaching threshold. Use source alert codes and verify mapping against official metadata; present exact verified alert category, otherwise raw code + unknown. NOAA current alert framework includes No Stress, Watch, Warning, Alert Levels 1–5. Do not simplify into unsupported low/medium/high probability. Numeric code mapping must be verified (legacy vs current); see [official station methodology via station page](https://www.coralreefwatch.noaa.gov/product/vs/data.php) and [alert product](https://coralreefwatch.noaa.gov/product/5km/index_5km_baa.php).

## Fetch, normalize, cache
1. Source registry maps stable station key to HTTPS URL. Use bounded response size (5 MiB), timeout 20s, max 2 retries with backoff for network/5xx only. Do not retry invalid schema/4xx. Redirect only to approved NOAA host. Validate content is not HTML error and includes expected headers.
2. Parse full raw file; reject no valid rows or duplicates; retain raw bytes SHA-256, source URL, fetched_at UTC, source name and marker. Store raw snapshot atomically, normalize rows into DB or derived JSON. Keep previous successful snapshot on failure. No source freshness inferred from local fetch time.
3. Fresh cache TTL 6h; refresh on demand, do not hammer NOAA. If network fails and a cache exists, show `cached_stale` and timestamp. If latest observation age >3 days mark delayed (engineering heuristic). Distinguish cache retrieval age from observation age. If no cache, return `unavailable` with null observations; no fake fallback.
4. For 30/90/365-day history return bounded rows, gaps retained. Latest observation date = max date at/before requested as-of date; if selected date unavailable, show exact returned date and age. Do not use future data to contextualize historic image. If sample image date unknown, user chooses current environmental context separately; label it as unpaired.
5. On demo machine cache data successfully before review; actual raw snapshots stored locally, not fabricated. Demonstration offline should explicitly display cache badge.

## Response contract
```typescript
interface ClimateResult {
 stationId:string; stationName:string; marker:{lat:number;lon:number}|null;
 sourceUrl:string; fetchedAt:string|null; observationDate:string|null;
 status:'live'|'cached'|'cached_stale'|'unavailable'; delayed:boolean;
 latest: ClimateRow|null; rows:ClimateRow[]; warnings:string[];
 rawSha256:string|null; parserVersion:string;
}
interface ClimateRow { date:string; sst_min_c:number|null; sst_max_c:number|null;
 sst_c:number|null; anomaly_c:number|null; hotspot_c:number|null;
 dhw_c_weeks:number|null; alert_code:number|null }
```
Marker may be null when no cache/metadata; interface should permit null in unavailable state. Source URL and timestamp shown in UI and exported report. No data interpolation without clear labels. Alert name resolved separately from verified mapping; no unsupported environmental confidence score.

## Optional ERDDAP point query (not required for P0)
Base `https://oceanwatch.pifsc.noaa.gov/erddap/griddap/`. Verified variables: `CRW_sst_v3_1` → `analysed_sst`; `CRW_sst_anom_v1_0` → `sea_surface_temperature_anomaly`; `CRW_dhw_v1_0` → `degree_heating_week`; `CRW_baa_max_7d_v1_0` → `bleaching_alert_area`. Use each dataset's `.das/.dds` and form to verify dimensions and coverage; different latest dates and latitude order are possible. Longitude 0–360 for verified forms; normalize `lon % 360`. Query structure illustrative only: `dataset.csv?variable[(UTC date)][(latitude)][(longitude)]`. Request limited cells; inspect units header, actual returned grid coordinates and date; do not report nearest land/missing as ocean data. Use exact matched date for combined series or explicitly show each separate date. Resolution about 5 km, not precise colony measurement.

## Forecast product P1
Use official [NOAA four-month outlook](https://coralreefwatch.noaa.gov/satellite/bleachingoutlook_cfs/index_all.php). 0.5° experimental weekly CFS-based outlook with heritage heat-stress categories. Best low-risk feature: clearly labelled external link in Climate Monitor. To call it integrated, fetch verified official image or NetCDF, validate issue/target period, resolution, threshold and probability type, display attribution and stale status. No extrapolated line chart or made-up local probability. If inaccessible, retain link and mark integration deferred. Never label as local LSTM/XGBoost.

## Evidence combination (P0)
Keep visual and environmental evidence separate, do not average scores. Rule-based recommendations:
- Bleached patch or uncertain visual result: recommend expert review / repeat photo survey.
- Verified alert above no stress: recommend checking regional thermal stress and follow-up monitoring; cite actual alert/date.
- Both observed and same confirmed location/date context: present concordant evidence, not causation.
- Unpaired, missing or conflicting inputs: state that evidence cannot establish local correlation; no single fused health score.
No invasive intervention or ecological certainty. Rule version saved. Future forecasting: build historical features available at forecast origin, use independently observed bleaching labels, time/site group splits, compare persistence/NOAA baselines, evaluate calibration, then SHAP.
