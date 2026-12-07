export interface GeoMarker {
  lat: number;
  lon: number;
}

export interface DbHealth {
  status: 'ok' | 'unavailable';
  latencyMs?: number | null;
}

export interface ModelHealth {
  status: 'ready' | 'loading' | 'unavailable' | 'failed';
  modelId: string;
  revision: string;
  device: string;
  runtimeVersion?: string | null;
  errorCode?: string | null;
}

export interface SegmentationHealth {
  status: 'ready' | 'loading' | 'unavailable' | 'failed' | 'disabled';
  modelId: string;
  revision: string;
  device: string;
  maxDim: number;
  allowlistVersion: string;
  runtimeVersion?: string | null;
  errorCode?: string | null;
}

export interface NoaaCacheHealth {
  regionsCached: number;
  oldestFetchedAt?: string | null;
  newestFetchedAt?: string | null;
}

export type CapabilityStatus =
  | 'ready'
  | 'experimental'
  | 'disabled'
  | 'unavailable'
  | 'failed'
  | 'blocked';

export interface CapabilityInfo {
  id: string;
  label: string;
  category: string;
  status: CapabilityStatus;
  enabled: boolean;
  liveIntegrated: boolean;
  modelId?: string | null;
  revision?: string | null;
  license?: string | null;
  disclaimer: string;
  errorCode?: string | null;
}

export interface CapabilitiesResponse {
  version: string;
  capabilities: Record<string, CapabilityInfo>;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  db: DbHealth;
  model: ModelHealth;
  segmentation?: SegmentationHealth | null;
  noaaCache: NoaaCacheHealth;
  version: string;
  capabilities?: Record<string, CapabilityInfo> | null;
}

export type ClimateStatus = 'live' | 'cached' | 'cached_stale' | 'unavailable';

export interface RegionSummary {
  id: string;
  name: string;
  marker?: GeoMarker | null;
  sourceUrl: string;
  latestObservationDate?: string | null;
  fetchedAt?: string | null;
  status: ClimateStatus;
}

export interface RegionListResponse {
  regions: RegionSummary[];
}

export interface ClimateRow {
  date: string;
  sst_min_c?: number | null;
  sst_max_c?: number | null;
  sst_c?: number | null;
  anomaly_c?: number | null;
  hotspot_c?: number | null;
  dhw_c_weeks?: number | null;
  alert_code?: number | null;
}

export interface ClimateResult {
  stationId: string;
  stationName: string;
  marker?: GeoMarker | null;
  sourceUrl: string;
  fetchedAt?: string | null;
  observationDate?: string | null;
  status: ClimateStatus;
  delayed: boolean;
  latest?: ClimateRow | null;
  latestAlertLabel?: string | null;
  rows: ClimateRow[];
  warnings: string[];
  rawSha256?: string | null;
  parserVersion: string;
}

export interface OutlookResponse {
  status: 'live' | 'cached' | 'unavailable';
  sourceUrl: string;
  productPageUrl: string;
  productName: string;
  resolution: string;
  issuedAt?: string | null;
  validPeriod?: string | null;
  fetchedAt?: string | null;
  rawSha256?: string | null;
  disclaimer: string;
  warnings: string[];
}

export interface UploadResponse {
  uploadId: string;
  width: number;
  height: number;
  contentType: string;
  originalSha256: string;
  previewUrl: string;
  expiresAt: string;
}

export interface RoiBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface PixelBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface SemanticClassStat {
  classId: number;
  label: string;
  isHardCoral: boolean;
  pixelCount: number;
  fraction: number;
}

export interface RoiCandidate {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
  pixelBox: PixelBox;
  occupancy: number;
  meetsOccupancyThreshold: boolean;
  hardCoralPixels: number;
}

export interface SegmentationResponse {
  segmentationId: string;
  uploadId: string;
  width: number;
  height: number;
  modelId: string;
  revision: string;
  allowlistVersion: string;
  maskUrl: string;
  overlayUrl: string;
  visibleHardCoralFraction: number;
  hardCoralPixelCount: number;
  classCounts: SemanticClassStat[];
  roiCandidates: RoiCandidate[];
  elapsedMs: number;
  warnings: string[];
}

export interface ImageOrigin {
  label?: string | null;
  lat?: number | null;
  lon?: number | null;
  capturedOn?: string | null;
  provenance: 'known' | 'unknown';
}

export interface SurveyCreateRequest {
  uploadId: string;
  roi: RoiBox;
  roiMethod?: 'manual' | 'segmentation_assisted';
  hardCoralConfirmed: boolean;
  imageOrigin?: ImageOrigin;
  environmentRegionId?: string | null;
  environmentAsOf?: string | null;
  pairingConfirmed?: boolean;
  segmentationId?: string | null;
  preprocessingId?: string | null;
  sam2SegmentationId?: string | null;
  detectionId?: string | null;
  selectedDetectionBoxId?: string | null;
  enableXai?: boolean;
  enableTaxonomy?: boolean;
  notes?: string;
}

export interface HealthResult {
  status: 'complete' | 'unavailable' | 'failed';
  rawLabel?: 'CORAL' | 'CORAL_BL' | null;
  displayLabel?: 'Healthy hard coral' | 'Bleached hard coral' | null;
  scores?: Record<string, number> | null;
  reviewRequired: boolean;
  threshold: number;
  modelId: string;
  revision: string;
  device: string;
  roi: RoiBox;
  roiMethod: 'manual' | 'segmentation_assisted';
  preprocessingVersion: string;
  runtimeVersion: string;
  elapsedMs?: number | null;
  errorCode?: string | null;
  warnings: string[];
}

export interface SurveyImageMeta {
  uploadId: string;
  width: number;
  height: number;
  originalSha256: string;
  previewUrl: string;
  cropUrl: string;
}

export interface RecommendationItem {
  ruleId: string;
  text: string;
  evidence: string[];
}

export interface VitXaiMetadata {
  method: string;
  targetClass: 'CORAL' | 'CORAL_BL' | string;
  targetScore?: number;
  gridSize: [number, number] | number[];
  numLayers?: number;
  peakPatch?: { row: number; col: number };
  modelId: string;
  revision: string;
  heatmapUrl: string;
  artifactId?: string;
  elapsedMs?: number;
  disclaimer: string;
}

export interface TaxonomySurveyMetadata {
  taxonomyId?: string;
  uploadId?: string;
  status: 'complete' | 'unavailable' | 'failed';
  level: 'genus' | 'morphology';
  predictedClass: string;
  displayLabel: string;
  scores: Record<string, number>;
  confidence: number;
  threshold: number;
  reviewRequired: boolean;
  modelId: string;
  revision: string;
  device: string;
  roi: RoiBox;
  elapsedMs: number;
  warnings: string[];
}

export interface SurveyRecord {
  id: string;
  createdAt: string;
  status: 'complete' | 'partial' | 'running' | 'failed';
  image: SurveyImageMeta;
  imageOrigin: ImageOrigin;
  environmentRegionId?: string | null;
  environmentAsOf?: string | null;
  pairingConfirmed: boolean;
  pairingStatus: 'paired' | 'unpaired' | 'climate_unavailable';
  temporalContext?: 'matched_observation' | 'historical_context' | 'unverified_temporal_match' | 'unpaired';
  geographicalMatch?: 'matched' | 'mismatched' | 'unverified';
  legacyRuleWarning?: string | null;
  notes: string;
  health?: HealthResult | null;
  climate?: ClimateResult | null;
  segmentation?: Record<string, unknown> | null;
  preprocessing?: Record<string, unknown> | null;
  detection?: Record<string, unknown> | null;
  taxonomy?: TaxonomySurveyMetadata | null;
  xai?: VitXaiMetadata | null;
  environmentalModels?: Record<string, unknown> | null;
  recommendations: RecommendationItem[];
  ruleVersion: string;
  warnings: string[];
}

export interface SurveyListResponse {
  items: SurveyListResponseItem[];
  total: number;
  limit: number;
  offset: number;
}

export type SurveyListResponseItem = SurveyRecord;

export interface ErrorDetail {
  code: string;
  message: string;
  field?: string | null;
  requestId: string;
}

export interface ErrorEnvelope {
  error: ErrorDetail;
}

export type UserRole = 'researcher' | 'administrator';

export interface UserSummary {
  id: string;
  email: string;
  fullName: string;
  role: UserRole;
  isActive: boolean;
  createdAt: string;
}

export interface AuthTokenResponse {
  accessToken: string;
  tokenType: 'bearer';
  expiresAt: string;
  user: UserSummary;
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface RegisterRequest {
  email: string;
  fullName: string;
  password: string;
}

export interface AdminUserListResponse {
  items: UserSummary[];
  total: number;
}

export interface AdminUserRoleUpdateRequest {
  role: UserRole;
}
