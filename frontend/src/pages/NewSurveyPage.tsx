import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Circle,
  Eye,
  Layers,
  Loader2,
  RotateCcw,
  UploadCloud,
} from 'lucide-react';
import { AuthorizedImage } from '../components/AuthorizedImage';
import { DetectionOverlayPanel } from '../components/DetectionOverlayPanel';
import { ErrorAlert } from '../components/ErrorAlert';
import { PreprocessingPanel } from '../components/PreprocessingPanel';
import { RoiCropEditor } from '../components/RoiCropEditor';
import { Sam2PromptPanel } from '../components/Sam2PromptPanel';
import { SurveyResultView } from '../components/SurveyResultView';
import { TaxonomyResultPanel } from '../components/TaxonomyResultPanel';
import { useAppContext } from '../context/AppContext';
import { BUILTIN_SAMPLE_IMAGES, type SampleImageItem } from '../data/samples';
import {
  ApiError,
  createSurvey,
  segmentUpload,
  uploadImage,
} from '../lib/api';
import type {
  DetectionBox,
  DetectionResponse,
  TaxonomyResponse,
} from '../lib/v03_detection_taxonomy';
import {
  segmentUploadSam2,
  type PreprocessResponse,
  type Sam2SegmentResponse,
} from '../lib/v03_vision';
import { todayUtcIso } from '../lib/noaa';
import { clampRoiBox, roiToPixelBox } from '../lib/roi';
import type {
  ImageOrigin,
  RoiBox,
  RoiCandidate,
  SegmentationResponse,
  SurveyCreateRequest,
  SurveyRecord,
  UploadResponse,
} from '../types/api';

function generateIdempotencyKey(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `idem-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

type WorkflowStep = 1 | 2 | 3 | 4;

export function NewSurveyPage() {
  const {
    health,
    healthLoading,
    healthError,
    capabilities,
    regions,
    regionsError,
    selectedRegionId,
    reloadSystemState,
  } = useAppContext();

  const [step, setStep] = useState<WorkflowStep>(1);

  // Step 1: Upload & context
  const [upload, setUpload] = useState<UploadResponse | null>(null);
  const [uploading, setUploading] = useState(false);
  const [loadingSampleId, setLoadingSampleId] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<ApiError | Error | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const uploadAbortRef = useRef<AbortController | null>(null);

  const [imageOrigin, setImageOrigin] = useState<ImageOrigin>({
    provenance: 'unknown',
    label: null,
    lat: null,
    lon: null,
    capturedOn: null,
  });
  const [environmentRegionId, setEnvironmentRegionId] = useState<string>(selectedRegionId || '');
  const [environmentAsOf, setEnvironmentAsOf] = useState<string>('');
  const [pairingConfirmed, setPairingConfirmed] = useState(false);
  const [notes, setNotes] = useState('');

  // Step 2: ROI, optional S11 SegFormer segmentation, & hard coral confirmation
  const [roi, setRoi] = useState<RoiBox>({ x: 0.1, y: 0.1, w: 0.8, h: 0.8 });
  const [roiMethod, setRoiMethod] = useState<'manual' | 'segmentation_assisted'>('manual');
  const [hardCoralConfirmed, setHardCoralConfirmed] = useState(false);

  const [segmentation, setSegmentation] = useState<SegmentationResponse | null>(null);
  const [segmenting, setSegmenting] = useState(false);
  const [segmentationError, setSegmentationError] = useState<ApiError | Error | null>(null);
  const [showOverlay, setShowOverlay] = useState(false);
  const [selectedCandidateId, setSelectedCandidateId] = useState<string | null>(null);
  const segmentAbortRef = useRef<AbortController | null>(null);

  // v0.3 modular extensions (all opt-in / gated by capabilities)
  const [preprocessResult, setPreprocessResult] = useState<PreprocessResponse | null>(null);
  const [detectionResult, setDetectionResult] = useState<DetectionResponse | null>(null);
  const [selectedDetectionBoxId, setSelectedDetectionBoxId] = useState<string | null>(null);
  const [sam2Result, setSam2Result] = useState<Sam2SegmentResponse | null>(null);
  const [sam2BoxPromptSignal, setSam2BoxPromptSignal] = useState<number>(0);
  const [sam2BusyFromBox, setSam2BusyFromBox] = useState<boolean>(false);
  const [sam2BoxError, setSam2BoxError] = useState<string | null>(null);
  const [taxonomyPreview, setTaxonomyPreview] = useState<TaxonomyResponse | null>(null);
  const [enableXai, setEnableXai] = useState(false);
  const [enableTaxonomy, setEnableTaxonomy] = useState(false);

  // Step 3 & 4: Submission & result
  const [submitting, setSubmitting] = useState(false);
  const [submitStage, setSubmitStage] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<ApiError | Error | null>(null);
  const [surveyResult, setSurveyResult] = useState<SurveyRecord | null>(null);
  const submitAbortRef = useRef<AbortController | null>(null);

  const todayIso = todayUtcIso();

  useEffect(() => {
    if (!environmentRegionId && selectedRegionId) {
      setEnvironmentRegionId(selectedRegionId);
    }
  }, [selectedRegionId, environmentRegionId]);

  useEffect(() => {
    if (imageOrigin.provenance === 'unknown' || !environmentRegionId) {
      setPairingConfirmed(false);
    }
  }, [imageOrigin.provenance, environmentAsOf, environmentRegionId]);

  useEffect(() => {
    return () => {
      uploadAbortRef.current?.abort();
      segmentAbortRef.current?.abort();
      submitAbortRef.current?.abort();
    };
  }, []);

  const pixelBox = useMemo(() => {
    if (!upload) return null;
    return roiToPixelBox(roi, upload.width, upload.height);
  }, [upload, roi]);

  const submissionPayload: SurveyCreateRequest | null = useMemo(() => {
    if (!upload) return null;
    return {
      uploadId: upload.uploadId,
      roi,
      roiMethod,
      hardCoralConfirmed,
      imageOrigin: {
        provenance: imageOrigin.provenance,
        label: imageOrigin.provenance === 'known' ? imageOrigin.label || null : null,
        lat: imageOrigin.provenance === 'known' ? imageOrigin.lat : null,
        lon: imageOrigin.provenance === 'known' ? imageOrigin.lon : null,
        capturedOn: imageOrigin.capturedOn || null,
      },
      environmentRegionId: environmentRegionId || null,
      environmentAsOf: environmentRegionId && environmentAsOf ? environmentAsOf : null,
      pairingConfirmed:
        imageOrigin.provenance === 'known' && Boolean(environmentRegionId) && pairingConfirmed,
      segmentationId: segmentation?.segmentationId ?? null,
      preprocessingId: preprocessResult?.preprocessId ?? null,
      sam2SegmentationId: sam2Result?.segmentationId ?? null,
      detectionId: detectionResult?.detectionId ?? null,
      selectedDetectionBoxId:
        detectionResult && selectedDetectionBoxId ? selectedDetectionBoxId : null,
      enableXai: enableXai && capabilities.vit_xai?.status === 'ready',
      enableTaxonomy: enableTaxonomy && capabilities.species_taxonomy?.status === 'ready',
      notes: notes.trim(),
    };
  }, [
    upload,
    roi,
    roiMethod,
    hardCoralConfirmed,
    imageOrigin,
    environmentRegionId,
    environmentAsOf,
    pairingConfirmed,
    segmentation,
    preprocessResult,
    detectionResult,
    selectedDetectionBoxId,
    sam2Result,
    enableXai,
    enableTaxonomy,
    capabilities,
    notes,
  ]);

  const payloadKeySignature = useMemo(
    () => (submissionPayload ? JSON.stringify(submissionPayload) : ''),
    [submissionPayload],
  );
  const idempotencyKeyRef = useRef<{ sig: string; key: string }>({ sig: '', key: '' });

  const getOrCreateIntentKey = () => {
    if (idempotencyKeyRef.current.sig !== payloadKeySignature || !idempotencyKeyRef.current.key) {
      idempotencyKeyRef.current = {
        sig: payloadKeySignature,
        key: generateIdempotencyKey(),
      };
    }
    return idempotencyKeyRef.current.key;
  };

  const handleFileUpload = async (file: File) => {
    uploadAbortRef.current?.abort();
    segmentAbortRef.current?.abort();
    const controller = new AbortController();
    uploadAbortRef.current = controller;

    setUploading(true);
    setUploadError(null);
    try {
      const res = await uploadImage(file, controller.signal);
      setUpload(res);
      setRoi({ x: 0.1, y: 0.1, w: 0.8, h: 0.8 });
      setRoiMethod('manual');
      setHardCoralConfirmed(false);
      setSegmentation(null);
      setSegmentationError(null);
      setShowOverlay(false);
      setSelectedCandidateId(null);
      setPreprocessResult(null);
      setDetectionResult(null);
      setSelectedDetectionBoxId(null);
      setSam2Result(null);
      setSam2BoxPromptSignal(0);
      setSam2BusyFromBox(false);
      setSam2BoxError(null);
      setTaxonomyPreview(null);
      setSurveyResult(null);
      setSubmitError(null);
    } catch (err) {
      if ((err as Error).name === 'AbortError') return;
      setUploadError(err instanceof Error ? err : new Error('Image upload failed.'));
    } finally {
      if (!controller.signal.aborted) setUploading(false);
    }
  };

  const handleRunSegmentation = async () => {
    if (!upload || segmenting) return;
    segmentAbortRef.current?.abort();
    const controller = new AbortController();
    segmentAbortRef.current = controller;

    setSegmenting(true);
    setSegmentationError(null);
    try {
      const res = await segmentUpload(upload.uploadId, controller.signal);
      setSegmentation(res);
      setShowOverlay(true);
      setSelectedCandidateId(null);
    } catch (err) {
      if ((err as Error).name === 'AbortError') return;
      setSegmentationError(err instanceof Error ? err : new Error('Experimental segmentation failed.'));
    } finally {
      if (!controller.signal.aborted) setSegmenting(false);
    }
  };

  const handleSelectCandidate = (candidate: RoiCandidate) => {
    setRoi(clampRoiBox(candidate));
    setRoiMethod('segmentation_assisted');
    setSelectedCandidateId(candidate.id);
  };

  const handleManualRoiChange = (next: RoiBox) => {
    setRoi(next);
    setRoiMethod('manual');
    setSelectedCandidateId(null);
  };

  const handleSelectDetectionBox = (boxRoi: RoiBox, box: DetectionBox) => {
    setRoi(clampRoiBox(boxRoi));
    setRoiMethod('segmentation_assisted');
    setSelectedCandidateId(null);
    setSelectedDetectionBoxId(box.id);
    setSam2BoxPromptSignal((n) => n + 1);
    setSam2BoxError(null);
  };

  const handlePromptSam2WithDetectionBox = async (
    boxRoi: RoiBox,
    box: DetectionBox,
  ) => {
    if (!upload || !sam2Enabled || sam2BusyFromBox) return;
    const clamped = clampRoiBox(boxRoi);
    setRoi(clamped);
    setRoiMethod('segmentation_assisted');
    setSelectedCandidateId(null);
    setSelectedDetectionBoxId(box.id);
    setSam2BoxPromptSignal((n) => n + 1);
    setSam2BusyFromBox(true);
    setSam2BoxError(null);
    try {
      const resp = await segmentUploadSam2(upload.uploadId, {
        points: [],
        box: clamped,
        preprocessId: preprocessResult?.preprocessId ?? null,
      });
      setSam2Result(resp);
    } catch (err) {
      setSam2BoxError(
        err instanceof Error ? err.message : 'SAM2 box-prompt segmentation failed.',
      );
    } finally {
      setSam2BusyFromBox(false);
    }
  };

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      void handleFileUpload(file);
    }
    e.target.value = '';
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void handleFileUpload(file);
    }
  };

  const modelStatus = health?.model.status ?? (healthLoading ? 'loading' : 'unavailable');
  const modelReady = modelStatus === 'ready';
  const segStatus = health?.segmentation?.status ?? 'unavailable';
  const segReady = segStatus === 'ready';
  const prepEnabled = capabilities.underwater_preprocessing?.status === 'ready';
  const detectionEnabled =
    capabilities.coral_detection?.status === 'ready' &&
    Boolean(capabilities.coral_detection?.liveIntegrated);
  const sam2Enabled =
    capabilities.sam2_segmentation?.status === 'ready' &&
    capabilities.sam2_segmentation?.liveIntegrated;
  const taxonomyEnabled =
    capabilities.species_taxonomy?.status === 'ready' &&
    capabilities.species_taxonomy?.liveIntegrated;
  const vitXaiEnabled =
    capabilities.vit_xai?.status === 'ready' && capabilities.vit_xai?.liveIntegrated;
  const dateInFuture = Boolean(environmentAsOf && environmentAsOf > todayIso);

  const canContinueStep1 = Boolean(upload) && !uploading && !dateInFuture;
  const canContinueStep2 = Boolean(upload && pixelBox?.valid && hardCoralConfirmed);
  const canSubmit = Boolean(
    submissionPayload &&
      pixelBox?.valid &&
      hardCoralConfirmed &&
      modelReady &&
      !submitting &&
      !dateInFuture,
  );

  const handleRunAnalysis = async () => {
    if (!submissionPayload || !canSubmit) return;

    submitAbortRef.current?.abort();
    const controller = new AbortController();
    submitAbortRef.current = controller;

    const idemKey = getOrCreateIntentKey();
    setSubmitting(true);
    setSubmitError(null);
    setSubmitStage('Validating ROI, running M1 ViT inference, reading NOAA cache, and saving record…');

    try {
      const record = await createSurvey(submissionPayload, idemKey, controller.signal);
      setSurveyResult(record);
      setSubmitStage(null);
      setStep(4);
    } catch (err) {
      if ((err as Error).name === 'AbortError') return;
      setSubmitError(err instanceof Error ? err : new Error('Survey submission failed.'));
      setSubmitStage(null);
    } finally {
      if (!controller.signal.aborted) setSubmitting(false);
    }
  };

  const resetWorkflow = () => {
    uploadAbortRef.current?.abort();
    segmentAbortRef.current?.abort();
    submitAbortRef.current?.abort();
    setStep(1);
    setUpload(null);
    setUploadError(null);
    setRoiMethod('manual');
    setHardCoralConfirmed(false);
    setSegmentation(null);
    setSegmentationError(null);
    setShowOverlay(false);
    setSelectedCandidateId(null);
    setPreprocessResult(null);
    setDetectionResult(null);
    setSelectedDetectionBoxId(null);
    setSam2Result(null);
    setSam2BoxPromptSignal(0);
    setSam2BusyFromBox(false);
    setSam2BoxError(null);
    setTaxonomyPreview(null);
    setEnableXai(false);
    setEnableTaxonomy(false);
    setSurveyResult(null);
    setSubmitError(null);
    setSubmitStage(null);
    setNotes('');
    setEnvironmentAsOf('');
    setPairingConfirmed(false);
    setImageOrigin({ provenance: 'unknown', label: null, lat: null, lon: null, capturedOn: null });
    idempotencyKeyRef.current = { sig: '', key: '' };
  };

  const steps = [
    { num: 1 as const, label: '1. Upload & Context' },
    { num: 2 as const, label: '2. ROI & Confirmation' },
    { num: 3 as const, label: '3. Run Analysis' },
    { num: 4 as const, label: '4. Saved Results' },
  ];

  const hardCoralClasses = segmentation
    ? segmentation.classCounts.filter((c) => c.isHardCoral)
    : [];
  const qualifiedCandidates = segmentation
    ? segmentation.roiCandidates.filter((c) => c.meetsOccupancyThreshold)
    : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold text-[var(--rg-text,#172D3B)]">
            New Reef Patch Survey
          </h1>
          <p className="mt-1 max-w-[72ch] text-sm text-[var(--rg-secondary,#526879)]">
            Upload a hard-coral photo, confirm the crop ROI, and combine local M1 ViT scoring with
            cached NOAA regional context.
          </p>
        </div>
        {(upload || surveyResult) && (
          <button
            type="button"
            onClick={resetWorkflow}
            className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-3 py-1.5 text-xs font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-bg,#F4F7FA)]"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Start new survey
          </button>
        )}
      </div>

      {healthError && (
        <ErrorAlert
          title="Failed to load system health"
          error={healthError}
          onRetry={reloadSystemState}
        />
      )}

      {regionsError && (
        <ErrorAlert
          title="Failed to load regions"
          error={regionsError}
          onRetry={reloadSystemState}
        />
      )}

      {/* Model Availability Banner */}
      {((health && !modelReady) || (!health && healthLoading && !healthError)) && (
        <div
          role="status"
          className={`flex items-start gap-2.5 rounded-xl border p-3.5 text-sm ${
            modelStatus === 'loading'
              ? 'border-amber-200 bg-[var(--rg-attention-bg,#FDF6EC)] text-[var(--rg-attention,#A65B13)]'
              : 'border-red-200 bg-[var(--rg-alert-bg,#FDF2F2)] text-[var(--rg-alert,#AD3737)]'
          }`}
        >
          {modelStatus === 'loading' ? (
            <Loader2 className="mt-0.5 h-4 w-4 shrink-0 animate-spin" aria-hidden="true" />
          ) : (
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          )}
          <div>
            <p className="font-semibold">
              {modelStatus === 'loading'
                ? 'Loading local model…'
                : `Local vision classifier is ${modelStatus}`}
            </p>
            <p className="mt-0.5 max-w-[72ch] text-xs text-[var(--rg-text,#172D3B)]">
              {modelStatus === 'loading'
                ? 'Inference submission is disabled until the local ViT model finishes loading.'
                : `Survey analysis requires the local M1 classifier (${health?.model.errorCode ?? 'unavailable'}). You can inspect existing history or climate data in the meantime.`}
            </p>
          </div>
        </div>
      )}

      {/* Stepper */}
      <nav
        aria-label="Survey workflow steps"
        className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-3"
      >
        <ol className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          {steps.map((s) => {
            const isCurrent = step === s.num;
            const isDone =
              (s.num === 1 && Boolean(upload) && step > 1) ||
              (s.num === 2 && canContinueStep2 && step > 2) ||
              (s.num === 3 && Boolean(surveyResult) && step === 4) ||
              (s.num === 4 && Boolean(surveyResult));
            return (
              <li key={s.num}>
                <button
                  type="button"
                  disabled={
                    (s.num === 2 && !upload) ||
                    (s.num === 3 && !canContinueStep2) ||
                    (s.num === 4 && !surveyResult)
                  }
                  onClick={() => setStep(s.num)}
                  className={`flex min-h-[40px] w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                    isCurrent
                      ? 'bg-[var(--rg-primary-ink,#066D70)] text-white'
                      : isDone
                      ? 'bg-[var(--rg-healthy-bg,#ECFDF5)] text-[var(--rg-healthy,#16734B)] hover:opacity-90'
                      : 'bg-[var(--rg-surface-muted,#EDF2F6)] text-[var(--rg-secondary,#526879)] hover:text-[var(--rg-text,#172D3B)]'
                  }`}
                >
                  {isDone && !isCurrent ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
                  ) : (
                    <Circle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  )}
                  <span>{s.label}</span>
                </button>
              </li>
            );
          })}
        </ol>
      </nav>

      {/* STEP 1: Upload & Provenance Context */}
      {step === 1 && (
        <div className="grid gap-6 lg:grid-cols-12">
          <section className="min-w-0 space-y-5 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5 lg:col-span-6">
            <div>
              <h2 className="text-base font-semibold text-[var(--rg-text,#172D3B)]">
                Step 1A: Upload Coral Image (JPEG / PNG, ≤ 10 MiB)
              </h2>
              <p className="mt-1 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
                Images are oriented using EXIF tags, converted to RGB, and stripped of all EXIF/GPS
                metadata before storage.
              </p>
            </div>

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={handleDrop}
              className={`flex flex-col items-center justify-center rounded-lg border-2 border-dashed p-6 text-center transition-colors ${
                dragOver
                  ? 'border-[var(--rg-primary,#087F83)] bg-teal-50/50'
                  : 'border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-surface-muted,#EDF2F6)]'
              }`}
            >
              <UploadCloud className="h-8 w-8 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
              <p className="mt-2 text-sm font-medium text-[var(--rg-text,#172D3B)]">
                Drag and drop a reef photo here, or choose a file
              </p>
              <p className="mt-1 text-xs text-[var(--rg-secondary,#526879)]">
                Single-frame JPEG or PNG · Minimum 64×64 px · Max 16 MP / 10 MiB
              </p>
              <input
                ref={fileInputRef}
                id="coral-image-file-input"
                type="file"
                accept="image/jpeg,image/png,.jpg,.jpeg,.png"
                onChange={handleFileInputChange}
                className="sr-only"
              />
              <button
                type="button"
                disabled={uploading}
                onClick={() => fileInputRef.current?.click()}
                className="mt-4 inline-flex min-h-[44px] items-center gap-2 rounded-md bg-[var(--rg-primary-ink,#066D70)] px-4 py-2 text-sm font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)] disabled:opacity-60"
              >
                {uploading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                    Validating &amp; stripping EXIF…
                  </>
                ) : (
                  'Select image file'
                )}
              </button>
            </div>

            {uploadError && (
              <ErrorAlert title="Image upload rejected" error={uploadError} />
            )}

            {/* Built-in Licensed Sample Gallery (B2) */}
            <div className="space-y-2.5 border-t border-[var(--rg-border,#DCE5EB)] pt-4">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-xs font-semibold text-[var(--rg-text,#172D3B)]">
                  Or load a licensed reference sample (runs real pipeline)
                </h3>
              </div>
              <div className="grid gap-2.5 sm:grid-cols-3">
                {BUILTIN_SAMPLE_IMAGES.map((sample: SampleImageItem) => {
                  const isLoadingThis = loadingSampleId === sample.id;
                  return (
                    <button
                      key={sample.id}
                      type="button"
                      disabled={uploading}
                      onClick={async () => {
                        setLoadingSampleId(sample.id);
                        setUploadError(null);
                        try {
                          const resp = await fetch(sample.url);
                          if (!resp.ok) throw new Error(`Sample fetch failed (${resp.status})`);
                          const blob = await resp.blob();
                          const file = new File([blob], sample.filename, { type: 'image/png' });
                          setImageOrigin({
                            provenance: 'unknown',
                            label: `${sample.title} (${sample.sourceLabel})`,
                            lat: null,
                            lon: null,
                            capturedOn: null,
                          });
                          await handleFileUpload(file);
                        } catch (err) {
                          setUploadError(
                            err instanceof Error ? err : new Error('Failed to load sample image.'),
                          );
                        } finally {
                          setLoadingSampleId(null);
                        }
                      }}
                      className="flex flex-col rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-2.5 text-left transition-colors hover:bg-[var(--rg-bg,#F4F7FA)] focus-visible:ring-2 focus-visible:ring-[var(--rg-primary-ink,#066D70)] disabled:opacity-50"
                    >
                      <img
                        src={sample.url}
                        alt={sample.title}
                        className="h-16 w-full rounded bg-[var(--rg-panel,#FFFFFF)] object-cover"
                      />
                      <span className="mt-1.5 text-xs font-semibold text-[var(--rg-text,#172D3B)]">
                        {isLoadingThis ? 'Uploading…' : sample.title}
                      </span>
                      <span className="text-xs text-[var(--rg-secondary,#526879)]">
                        {sample.license}
                      </span>
                    </button>
                  );
                })}
              </div>
              <p className="max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
                Reference samples keep <span className="font-medium">unknown</span> capture-date/coordinate
                provenance so regional NOAA snapshots are never falsely paired.
              </p>
            </div>

            {upload && (
              <div className="space-y-3 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3.5">
                <div className="flex items-center justify-between text-xs font-semibold text-[var(--rg-healthy,#16734B)]">
                  <span>Oriented preview stored (EXIF stripped)</span>
                  <span className="font-mono tabular-nums">
                    {upload.width} × {upload.height} px
                  </span>
                </div>
                <AuthorizedImage
                  src={upload.previewUrl}
                  alt="Oriented uploaded reef image preview"
                  className="max-h-64 w-full rounded bg-[var(--rg-panel,#FFFFFF)] object-contain"
                />
                <dl className="grid grid-cols-1 gap-1 text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
                  <div className="flex justify-between gap-2">
                    <dt>Upload ID:</dt>
                    <dd className="truncate font-mono text-[var(--rg-text,#172D3B)]">
                      {upload.uploadId}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt>Original SHA-256:</dt>
                    <dd
                      className="truncate font-mono text-[var(--rg-text,#172D3B)]"
                      title={upload.originalSha256}
                    >
                      {upload.originalSha256.slice(0, 20)}…
                    </dd>
                  </div>
                </dl>
              </div>
            )}

            {upload && prepEnabled && (
              <PreprocessingPanel
                uploadId={upload.uploadId}
                originalPreviewUrl={upload.previewUrl}
                enabled={prepEnabled}
                embedded
                result={preprocessResult}
                onResultChange={setPreprocessResult}
              />
            )}
          </section>

          <section className="min-w-0 space-y-5 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5 lg:col-span-6">
            <div>
              <h2 className="text-base font-semibold text-[var(--rg-text,#172D3B)]">
                Step 1B: Image Origin &amp; Independent NOAA Context
              </h2>
              <p className="mt-1 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
                Image location provenance and NOAA environmental region are stored separately.
              </p>
            </div>

            {/* Image provenance */}
            <fieldset className="space-y-3 border-t border-[var(--rg-border,#DCE5EB)] pt-4">
              <legend className="text-xs font-semibold text-[var(--rg-text,#172D3B)]">
                Photo Provenance (Image Origin)
              </legend>
              <div className="flex flex-wrap gap-4 text-sm">
                <label className="inline-flex min-h-[36px] items-center gap-2">
                  <input
                    type="radio"
                    name="origin-provenance"
                    value="unknown"
                    checked={imageOrigin.provenance === 'unknown'}
                    onChange={() =>
                      setImageOrigin((prev) => ({ ...prev, provenance: 'unknown' }))
                    }
                    className="h-4 w-4 accent-[var(--rg-primary,#087F83)]"
                  />
                  <span>Unknown / unverified</span>
                </label>
                <label className="inline-flex min-h-[36px] items-center gap-2">
                  <input
                    type="radio"
                    name="origin-provenance"
                    value="known"
                    checked={imageOrigin.provenance === 'known'}
                    onChange={() =>
                      setImageOrigin((prev) => ({ ...prev, provenance: 'known' }))
                    }
                    className="h-4 w-4 accent-[var(--rg-primary,#087F83)]"
                  />
                  <span>Known survey location</span>
                </label>
              </div>

              {imageOrigin.provenance === 'unknown' ? (
                <p className="max-w-[72ch] rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3 text-xs text-[var(--rg-secondary,#526879)]">
                  Image location not verified; region is independent context.
                </p>
              ) : (
                <div className="grid gap-3 sm:grid-cols-2">
                  <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)] sm:col-span-2">
                    Site / Origin Label
                    <input
                      type="text"
                      maxLength={200}
                      placeholder="e.g. Agatti Lagoon Transect 2"
                      value={imageOrigin.label ?? ''}
                      onChange={(e) =>
                        setImageOrigin((prev) => ({ ...prev, label: e.target.value || null }))
                      }
                      className="mt-1 min-h-[36px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-sm text-[var(--rg-text,#172D3B)]"
                    />
                  </label>
                  <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
                    Latitude (optional)
                    <input
                      type="number"
                      step="0.001"
                      min={-90}
                      max={90}
                      value={imageOrigin.lat ?? ''}
                      onChange={(e) =>
                        setImageOrigin((prev) => ({
                          ...prev,
                          lat: e.target.value === '' ? null : Number(e.target.value),
                        }))
                      }
                      className="mt-1 min-h-[36px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-sm text-[var(--rg-text,#172D3B)] tabular-nums"
                    />
                  </label>
                  <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
                    Longitude (optional)
                    <input
                      type="number"
                      step="0.001"
                      min={-180}
                      max={180}
                      value={imageOrigin.lon ?? ''}
                      onChange={(e) =>
                        setImageOrigin((prev) => ({
                          ...prev,
                          lon: e.target.value === '' ? null : Number(e.target.value),
                        }))
                      }
                      className="mt-1 min-h-[36px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-sm text-[var(--rg-text,#172D3B)] tabular-nums"
                    />
                  </label>
                </div>
              )}

              <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
                Photo Captured Date (optional)
                <input
                  type="date"
                  max={todayIso}
                  value={imageOrigin.capturedOn ?? ''}
                  onChange={(e) =>
                    setImageOrigin((prev) => ({ ...prev, capturedOn: e.target.value || null }))
                  }
                  className="mt-1 min-h-[36px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-sm text-[var(--rg-text,#172D3B)] tabular-nums"
                />
              </label>
            </fieldset>

            {/* Independent environmental region context */}
            <fieldset className="space-y-3 border-t border-[var(--rg-border,#DCE5EB)] pt-4">
              <legend className="text-xs font-semibold text-[var(--rg-text,#172D3B)]">
                Regional NOAA Environmental Context (Separate)
              </legend>

              <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
                Allowlisted Monitoring Region
                <select
                  value={environmentRegionId}
                  onChange={(e) => setEnvironmentRegionId(e.target.value)}
                  className="mt-1 min-h-[36px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-sm text-[var(--rg-text,#172D3B)]"
                >
                  <option value="">None (visual analysis only)</option>
                  {regions.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.name} ({r.status})
                    </option>
                  ))}
                </select>
              </label>

              {environmentRegionId && (
                <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
                  Historical Context Date (optional, ≤ {todayIso})
                  <input
                    type="date"
                    max={todayIso}
                    value={environmentAsOf}
                    onChange={(e) => setEnvironmentAsOf(e.target.value)}
                    className="mt-1 min-h-[36px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-sm text-[var(--rg-text,#172D3B)] tabular-nums"
                  />
                  {dateInFuture && (
                    <span role="alert" className="mt-1 block text-xs text-[var(--rg-alert,#AD3737)]">
                      Historical as-of date cannot be in the future.
                    </span>
                  )}
                </label>
              )}

              {imageOrigin.provenance === 'known' && environmentRegionId && (
                <label className="flex items-start gap-2 text-xs text-[var(--rg-text,#172D3B)]">
                  <input
                    type="checkbox"
                    checked={pairingConfirmed}
                    onChange={(e) => setPairingConfirmed(e.target.checked)}
                    className="mt-0.5 h-4 w-4 accent-[var(--rg-primary,#087F83)]"
                  />
                  <span className="max-w-[72ch]">
                    Confirm this photo was captured inside the selected NOAA regional station area
                    and timeframe (still does not establish local causation).
                  </span>
                </label>
              )}
            </fieldset>

            <label className="block border-t border-[var(--rg-border,#DCE5EB)] pt-4 text-xs font-medium text-[var(--rg-secondary,#526879)]">
              Survey Notes (optional)
              <textarea
                rows={2}
                maxLength={2000}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Depth, transect ID, lighting conditions, or visual remarks…"
                className="mt-1 w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-sm text-[var(--rg-text,#172D3B)]"
              />
            </label>

            <div className="flex justify-end">
              <button
                type="button"
                disabled={!canContinueStep1}
                onClick={() => setStep(2)}
                className="inline-flex min-h-[44px] items-center gap-2 rounded-md bg-[var(--rg-primary-ink,#066D70)] px-4 py-2 text-sm font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)] disabled:cursor-not-allowed disabled:opacity-50"
              >
                Continue to ROI selection
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
          </section>
        </div>
      )}

      {/* STEP 2: Manual ROI, Experimental S11 Segmentation & Hard-Coral Confirmation */}
      {step === 2 && upload && (
        <section className="space-y-6 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5">
          {/* 2A: Detection & Semantic Segmentation Assist */}
          <div className="space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold text-[var(--rg-text,#172D3B)]">
                  Step 2: Select Hard-Coral ROI &amp; Confirm Domain Scope
                </h2>
                <p className="mt-1 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
                  2A. Optional detection or SegFormer semantic assist → 2B. Adjust ROI &amp; optional
                  SAM2.1 refinement → 2C. Confirm hard-coral domain scope.
                </p>
              </div>

              {segReady ? (
                <button
                  type="button"
                  disabled={segmenting}
                  onClick={() => void handleRunSegmentation()}
                  className="inline-flex min-h-[36px] items-center gap-2 rounded-md border border-[var(--rg-primary-ink,#066D70)] bg-[var(--rg-panel,#FFFFFF)] px-3.5 py-1.5 text-xs font-medium text-[var(--rg-primary-ink,#066D70)] hover:bg-[var(--rg-bg,#F4F7FA)] disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {segmenting ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                      Running SegFormer semantic mask...
                    </>
                  ) : (
                    <>
                      <Layers className="h-4 w-4" aria-hidden="true" />
                      Run experimental segmentation (SegFormer)
                    </>
                  )}
                </button>
              ) : (
                <span className="inline-flex min-h-[32px] items-center gap-1.5 rounded-full bg-[var(--rg-surface-muted,#EDF2F6)] px-3 py-1 text-xs font-medium text-[var(--rg-secondary,#526879)]">
                  Segmentation {segStatus === 'loading' ? 'loading' : 'unavailable'} ({segStatus})
                </span>
              )}
            </div>

            {segmenting && (
              <div
                role="status"
                className="flex items-center gap-2.5 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3 text-xs text-[var(--rg-primary-ink,#066D70)]"
              >
                <Loader2 className="h-4 w-4 shrink-0 animate-spin" aria-hidden="true" />
                <span>
                  Running SegFormer semantic mask... (CPU inference capped at{' '}
                  {health?.segmentation?.maxDim ?? 1024}px longest side)
                </span>
              </div>
            )}

            {segmentationError && (
              <ErrorAlert
                title="Experimental segmentation failed"
                error={segmentationError}
                onRetry={() => void handleRunSegmentation()}
                retryLabel="Retry segmentation"
              />
            )}

            {detectionEnabled && (
              <DetectionOverlayPanel
                uploadId={upload.uploadId}
                previewUrl={upload.previewUrl}
                enabled={detectionEnabled}
                embedded
                preprocessId={preprocessResult?.preprocessId ?? null}
                result={detectionResult}
                selectedBoxId={selectedDetectionBoxId}
                sam2Enabled={sam2Enabled}
                sam2Busy={sam2BusyFromBox}
                onResultChange={(next) => {
                  setDetectionResult(next);
                  setSelectedDetectionBoxId(null);
                }}
                onSelectBoxAsRoi={handleSelectDetectionBox}
                onPromptSam2WithBox={(boxRoi, box) => {
                  void handlePromptSam2WithDetectionBox(boxRoi, box);
                }}
              />
            )}

            {segmentation && (
              <div className="space-y-3 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-3">
                    <div className="inline-flex rounded-md bg-[var(--rg-panel,#FFFFFF)] p-0.5">
                      <button
                        type="button"
                        onClick={() => setShowOverlay(false)}
                        aria-pressed={!showOverlay}
                        className={`inline-flex min-h-[36px] items-center gap-1 rounded px-2.5 py-1 text-xs font-medium ${
                          !showOverlay
                            ? 'bg-[var(--rg-sidebar,#102D43)] text-white'
                            : 'text-[var(--rg-secondary,#526879)] hover:text-[var(--rg-text,#172D3B)]'
                        }`}
                      >
                        <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                        Original preview
                      </button>
                      <button
                        type="button"
                        onClick={() => setShowOverlay(true)}
                        aria-pressed={showOverlay}
                        className={`inline-flex min-h-[36px] items-center gap-1 rounded px-2.5 py-1 text-xs font-medium ${
                          showOverlay
                            ? 'bg-[var(--rg-primary-ink,#066D70)] text-white'
                            : 'text-[var(--rg-secondary,#526879)] hover:text-[var(--rg-text,#172D3B)]'
                        }`}
                      >
                        <Layers className="h-3.5 w-3.5" aria-hidden="true" />
                        SegFormer mask overlay
                      </button>
                    </div>
                    <span className="font-mono text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
                      {segmentation.allowlistVersion} · {segmentation.elapsedMs.toFixed(0)} ms
                    </span>
                  </div>

                  <div className="rounded-md bg-[var(--rg-panel,#FFFFFF)] px-3 py-1.5 text-xs">
                    <span className="text-[var(--rg-secondary,#526879)]">
                      Visible image pixel fraction (not reef-wide coverage):{' '}
                    </span>
                    <strong className="font-mono text-[var(--rg-primary-ink,#066D70)] tabular-nums">
                      {(segmentation.visibleHardCoralFraction * 100).toFixed(2)}%
                    </strong>
                    <span className="ml-1 font-mono text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
                      ({segmentation.hardCoralPixelCount.toLocaleString()} px)
                    </span>
                  </div>
                </div>

                {segmentation.warnings.length > 0 && (
                  <p className="max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
                    {segmentation.warnings.join(' ')}
                  </p>
                )}

                {/* Detected reviewed hard-coral classes legend */}
                {hardCoralClasses.length > 0 ? (
                  <div>
                    <div className="text-xs font-semibold text-[var(--rg-text,#172D3B)]">
                      Detected Reviewed Hard-Coral Classes (Coralscapes)
                    </div>
                    <div className="mt-1.5 flex flex-wrap gap-1.5">
                      {hardCoralClasses.map((cls) => (
                        <span
                          key={cls.classId}
                          className="inline-flex items-center gap-1.5 rounded bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1 text-xs text-[var(--rg-text,#172D3B)] tabular-nums"
                        >
                          <span
                            className="h-2 w-2 rounded-full bg-[var(--rg-primary,#087F83)]"
                            aria-hidden="true"
                          />
                          <span>
                            #{cls.classId} {cls.label}
                          </span>
                          <span className="font-mono text-[var(--rg-secondary,#526879)]">
                            {(cls.fraction * 100).toFixed(1)}%
                          </span>
                        </span>
                      ))}
                    </div>
                  </div>
                ) : (
                  <p className="max-w-[72ch] text-xs font-medium text-[var(--rg-attention,#A65B13)]">
                    No reviewed hard-coral pixels met detection in the semantic mask; adjust crop
                    manually if a hard-coral patch is present.
                  </p>
                )}

                {/* Clickable ROI candidates */}
                <div>
                  <div className="text-xs font-semibold text-[var(--rg-text,#172D3B)]">
                    Suggested Hard-Coral ROI Candidates
                  </div>
                  {segmentation.roiCandidates.length === 0 ? (
                    <p className="mt-1 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
                      No connected hard-coral regions reached the minimum 64×64 px crop size. Use the
                      manual crop handles or numeric ROI inputs below.
                    </p>
                  ) : (
                    <>
                      {qualifiedCandidates.length === 0 && (
                        <p className="mt-1 max-w-[72ch] text-xs text-[var(--rg-attention,#A65B13)]">
                          No candidate reached the 70% hard-coral occupancy threshold; verify the box
                          carefully or select a manual ROI.
                        </p>
                      )}
                      <div className="mt-2 flex flex-wrap gap-2">
                        {segmentation.roiCandidates.map((cand) => {
                          const pxW = cand.pixelBox.x1 - cand.pixelBox.x0;
                          const pxH = cand.pixelBox.y1 - cand.pixelBox.y0;
                          const isSelected =
                            selectedCandidateId === cand.id &&
                            roiMethod === 'segmentation_assisted';
                          return (
                            <button
                              key={cand.id}
                              type="button"
                              onClick={() => handleSelectCandidate(cand)}
                              aria-pressed={isSelected}
                              className={`min-h-[40px] rounded-lg border px-3 py-1.5 text-left text-xs transition-colors tabular-nums ${
                                isSelected
                                  ? 'border-[var(--rg-primary-ink,#066D70)] bg-[var(--rg-primary-ink,#066D70)] text-white'
                                  : 'border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] text-[var(--rg-text,#172D3B)] hover:border-[var(--rg-primary,#087F83)]'
                              }`}
                            >
                              <div className="font-semibold">
                                {cand.id} · {pxW}×{pxH} px
                              </div>
                              <div
                                className={`text-xs ${
                                  isSelected
                                    ? 'text-teal-50'
                                    : 'text-[var(--rg-secondary,#526879)]'
                                }`}
                              >
                                Occupancy {(cand.occupancy * 100).toFixed(1)}% ·{' '}
                                {cand.meetsOccupancyThreshold ? '≥70% target' : '<70% occupancy'}
                              </div>
                            </button>
                          );
                        })}
                      </div>
                    </>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* 2B: ROI Editor & SAM2.1 Refinement */}
          <div className="space-y-4 border-t border-[var(--rg-border,#DCE5EB)] pt-5">
            <h3 className="text-sm font-semibold text-[var(--rg-text,#172D3B)]">
              2B. Interactive ROI Editor &amp; Optional SAM2.1 Refinement
            </h3>

            <RoiCropEditor
              previewUrl={upload.previewUrl}
              imageWidth={upload.width}
              imageHeight={upload.height}
              roi={roi}
              onChange={handleManualRoiChange}
              overlayUrl={
                showOverlay
                  ? segmentation?.overlayUrl
                  : sam2Result?.overlayUrl ?? null
              }
              overlayAlt={
                showOverlay
                  ? 'Experimental SegFormer hard-coral semantic mask overlay'
                  : 'Experimental SAM2 promptable foreground overlay'
              }
              showOverlay={showOverlay || Boolean(sam2Result?.overlayUrl)}
            />

            {sam2Enabled && (
              <Sam2PromptPanel
                uploadId={upload.uploadId}
                previewUrl={upload.previewUrl}
                enabled={sam2Enabled}
                embedded
                currentRoi={roi}
                preprocessId={preprocessResult?.preprocessId ?? null}
                selectedDetectionBoxId={selectedDetectionBoxId}
                boxPromptSignal={sam2BoxPromptSignal}
                externalBusy={sam2BusyFromBox}
                externalError={sam2BoxError}
                result={sam2Result}
                onResultChange={setSam2Result}
                onApplyRoi={(nextRoi) => {
                  setRoi(clampRoiBox(nextRoi));
                  setRoiMethod('segmentation_assisted');
                  setSelectedCandidateId(null);
                }}
              />
            )}
          </div>

          {/* 2C: Hard-Coral Confirmation & Optional v0.3 Extensions */}
          <div className="space-y-4 border-t border-[var(--rg-border,#DCE5EB)] pt-5">
            <div className="rounded-lg bg-[var(--rg-attention-bg,#FDF6EC)] p-4">
              <h3 className="text-sm font-semibold text-[var(--rg-attention,#A65B13)]">
                Required Domain Limitation Check (Hard Coral Only)
              </h3>
              <p className="mt-1 max-w-[72ch] text-xs leading-relaxed text-[var(--rg-text,#172D3B)]">
                The M1 ViT classifier only distinguishes <strong>Healthy hard coral (CORAL)</strong>{' '}
                vs <strong>Bleached hard coral (CORAL_BL)</strong> within a hard-coral patch. Do not
                submit sand, algae, sea grass, soft coral, fish, or non-coral objects.
              </p>
              <label className="mt-3 flex items-start gap-2.5 text-sm font-medium text-[var(--rg-text,#172D3B)]">
                <input
                  type="checkbox"
                  checked={hardCoralConfirmed}
                  onChange={(e) => setHardCoralConfirmed(e.target.checked)}
                  className="mt-1 h-4 w-4 accent-[var(--rg-primary,#087F83)]"
                />
                <span className="max-w-[72ch]">
                  Hard coral patch confirmed — the selected ROI depicts a hard-coral colony patch
                  suitable for binary healthy/bleached screening.
                </span>
              </label>
            </div>

            {(taxonomyEnabled || vitXaiEnabled) && (
              <div className="space-y-4 border-t border-[var(--rg-border,#DCE5EB)] pt-4">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-[var(--rg-secondary,#526879)]">
                  Optional v0.3 Analysis Extensions (Confirmed ROI Only)
                </h3>
                <div className="space-y-2.5 text-xs text-[var(--rg-text,#172D3B)]">
                  {vitXaiEnabled && (
                    <label className="flex items-start gap-2.5">
                      <input
                        type="checkbox"
                        checked={enableXai}
                        onChange={(e) => setEnableXai(e.target.checked)}
                        className="mt-0.5 h-4 w-4 accent-[var(--rg-primary,#087F83)]"
                      />
                      <span className="max-w-[72ch]">
                        <strong>Generate ViT Visual Explainability (XAI):</strong> computes a 14×14
                        Gradient-Weighted Attention Rollout heatmap for the M1 prediction (distinct
                        from semantic segmentation).
                      </span>
                    </label>
                  )}
                  {taxonomyEnabled && (
                    <label className="flex items-start gap-2.5">
                      <input
                        type="checkbox"
                        checked={enableTaxonomy}
                        onChange={(e) => setEnableTaxonomy(e.target.checked)}
                        className="mt-0.5 h-4 w-4 accent-[var(--rg-primary,#087F83)]"
                      />
                      <span className="max-w-[72ch]">
                        <strong>Include 4-Class Coral Morphology (EfficientNetV2-S):</strong>{' '}
                        classifies growth form (branching, massive/meandering, tabular Acropora,
                        other) on the confirmed crop without overriding M1 health.
                      </span>
                    </label>
                  )}
                </div>

                {taxonomyEnabled && (
                  <TaxonomyResultPanel
                    uploadId={upload.uploadId}
                    enabled={taxonomyEnabled}
                    embedded
                    roi={roi}
                    hardCoralConfirmed={hardCoralConfirmed}
                    preprocessId={preprocessResult?.preprocessId ?? null}
                    result={taxonomyPreview}
                    onResultChange={setTaxonomyPreview}
                  />
                )}
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--rg-border,#DCE5EB)] pt-4">
            <button
              type="button"
              onClick={() => setStep(1)}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-4 py-2 text-sm font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-bg,#F4F7FA)]"
            >
              <ArrowLeft className="h-4 w-4" aria-hidden="true" />
              Back
            </button>
            <button
              type="button"
              disabled={!canContinueStep2}
              onClick={() => setStep(3)}
              className="inline-flex min-h-[44px] items-center gap-2 rounded-md bg-[var(--rg-primary-ink,#066D70)] px-4 py-2 text-sm font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)] disabled:cursor-not-allowed disabled:opacity-50"
            >
              Review &amp; run analysis
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        </section>
      )}

      {/* STEP 3: Review & Execute */}
      {step === 3 && upload && submissionPayload && pixelBox && (
        <section className="space-y-5 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5">
          <div>
            <h2 className="text-base font-semibold text-[var(--rg-text,#172D3B)]">
              Step 3: Review Parameters &amp; Run Survey Analysis
            </h2>
            <p className="mt-1 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
              Submitting creates an immutable database record with pinned NOAA climate snapshot and
              an idempotency key to prevent duplicate model runs.
            </p>
          </div>

          <dl className="grid gap-3 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-4 text-xs sm:grid-cols-2 lg:grid-cols-3">
            <div>
              <dt className="text-[var(--rg-secondary,#526879)]">Upload Dimensions</dt>
              <dd className="mt-0.5 font-mono text-[var(--rg-text,#172D3B)] tabular-nums">
                {upload.width} × {upload.height} px
              </dd>
            </div>
            <div>
              <dt className="text-[var(--rg-secondary,#526879)]">Crop Pixel Box</dt>
              <dd className="mt-0.5 font-mono text-[var(--rg-text,#172D3B)] tabular-nums">
                ({pixelBox.x0}, {pixelBox.y0}) → ({pixelBox.x1}, {pixelBox.y1}) ({pixelBox.cropWidth}
                ×{pixelBox.cropHeight})
              </dd>
            </div>
            <div>
              <dt className="text-[var(--rg-secondary,#526879)]">Hard Coral Confirmed</dt>
              <dd className="mt-0.5 font-semibold text-[var(--rg-healthy,#16734B)]">
                Yes ({roiMethod})
              </dd>
            </div>
            <div>
              <dt className="text-[var(--rg-secondary,#526879)]">Photo Provenance</dt>
              <dd className="mt-0.5 text-[var(--rg-text,#172D3B)]">
                {imageOrigin.provenance === 'known'
                  ? `Known (${imageOrigin.label || 'labelled'})`
                  : 'Unknown (unpaired)'}
              </dd>
            </div>
            <div>
              <dt className="text-[var(--rg-secondary,#526879)]">Environmental Region</dt>
              <dd className="mt-0.5 text-[var(--rg-text,#172D3B)]">
                {environmentRegionId
                  ? regions.find((r) => r.id === environmentRegionId)?.name ?? environmentRegionId
                  : 'None'}
                {environmentAsOf ? ` (as of ${environmentAsOf})` : ''}
              </dd>
            </div>
            <div>
              <dt className="text-[var(--rg-secondary,#526879)]">Vision Model Status</dt>
              <dd className="mt-0.5 font-mono text-[var(--rg-text,#172D3B)]">
                {health
                  ? `${health.model.modelId} (${health.model.status})`
                  : healthLoading
                  ? 'Checking…'
                  : healthError
                  ? `Unavailable (${healthError.code})`
                  : 'Unavailable'}
              </dd>
            </div>
          </dl>

          {/* Real stage indicator (no fake percentage) */}
          {submitting && submitStage && (
            <div
              role="status"
              className="flex items-center gap-3 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-4 text-sm text-[var(--rg-primary-ink,#066D70)]"
            >
              <Loader2 className="h-5 w-5 shrink-0 animate-spin" aria-hidden="true" />
              <div>
                <p className="font-semibold">Executing survey pipeline</p>
                <p className="max-w-[72ch] text-xs text-[var(--rg-text,#172D3B)]">{submitStage}</p>
              </div>
            </div>
          )}

          {submitError && (
            <ErrorAlert
              title="Survey analysis failed"
              error={submitError}
              onRetry={() => void handleRunAnalysis()}
              retryLabel="Retry analysis"
            />
          )}

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--rg-border,#DCE5EB)] pt-4">
            <button
              type="button"
              disabled={submitting}
              onClick={() => setStep(2)}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-4 py-2 text-sm font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-bg,#F4F7FA)] disabled:opacity-50"
            >
              <ArrowLeft className="h-4 w-4" aria-hidden="true" />
              Back to ROI
            </button>
            <button
              type="button"
              disabled={!canSubmit}
              onClick={() => void handleRunAnalysis()}
              className="inline-flex min-h-[44px] items-center gap-2 rounded-md bg-[var(--rg-primary-ink,#066D70)] px-5 py-2.5 text-sm font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {submitting ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  Running analysis…
                </>
              ) : (
                'Run classification & save survey'
              )}
            </button>
          </div>
        </section>
      )}

      {/* STEP 4: Results */}
      {step === 4 && surveyResult && <SurveyResultView survey={surveyResult} />}
    </div>
  );
}
