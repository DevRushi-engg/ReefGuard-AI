import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  HelpCircle,
  Loader2,
  ShieldAlert,
  WifiOff,
} from 'lucide-react';
import { getAlertLevelMeta } from '../lib/noaa';
import type { ClimateStatus, ModelHealth, SurveyRecord } from '../types/api';

export function ClimateStatusBadge({
  status,
  delayed,
}: {
  status: ClimateStatus;
  delayed?: boolean;
}) {
  if (status === 'live') {
    return (
      <span className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-[#16734B]">
        <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
        Live NOAA fetch{delayed ? ' (delayed obs)' : ''}
      </span>
    );
  }
  if (status === 'cached') {
    return (
      <span className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border border-teal-200 bg-teal-50 px-2.5 py-0.5 text-xs font-medium text-[#087F83]">
        <Clock className="h-3.5 w-3.5" aria-hidden="true" />
        Cached snapshot{delayed ? ' (delayed obs)' : ''}
      </span>
    );
  }
  if (status === 'cached_stale') {
    return (
      <span className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border border-amber-200 bg-[#FDF6EC] px-2.5 py-0.5 text-xs font-medium text-[#A65B13]">
        <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
        Cached stale (&gt;6h){delayed ? ' · delayed' : ''}
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border border-slate-300 bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-[#526879]">
      <WifiOff className="h-3.5 w-3.5" aria-hidden="true" />
      Unavailable
    </span>
  );
}

export function AlertCodeBadge({
  code,
  label,
}: {
  code: number | null | undefined;
  label?: string | null;
}) {
  const meta = getAlertLevelMeta(code);
  if (!meta) {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-dashed border-slate-300 bg-slate-50 px-2.5 py-0.5 text-xs font-medium text-[#526879]">
        <HelpCircle className="h-3.5 w-3.5 text-[#64748B]" aria-hidden="true" />
        {label ?? 'No alert data'}
      </span>
    );
  }

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium tabular-nums ${meta.bgClass} ${meta.textClass} ${meta.borderClass}`}
    >
      <span
        className="h-2 w-2 rounded-full"
        style={{ backgroundColor: meta.color }}
        aria-hidden="true"
      />
      Code {meta.code}: {label ?? meta.label}
    </span>
  );
}

export function SurveyStatusBadge({ status }: { status: SurveyRecord['status'] }) {
  if (status === 'complete') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-xs font-medium text-[#16734B]">
        <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
        Complete
      </span>
    );
  }
  if (status === 'partial') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-amber-200 bg-[#FDF6EC] px-2 py-0.5 text-xs font-medium text-[#A65B13]">
        <AlertTriangle className="h-3 w-3" aria-hidden="true" />
        Partial (no climate)
      </span>
    );
  }
  if (status === 'running') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-teal-200 bg-teal-50 px-2 py-0.5 text-xs font-medium text-[#087F83]">
        <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
        Running
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-red-200 bg-[#FDF2F2] px-2 py-0.5 text-xs font-medium text-[#AD3737]">
      <ShieldAlert className="h-3 w-3" aria-hidden="true" />
      Failed
    </span>
  );
}

export function ModelStatusBadge({ status }: { status: ModelHealth['status'] }) {
  if (status === 'ready') {
    return (
      <span className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-[#16734B]">
        <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
        Model ready
      </span>
    );
  }
  if (status === 'loading') {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-200 bg-[#FDF6EC] px-2.5 py-0.5 text-xs font-medium text-[#A65B13]">
        <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
        Loading local model
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-red-200 bg-[#FDF2F2] px-2.5 py-0.5 text-xs font-medium text-[#AD3737]">
      <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />
      Model {status}
    </span>
  );
}

export function ClassificationBadge({
  rawLabel,
  displayLabel,
  reviewRequired,
}: {
  rawLabel?: 'CORAL' | 'CORAL_BL' | null;
  displayLabel?: string | null;
  reviewRequired?: boolean;
}) {
  if (!rawLabel || !displayLabel) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-slate-300 bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-[#526879]">
        Unavailable
      </span>
    );
  }
  const isBleached = rawLabel === 'CORAL_BL';
  return (
    <span className="inline-flex flex-wrap items-center gap-1.5">
      <span
        className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-0.5 text-xs font-semibold ${
          isBleached
            ? 'border-amber-300 bg-[#FDF6EC] text-[#A65B13]'
            : 'border-emerald-200 bg-emerald-50 text-[#16734B]'
        }`}
      >
        {isBleached ? (
          <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
        ) : (
          <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
        )}
        {displayLabel}
      </span>
      {reviewRequired && (
        <span className="inline-flex items-center gap-1 rounded-full border border-amber-300 bg-[#FDF6EC] px-2 py-0.5 text-xs font-medium text-[#A65B13]">
          <AlertTriangle className="h-3 w-3" aria-hidden="true" />
          Review required
        </span>
      )}
    </span>
  );
}
