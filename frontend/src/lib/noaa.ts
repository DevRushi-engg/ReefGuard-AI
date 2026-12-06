export interface NoaaAlertLevelMeta {
  code: number;
  label: string;
  criteria: string;
  color: string;
  bgClass: string;
  textClass: string;
  borderClass: string;
}

export const NOAA_ALERT_LEVELS: NoaaAlertLevelMeta[] = [
  {
    code: 0,
    label: 'No Stress',
    criteria: 'HS ≤ 0 °C',
    color: '#16734B',
    bgClass: 'bg-emerald-50',
    textClass: 'text-[#16734B]',
    borderClass: 'border-emerald-200',
  },
  {
    code: 1,
    label: 'Bleaching Watch',
    criteria: '0 < HS < 1 °C',
    color: '#A65B13',
    bgClass: 'bg-[#FDF6EC]',
    textClass: 'text-[#A65B13]',
    borderClass: 'border-amber-200',
  },
  {
    code: 2,
    label: 'Bleaching Warning',
    criteria: 'HS ≥ 1 °C, DHW < 4',
    color: '#A65B13',
    bgClass: 'bg-[#FDF6EC]',
    textClass: 'text-[#A65B13]',
    borderClass: 'border-amber-300',
  },
  {
    code: 3,
    label: 'Bleaching Alert Level 1',
    criteria: '4 ≤ DHW < 8 °C-weeks',
    color: '#AD3737',
    bgClass: 'bg-[#FDF2F2]',
    textClass: 'text-[#AD3737]',
    borderClass: 'border-red-200',
  },
  {
    code: 4,
    label: 'Bleaching Alert Level 2',
    criteria: '8 ≤ DHW < 12 °C-weeks',
    color: '#AD3737',
    bgClass: 'bg-[#FDF2F2]',
    textClass: 'text-[#AD3737]',
    borderClass: 'border-red-300',
  },
  {
    code: 5,
    label: 'Bleaching Alert Level 3',
    criteria: '12 ≤ DHW < 16 °C-weeks',
    color: '#AD3737',
    bgClass: 'bg-[#FDF2F2]',
    textClass: 'text-[#AD3737]',
    borderClass: 'border-red-300',
  },
  {
    code: 6,
    label: 'Bleaching Alert Level 4',
    criteria: '16 ≤ DHW < 20 °C-weeks',
    color: '#AD3737',
    bgClass: 'bg-[#FDF2F2]',
    textClass: 'text-[#AD3737]',
    borderClass: 'border-red-400',
  },
  {
    code: 7,
    label: 'Bleaching Alert Level 5',
    criteria: 'DHW ≥ 20 °C-weeks',
    color: '#AD3737',
    bgClass: 'bg-[#FDF2F2]',
    textClass: 'text-[#AD3737]',
    borderClass: 'border-red-500',
  },
];

export function getAlertLevelMeta(code: number | null | undefined): NoaaAlertLevelMeta | null {
  if (code === null || code === undefined || !Number.isInteger(code)) {
    return null;
  }
  return NOAA_ALERT_LEVELS.find((item) => item.code === code) ?? null;
}

export function formatUtcTimestamp(iso: string | null | undefined): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
}

export function formatNumber(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  return val.toFixed(digits);
}

export function todayUtcIso(): string {
  return new Date().toISOString().slice(0, 10);
}
