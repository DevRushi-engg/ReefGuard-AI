import { Link } from 'react-router-dom';

interface ProvenanceFootnoteProps {
  sourceLabel: string;
  sourceUrl?: string;
  detail?: string;
}

export function ProvenanceFootnote({ sourceLabel, sourceUrl, detail }: ProvenanceFootnoteProps) {
  return (
    <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--rg-border)] pt-2.5 text-xs text-[var(--rg-secondary)]">
      <div className="flex flex-wrap items-center gap-1.5">
        <span>Source: {sourceLabel}</span>
        {sourceUrl && (
          <a
            href={sourceUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex min-h-[24px] items-center text-[var(--rg-primary-ink)] underline hover:text-[var(--rg-primary-hover)]"
          >
            Upstream file
          </a>
        )}
        {detail && <span className="break-all font-mono text-xs tabular-nums">· {detail}</span>}
      </div>
      <Link
        to="/about"
        className="inline-flex min-h-[24px] items-center text-[var(--rg-primary-ink)] underline hover:text-[var(--rg-primary-hover)]"
      >
        Methodology &amp; provenance
      </Link>
    </div>
  );
}
