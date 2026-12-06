import { Link } from 'react-router-dom';

interface ProvenanceFootnoteProps {
  sourceLabel: string;
  sourceUrl?: string;
  detail?: string;
}

export function ProvenanceFootnote({ sourceLabel, sourceUrl, detail }: ProvenanceFootnoteProps) {
  return (
    <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[#DCE5EB] pt-2.5 text-xs text-[#526879]">
      <div className="flex flex-wrap items-center gap-1.5">
        <span>Source: {sourceLabel}</span>
        {sourceUrl && (
          <a
            href={sourceUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="text-[#087F83] underline hover:text-[#05686D]"
          >
            Upstream file
          </a>
        )}
        {detail && <span className="break-all font-mono text-[11px] tabular-nums">· {detail}</span>}
      </div>
      <Link to="/about" className="text-[#087F83] underline hover:text-[#05686D]">
        Methodology &amp; provenance
      </Link>
    </div>
  );
}
