import { ExternalLink, Layers, Scale, ShieldAlert } from 'lucide-react';
import { Link } from 'react-router-dom';
import { useAppContext } from '../context/AppContext';

const CAPABILITY_BADGE_STYLES: Record<string, string> = {
  ready: 'border-emerald-200 bg-[var(--rg-healthy-bg,#ECFDF5)] text-[var(--rg-healthy,#16734B)]',
  experimental:
    'border-amber-200 bg-[var(--rg-attention-bg,#FDF6EC)] text-[var(--rg-attention,#A65B13)]',
  disabled: 'border-slate-300 bg-slate-100 text-[var(--rg-secondary,#526879)]',
  unavailable: 'border-slate-300 bg-slate-100 text-[var(--rg-secondary,#526879)]',
  blocked: 'border-red-200 bg-[var(--rg-alert-bg,#FDF2F2)] text-[var(--rg-alert,#AD3737)]',
  failed: 'border-red-200 bg-[var(--rg-alert-bg,#FDF2F2)] text-[var(--rg-alert,#AD3737)]',
};

export function AboutPage() {
  const { health, capabilities } = useAppContext();
  const capList = Object.values(capabilities);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-[var(--rg-text,#172D3B)]">
          Methodology, Provenance &amp; Licenses
        </h1>
        <p className="mt-1 max-w-[72ch] text-sm text-[var(--rg-secondary,#526879)]">
          System scope, pinned model cards, NOAA data provenance, AGPL-3.0 licensing disclosures,
          and scientific limitations for the Semester I ReefGuard AI prototype.
        </p>
      </div>

      {/* Prominent AGPL-3.0 Notice */}
      <section
        aria-labelledby="agpl-notice-heading"
        className="rounded-xl border-2 border-[var(--rg-primary,#087F83)] bg-[var(--rg-panel,#FFFFFF)] p-5"
      >
        <div className="flex items-start gap-3">
          <Scale
            className="mt-0.5 h-6 w-6 shrink-0 text-[var(--rg-primary,#087F83)]"
            aria-hidden="true"
          />
          <div className="space-y-2">
            <h2
              id="agpl-notice-heading"
              className="text-lg font-semibold text-[var(--rg-text,#172D3B)]"
            >
              GNU Affero General Public License v3.0 (AGPL-3.0) &amp; Corresponding Source
            </h2>
            <p className="max-w-[72ch] text-sm leading-relaxed text-[var(--rg-text,#172D3B)]">
              ReefGuard AI integrates the{' '}
              <code className="rounded bg-[var(--rg-bg,#F4F7FA)] px-1.5 py-0.5 text-xs">
                NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1
              </code>{' '}
              model weights, which are published under <strong>AGPL-3.0</strong>. To satisfy
              AGPL-3.0 Sections 4–6 and Section 13 (Remote Network Interaction), the full ReefGuard
              AI application source code is licensed under AGPL-3.0 (root{' '}
              <code className="rounded bg-[var(--rg-bg,#F4F7FA)] px-1.5 py-0.5 text-xs">
                LICENSE
              </code>{' '}
              and{' '}
              <code className="rounded bg-[var(--rg-bg,#F4F7FA)] px-1.5 py-0.5 text-xs">
                NOTICE
              </code>
              ).
            </p>
            <p className="max-w-[72ch] text-xs leading-relaxed text-[var(--rg-secondary,#526879)]">
              <strong>Corresponding Source Availability:</strong> Any user interacting with this
              service over a computer network is entitled to receive the complete Corresponding
              Source of the combined application at no charge under AGPL-3.0 alongside the
              repository distribution. Academic or local prototype use is not exempt from notice
              preservation.
            </p>
          </div>
        </div>
      </section>

      <div className="grid gap-6 lg:grid-cols-2">
        {/* M1 Vision Model Card */}
        <section className="space-y-3 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5">
          <h2 className="text-base font-semibold text-[var(--rg-text,#172D3B)]">
            M1 Vision Model Card &amp; Limitations
          </h2>
          <dl className="space-y-2 text-xs">
            <div>
              <dt className="font-medium text-[var(--rg-secondary,#526879)]">
                Model ID &amp; Upstream
              </dt>
              <dd className="font-mono text-[var(--rg-text,#172D3B)]">
                NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1
              </dd>
            </div>
            <div>
              <dt className="font-medium text-[var(--rg-secondary,#526879)]">
                Pinned 40-char Commit SHA
              </dt>
              <dd className="break-all font-mono text-[var(--rg-text,#172D3B)] tabular-nums">
                {health?.model.revision ?? '678da240bd46d5a00d5d0f26cd5e4e129685ca71'}
              </dd>
            </div>
            <div>
              <dt className="font-medium text-[var(--rg-secondary,#526879)]">
                Architecture &amp; Safe Loading
              </dt>
              <dd className="max-w-[72ch] text-[var(--rg-text,#172D3B)]">
                ViTForImageClassification (google/vit-base-patch16-224 base, Apache-2.0) loaded via{' '}
                <code>model.safetensors</code> with <code>trust_remote_code=False</code>.
              </dd>
            </div>
            <div>
              <dt className="font-medium text-[var(--rg-secondary,#526879)]">
                Training Data Origin
              </dt>
              <dd className="max-w-[72ch] text-[var(--rg-text,#172D3B)]">
                NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset (Hawaiian Archipelago benthic
                surveys, 2014–2019; Public Domain). Local 20-patch evaluation on test split: 18/20
                sample accuracy (0.9000; CORAL F1 0.9091, CORAL_BL F1 0.8889; 4/20 flagged for
                review) — this is a functional integration check, <strong>not</strong> validated
                generalization accuracy for Indian Ocean reefs.
              </dd>
            </div>
          </dl>

          <div className="rounded-lg bg-[var(--rg-attention-bg,#FDF6EC)] p-3.5 text-xs text-[var(--rg-attention,#A65B13)]">
            <p className="flex max-w-[72ch] items-center gap-1.5 font-semibold">
              <ShieldAlert className="h-4 w-4 shrink-0" aria-hidden="true" />
              Strict Model Boundaries
            </p>
            <ul className="mt-1.5 max-w-[72ch] list-disc space-y-1 pl-4 text-[var(--rg-text,#172D3B)]">
              <li>Binary hard-coral patch classification only (CORAL vs CORAL_BL).</li>
              <li>No species identification, disease/dead-coral classification, or soft coral.</li>
              <li>Softmax scores are not calibrated ecological certainty; &lt; 0.70 triggers review.</li>
              <li>Requires explicit user confirmation that the cropped ROI is hard coral.</li>
            </ul>
          </div>
        </section>

        {/* NOAA Data & Non-Endorsement */}
        <section className="space-y-3 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5">
          <h2 className="text-base font-semibold text-[var(--rg-text,#172D3B)]">
            NOAA Coral Reef Watch (CRW) Data &amp; Caveats
          </h2>
          <p className="max-w-[72ch] text-xs leading-relaxed text-[var(--rg-text,#172D3B)]">
            Environmental time series are retrieved directly from NOAA Coral Reef Watch Daily
            Global 5 km Satellite Virtual Stations (v3.1, Dec 2023 expanded 0–7 alert scale):
          </p>
          <ul className="space-y-1.5 text-xs">
            {[
              ['Lakshadweep, India', 'https://www.coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt'],
              ['Gulf of Kutch, India', 'https://www.coralreefwatch.noaa.gov/product/vs/data/gulf_of_kutch.txt'],
              ['Gulf of Mannar', 'https://www.coralreefwatch.noaa.gov/product/vs/data/gulf_of_mannar.txt'],
            ].map(([name, url]) => (
              <li
                key={url}
                className="flex items-center justify-between gap-2 rounded bg-[var(--rg-bg,#F4F7FA)] px-3 py-1.5"
              >
                <span className="font-medium text-[var(--rg-text,#172D3B)]">{name}</span>
                <a
                  href={url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex min-h-[24px] items-center gap-1 font-medium text-[var(--rg-primary-ink,#066D70)] hover:text-[var(--rg-primary-hover,#05585B)] hover:underline"
                >
                  Station .txt
                  <ExternalLink className="h-3 w-3" aria-hidden="true" />
                </a>
              </li>
            ))}
          </ul>

          <div className="space-y-2 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3.5 text-xs text-[var(--rg-secondary,#526879)]">
            <p className="max-w-[72ch]">
              <strong className="text-[var(--rg-text,#172D3B)]">
                5 km Regional Indicator Caveat:
              </strong>{' '}
              Virtual station markers represent 5 km satellite monitoring grid cells, not in-situ
              colony temperature loggers.
            </p>
            <p className="max-w-[72ch]">
              <strong className="text-[var(--rg-text,#172D3B)]">External 4-Month Outlook:</strong>{' '}
              Seasonal outlook metadata is fetched from NOAA CRW CFSv2 v5 (0.5° global grid) with
              explicit external attribution, not a local ReefGuard forecast model.
            </p>
            <p className="max-w-[72ch]">
              <strong className="text-[var(--rg-text,#172D3B)]">No Implied Endorsement:</strong>{' '}
              ReefGuard AI is an experimental academic prototype. It is not an official NOAA,
              PIFSC, or U.S. Department of Commerce product, and no agency endorsement is implied.
            </p>
            <p className="max-w-[72ch]">
              <strong className="text-[var(--rg-text,#172D3B)]">No Fused Health Score:</strong>{' '}
              Visual patch scores and regional NOAA indicators are evaluated transparently via
              deterministic rules (<code>evidence-v2</code>) and are never blended into a synthetic
              reef index.
            </p>
          </div>
        </section>
      </div>

      {/* Live Capability & 7-Category Model Registry */}
      {capList.length > 0 && (
        <section className="space-y-3 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-[var(--rg-text,#172D3B)]">
                Live Module Capabilities &amp; 7-Category Registry
              </h2>
              <p className="mt-0.5 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
                Read directly from <code>/api/v1/capabilities</code> reflecting real startup checks
                and v0.3 feasibility gates.
              </p>
            </div>
            <Link
              to="/research"
              className="inline-flex min-h-[24px] items-center text-xs font-medium text-[var(--rg-primary-ink,#066D70)] hover:text-[var(--rg-primary-hover,#05585B)] hover:underline"
            >
              Open Research &amp; Gates →
            </Link>
          </div>

          <div className="overflow-x-auto border-t border-[var(--rg-border,#DCE5EB)]">
            <table className="min-w-full divide-y divide-[var(--rg-border,#DCE5EB)] text-left text-xs">
              <thead className="bg-[var(--rg-bg,#F4F7FA)] text-[var(--rg-secondary,#526879)]">
                <tr>
                  <th className="px-3 py-2 font-semibold">Module</th>
                  <th className="px-3 py-2 font-semibold">Status</th>
                  <th className="px-3 py-2 font-semibold">7-Category Disposition</th>
                  <th className="px-3 py-2 font-semibold">Live UI</th>
                  <th className="px-3 py-2 font-semibold">Model / License</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)]">
                {capList.map((cap) => (
                  <tr key={cap.id}>
                    <td className="px-3 py-2 align-top">
                      <div className="font-medium text-[var(--rg-text,#172D3B)]">{cap.label}</div>
                      <div className="mt-0.5 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
                        {cap.disclaimer}
                      </div>
                    </td>
                    <td className="px-3 py-2 align-top">
                      <span
                        className={`inline-flex rounded-full border px-2 py-0.5 font-mono text-xs font-semibold ${
                          CAPABILITY_BADGE_STYLES[cap.status] ?? CAPABILITY_BADGE_STYLES.unavailable
                        }`}
                      >
                        {cap.status}
                      </span>
                      {cap.errorCode && (
                        <div className="mt-1 font-mono text-xs text-[var(--rg-secondary,#526879)]">
                          {cap.errorCode}
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-2 align-top text-[var(--rg-text,#172D3B)]">
                      {cap.category}
                    </td>
                    <td className="px-3 py-2 align-top font-mono text-xs text-[var(--rg-secondary,#526879)]">
                      {cap.liveIntegrated ? 'yes' : 'no'}
                    </td>
                    <td className="px-3 py-2 align-top font-mono text-xs text-[var(--rg-secondary,#526879)]">
                      <div>{cap.modelId ?? '—'}</div>
                      <div>{cap.license ?? '—'}</div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* M3 SegFormer P1 Provenance */}
      <section className="space-y-3 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
          <h2 className="text-base font-semibold text-[var(--rg-text,#172D3B)]">
            M3 Experimental Semantic Segmentation &amp; 13-Class Coralscapes Allowlist (P1 S11)
          </h2>
        </div>
        <dl className="grid gap-3 text-xs sm:grid-cols-2">
          <div>
            <dt className="font-medium text-[var(--rg-secondary,#526879)]">Model ID &amp; License</dt>
            <dd className="font-mono text-[var(--rg-text,#172D3B)]">
              EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024 (Apache-2.0)
            </dd>
          </div>
          <div>
            <dt className="font-medium text-[var(--rg-secondary,#526879)]">
              Pinned 40-char Commit SHA
            </dt>
            <dd className="break-all font-mono text-[var(--rg-text,#172D3B)] tabular-nums">
              {health?.segmentation?.revision ?? 'c4bf10da31d01e6d628da7febec9dc52f8c708e4'}
            </dd>
          </div>
          <div>
            <dt className="font-medium text-[var(--rg-secondary,#526879)]">
              Authoritative Taxonomy Source
            </dt>
            <dd className="text-[var(--rg-text,#172D3B)]">
              <code>EPFL-ECEO/coralscapes/id2label.json</code> (SHA{' '}
              <code>ce6fa7f56460e1a8f683e4d73b2858145cf70020</code>, Apache-2.0); manifest{' '}
              <code>coralscapes-hard-coral-v1</code>.
            </dd>
          </div>
          <div>
            <dt className="font-medium text-[var(--rg-secondary,#526879)]">
              Reviewed 13 Hard-Coral Class IDs
            </dt>
            <dd className="font-mono text-[var(--rg-text,#172D3B)]">
              [4, 6, 16, 17, 19, 22, 25, 27, 28, 31, 33, 34, 36]
            </dd>
          </div>
        </dl>
        <p className="max-w-[72ch] text-xs leading-relaxed text-[var(--rg-secondary,#526879)]">
          Only live/bleached Scleractinian hard-coral classes are included in{' '}
          <code>coralscapes-hard-coral-v1</code>. Dead coral skeletons (3, 20, 23, 32, 37),
          hydrocoral/fire coral (21: <em>Millepora</em>), algae/rubble/sand substrates (5, 10, 12,
          18), and fauna/transect gear are explicitly excluded. Reported{' '}
          <em>visible image pixel fraction</em> is an image-frame pixel count ratio, not benthic
          reef-wide coral cover, and crops remain strictly derived from the EXIF-stripped RGB photo
          with manual confirmation required.
        </p>
      </section>

      {/* Deferred Scope & Contributor Transparency */}
      <section className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5">
        <h2 className="text-base font-semibold text-[var(--rg-text,#172D3B)]">
          Scope Boundaries &amp; Contributor Transparency
        </h2>
        <p className="mt-2 max-w-[72ch] text-xs leading-relaxed text-[var(--rg-secondary,#526879)]">
          ReefGuard AI v0.3 preserves all Semester I P0/P1 workflows (M1 NOAA ViT, M3 SegFormer,
          immutable PDF export, NOAA CRW virtual stations, and external 4-month outlook) while
          modularly integrating verified v0.3 components: OpenCV underwater visual preprocessing (
          <code>appliedToClassifier=false</code>), SAM2.1 promptable masks, CPU PyTorch LSTM SST
          trajectory forecasting, EfficientNetV2-S 4-class coral morphology, and ViT
          Gradient-Weighted Attention Rollout (XAI). Research-only XGBoost+SHAP, gated YOLO11, and
          credential-blocked Copernicus Marine remain separated under{' '}
          <Link
            to="/research"
            className="inline-flex min-h-[24px] items-center font-medium text-[var(--rg-primary-ink,#066D70)] hover:text-[var(--rg-primary-hover,#05585B)] hover:underline"
          >
            Research &amp; Gates
          </Link>
          .
        </p>
      </section>
    </div>
  );
}
