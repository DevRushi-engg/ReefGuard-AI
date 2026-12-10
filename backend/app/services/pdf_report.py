"""P1 ReportLab PDF export from immutable saved SurveyRecord (S12 / T24)."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.schemas.surveys import SurveyRecord


def _safe(text: object) -> str:
    return escape(str(text if text is not None else "—"))


def _plain_language_summary(survey: SurveyRecord) -> list[tuple[str, str]]:
    """Explain saved outputs first; keep technical values in the detail sections below."""
    h = survey.health
    if h is None or h.status != "complete" or not h.raw_label:
        photo = "The image model did not produce a usable result for this survey."
    else:
        score = (h.scores or {}).get(h.raw_label)
        score_text = f" (model score: {score:.1%}; this is not a probability)" if score is not None else ""
        photo = f"For the crop you confirmed as hard coral, the model leaned toward {h.display_label}{score_text}."
        if h.review_required:
            photo += " The score is below the system's low-score cutoff, so treat this result as uncertain and ask an experienced reviewer to check the image."
        else:
            photo += " The score is above the system's low-score cutoff. This does not mean an expert checked the image; the result is still experimental, not a diagnosis."

    climate = survey.climate
    if climate is None:
        regional = "No NOAA region was selected, so this report has no regional environmental reading."
    elif climate.status == "unavailable" or climate.latest is None:
        regional = f"NOAA data for {climate.station_name} was unavailable when this survey was analyzed."
    else:
        parts = []
        if climate.latest_alert_label:
            parts.append(
                f"On {climate.observation_date or 'the recorded observation date'}, NOAA reported "
                f"{climate.latest_alert_label} for {climate.station_name}"
            )
        if climate.latest.dhw_c_weeks is not None:
            parts.append(
                f"The station's accumulated heat-stress reading was "
                f"{climate.latest.dhw_c_weeks:g} °C-weeks"
            )
        if climate.latest.anomaly_c is not None:
            comparison = "above" if climate.latest.anomaly_c > 0 else "below" if climate.latest.anomaly_c < 0 else "at"
            parts.append(
                f"The temperature reading was {abs(climate.latest.anomaly_c):g} °C {comparison} "
                "the product's baseline"
            )
        regional = " ".join(f"{part}." for part in parts) if parts else (
            f"NOAA data is available for {climate.station_name}, but the latest alert and "
            "temperature measures are missing."
        )
        regional += " These are satellite indicators for a regional 5 km area, not a temperature reading from the photographed coral."

    if survey.pairing_status == "paired":
        relationship = "The recorded image location and date were confirmed as a match for this regional observation. This is observational context only; it does not show that heat conditions caused the image result."
    elif survey.pairing_status == "climate_unavailable":
        relationship = "The image and regional conditions cannot be compared because NOAA data was unavailable."
    elif climate is None:
        relationship = "There is no regional reading to compare with the image."
    else:
        reasons = []
        if survey.image_origin.provenance != "known":
            reasons.append("the image location is unknown")
        elif survey.geographical_match == "unverified":
            reasons.append("the image location could not be checked against the station")
        elif survey.geographical_match == "mismatched":
            reasons.append("the image location does not match the station area")
        if survey.temporal_context in ("unverified_temporal_match", "unpaired"):
            reasons.append("the image capture date is missing or unverified")
        elif survey.temporal_context == "historical_context":
            reasons.append("the selected NOAA observation is historical context, not a same-day match")
        reason_text = "; ".join(reasons)
        relationship = "The photo and NOAA reading are not a matched observation"
        if reason_text:
            relationship += f": {reason_text}."
        else:
            relationship += "."
        relationship += " The NOAA data is included as regional context only."

    next_step = (
        "Keep the original photo and confirmed crop with this record. For a closer comparison "
        "with local conditions, record the photo's capture date and location and review it "
        "alongside a matching observation."
    )
    if h and (h.status != "complete" or h.review_required or h.raw_label == "CORAL_BL"):
        next_step = "Have a qualified reviewer inspect the original photo and crop. A repeat photo survey can help check whether the appearance persists."
    if climate and climate.latest and climate.latest.alert_code is not None and climate.latest.alert_code > 0:
        next_step += " NOAA's regional alert also supports checking conditions again during follow-up monitoring."

    return [
        ("Photo result", photo),
        ("Regional conditions", regional),
        ("How to read them together", relationship),
        ("Suggested follow-up", next_step),
    ]


def _build_rl_thumbnail(path: Path, max_w_pt: float, max_h_pt: float) -> RLImage | None:
    if not path.is_file():
        return None
    try:
        with PILImage.open(path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w <= 0 or h <= 0:
                return None
            scale = min(max_w_pt / w, max_h_pt / h, 1.0)
            disp_w = max(24.0, w * scale)
            disp_h = max(24.0, h * scale)
            buf = BytesIO()
            rgb.thumbnail((600, 600), PILImage.Resampling.BILINEAR)
            rgb.save(buf, format="PNG")
            buf.seek(0)
        return RLImage(buf, width=disp_w, height=disp_h)
    except Exception:
        return None


def _draw_report_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#526879"))
    canvas.drawString(
        doc.leftMargin,
        8 * mm,
        "Source: ReefGuard AI (AGPL-3.0; LICENSE/NOTICE); M1: NOAA PIFSC ESD; environmental data: NOAA CRW.",
    )
    canvas.drawRightString(A4[0] - doc.rightMargin, 8 * mm, f"Page {doc.page}")
    canvas.restoreState()


def generate_survey_pdf(
    survey: SurveyRecord,
    *,
    preview_path: Path | None,
    crop_path: Path | None,
    xai_path: Path | None = None,
) -> bytes:
    """Render an immutable PDF report from saved survey evidence (no inference rerun)."""
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title=f"ReefGuard AI Survey {survey.id}",
        author="ReefGuard AI (AGPL-3.0 Experimental Prototype)",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "RGTitle",
        parent=styles["Heading1"],
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#102D43"),
        spaceAfter=4,
    )
    h2_style = ParagraphStyle(
        "RGH2",
        parent=styles["Heading2"],
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#087F83"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "RGBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#172D3B"),
    )
    muted_style = ParagraphStyle(
        "RGMuted",
        parent=styles["Normal"],
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#526879"),
    )
    warn_style = ParagraphStyle(
        "RGWarn",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#A65B13"),
    )

    story: list[object] = []

    # 1. Header & Experimental Disclaimer
    story.append(Paragraph("ReefGuard AI — Survey Decision-Support Report", title_style))
    story.append(
        Paragraph(
            "Experimental Semester I marine decision-support prototype (AGPL-3.0). "
            "Not an official NOAA/DOC communication or validated ecological diagnosis.",
            muted_style,
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("What this report says", h2_style))
    summary_rows = [
        [Paragraph(f"<b>{_safe(label)}</b>", muted_style), Paragraph(_safe(text), body_style)]
        for label, text in _plain_language_summary(survey)
    ]
    summary_tbl = Table(summary_rows, colWidths=[39 * mm, 137 * mm])
    summary_tbl.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DCE5EB")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F4F7FA")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(summary_tbl)
    story.append(Spacer(1, 5))
    story.append(
        Paragraph(
            "Model scores are not probabilities. This report is not an ecological diagnosis.",
            warn_style,
        )
    )

    # 2. Survey Metadata Table
    origin = survey.image_origin
    origin_desc = "User-provided" if origin.provenance == "known" else "Not provided"
    if origin.label:
        origin_desc += f" ({_safe(origin.label)})"
    if origin.captured_on:
        origin_desc += f" · captured {_safe(origin.captured_on.isoformat())}"
    if origin.lat is not None and origin.lon is not None:
        origin_desc += f" · ({origin.lat:.4f}, {origin.lon:.4f})"

    meta_rows = [
        [Paragraph("<b>Survey ID</b>", muted_style), Paragraph(_safe(survey.id), body_style)],
        [Paragraph("<b>Created (UTC)</b>", muted_style), Paragraph(_safe(survey.created_at.isoformat()), body_style)],
        [Paragraph("<b>Survey status</b>", muted_style), Paragraph(_safe({"complete": "Analysis complete", "partial": "Partly complete", "running": "In progress", "failed": "Analysis failed"}.get(survey.status, survey.status)), body_style)],
        [
            Paragraph("<b>Image and NOAA relationship</b>", muted_style),
            Paragraph(_safe("Matched for observational context" if survey.pairing_status == "paired" else "Not matched; shown as separate context"), body_style),
        ],
        [Paragraph("<b>Image location source</b>", muted_style), Paragraph(origin_desc, body_style)],
        [Paragraph("<b>NOAA region</b>", muted_style), Paragraph(_safe(survey.environment_region_id or "None selected"), body_style)],
        [Paragraph("<b>NOAA date selection</b>", muted_style), Paragraph(_safe(survey.environment_as_of.isoformat() if survey.environment_as_of else "Most recent cached observation"), body_style)],
    ]
    if survey.legacy_rule_warning:
        meta_rows.append(
            [Paragraph("<b>Legacy Warning</b>", warn_style), Paragraph(_safe(survey.legacy_rule_warning), warn_style)]
        )
    meta_tbl = Table(meta_rows, colWidths=[40 * mm, 136 * mm])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DCE5EB")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F4F7FA")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(meta_tbl)
    # 3. Visual Artifacts & ROI
    photo_block: list[object] = [
        Paragraph("Detailed record", h2_style),
        Paragraph(
            "The following sections preserve the image, model and NOAA values used for this report.",
            muted_style,
        ),
        Paragraph("Photo and selected crop", h2_style),
    ]
    roi = survey.health.roi if survey.health else None
    roi_text = (
        f"Normalized ROI: x={roi.x:.4f}, y={roi.y:.4f}, w={roi.w:.4f}, h={roi.h:.4f} "
        f"(method={_safe(survey.health.roi_method)})"
        if roi
        else "ROI metadata unavailable"
    )
    photo_block.append(
        Paragraph(
            f"Image size: {survey.image.width} × {survey.image.height} pixels · "
            f"Original SHA-256: <font face='Courier'>{_safe(survey.image.original_sha256[:24])}…</font><br/>"
            f"{roi_text}",
            body_style,
        )
    )
    photo_block.append(Spacer(1, 4))

    preview_rl = _build_rl_thumbnail(preview_path, 76 * mm, 54 * mm) if preview_path else None
    crop_rl = _build_rl_thumbnail(crop_path, 54 * mm, 54 * mm) if crop_path else None
    if preview_rl or crop_rl:
        img_tbl = Table(
            [
                [
                    Paragraph("<b>Oriented Upload (EXIF-stripped)</b>", muted_style),
                    Paragraph("<b>Evaluated Hard-Coral Crop</b>", muted_style),
                ],
                [
                    preview_rl if preview_rl else Paragraph("Preview unavailable", muted_style),
                    crop_rl if crop_rl else Paragraph("Crop unavailable", muted_style),
                ],
            ],
            colWidths=[92 * mm, 84 * mm],
        )
        img_tbl.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DCE5EB")),
                    ("ALIGN", (0, 1), (-1, 1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        photo_block.append(img_tbl)
    story.append(KeepTogether(photo_block))

    # 4. Visual Health Classification (M1)
    story.append(Paragraph("Image-model result", h2_style))
    if survey.health is not None:
        h = survey.health
        scores_str = ", ".join(
            f"{_safe(k)}: {v:.1%}" for k, v in (h.scores or {}).items()
        ) or "—"
        latency_str = f"{h.elapsed_ms:.1f} ms" if h.elapsed_ms is not None else "—"
        health_rows = [
            [Paragraph("<b>Model result</b>", muted_style), Paragraph(f"{_safe(h.display_label)} ({_safe(h.raw_label)})", body_style)],
            [Paragraph("<b>Model scores (not probabilities)</b>", muted_style), Paragraph(scores_str, body_style)],
            [Paragraph("<b>Review guidance</b>", muted_style), Paragraph((f"Review suggested: below the {h.threshold:.0%} model threshold." if h.review_required else f"No low-score review flag (threshold {h.threshold:.0%}); this is not expert verification."), body_style)],
            [Paragraph("<b>Model &amp; Revision</b>", muted_style), Paragraph(f"{_safe(h.model_id)} @ {_safe(h.revision)}", body_style)],
            [Paragraph("<b>Runtime / Latency</b>", muted_style), Paragraph(f"{_safe(h.runtime_version)} · device={_safe(h.device)} · {latency_str}", body_style)],
        ]
        htbl = Table(health_rows, colWidths=[40 * mm, 136 * mm])
        htbl.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DCE5EB")),
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F4F7FA")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(KeepTogether([htbl]))
        story.append(
            Paragraph(
                "In this model, CORAL is the non-bleached class and CORAL_BL is the bleached class. "
                "The labels apply only to the selected crop.",
                muted_style,
            )
        )
    else:
        story.append(Paragraph("Visual health result unavailable.", warn_style))

    story.append(Spacer(1, 3))
    story.append(
        Paragraph(
            "The model was designed for a crop that a user confirms is hard coral. It cannot identify "
            "species, diagnose disease, assess soft coral, or establish reef-wide health.",
            warn_style,
        )
    )

    # Optional S11 Segmentation Summary if attached (SegFormer and/or SAM2.1)
    if survey.segmentation:
        seg = survey.segmentation
        frac = seg.get("visibleHardCoralFraction")
        if not isinstance(frac, (int, float)):
            frac = seg.get("visibleSelectedFraction")
        frac_pct = f"{float(frac) * 100:.1f}%" if isinstance(frac, (int, float)) else "—"
        story.append(Paragraph("AI-selected image area (optional)", h2_style))
        method = seg.get("allowlistVersion") or seg.get("method") or "—"
        method_label = "SAM2 user-prompted mask" if method == "sam2_prompt" else str(method)
        seg_parts = [
            f"The AI-selected area covers <b>{_safe(frac_pct)}</b> of the visible image. "
            "This image mask is not a measurement of coral cover on the reef.",
            f"Method: {_safe(method_label)}; "
            f"model: {_safe(seg.get('modelId'))}@{_safe(str(seg.get('revision', ''))[:12])}",
        ]
        story.append(Paragraph(" · ".join(seg_parts), body_style))

        sam2_prompt = seg.get("sam2Prompt")
        if isinstance(sam2_prompt, dict):
            s2_frac = sam2_prompt.get("visibleSelectedFraction")
            s2_frac_pct = f"{float(s2_frac) * 100:.1f}%" if isinstance(s2_frac, (int, float)) else "—"
            story.append(
                Paragraph(
                    f"A second prompt-based mask selected {_safe(s2_frac_pct)} of the visible image. "
                    f"It is another image selection, not a coral-cover measurement. "
                    f"Model: {_safe(sam2_prompt.get('modelId'))}@{_safe(str(sam2_prompt.get('revision', ''))[:12])}.",
                    body_style,
                )
            )

    # Optional v0.3 OpenCV Preprocessing Summary
    if survey.preprocessing:
        prep = survey.preprocessing
        cfg = prep.get("config") or {}
        story.append(Paragraph("Image appearance adjustment (optional)", h2_style))
        story.append(
            Paragraph(
                f"Visual settings: white balance {_safe(cfg.get('whiteBalance'))}, "
                f"local contrast adjustment {'on' if cfg.get('claheEnabled') else 'off'}, "
                f"contrast {_safe(cfg.get('contrastAlpha'))}, noise reduction {_safe(cfg.get('denoiseMethod'))}. "
                "This adjusted copy was for visual inspection only; the classifier analyzed the original image.",
                body_style,
            )
        )

    # Optional v0.3 Morphology Taxonomy Summary
    if survey.taxonomy:
        tax = survey.taxonomy
        conf_val = tax.get("confidence")
        conf_str = f"{float(conf_val) * 100:.1f}%" if isinstance(conf_val, (int, float)) else "—"
        story.append(Paragraph("Coral growth-form estimate (optional)", h2_style))
        story.append(
            Paragraph(
                f"The model's best shape match was <b>{_safe(tax.get('displayLabel'))}</b> "
                f"(model score {_safe(conf_str)}; not calibrated certainty). This describes visible growth form, "
                "not species identity, and does not change the image-model result. "
                f"Model: {_safe(tax.get('modelId'))}.",
                body_style,
            )
        )

    # Optional v0.3 ViT Visual Explainability Summary
    if survey.xai:
        xai = survey.xai
        story.append(Paragraph("Why the image model responded this way (optional)", h2_style))
        grid_sz = xai.get("gridSize") or [14, 14]
        story.append(
            Paragraph(
                f"The highlight shows image areas that contributed more strongly to the model's "
                f"<b>{_safe(xai.get('targetClass'))}</b> output. It is a coarse {_safe(grid_sz[0])}×{_safe(grid_sz[1])} "
                "patch explanation, not a coral outline, proof, or explanation of ecological cause.",
                body_style,
            )
        )
        xai_rl = _build_rl_thumbnail(xai_path, 48 * mm, 48 * mm) if xai_path else None
        if xai_rl is not None:
            story.append(Spacer(1, 3))
            story.append(xai_rl)

    # Optional v0.3 Detection Summary (if attached)
    if survey.detection:
        det = survey.detection
        boxes = det.get("boxes") or []
        selected_box_id = det.get("selectedBoxId")
        story.append(Paragraph("Automatic coral-area suggestions (optional)", h2_style))
        story.append(
            Paragraph(
                f"The detector marked {len(boxes)} possible hard-coral area(s). These are suggestions "
                "for choosing a crop; a person still confirms the image area before analysis.",
                body_style,
            )
        )
        story.append(
            Paragraph(
                f"Detector model: {_safe(det.get('modelId'))}@{_safe(str(det.get('revision', ''))[:12])}. "
                f"Selected suggestion: {_safe(selected_box_id or 'None')}.",
                muted_style,
            )
        )

    # 5. Environmental Context (NOAA CRW)
    noaa_heading = Paragraph("Regional NOAA conditions", h2_style)
    c = survey.climate
    if c is None:
        story.append(KeepTogether([noaa_heading, Paragraph("No environmental region was selected for this survey.", muted_style)]))
    elif c.status == "unavailable" or c.latest is None:
        story.append(
            KeepTogether([noaa_heading, Paragraph(
                f"NOAA virtual station data for <b>{_safe(c.station_name)}</b> ({_safe(c.station_id)}) "
                f"was <b>unavailable</b> at analysis time. No synthetic fallback values were generated.",
                warn_style,
            )])
        )
    else:
        lt = c.latest
        marker_str = f"{c.marker.lat:.3f}, {c.marker.lon:.3f}" if c.marker else "—"
        env_rows = [
            [Paragraph("<b>NOAA station / map reference</b>", muted_style), Paragraph(f"{_safe(c.station_name)} · {marker_str}", body_style)],
            [Paragraph("<b>Observation date / data status</b>", muted_style), Paragraph(f"{_safe(c.observation_date)} · {_safe(c.status)}{ ' · delayed' if c.delayed else ''}", body_style)],
            [Paragraph("<b>Data retrieved (UTC)</b>", muted_style), Paragraph(_safe(c.fetched_at), body_style)],
            [
                Paragraph("<b>Satellite temperature reading</b>", muted_style),
                Paragraph(f"{lt.sst_c if lt.sst_c is not None else 'Not available'} °C "
                f"(daily min {lt.sst_min_c if lt.sst_min_c is not None else 'not available'}; "
                f"max {lt.sst_max_c if lt.sst_max_c is not None else 'not available'} °C)", body_style),
            ],
            [
                Paragraph("<b>Temperature vs baseline</b>", muted_style),
                Paragraph(f"{lt.anomaly_c if lt.anomaly_c is not None else 'Not available'} °C "
                "(positive means warmer than the product's baseline)", body_style),
            ],
            [
                Paragraph("<b>Accumulated heat-stress measure</b>", muted_style),
                Paragraph(f"{lt.dhw_c_weeks if lt.dhw_c_weeks is not None else 'Not available'} °C-weeks "
                "(heat accumulated over time)", body_style),
            ],
            [
                Paragraph("<b>NOAA HotSpot reading</b>", muted_style),
                Paragraph(f"{lt.hotspot_c if lt.hotspot_c is not None else 'Not available'} °C", body_style),
            ],
            [
                Paragraph("<b>NOAA alert category</b>", muted_style),
                Paragraph(f"{_safe(c.latest_alert_label or 'Not available')} (source code {_safe(lt.alert_code)})", body_style),
            ],
            [Paragraph("<b>Data source / checksum</b>", muted_style), Paragraph(f"{_safe(c.source_url)} · SHA-256 {_safe((c.raw_sha256 or '')[:20])}…", body_style)],
        ]
        etbl = Table(env_rows, colWidths=[38 * mm, 138 * mm])
        etbl.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DCE5EB")),
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F4F7FA")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(
            KeepTogether([
                noaa_heading,
                etbl,
                Spacer(1, 3),
                Paragraph(
                "How to read this: The station represents a roughly 5 km regional satellite area. "
                "It is not a thermometer at the photographed coral; the alert describes regional conditions, "
                "not the health of this individual patch.",
                muted_style,
                ),
            ])
        )

    # 6. Evidence Rules & Notes
    story.append(
        Paragraph(
            "Caveats and record notes",
            h2_style,
        )
    )
    story.append(
        Paragraph(
            f"Technical rule version: {_safe(survey.rule_version)}. The report keeps image scores and regional "
            "NOAA readings separate; it does not calculate a combined reef-health score.",
            muted_style,
        )
    )

    if survey.warnings:
        story.append(Spacer(1, 3))
        for w in survey.warnings:
            story.append(Paragraph(f"⚠ {_safe(w)}", warn_style))

    bounded_notes = (survey.notes or "").strip()[:2000]
    if bounded_notes:
        story.append(Spacer(1, 4))
        story.append(Paragraph(f"<b>Operator Notes:</b> {_safe(bounded_notes)}", body_style))

    doc.build(story, onFirstPage=_draw_report_footer, onLaterPages=_draw_report_footer)
    return buf.getvalue()
