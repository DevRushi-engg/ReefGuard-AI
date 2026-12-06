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

    # 2. Survey Metadata Table
    origin = survey.image_origin
    origin_desc = _safe(origin.provenance)
    if origin.label:
        origin_desc += f" ({_safe(origin.label)})"
    if origin.captured_on:
        origin_desc += f" · captured {_safe(origin.captured_on.isoformat())}"
    if origin.lat is not None and origin.lon is not None:
        origin_desc += f" · ({origin.lat:.4f}, {origin.lon:.4f})"

    meta_rows = [
        [Paragraph("<b>Survey ID</b>", muted_style), Paragraph(_safe(survey.id), body_style)],
        [Paragraph("<b>Created (UTC)</b>", muted_style), Paragraph(_safe(survey.created_at.isoformat()), body_style)],
        [Paragraph("<b>Survey Status</b>", muted_style), Paragraph(_safe(survey.status), body_style)],
        [
            Paragraph("<b>Pairing &amp; Geo/Temporal</b>", muted_style),
            Paragraph(
                f"pairing={_safe(survey.pairing_status)} (confirmed={_safe(survey.pairing_confirmed)}) · "
                f"geo={_safe(survey.geographical_match)} · temporal={_safe(survey.temporal_context)}",
                body_style,
            ),
        ],
        [Paragraph("<b>Image Origin</b>", muted_style), Paragraph(origin_desc, body_style)],
        [Paragraph("<b>Env Region</b>", muted_style), Paragraph(_safe(survey.environment_region_id or "None selected"), body_style)],
        [Paragraph("<b>Env As-Of</b>", muted_style), Paragraph(_safe(survey.environment_as_of.isoformat() if survey.environment_as_of else "Latest cached"), body_style)],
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
    story.append(Paragraph("1. Confirmed Image & ROI Crop", h2_style))
    roi = survey.health.roi if survey.health else None
    roi_text = (
        f"Normalized ROI: x={roi.x:.4f}, y={roi.y:.4f}, w={roi.w:.4f}, h={roi.h:.4f} "
        f"(method={_safe(survey.health.roi_method)})"
        if roi
        else "ROI metadata unavailable"
    )
    story.append(
        Paragraph(
            f"Oriented Dimensions: {survey.image.width} × {survey.image.height} px · "
            f"Original SHA-256: <font face='Courier'>{_safe(survey.image.original_sha256[:24])}…</font><br/>"
            f"{roi_text}",
            body_style,
        )
    )
    story.append(Spacer(1, 4))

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
        story.append(img_tbl)

    # 4. Visual Health Classification (M1)
    story.append(Paragraph("2. Hard-Coral Health Classification (M1 ViT)", h2_style))
    if survey.health is not None:
        h = survey.health
        scores_str = ", ".join(
            f"{_safe(k)}: {v:.4f}" for k, v in (h.scores or {}).items()
        ) or "—"
        latency_str = f"{h.elapsed_ms:.1f} ms" if h.elapsed_ms is not None else "—"
        health_rows = [
            [Paragraph("<b>Predicted Class</b>", muted_style), Paragraph(f"{_safe(h.display_label)} ({_safe(h.raw_label)})", body_style)],
            [Paragraph("<b>Softmax Scores</b>", muted_style), Paragraph(scores_str, body_style)],
            [Paragraph("<b>Review Status</b>", muted_style), Paragraph(f"reviewRequired={_safe(h.review_required)} (threshold={h.threshold:.2f})", body_style)],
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
    else:
        story.append(Paragraph("Visual health result unavailable.", warn_style))

    story.append(Spacer(1, 3))
    story.append(
        Paragraph(
            "Caveat: Softmax is not calibrated ecological certainty. Model supports user-confirmed "
            "hard-coral patches only (no species, disease, or soft-coral claims).",
            warn_style,
        )
    )

    # Optional S11 Segmentation Summary if attached (SegFormer and/or SAM2.1)
    if survey.segmentation:
        seg = survey.segmentation
        frac = seg.get("visibleHardCoralFraction")
        if not isinstance(frac, (int, float)):
            frac = seg.get("visibleSelectedFraction")
        frac_pct = f"{float(frac) * 100:.2f}%" if isinstance(frac, (int, float)) else "—"
        story.append(Paragraph("Optional Segmentation Context", h2_style))
        seg_parts = [
            f"Visible Hard-Coral / Selected Pixel Fraction: <b>{_safe(frac_pct)}</b> "
            f"(visible image pixels only, not true reef cover)",
            f"Allowlist/Method: {_safe(seg.get('allowlistVersion') or seg.get('method') or '—')}",
            f"Model: {_safe(seg.get('modelId'))}@{_safe(str(seg.get('revision', ''))[:12])}",
        ]
        if seg.get("segmentationId"):
            seg_parts.append(f"ID: {_safe(seg.get('segmentationId'))}")
        if seg.get("method") == "sam2_prompt":
            if isinstance(seg.get("predictedIou"), (int, float)):
                seg_parts.append(f"Predicted IoU: {float(seg['predictedIou']):.3f}")
            prompt = seg.get("prompt") if isinstance(seg.get("prompt"), dict) else {}
            pts = prompt.get("points") if isinstance(prompt.get("points"), list) else []
            pbox = prompt.get("box") if isinstance(prompt.get("box"), dict) else None
            box_str = (
                f"x={float(pbox['x']):.4f}, y={float(pbox['y']):.4f}, "
                f"w={float(pbox['w']):.4f}, h={float(pbox['h']):.4f}"
                if pbox and all(isinstance(pbox.get(k), (int, float)) for k in ("x", "y", "w", "h"))
                else "none"
            )
            seg_parts.append(f"Prompt: {len(pts)} pt(s), box={_safe(box_str)}")
        story.append(Paragraph(" · ".join(seg_parts), body_style))

        sam2_prompt = seg.get("sam2Prompt")
        if isinstance(sam2_prompt, dict):
            s2_frac = sam2_prompt.get("visibleSelectedFraction")
            s2_frac_pct = f"{float(s2_frac) * 100:.2f}%" if isinstance(s2_frac, (int, float)) else "—"
            s2_parts = [
                f"<b>SAM2.1 Prompt Refinement:</b> Selected Fraction: <b>{_safe(s2_frac_pct)}</b>",
                f"Model: {_safe(sam2_prompt.get('modelId'))}@{_safe(str(sam2_prompt.get('revision', ''))[:12])}",
            ]
            if sam2_prompt.get("segmentationId"):
                s2_parts.append(f"ID: {_safe(sam2_prompt.get('segmentationId'))}")
            if isinstance(sam2_prompt.get("predictedIou"), (int, float)):
                s2_parts.append(f"Predicted IoU: {float(sam2_prompt['predictedIou']):.3f}")
            s2_prompt_obj = sam2_prompt.get("prompt") if isinstance(sam2_prompt.get("prompt"), dict) else {}
            s2_pts = s2_prompt_obj.get("points") if isinstance(s2_prompt_obj.get("points"), list) else []
            s2_box = s2_prompt_obj.get("box") if isinstance(s2_prompt_obj.get("box"), dict) else None
            s2_box_str = (
                f"x={float(s2_box['x']):.4f}, y={float(s2_box['y']):.4f}, "
                f"w={float(s2_box['w']):.4f}, h={float(s2_box['h']):.4f}"
                if s2_box and all(isinstance(s2_box.get(k), (int, float)) for k in ("x", "y", "w", "h"))
                else "none"
            )
            s2_parts.append(f"Prompt: {len(s2_pts)} pt(s), box={_safe(s2_box_str)}")
            story.append(Paragraph(" · ".join(s2_parts), body_style))

    # Optional v0.3 OpenCV Preprocessing Summary
    if survey.preprocessing:
        prep = survey.preprocessing
        cfg = prep.get("config") or {}
        story.append(Paragraph("Optional OpenCV Visual Preprocessing (v0.3)", h2_style))
        story.append(
            Paragraph(
                f"Preprocess ID: {_safe(prep.get('preprocessId'))} · "
                f"WB={_safe(cfg.get('whiteBalance'))} · CLAHE={_safe(cfg.get('claheEnabled'))} · "
                f"Contrast={_safe(cfg.get('contrastAlpha'))} · Denoise={_safe(cfg.get('denoiseMethod'))} · "
                f"<b>appliedToClassifier={_safe(prep.get('appliedToClassifier', False))}</b> "
                "(original EXIF-stripped RGB was classified by M1).",
                body_style,
            )
        )

    # Optional v0.3 Morphology Taxonomy Summary
    if survey.taxonomy:
        tax = survey.taxonomy
        conf_val = tax.get("confidence")
        conf_str = f"{float(conf_val) * 100:.1f}%" if isinstance(conf_val, (int, float)) else "—"
        story.append(Paragraph("Optional Coral Morphology Taxonomy (v0.3)", h2_style))
        story.append(
            Paragraph(
                f"Level: {_safe(tax.get('level'))} · Prediction: <b>{_safe(tax.get('displayLabel'))}</b> "
                f"({_safe(tax.get('predictedClass'))}, confidence={_safe(conf_str)}, "
                f"reviewRequired={_safe(tax.get('reviewRequired'))}) · "
                f"Model: {_safe(tax.get('modelId'))}. "
                "Independent morphology estimate only; does not claim species identity or override M1 health.",
                body_style,
            )
        )

    # Optional v0.3 ViT Visual Explainability Summary
    if survey.xai:
        xai = survey.xai
        story.append(Paragraph("Optional ViT Visual Explainability (v0.3)", h2_style))
        grid_sz = xai.get("gridSize") or [14, 14]
        story.append(
            Paragraph(
                f"Method: {_safe(xai.get('method'))} · Target Class: <b>{_safe(xai.get('targetClass'))}</b> · "
                f"Patch Grid: {_safe(grid_sz[0])}×{_safe(grid_sz[1])} · "
                f"Peak Patch: {_safe(xai.get('peakPatch'))}",
                body_style,
            )
        )
        xai_rl = _build_rl_thumbnail(xai_path, 48 * mm, 48 * mm) if xai_path else None
        if xai_rl is not None:
            story.append(Spacer(1, 3))
            story.append(xai_rl)
        story.append(
            Paragraph(
                _safe(
                    xai.get("disclaimer")
                    or "ViT patch attribution highlights classifier attention/gradient regions and is NOT a pixel-level semantic segmentation mask."
                ),
                muted_style,
            )
        )

    # Optional v0.3 Detection Summary (if attached)
    if survey.detection:
        det = survey.detection
        boxes = det.get("boxes") or []
        selected_box_id = det.get("selectedBoxId")
        matched_box = next(
            (b for b in boxes if isinstance(b, dict) and b.get("id") == selected_box_id),
            None,
        )
        conf_th = det.get("confidenceThreshold")
        conf_th_str = f"{float(conf_th):.2f}" if isinstance(conf_th, (int, float)) else "—"
        story.append(Paragraph("Optional Coral Detection Metadata (v0.3)", h2_style))
        det_parts = [
            f"Detection ID: {_safe(det.get('detectionId'))}",
            f"Model: {_safe(det.get('modelId'))}@{_safe(str(det.get('revision', ''))[:12])}",
            f"Threshold: {_safe(conf_th_str)}",
            f"Candidate Boxes: {_safe(len(boxes))}",
            f"Selected Box: {_safe(selected_box_id or 'None')}",
        ]
        if matched_box is not None and all(
            isinstance(matched_box.get(k), (int, float)) for k in ("x", "y", "w", "h")
        ):
            m_conf = matched_box.get("confidence")
            m_conf_str = f"{float(m_conf):.3f}" if isinstance(m_conf, (int, float)) else "—"
            det_parts.append(
                f"Selected Box Detail: {_safe(matched_box.get('label'))} "
                f"(conf={_safe(m_conf_str)}, x={float(matched_box['x']):.4f}, "
                f"y={float(matched_box['y']):.4f}, w={float(matched_box['w']):.4f}, h={float(matched_box['h']):.4f})"
            )
        story.append(Paragraph(" · ".join(det_parts), body_style))

    # 5. Environmental Context (NOAA CRW)
    story.append(Paragraph("3. Regional Environmental Context (NOAA CRW Virtual Station)", h2_style))
    c = survey.climate
    if c is None:
        story.append(Paragraph("No environmental region selected for this survey.", muted_style))
    elif c.status == "unavailable" or c.latest is None:
        story.append(
            Paragraph(
                f"NOAA virtual station data for <b>{_safe(c.station_name)}</b> ({_safe(c.station_id)}) "
                f"was <b>unavailable</b> at analysis time. No synthetic fallback values were generated.",
                warn_style,
            )
        )
    else:
        lt = c.latest
        marker_str = f"{c.marker.lat:.3f}, {c.marker.lon:.3f}" if c.marker else "—"
        env_rows = [
            ["Station / Marker", f"{_safe(c.station_name)} ({_safe(c.station_id)}) · {marker_str}"],
            ["Cache Status / Obs Date", f"status={_safe(c.status)} · delayed={_safe(c.delayed)} · observationDate={_safe(c.observation_date)}"],
            ["Fetched At (UTC)", _safe(c.fetched_at)],
            [
                "SST / Anomaly / HotSpot",
                f"SST={lt.sst_c if lt.sst_c is not None else 'null'} °C "
                f"(min {lt.sst_min_c if lt.sst_min_c is not None else 'null'}, "
                f"max {lt.sst_max_c if lt.sst_max_c is not None else 'null'}) · "
                f"SSTA={lt.anomaly_c if lt.anomaly_c is not None else 'null'} °C · "
                f"HS={lt.hotspot_c if lt.hotspot_c is not None else 'null'} °C",
            ],
            [
                "DHW & BAA Alert",
                f"DHW={lt.dhw_c_weeks if lt.dhw_c_weeks is not None else 'null'} °C-weeks · "
                f"Alert={_safe(c.latest_alert_label)} (code={_safe(lt.alert_code)})",
            ],
            ["Source URL & SHA-256", f"{_safe(c.source_url)} · sha256={_safe((c.raw_sha256 or '')[:20])}…"],
        ]
        etbl = Table(env_rows, colWidths=[38 * mm, 138 * mm])
        etbl.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DCE5EB")),
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F4F7FA")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(etbl)
        story.append(Spacer(1, 3))
        story.append(
            Paragraph(
                "Note: NOAA Virtual Stations reflect 5 km regional satellite polygons, not in-situ colony temperatures.",
                muted_style,
            )
        )

    # 6. Evidence Rules & Notes
    story.append(
        Paragraph(
            f"4. Evidence Synthesis & Notes (Rule Version: {_safe(survey.rule_version)})",
            h2_style,
        )
    )
    for rec in survey.recommendations:
        ev = ", ".join(_safe(e) for e in rec.evidence)
        story.append(
            Paragraph(
                f"• <b>[{_safe(rec.rule_id)}]</b> {_safe(rec.text)}<br/>"
                f"<font size='7.5' color='#526879'>Evidence: {ev}</font>",
                body_style,
            )
        )
        story.append(Spacer(1, 2))

    if survey.warnings:
        story.append(Spacer(1, 3))
        for w in survey.warnings:
            story.append(Paragraph(f"⚠ {_safe(w)}", warn_style))

    bounded_notes = (survey.notes or "").strip()[:2000]
    if bounded_notes:
        story.append(Spacer(1, 4))
        story.append(Paragraph(f"<b>Operator Notes:</b> {_safe(bounded_notes)}", body_style))

    # 7. Provenance & AGPL-3.0 Footer
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "<b>Provenance & Licensing:</b> ReefGuard AI application source is licensed under GNU AGPL-3.0 "
            "(Corresponding Source available alongside repository LICENSE and NOTICE). "
            "M1 weights: NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1 (AGPL-3.0, NOAA PIFSC ESD). "
            "Environmental series: NOAA Coral Reef Watch v3.1 Virtual Stations.",
            muted_style,
        )
    )

    doc.build(story)
    return buf.getvalue()
