"""Local pelvic registration report with embedded axial overlays."""

from base64 import b64encode
from html import escape
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import SimpleITK as sitk

from .evaluation import MOBILE, PELVIS


def _overlay(images, label, path):
    view = sitk.GetArrayViewFromImage
    valid = view(images["fov_mask"]) > 0
    ct = (view(images["ct_labels"]) == label) & valid
    cbct = (view(images["cbct_labels"]) == label) & valid
    counts = (ct | cbct).sum((1, 2))
    if not counts.any():
        return ""
    z = int(counts.argmax())
    raw = view(images["cbct_image"])[z].astype(float)
    low, high = np.percentile(raw[valid[z]], [1, 99])
    gray = np.clip((raw - low) * 255 / max(high - low, 1e-6), 0, 255).astype(np.uint8)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    for mask, color in [(ct, [0, 235, 255]), (cbct, [255, 175, 40])]:
        edge = sitk.BinaryContour(sitk.GetImageFromArray(mask[z].astype(np.uint8)))
        rgb[view(edge) > 0] = color
    sitk.WriteImage(sitk.GetImageFromArray(rgb, isVector=True), str(path))
    x, y, _ = images["cbct_image"].GetSpacing()
    ratio = gray.shape[1] * x / (gray.shape[0] * y)
    return f'<img alt="Axial slice {z}" style="aspect-ratio:{ratio}" src="data:image/png;base64,{b64encode(path.read_bytes()).decode()}">'


def _fmt(number):
    return "N/A" if number is None else f"{number:.3f}"


def write_report(folder, images, metrics, *, baseline=None, organs=None):
    """Write a portable HTML review and print scores. No imaging data leaves the machine."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "organ_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if baseline is not None:
        (folder / "rigid_metrics.json").write_text(
            json.dumps(baseline, indent=2) + "\n"
        )
    parts = [
        """<!doctype html><meta charset="utf-8"><title>Pelvic registration</title>
<style>body{font:16px system-ui;color:#17283b;max-width:980px;margin:3rem auto;padding:0 12px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:10px;text-align:right;border-bottom:1px solid #d6e0e6}th:first-child,td:first-child{text-align:left}
thead,tr.group{background:#edf4f7}img{width:100%;display:block}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}
figure{margin:0;background:#102234;color:white}figcaption{padding:10px}p{line-height:1.55}</style>
<h1>Pelvic registration</h1><p>Within the CBCT field of view, before air copying. Dice measures label overlap from 0 to 1. Automated agreement does not establish anatomical accuracy.</p>"""
    ]
    if organs is None:
        parts.append(
            "<p>IMPACT-Seg fine-3D has no separate rectum label. Colon is scored independently. Missing labels have no Dice score.</p>"
        )
    before = "<th>Rigid Dice</th>" if baseline is not None else ""
    parts.append(
        f"<table><thead><tr><th>Organ</th>{before}<th>Final Dice</th><th>Centroid mm</th><th>CT mL</th><th>CBCT mL</th></tr></thead>"
    )
    cards = []
    print(
        "Organ                    Rigid Dice   Final Dice"
        if baseline is not None
        else "Organ                    Final Dice"
    )
    with TemporaryDirectory() as tmp:
        for name, row in metrics.items():
            if organs is None and name in ("urinary_bladder", "femur_left"):
                group = "Mobile organs" if name in MOBILE else "Bone landmarks"
                columns = 6 if baseline is not None else 5
                parts.append(
                    f'<tr class="group"><th colspan="{columns}">{group}</th></tr>'
                )
            title = escape(name.replace("_", " ").capitalize())
            score = _fmt(row["dice"])
            rigid = _fmt(baseline[name]["dice"]) if baseline is not None else ""
            print(f"{name:25}" + (f"{rigid:13}" if rigid else "") + score)
            previous = f"<td>{rigid}</td>" if rigid else ""
            if "missing" in row:
                score += " (missing " + ", ".join(row["missing"]).upper() + ")"
            parts.append(
                f"<tr><td>{title}</td>{previous}<td>{score}</td><td>{_fmt(row['centroid_mm'])}</td><td>{row['ct_ml']:.1f}</td><td>{row['cbct_ml']:.1f}</td></tr>"
            )
            if organs is not None or name in MOBILE:
                img = _overlay(
                    images,
                    (PELVIS if organs is None else organs)[name],
                    Path(tmp) / "slice.png",
                )
                if img:
                    cards.append(
                        f"<figure>{img}<figcaption>{title} · Dice {score}</figcaption></figure>"
                    )
    parts.append("</table>")
    if cards:
        parts.append(
            '<h2>Final contours on CBCT</h2><p>Each panel shows the axial slice with the largest combined label area. <b style="color:#007e89">Cyan marks registered CT</b> and <b style="color:#aa5900">orange marks CBCT</b>. Orange covers coincident contours.</p><section>'
            + "".join(cards)
            + "</section>"
        )
    path = folder / "report.html"
    path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Registration report saved to {path}")
    return path
