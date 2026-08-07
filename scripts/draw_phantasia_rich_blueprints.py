#!/usr/bin/env python3
"""Generate rich SVG blueprint figures for the Ekphrasis paper.

These are deterministic, editable drawing drafts designed to mimic the
visual grammar of benchmark papers such as DFBench and UniREditBench:
taxonomy wheels, mosaics, qualitative rows, method engines, dashboards,
failure atlases, and grounding funnels.
"""

from __future__ import annotations

import math
from pathlib import Path
from xml.sax.saxutils import escape


OUT_DIR = Path("outputs/phantasia_rich_benchmark_blueprints")
W, H = 1800, 1050

NAVY = "#17375E"
TEAL = "#148F8B"
AMBER = "#E6A000"
CORAL = "#E85B47"
PURPLE = "#7251A5"
BLUE = "#2D72B8"
GREEN = "#5AA469"
GRAY = "#6B7280"
LIGHT = "#F7F9FC"
INK = "#111827"


def clamp_text(s: str) -> str:
    return escape(s)


class SVG:
    def __init__(self, title: str):
        self.title = title
        self.parts: list[str] = []
        self.defs = [
            '<filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">'
            '<feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#000000" flood-opacity="0.14"/>'
            "</filter>",
            '<marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{NAVY}"/></marker>',
            '<marker id="arrow-coral" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{CORAL}"/></marker>',
        ]

    def add(self, s: str) -> None:
        self.parts.append(s)

    def rect(self, x, y, w, h, fill="white", stroke="#D1D5DB", sw=2, rx=12, filt=False, opacity=1):
        f = ' filter="url(#shadow)"' if filt else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"{f}/>'
        )

    def line(self, x1, y1, x2, y2, stroke=NAVY, sw=3, dash=None, arrow=False, coral=False):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = ' marker-end="url(#arrow-coral)"' if coral else (' marker-end="url(#arrow)"' if arrow else "")
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"{d}{m}/>'
        )

    def path(self, d, fill="none", stroke=NAVY, sw=2, opacity=1, dash=None):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"{ds}/>'
        )

    def circle(self, cx, cy, r, fill="white", stroke=NAVY, sw=2, opacity=1):
        self.add(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"/>'
        )

    def text(self, x, y, text, size=26, weight=500, fill=INK, anchor="start", italic=False):
        style = "italic" if italic else "normal"
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{size}" font-weight="{weight}" font-style="{style}" fill="{fill}" '
            f'text-anchor="{anchor}">{clamp_text(text)}</text>'
        )

    def title_text(self, text):
        self.text(W / 2, 58, text, size=42, weight=800, fill=NAVY, anchor="middle")

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        body = "\n".join(self.parts)
        defs = "\n".join(self.defs)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
            f"<defs>{defs}</defs>"
            f'<rect width="{W}" height="{H}" fill="white"/>'
            f"{body}</svg>\n"
        )
        path.write_text(svg, encoding="utf-8")


def polar(cx, cy, r, deg):
    a = math.radians(deg)
    return cx + r * math.cos(a), cy + r * math.sin(a)


def annular(svg: SVG, cx, cy, r0, r1, a0, a1, fill, stroke="white"):
    x1, y1 = polar(cx, cy, r1, a0)
    x2, y2 = polar(cx, cy, r1, a1)
    x3, y3 = polar(cx, cy, r0, a1)
    x4, y4 = polar(cx, cy, r0, a0)
    large = 1 if abs(a1 - a0) > 180 else 0
    d = (
        f"M {x1:.1f} {y1:.1f} A {r1:.1f} {r1:.1f} 0 {large} 1 {x2:.1f} {y2:.1f} "
        f"L {x3:.1f} {y3:.1f} A {r0:.1f} {r0:.1f} 0 {large} 0 {x4:.1f} {y4:.1f} Z"
    )
    svg.path(d, fill=fill, stroke=stroke, sw=3)


def label_box(svg: SVG, x, y, w, h, label, color=NAVY, fill="white", size=22):
    svg.rect(x, y, w, h, fill=fill, stroke=color, sw=2, rx=10)
    svg.text(x + w / 2, y + h / 2 + 8, label, size=size, weight=700, fill=color, anchor="middle")


def mini_thumb(svg: SVG, x, y, w, h, theme="landscape", label=None):
    svg.rect(x, y, w, h, fill="#EEF6FF", stroke="#CBD5E1", sw=1.5, rx=8)
    if theme == "landscape":
        svg.path(f"M{x+10} {y+h-18} L{x+w*0.38} {y+h*0.48} L{x+w*0.58} {y+h-18} Z", fill="#8DB5D8", stroke=NAVY, sw=1.5)
        svg.path(f"M{x+w*0.42} {y+h-18} L{x+w*0.72} {y+h*0.35} L{x+w-10} {y+h-18} Z", fill="#C5DDF0", stroke=NAVY, sw=1.5)
        svg.circle(x + w * 0.75, y + h * 0.24, min(w, h) * 0.08, fill="#FFD166", stroke=AMBER, sw=1)
    elif theme == "fusion":
        svg.circle(x + w * 0.38, y + h * 0.50, min(w, h) * 0.22, fill="#9AD7D3", stroke=TEAL, sw=2, opacity=0.9)
        svg.circle(x + w * 0.58, y + h * 0.50, min(w, h) * 0.22, fill="#F7C76A", stroke=AMBER, sw=2, opacity=0.9)
        svg.line(x + 12, y + h - 14, x + w - 12, y + 14, stroke=PURPLE, sw=2, dash="5 5")
    elif theme == "poster":
        svg.rect(x + w * 0.25, y + h * 0.12, w * 0.48, h * 0.74, fill="#F7FFF7", stroke=GREEN, sw=2, rx=4)
        svg.text(x + w * 0.49, y + h * 0.38, "POSTER", size=14, weight=800, fill=GREEN, anchor="middle")
        svg.circle(x + w * 0.50, y + h * 0.58, min(w, h) * 0.12, fill="#A7F3D0", stroke=GREEN, sw=1)
    elif theme == "graph":
        pts = [(x+w*.25,y+h*.3),(x+w*.45,y+h*.2),(x+w*.7,y+h*.35),(x+w*.55,y+h*.65),(x+w*.3,y+h*.7)]
        for a,b in zip(pts, pts[1:]+pts[:1]):
            svg.line(a[0],a[1],b[0],b[1],stroke="#94A3B8",sw=2)
        for i,p in enumerate(pts):
            svg.circle(p[0],p[1],min(w,h)*.055,fill=[TEAL,AMBER,CORAL,PURPLE,BLUE][i],stroke="white",sw=2)
    else:
        svg.circle(x+w/2, y+h/2, min(w,h)*.25, fill="#E5E7EB", stroke=NAVY, sw=2)
    if label:
        svg.text(x + w / 2, y + h + 20, label, size=16, weight=700, fill=GRAY, anchor="middle")


def draw_radar(svg: SVG, cx, cy, r, labels, polys):
    n = len(labels)
    for rr in [0.33, 0.66, 1.0]:
        pts = [polar(cx, cy, r * rr, -90 + i * 360 / n) for i in range(n)]
        d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"
        svg.path(d, fill="none", stroke="#CBD5E1", sw=1.5)
    for i, lab in enumerate(labels):
        x, y = polar(cx, cy, r + 30, -90 + i * 360 / n)
        svg.line(cx, cy, *polar(cx, cy, r, -90 + i * 360 / n), stroke="#CBD5E1", sw=1)
        svg.text(x, y + 5, lab, size=16, weight=700, fill=INK, anchor="middle")
    for vals, color, opacity in polys:
        pts = [polar(cx, cy, r * vals[i], -90 + i * 360 / n) for i in range(n)]
        d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"
        svg.path(d, fill=color, stroke=color, sw=3, opacity=opacity)


def fig1():
    svg = SVG("fig1")
    svg.title_text("Ekphrasis: Visual Creative Ideation Before Image Generation")
    # Taxonomy wheel
    cx, cy = 330, 430
    sectors = [
        ("Abstraction", NAVY, -150, -60),
        ("Combination", TEAL, -60, 30),
        ("Transformation", AMBER, 30, 120),
        ("Adaptation", PURPLE, 120, 210),
    ]
    for label, color, a0, a1 in sectors:
        annular(svg, cx, cy, 150, 260, a0, a1, color + "33")
        tx, ty = polar(cx, cy, 215, (a0 + a1) / 2)
        svg.text(tx, ty, label, size=20, weight=800, fill=color, anchor="middle")
    for label, color, a0, a1 in [("Useful", BLUE, -150, -30), ("Expressive", AMBER, -30, 90), ("Novel", CORAL, 90, 210)]:
        annular(svg, cx, cy, 78, 145, a0, a1, color + "44")
        tx, ty = polar(cx, cy, 112, (a0 + a1) / 2)
        svg.text(tx, ty, label, size=19, weight=800, fill=color, anchor="middle")
    svg.circle(cx, cy, 72, fill="white", stroke=NAVY, sw=4)
    svg.text(cx, cy - 8, "Ekphrasis", size=24, weight=900, fill=NAVY, anchor="middle")
    svg.text(cx, cy + 24, "VCI", size=20, weight=800, fill=TEAL, anchor="middle")
    svg.text(330, 715, "taxonomy wheel", size=20, weight=700, fill=GRAY, anchor="middle")

    # Qualitative cases
    svg.text(920, 128, "Representative visual-ideation cases", size=28, weight=850, fill=NAVY, anchor="middle")
    for row, (case, theme) in enumerate([("Abstraction case", "landscape"), ("Combination case", "fusion")]):
        y = 180 + row * 255
        svg.rect(640, y, 1030, 220, fill="#FFFFFF", stroke="#CBD5E1", sw=2, rx=18, filt=True)
        svg.text(665, y + 35, case, size=24, weight=850, fill=[BLUE, TEAL][row])
        xs = [690, 925, 1160, 1395]
        labels = ["Brief", "Text Plan", "Render", "Preference"]
        for i, (x, lab) in enumerate(zip(xs, labels)):
            label_box(svg, x, y + 62, 165, 34, lab, color=[NAVY, TEAL, AMBER, CORAL][i], size=17)
            if lab == "Brief":
                svg.rect(x, y + 110, 165, 70, fill="#F8FAFC", stroke="#CBD5E1", sw=1.5, rx=8)
                svg.text(x + 82, y + 140, "visual brief", size=16, weight=700, fill=GRAY, anchor="middle")
            elif lab == "Text Plan":
                svg.rect(x, y + 110, 165, 70, fill="#FFFBEB", stroke="#FCD34D", sw=1.5, rx=8)
                svg.text(x + 82, y + 137, "Core Idea", size=16, weight=700, fill=AMBER, anchor="middle")
                svg.line(x + 30, y + 154, x + 135, y + 154, stroke="#CBD5E1", sw=3)
            elif lab == "Render":
                mini_thumb(svg, x, y + 104, 165, 82, theme=theme)
            else:
                svg.circle(x + 82, y + 148, 42, fill="#ECFDF5", stroke=GREEN, sw=3)
                svg.text(x + 82, y + 157, "win", size=22, weight=900, fill=GREEN, anchor="middle")
            if i < 3:
                svg.line(x + 176, y + 145, x + 220, y + 145, stroke=NAVY, sw=3, arrow=True)

    # Mini benchmark map
    svg.rect(110, 810, 1580, 170, fill="#F8FAFC", stroke=NAVY, sw=2, rx=18)
    svg.text(150, 848, "Construct gap map", size=22, weight=850, fill=NAVY)
    mx, my, mw, mh = 520, 835, 720, 120
    svg.line(mx, my + mh/2, mx + mw, my + mh/2, stroke="#94A3B8", sw=2, arrow=True)
    svg.line(mx + mw/2, my + mh, mx + mw/2, my, stroke="#94A3B8", sw=2, arrow=True)
    svg.text(mx + mw - 20, my + mh/2 - 8, "Ideation", size=16, weight=700, fill=GRAY, anchor="end")
    svg.text(mx + mw/2 + 12, my + 18, "Visual target", size=16, weight=700, fill=GRAY)
    for x, y, lab in [
        (mx+100, my+88, "Verbal artifact"),
        (mx+100, my+35, "Image artifact"),
        (mx+540, my+88, "General ideation"),
        (mx+540, my+35, "Ekphrasis"),
    ]:
        color = CORAL if lab == "Ekphrasis" else "#E5E7EB"
        stroke = CORAL if lab == "Ekphrasis" else "#CBD5E1"
        svg.rect(x-85, y-22, 170, 44, fill=color if lab=="Ekphrasis" else "white", stroke=stroke, sw=2, rx=10)
        svg.text(x, y+7, lab, size=16, weight=800, fill="white" if lab=="Ekphrasis" else GRAY, anchor="middle")
    svg.text(1450, 885, "visual ideation before pixels", size=24, weight=850, fill=CORAL, anchor="middle")
    return svg


def fig2():
    svg = SVG("fig2")
    svg.title_text("Ekphrasis Task Suite Atlas")
    cx, cy = 900, 455
    families = [
        ("Abstraction", "120", NAVY, -130, -22),
        ("Combination", "90", TEAL, -22, 59),
        ("Transformation", "90", AMBER, 59, 140),
        ("Adaptation", "100", PURPLE, 140, 230),
    ]
    for fam, count, color, a0, a1 in families:
        annular(svg, cx, cy, 125, 265, a0, a1, color + "55")
        tx, ty = polar(cx, cy, 205, (a0 + a1) / 2)
        svg.text(tx, ty - 8, fam, size=22, weight=850, fill=color, anchor="middle")
        svg.text(tx, ty + 22, count, size=26, weight=900, fill=color, anchor="middle")
        # subtype outer ticks
        steps = 5 if fam != "Abstraction" else 6
        for k in range(steps):
            ang = a0 + (k + .5) * (a1 - a0) / steps
            x1, y1 = polar(cx, cy, 282, ang)
            x2, y2 = polar(cx, cy, 318, ang)
            svg.line(x1, y1, x2, y2, stroke=color, sw=3)
    svg.circle(cx, cy, 110, fill="white", stroke=NAVY, sw=4)
    svg.text(cx, cy - 8, "400", size=42, weight=900, fill=NAVY, anchor="middle")
    svg.text(cx, cy + 30, "Briefs", size=26, weight=800, fill=TEAL, anchor="middle")
    svg.text(cx, cy + 365, "radial task universe + outer examples", size=20, weight=700, fill=GRAY, anchor="middle")
    # outer example cards
    cards = [
        (80, 165, "Abstraction", "abstract concept", "concrete carrier", "landscape", NAVY),
        (1280, 165, "Combination", "two concepts", "fused entity", "fusion", TEAL),
        (80, 650, "Transformation", "object state", "rewritten object", "landscape", AMBER),
        (1280, 650, "Adaptation", "constraints", "visual plan", "poster", PURPLE),
    ]
    for x, y, fam, a, b, theme, color in cards:
        svg.rect(x, y, 430, 250, fill="white", stroke=color, sw=3, rx=18, filt=True)
        svg.text(x + 22, y + 38, fam, size=24, weight=850, fill=color)
        label_box(svg, x + 34, y + 70, 150, 36, a, color=color, size=16)
        svg.line(x + 190, y + 88, x + 235, y + 88, stroke=color, sw=3, arrow=True)
        label_box(svg, x + 248, y + 70, 150, 36, b, color=color, size=16)
        mini_thumb(svg, x + 45, y + 125, 150, 82, theme="graph" if fam == "Abstraction" else theme)
        mini_thumb(svg, x + 248, y + 125, 150, 82, theme=theme)
    # distribution strip
    svg.rect(310, 895, 1180, 90, fill="#F8FAFC", stroke="#CBD5E1", sw=2, rx=16)
    for i, (fam, count, color, _, _) in enumerate(families):
        x = 405 + i * 260
        svg.rect(x, 925, int(count) * 1.1, 24, fill=color, stroke="none", rx=6)
        svg.text(x, 915, f"{fam} {count}", size=18, weight=800, fill=color)
    return svg


def fig3():
    svg = SVG("fig3")
    svg.title_text("Why Ekphrasis Needs Construct-Aware Evaluation")
    # left naive
    svg.rect(70, 140, 760, 710, fill="#FFF7ED", stroke=CORAL, sw=3, rx=22, filt=True)
    svg.text(450, 185, "Naive text-only judging", size=30, weight=900, fill=CORAL, anchor="middle")
    mini_thumb(svg, 120, 230, 190, 110, theme="landscape")
    svg.rect(340, 225, 420, 120, fill="white", stroke="#FED7AA", sw=2, rx=12)
    svg.text(365, 260, "Verbose, polished description", size=22, weight=800, fill=INK)
    svg.line(365, 288, 710, 288, stroke="#CBD5E1", sw=5)
    svg.line(365, 315, 650, 315, stroke="#CBD5E1", sw=5)
    svg.text(185, 400, "high score", size=28, weight=900, fill=GREEN, anchor="middle")
    svg.circle(185, 470, 58, fill="#ECFDF5", stroke=GREEN, sw=4)
    svg.text(185, 483, "9/10", size=30, weight=900, fill=GREEN, anchor="middle")
    svg.text(540, 405, "missed problems", size=26, weight=900, fill=CORAL, anchor="middle")
    for i, txt in enumerate(["cliche idea", "not renderable", "surface fluency"]):
        y = 455 + i * 58
        svg.circle(365, y, 16, fill=CORAL, stroke="white", sw=2)
        svg.text(395, y + 8, txt, size=24, weight=700, fill=INK)

    # warning center
    svg.circle(900, 500, 82, fill="#FFF1F2", stroke=CORAL, sw=4)
    svg.text(900, 488, "grounding", size=22, weight=900, fill=CORAL, anchor="middle")
    svg.text(900, 520, "gap", size=28, weight=900, fill=CORAL, anchor="middle")
    svg.line(830, 500, 970, 500, stroke=CORAL, sw=6, arrow=True, coral=True)

    # right phantasia
    svg.rect(970, 140, 760, 710, fill="#F0FDFA", stroke=TEAL, sw=3, rx=22, filt=True)
    svg.text(1350, 185, "Ekphrasis evaluation", size=30, weight=900, fill=TEAL, anchor="middle")
    # three modules as comparison, not identical full panels
    label_box(svg, 1030, 240, 210, 48, "Checklist-BT", color=NAVY, size=22)
    svg.text(1065, 320, "Useful", size=22, weight=800, fill=BLUE)
    svg.text(1065, 365, "Expressive", size=22, weight=800, fill=AMBER)
    mini_thumb(svg, 1280, 235, 170, 105, theme="graph")
    label_box(svg, 1490, 240, 180, 48, "BT ranks", color=NAVY, size=22)
    svg.line(1248, 290, 1272, 290, stroke=NAVY, sw=3, arrow=True)
    svg.line(1458, 290, 1482, 290, stroke=NAVY, sw=3, arrow=True)

    svg.rect(1030, 425, 640, 160, fill="white", stroke=PURPLE, sw=2, rx=16)
    svg.text(1350, 462, "Typed Idea Graph checks population cliches", size=24, weight=850, fill=PURPLE, anchor="middle")
    mini_thumb(svg, 1070, 490, 150, 70, theme="graph")
    svg.line(1240, 525, 1310, 525, stroke=PURPLE, sw=3, arrow=True)
    for k, col in enumerate([CORAL, GREEN, BLUE]):
        svg.circle(1370 + k * 70, 525, 32, fill=col + "33", stroke=col, sw=3, opacity=1)
    svg.text(1495, 532, "cliche clusters", size=18, weight=800, fill=GRAY)

    svg.rect(1030, 645, 640, 120, fill="white", stroke=AMBER, sw=2, rx=16)
    svg.text(1350, 685, "Cross-modal grounding checks visual survival", size=24, weight=850, fill=AMBER, anchor="middle")
    mini_thumb(svg, 1070, 705, 120, 52, theme="landscape")
    svg.line(1210, 730, 1290, 730, stroke=AMBER, sw=3, arrow=True)
    svg.circle(1340, 730, 28, fill="#ECFDF5", stroke=GREEN, sw=3)
    svg.text(1340, 739, "pass", size=16, weight=900, fill=GREEN, anchor="middle")
    svg.line(1380, 730, 1460, 730, stroke=AMBER, sw=3, arrow=True)
    svg.text(1530, 738, "image preference", size=17, weight=800, fill=GRAY, anchor="middle")
    svg.text(900, 930, "Old method inflates fluent text; Ekphrasis separates task fit, visual concreteness, novelty, and rendering validity.", size=27, weight=800, fill=NAVY, anchor="middle")
    return svg


def fig4():
    svg = SVG("fig4")
    svg.title_text("Evaluation Pipeline: Checklist-BT and Typed Idea Graphs")
    # Pairwise input tray
    svg.rect(60, 130, 430, 760, fill="#F8FAFC", stroke=NAVY, sw=3, rx=20, filt=True)
    svg.text(275, 175, "A/B pairwise input tray", size=26, weight=900, fill=NAVY, anchor="middle")
    mini_thumb(svg, 105, 220, 150, 95, theme="landscape", label="Response A")
    mini_thumb(svg, 295, 220, 150, 95, theme="fusion", label="Response B")
    svg.text(275, 380, "dimension checklist", size=22, weight=850, fill=INK, anchor="middle")
    for i, (lab, col) in enumerate([("U", BLUE), ("E", AMBER), ("N", PURPLE)]):
        y = 420 + i * 70
        svg.rect(105, y, 340, 48, fill="white", stroke="#CBD5E1", sw=1.5, rx=8)
        svg.text(130, y + 32, lab, size=24, weight=900, fill=col)
        for j in range(3):
            svg.circle(250 + j * 70, y + 24, 12, fill="white", stroke=col, sw=2)
    svg.line(490, 500, 575, 500, stroke=NAVY, sw=5, arrow=True)

    # Method engine
    svg.rect(575, 130, 790, 760, fill="#FFFBEB", stroke=AMBER, sw=3, rx=24, filt=True)
    svg.text(970, 175, "method engine", size=30, weight=900, fill=AMBER, anchor="middle")
    # Checklist BT
    svg.rect(625, 220, 320, 240, fill="white", stroke=BLUE, sw=2.5, rx=18)
    svg.text(785, 255, "Checklist-BT", size=24, weight=900, fill=BLUE, anchor="middle")
    for i in range(4):
        svg.rect(665, 285 + i * 36, 150, 18, fill="#E0F2FE", stroke="none", rx=4)
        svg.rect(835, 285 + i * 36, 70 + i * 22, 18, fill=[BLUE, TEAL, AMBER, PURPLE][i % 4], stroke="none", rx=4)
    svg.text(785, 430, "pairwise -> BT ranks", size=19, weight=800, fill=GRAY, anchor="middle")
    # Typed idea graph prominent
    svg.rect(985, 220, 330, 470, fill="white", stroke=PURPLE, sw=3, rx=18)
    svg.text(1150, 255, "Typed Idea Graph", size=24, weight=900, fill=PURPLE, anchor="middle")
    mini_thumb(svg, 1040, 285, 220, 120, theme="graph")
    svg.text(1150, 435, "idea atoms -> graph", size=19, weight=800, fill=GRAY, anchor="middle")
    for k, col in enumerate([CORAL, GREEN, BLUE]):
        svg.circle(1070 + k * 75, 510, 38, fill=col + "22", stroke=col, sw=3)
        svg.text(1070 + k * 75, 518, "C", size=22, weight=900, fill=col, anchor="middle")
    svg.text(1150, 585, "population cliche clusters", size=19, weight=900, fill=CORAL, anchor="middle")
    svg.rect(1042, 620, 220, 45, fill="#F5F3FF", stroke=PURPLE, sw=2, rx=10)
    svg.text(1152, 650, "leave-two-models-out", size=18, weight=850, fill=PURPLE, anchor="middle")
    # calibration lower
    svg.rect(625, 520, 320, 170, fill="white", stroke=TEAL, sw=2.5, rx=18)
    svg.text(785, 558, "human calibration", size=23, weight=900, fill=TEAL, anchor="middle")
    for i, lab in enumerate(["agreement", "swap bias", "length bias"]):
        y = 590 + i * 34
        svg.text(655, y + 12, lab, size=15, weight=700, fill=INK)
        svg.rect(770, y, 140, 16, fill="#E5E7EB", stroke="none", rx=5)
        svg.rect(770, y, 95 - i * 10, 16, fill=TEAL if i == 0 else AMBER, stroke="none", rx=5)
    svg.line(1365, 500, 1450, 500, stroke=NAVY, sw=5, arrow=True)

    # outputs
    svg.rect(1450, 130, 300, 760, fill="#F0FDFA", stroke=TEAL, sw=3, rx=20, filt=True)
    svg.text(1600, 175, "outputs", size=27, weight=900, fill=TEAL, anchor="middle")
    for i, lab in enumerate(["Useful", "Expressive", "Novel", "Overall"]):
        y = 240 + i * 70
        svg.text(1490, y + 20, lab, size=18, weight=800, fill=INK)
        svg.rect(1600, y, 105, 22, fill=[BLUE, AMBER, PURPLE, GRAY][i], stroke="none", rx=6)
    draw_radar(svg, 1605, 650, 90, ["U", "E", "N"], [([0.85, 0.78, 0.55], TEAL, 0.25), ([0.55, 0.85, 0.82], PURPLE, 0.22)])
    svg.text(1600, 800, "dimension rankings + reliability", size=19, weight=800, fill=GRAY, anchor="middle")
    return svg


def fig5():
    svg = SVG("fig5")
    svg.title_text("Main VCI Results Dashboard")
    # leaderboard
    svg.rect(60, 135, 760, 740, fill="white", stroke=NAVY, sw=3, rx=20, filt=True)
    svg.text(440, 180, "Overall VCI leaderboard", size=28, weight=900, fill=NAVY, anchor="middle")
    headers = ["Model", "U", "E", "N", "Overall"]
    xs = [135, 320, 440, 560, 675]
    for x, h in zip(xs, headers):
        svg.text(x, 230, h, size=20, weight=850, fill=NAVY, anchor="middle")
    for i in range(8):
        y = 270 + i * 62
        svg.circle(95, y + 12, 20, fill=NAVY if i < 3 else "#E5E7EB", stroke="none")
        svg.text(95, y + 20, str(i + 1), size=17, weight=900, fill="white" if i < 3 else GRAY, anchor="middle")
        svg.text(170, y + 19, f"Model {chr(65+i)}", size=20, weight=750, fill=INK)
        vals = [120 - i*6, 105 + (i%3)*14, 90 + ((i*17)%55), 155 - i*10]
        for j, val in enumerate(vals):
            svg.rect(285 + j*120, y, max(42, val), 22, fill=[BLUE, AMBER, PURPLE, GRAY][j], stroke="none", rx=6, opacity=0.88)
        svg.line(80, y + 42, 780, y + 42, stroke="#E5E7EB", sw=1)
    # radar and scatter
    svg.rect(860, 135, 410, 350, fill="#F8FAFC", stroke=PURPLE, sw=3, rx=20, filt=True)
    svg.text(1065, 180, "VCI profiles", size=26, weight=900, fill=PURPLE, anchor="middle")
    draw_radar(svg, 1065, 330, 115, ["Useful", "Expressive", "Novel"], [([0.9,0.8,0.7], TEAL, .26), ([0.65,0.92,0.45], AMBER, .23), ([0.52,0.58,0.88], PURPLE, .22)])
    svg.rect(1305, 135, 430, 350, fill="#F8FAFC", stroke=TEAL, sw=3, rx=20, filt=True)
    svg.text(1520, 180, "Usefulness-Novelty", size=26, weight=900, fill=TEAL, anchor="middle")
    sx, sy, sw, sh = 1370, 245, 300, 190
    svg.line(sx, sy+sh, sx+sw, sy+sh, stroke=INK, sw=3, arrow=True)
    svg.line(sx, sy+sh, sx, sy, stroke=INK, sw=3, arrow=True)
    svg.text(sx+sw/2, sy+sh+42, "Usefulness", size=18, weight=850, fill=INK, anchor="middle")
    svg.text(sx-45, sy+sh/2, "Novelty", size=18, weight=850, fill=INK, anchor="middle")
    for k in range(28):
        x = sx + 30 + (k*41 % 250)
        y = sy + 25 + (k*67 % 150)
        col = TEAL if x > sx+145 and y < sy+95 else (CORAL if x < sx+145 and y > sy+95 else PURPLE)
        svg.circle(x, y, 8, fill=col, stroke="white", sw=1.5)
    svg.text(1590, 250, "Top VCI", size=18, weight=850, fill=TEAL, anchor="middle")
    svg.text(1498, 445, "Useful but cliche", size=15, weight=800, fill=CORAL, anchor="middle")
    # qualitative strip
    svg.rect(860, 535, 875, 340, fill="white", stroke="#CBD5E1", sw=2, rx=20, filt=True)
    svg.text(1298, 580, "score differences correspond to visual behavior", size=25, weight=850, fill=NAVY, anchor="middle")
    for i, (lab, theme, col) in enumerate([("faithful + vivid", "landscape", TEAL), ("useful but cliche", "poster", AMBER), ("novel but risky", "fusion", PURPLE)]):
        x = 900 + i * 275
        mini_thumb(svg, x, 625, 220, 118, theme=theme)
        label_box(svg, x, 775, 220, 42, lab, color=col, fill="#FFFFFF", size=18)
    return svg


def fig6():
    svg = SVG("fig6")
    svg.title_text("Behavior and Failure Atlas")
    rows = ["Abstraction", "Combination", "Transformation", "Adaptation"]
    cols = ["Cliche-heavy", "Visually shallow", "Task-risky novelty"]
    x0, y0 = 95, 160
    cellw, cellh = 360, 165
    for j, c in enumerate(cols):
        label_box(svg, x0 + 170 + j*cellw, 110, 300, 42, c, color=[CORAL, AMBER, PURPLE][j], size=20)
    for i, r in enumerate(rows):
        y = y0 + i * cellh
        svg.text(45, y + 88, r, size=22, weight=850, fill=[NAVY, TEAL, AMBER, PURPLE][i])
        for j, c in enumerate(cols):
            x = x0 + 160 + j * cellw
            svg.rect(x, y, cellw - 25, cellh - 18, fill="#FFFFFF", stroke="#CBD5E1", sw=2, rx=14)
            theme = ["poster", "landscape", "fusion"][(i+j) % 3]
            mini_thumb(svg, x + 18, y + 18, 125, 76, theme=theme)
            svg.rect(x + 160, y + 22, 145, 28, fill="#F8FAFC", stroke="#E5E7EB", sw=1, rx=6)
            svg.text(x + 232, y + 43, "text plan", size=14, weight=800, fill=GRAY, anchor="middle")
            for k in range(2):
                svg.line(x + 168, y + 70 + k*20, x + 295, y + 70 + k*20, stroke="#CBD5E1", sw=4)
            svg.text(x + 168, y + 125, ["stock motif", "empty detail", "weak fit"][(i+j)%3], size=17, weight=850, fill=[CORAL, AMBER, PURPLE][j])
    # compact heatmap
    svg.rect(1340, 165, 390, 520, fill="#F8FAFC", stroke=NAVY, sw=3, rx=20, filt=True)
    svg.text(1535, 210, "task-family residuals", size=24, weight=900, fill=NAVY, anchor="middle")
    hm_x, hm_y = 1430, 260
    for j, lab in enumerate(["U", "E", "N"]):
        svg.text(hm_x + j*75 + 35, hm_y - 18, lab, size=20, weight=900, fill=[BLUE, AMBER, PURPLE][j], anchor="middle")
    vals = [[1,1,-1],[-1,-1,-1],[1,0,1],[0,1,0]]
    for i, r in enumerate(rows):
        svg.text(1365, hm_y + i*70 + 44, r[:4], size=15, weight=800, fill=GRAY)
        for j, v in enumerate(vals[i]):
            fill = "#FCA5A5" if v < 0 else ("#BFDBFE" if v == 0 else "#BBF7D0")
            svg.rect(hm_x + j*75, hm_y + i*70, 65, 55, fill=fill, stroke="white", sw=2, rx=4)
            svg.text(hm_x + j*75+32, hm_y + i*70+36, "+" if v>0 else ("-" if v<0 else "0"), size=24, weight=900, fill=INK, anchor="middle")
    svg.rect(1340, 730, 390, 145, fill="#FFF7ED", stroke=CORAL, sw=2, rx=18)
    svg.text(1535, 770, "Combination exposes", size=22, weight=900, fill=CORAL, anchor="middle")
    svg.text(1535, 805, "fusion failures", size=26, weight=900, fill=CORAL, anchor="middle")
    svg.text(900, 965, "Qualitative atlas: Ekphrasis explains behavior profiles, not only rankings.", size=28, weight=850, fill=NAVY, anchor="middle")
    return svg


def fig7():
    svg = SVG("fig7")
    svg.title_text("Cross-Modal Grounding Validation")
    # text pool
    svg.rect(50, 140, 310, 760, fill="#F8FAFC", stroke=NAVY, sw=3, rx=20, filt=True)
    svg.text(205, 185, "text plan pool", size=25, weight=900, fill=NAVY, anchor="middle")
    for i in range(5):
        y = 230 + i * 115
        svg.rect(85, y, 240, 82, fill="white", stroke="#CBD5E1", sw=1.5, rx=10)
        svg.text(110, y + 30, "Core Idea", size=15, weight=850, fill=TEAL)
        svg.line(110, y + 48, 290, y + 48, stroke="#CBD5E1", sw=4)
        svg.line(110, y + 66, 260, y + 66, stroke="#CBD5E1", sw=4)
    svg.line(360, 520, 455, 520, stroke=NAVY, sw=5, arrow=True)
    # render mosaic
    svg.rect(455, 140, 430, 760, fill="#FFFFFF", stroke=TEAL, sw=3, rx=20, filt=True)
    svg.text(670, 185, "T2I render mosaic", size=25, weight=900, fill=TEAL, anchor="middle")
    for r in range(4):
        for c in range(2):
            mini_thumb(svg, 505 + c*170, 235 + r*130, 140, 82, theme=["landscape","fusion","poster","graph"][(r+c)%4])
            svg.text(575 + c*170, 335 + r*130, f"Seed {'AB'[c]}", size=15, weight=800, fill=GRAY, anchor="middle")
    svg.line(885, 520, 990, 520, stroke=NAVY, sw=5, arrow=True)
    # funnel
    svg.rect(990, 140, 300, 760, fill="#FFFBEB", stroke=AMBER, sw=3, rx=20, filt=True)
    svg.text(1140, 185, "faithfulness funnel", size=24, weight=900, fill=AMBER, anchor="middle")
    svg.path("M 1035 250 L 1245 250 L 1190 520 L 1090 520 Z", fill="#FEF3C7", stroke=AMBER, sw=4)
    svg.text(1140, 305, "core idea", size=20, weight=850, fill=INK, anchor="middle")
    svg.text(1140, 365, "visual relations", size=20, weight=850, fill=INK, anchor="middle")
    svg.text(1140, 425, "no drift", size=20, weight=850, fill=INK, anchor="middle")
    svg.circle(1095, 610, 42, fill="#ECFDF5", stroke=GREEN, sw=4)
    svg.text(1095, 620, "Pass", size=18, weight=900, fill=GREEN, anchor="middle")
    svg.circle(1190, 610, 42, fill="#FEF2F2", stroke=CORAL, sw=4)
    svg.text(1190, 620, "Fail", size=18, weight=900, fill=CORAL, anchor="middle")
    svg.text(1140, 725, "discard unfaithful renderings", size=17, weight=800, fill=GRAY, anchor="middle")
    svg.line(1290, 520, 1380, 520, stroke=NAVY, sw=5, arrow=True)
    # preference and agreement
    svg.rect(1380, 140, 370, 365, fill="#FFF7ED", stroke=CORAL, sw=3, rx=20, filt=True)
    svg.text(1565, 185, "blind image preference", size=23, weight=900, fill=CORAL, anchor="middle")
    mini_thumb(svg, 1420, 240, 125, 80, theme="landscape", label="Image A")
    svg.text(1565, 287, "vs", size=24, weight=900, fill=INK, anchor="middle")
    mini_thumb(svg, 1590, 240, 125, 80, theme="fusion", label="Image B")
    svg.circle(1565, 410, 45, fill="#FFE4E6", stroke=CORAL, sw=4)
    svg.text(1565, 421, "human", size=18, weight=900, fill=CORAL, anchor="middle")
    svg.rect(1380, 545, 370, 355, fill="#F8FAFC", stroke=PURPLE, sw=3, rx=20, filt=True)
    svg.text(1565, 590, "text-image agreement", size=23, weight=900, fill=PURPLE, anchor="middle")
    # scatter
    sx, sy = 1435, 655
    svg.line(sx, sy+150, sx+240, sy+150, stroke=INK, sw=2, arrow=True)
    svg.line(sx, sy+150, sx, sy, stroke=INK, sw=2, arrow=True)
    for k in range(16):
        x = sx + 25 + (k*43 % 200)
        y = sy + 130 - (k*37 % 115)
        svg.circle(x, y, 6, fill=PURPLE, stroke="white", sw=1)
    svg.line(sx+22, sy+128, sx+225, sy+28, stroke=PURPLE, sw=3, dash="8 6")
    svg.text(1565, 845, "rho / tau / agreement", size=19, weight=850, fill=GRAY, anchor="middle")
    return svg


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figures = [
        ("fig1_overview_rich.svg", fig1()),
        ("fig2_task_suite_atlas.svg", fig2()),
        ("fig3_measurement_motivation.svg", fig3()),
        ("fig4_evaluation_pipeline.svg", fig4()),
        ("fig5_main_results_dashboard.svg", fig5()),
        ("fig6_behavior_failure_atlas.svg", fig6()),
        ("fig7_cross_modal_grounding.svg", fig7()),
    ]
    for name, svg in figures:
        svg.save(OUT_DIR / name)
    (OUT_DIR / "README.md").write_text(
        "# Ekphrasis rich benchmark figure blueprints\n\n"
        "These SVG drafts are deterministic, editable blueprints created after image2 repeatedly failed to follow the scientific benchmark figure prompts. "
        "They implement the richer visual grammar learned from DFBench and UniREditBench: taxonomy wheels, sunburst task atlases, method engines, dashboards, qualitative atlases, and cross-modal mosaics/funnels.\n\n"
        "The SVGs are intended as layout references for final camera-ready figures. Results panels still need final data/code overlays.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
