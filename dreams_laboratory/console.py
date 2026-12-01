"""Superuser console at /admin/console/. The page only reads the report the
cron writes; it does not query the GPUs or Docker itself."""

import json

from django.http import HttpResponseForbidden
from django.shortcuts import redirect, render

REPORT = "/app/var/ops/console.json"


def _svg(series, key, color):
    pts = [(i, row[key]) for i, row in enumerate(series) if row.get(key) is not None]
    if len(pts) < 2:
        return ""
    w, h = 320, 72
    vals = [v for _, v in pts]
    lo, hi = min(vals), max(min(vals) + 1, max(vals))
    def xy(i, v):
        x = 4 + (w - 8) * i / max(1, len(series) - 1)
        y = h - 6 - (h - 14) * (v - lo) / (hi - lo)
        return f"{x:.1f},{y:.1f}"
    points = " ".join(xy(i, v) for i, v in pts)
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">'
            f'<polyline fill="none" stroke="{color}" stroke-width="1.6" points="{points}"/></svg>')


def console_view(request):
    if not request.user.is_authenticated:
        return redirect(f"/admin/login/?next={request.path}")
    if not request.user.is_superuser:
        return HttpResponseForbidden("This page is for superusers.")
    try:
        report = json.loads(open(REPORT, encoding="utf-8").read())
    except (OSError, ValueError):
        report = {}
    panels = []
    for name in ("tesseract", "dreamslab"):
        host = (report.get("hosts") or {}).get(name)
        if not host:
            continue
        sar = host.get("sar") or []
        panels.append({"name": name, "host": host,
                       "cpu_svg": _svg(sar, "cpu", "#5aa0e0"),
                       "mem_svg": _svg(sar, "mem", "#e0a63a")})
    for name, host in (report.get("hosts") or {}).items():
        if name not in ("tesseract", "dreamslab"):
            panels.append({"name": name, "host": host, "cpu_svg": "", "mem_svg": ""})
    return render(request, "admin_console.html", {"report": report, "panels": panels})
