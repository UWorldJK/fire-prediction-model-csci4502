# builds and publishes an html page summarizing what data is in the lake
from __future__ import annotations

import json
import re
import tempfile
import webbrowser
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

import pandas as pd

from lakehouse import config, s3
from lakehouse.manifest import ManifestRecord, git_sha, read_manifests, utc_now

VIEWER_KEY = "viewer/index.html"


@dataclass
class ViewerData:
    bucket: str
    region: str
    study_years: range
    generated_at: str
    git_sha: str
    manifests: list[ManifestRecord]
    gridmet_raw: set[tuple[str, int]]
    gridmet_integrated: dict[str, tuple[int, int]]
    mtbs_counts: pd.DataFrame
    landfire_tiles: set[tuple[str, str]]
    landfire_integrated: set[str]
    silver_tables: list[str] = field(default_factory=list)


def _gridmet_integrated(manifests: list[ManifestRecord]) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for rec in sorted(manifests, key=lambda r: r.downloaded_at):
        if rec.source == "integrated_gridmet":
            params = json.loads(rec.params)
            out[params["variable"]] = tuple(params["years"])
    return out


def _mtbs_counts() -> pd.DataFrame:
    from lakehouse.read import read_mtbs

    if s3.object_exists(config.INTEGRATED_MTBS_KEY):
        fires = read_mtbs()
    else:
        snaps = [k for k in s3.list_keys("bronze/mtbs/") if k.endswith(".parquet")]
        if not snaps:
            return pd.DataFrame()
        fires = read_mtbs(re.search(r"snapshot=([^/]+)/", snaps[-1]).group(1))
    year = pd.to_datetime(fires["ig_date"], errors="coerce").dt.year
    return pd.crosstab(year, fires["incid_type"]).sort_index()


def collect_viewer_data() -> ViewerData:
    manifests = read_manifests()
    gridmet_raw = set()
    for key in s3.list_keys("bronze/gridmet/"):
        m = re.search(r"variable=([^/]+)/year=(\d{4})/", key)
        if m:
            gridmet_raw.add((m.group(1), int(m.group(2))))
    tiles = set()
    for key in s3.list_keys("bronze/landfire/"):
        m = re.search(r"group=([^/]+)/tile=([^/]+)/[^/]+\.tif$", key)
        if m:
            tiles.add((m.group(1), m.group(2)))
    integrated_lf = {
        Path(k).stem
        for k in s3.list_keys("bronze/integrated/landfire/")
        if k.endswith(".tif")
    }
    silver = sorted(
        {
            f"silver_{k.split('/')[1].removesuffix('.zarr')}"
            for k in s3.list_keys("silver/")
            if k.count("/") >= 2
        }
    )
    return ViewerData(
        bucket=config.bucket(),
        region=config.REGION,
        study_years=config.study_years(),
        generated_at=utc_now(),
        git_sha=git_sha(),
        manifests=manifests,
        gridmet_raw=gridmet_raw,
        gridmet_integrated=_gridmet_integrated(manifests),
        mtbs_counts=_mtbs_counts(),
        landfire_tiles=tiles,
        landfire_integrated=integrated_lf,
        silver_tables=silver,
    )


CSS = """
:root{--bg:#fbfaf7;--panel:#fff;--ink:#1d1d1b;--muted:#6b6a64;--line:#e4e1d8;
--raw:#9dbcd0;--int:#b4441f;--miss:#efece4;--wild:#b4441f;--rx:#5b7f95;--other:#a39e8f;--accent:#b4441f}
@media (prefers-color-scheme:dark){:root{--bg:#171614;--panel:#201f1c;--ink:#ecebe6;--muted:#9c9a92;
--line:#34322d;--raw:#5f879e;--int:#e0683f;--miss:#2a2925;--wild:#e0683f;--rx:#7fa3b8;--other:#77736a;--accent:#e0683f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}
.meta{color:var(--muted);font-size:13px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-top:18px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.card b{display:block;font-size:22px}.card span{color:var(--muted);font-size:13px}
.scroll{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px}
table{border-collapse:collapse;font-size:12px}th,td{padding:3px 6px;text-align:left;white-space:nowrap}
table.matrix td{width:18px;height:18px;padding:0;border:2px solid var(--panel)}
td.raw{background:var(--raw)}td.integrated{background:var(--int)}td.missing{background:var(--miss)}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin:8px 0}
.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:5px;vertical-align:-2px}
table.lineage td,table.lineage th{border-bottom:1px solid var(--line)}
input[type=search]{width:100%;max-width:360px;padding:7px 10px;border:1px solid var(--line);border-radius:6px;
background:var(--panel);color:var(--ink);margin:6px 0 10px}
pre{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;overflow-x:auto;font-size:12.5px}
code{font-family:ui-monospace,Menlo,monospace}a{color:var(--accent)}svg text{fill:var(--muted);font-size:11px}svg rect+text{fill:var(--ink)}
"""


def _cards(data: ViewerData) -> str:
    by_source: dict[str, list[ManifestRecord]] = {}
    for rec in data.manifests:
        by_source.setdefault(rec.source, []).append(rec)
    cards = []
    for source in sorted(by_source):
        recs = by_source[source]
        gb = sum(r.bytes for r in recs) / 1e9
        last = max(r.downloaded_at for r in recs)
        cards.append(
            f'<div class="card"><span>{escape(source)}</span><b>{len(recs)} files</b>'
            f"<span>{gb:.2f} GB · last {escape(last[:10])}</span></div>"
        )
    return (
        '<div class="cards">'
        + "".join(
            cards
            or ['<div class="card"><b>empty</b><span>no manifests yet</span></div>']
        )
        + "</div>"
    )


def _gridmet_matrix(data: ViewerData) -> str:
    years = list(range(data.study_years.start - 1, data.study_years.stop))
    head = "".join(f"<th>{str(y)[2:]}</th>" for y in years)
    rows = []
    for var in config.GRIDMET_VARS:
        lo, hi = data.gridmet_integrated.get(var, (None, None))
        cells = []
        for y in years:
            if (var, y) in data.gridmet_raw:
                cls = "raw integrated" if lo is not None and lo <= y <= hi else "raw"
            else:
                cls = "missing"
            cells.append(
                f'<td data-cell="{var}-{y}" class="{cls}" title="{var} {y}: {cls}"></td>'
            )
        rows.append(f"<tr><th>{var}</th>{''.join(cells)}</tr>")
    legend = (
        '<div class="legend"><span><i style="background:var(--raw)"></i>raw file</span>'
        '<span><i style="background:var(--int)"></i>raw + in integrated Zarr</span>'
        '<span><i style="background:var(--miss)"></i>missing</span></div>'
    )
    return f'{legend}<div class="scroll"><table class="matrix"><tr><th></th>{head}</tr>{"".join(rows)}</table></div>'


def _mtbs_chart(counts: pd.DataFrame) -> str:
    if counts.empty:
        return "<p class=meta>No MTBS data yet.</p>"
    colors = {"Wildfire": "var(--wild)", "Prescribed Fire": "var(--rx)"}
    years = list(counts.index)
    totals = counts.sum(axis=1)
    peak = max(int(totals.max()), 1)
    w, h, pad = 900, 220, 28
    bw = (w - pad) / len(years)
    bars = []
    for i, year in enumerate(years):
        y0 = h - 20
        for col in counts.columns:
            n = int(counts.loc[year, col])
            if not n:
                continue
            bh = n / peak * (h - 40)
            y0 -= bh
            bars.append(
                f'<rect x="{pad + i * bw + 1:.1f}" y="{y0:.1f}" width="{max(bw - 2, 1):.1f}" height="{bh:.1f}" '
                f'fill="{colors.get(col, "var(--other)")}"><title>{year} {escape(str(col))}: {n}</title></rect>'
            )
        if len(years) <= 30 or i % 2 == 0:
            bars.append(
                f'<text x="{pad + i * bw + bw / 2:.1f}" y="{h - 5}" text-anchor="middle">{str(year)[2:]}</text>'
            )
    bars.append(f'<text x="0" y="14">{peak}</text>')
    legend = "".join(
        f'<span><i style="background:{colors.get(c, "var(--other)")}"></i>{escape(str(c))} ({int(counts[c].sum())})</span>'
        for c in counts.columns
    )
    return (
        f'<div class="legend">{legend}</div><div class="scroll"><svg viewBox="0 0 {w} {h}" width="100%" '
        f'role="img" aria-label="MTBS fires per year">{"".join(bars)}</svg></div>'
        f'<p class="meta">{int(totals.sum())} fires total, {years[0]}–{years[-1]}.</p>'
    )


def _landfire(data: ViewerData) -> str:
    tiles = config.make_tiles(config.WEST_BBOX, config.LANDFIRE_TILE_DEG)
    groups = list(config.LANDFIRE_GROUPS)
    west, south, east, north = config.WEST_BBOX
    scale = 20
    w, h = (east - west) * scale, (north - south) * scale
    rects = []
    for tile_id, (tw, ts, te, tn) in tiles:
        n = sum((g, tile_id) in data.landfire_tiles for g in groups)
        opacity = 0.12 + 0.88 * n / len(groups)
        rects.append(
            f'<rect x="{(tw - west) * scale:.0f}" y="{(north - tn) * scale:.0f}" width="{(te - tw) * scale:.0f}" '
            f'height="{(tn - ts) * scale:.0f}" fill="var(--int)" fill-opacity="{opacity:.2f}" stroke="var(--panel)">'
            f"<title>{tile_id}: {n}/{len(groups)} groups</title></rect>"
            f'<text x="{(tw - west) * scale + 4:.0f}" y="{(north - tn) * scale + 14:.0f}">{tile_id}</text>'
        )
    svg = (
        f'<svg viewBox="0 0 {w:.0f} {h:.0f}" width="100%" style="max-width:420px" role="img" '
        f'aria-label="LANDFIRE tile coverage">{"".join(rects)}</svg>'
    )
    head = "".join(f"<th>{t}</th>" for t, _ in tiles)
    rows = []
    for g in groups:
        cells = "".join(
            f'<td data-tile="{g}-{t}" class="{"integrated" if (g, t) in data.landfire_tiles else "missing"}" title="{g} {t}"></td>'
            for t, _ in tiles
        )
        rows.append(f"<tr><th>{g}</th>{cells}</tr>")
    layer_rows = "".join(
        f"<tr><td>{g}</td><td>{name}</td><td>{'mosaic ready' if name in data.landfire_integrated else '—'}</td></tr>"
        for g, names in config.LANDFIRE_GROUPS.items()
        for name in names
    )
    return (
        f'<p class="meta">Tile map (darker = more layer groups downloaded):</p>{svg}'
        f'<div class="scroll"><table class="matrix"><tr><th></th>{head}</tr>{"".join(rows)}</table></div>'
        f'<div class="scroll" style="margin-top:12px"><table class="lineage"><tr><th>group</th><th>layer</th>'
        f"<th>integrated COG</th></tr>{layer_rows}</table></div>"
    )


def _lineage(data: ViewerData) -> str:
    rows = "".join(
        f"<tr><td>{escape(r.source)}</td><td><code>{escape(r.s3_key)}</code></td><td>{r.bytes / 1e6:,.1f} MB</td>"
        f"<td>{escape(r.downloaded_at)}</td><td><code>{escape(r.sha256[:12])}</code></td>"
        f"<td>{escape(r.source_url)}</td><td><code>{escape(r.git_sha[:8])}</code></td></tr>"
        for r in sorted(data.manifests, key=lambda r: r.downloaded_at, reverse=True)
    )
    return (
        '<input type="search" id="q" placeholder="Filter by source, key, URL…" aria-label="Filter lineage">'
        '<div class="scroll"><table class="lineage" id="lineage"><tr><th>source</th><th>S3 key</th><th>size</th>'
        f"<th>downloaded</th><th>sha256</th><th>source</th><th>commit</th></tr>{rows}</table></div>"
    )


HOW_TO = """export AWS_PROFILE=fire-lakehouse
from lakehouse import open_gridmet, read_mtbs, open_landfire, open_landfire_series, query

co_ut_ca = (-124.5, 31.3, -102.0, 42.0)                      # west, south, east, north
wx = open_gridmet(["tmmx", "rmin", "erc", "fm100"], range(2010, 2021), bbox=co_ut_ca)
fires = read_mtbs()                                           # all years, deduplicated
fuel = open_landfire("LF2022_FBFM40", bbox=co_ut_ca)         # EPSG:5070 DataArray
canopy = open_landfire_series("CC")                           # version = 2016, 2022, 2024
query("select incid_type, count(*) from bronze_mtbs_integrated group by 1")"""

FILTER_JS = """const q=document.getElementById('q');q&&q.addEventListener('input',()=>{const t=q.value.toLowerCase();
document.querySelectorAll('#lineage tr').forEach((r,i)=>{if(i)r.style.display=r.textContent.toLowerCase().includes(t)?'':'none';});});"""


def render_html(data: ViewerData) -> str:
    years = f"{data.study_years.start}–{data.study_years.stop - 1}"
    silver = (
        "<ul>"
        + "".join(f"<li><code>{escape(t)}</code></li>" for t in data.silver_tables)
        + "</ul>"
        if data.silver_tables
        else '<p class="meta">None yet. The cleaning stage writes these with <code>write_silver</code>.</p>'
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Fire Lakehouse Contents</title>
<style>{CSS}</style></head><body><main>
<h1>Fire lakehouse contents</h1>
<p class="meta">s3://{escape(data.bucket)} · {escape(data.region)} · study years {years} · generated {escape(data.generated_at)} · commit {escape(data.git_sha[:8])}</p>
{_cards(data)}
<h2>gridMET (daily weather, 4 km)</h2>{_gridmet_matrix(data)}
<h2>MTBS fires per year</h2>{_mtbs_chart(data.mtbs_counts)}
<h2>LANDFIRE (terrain, fuels, fire regime)</h2>{_landfire(data)}
<h2>Silver tables</h2>{silver}
<h2>Lineage</h2>{_lineage(data)}
<h2>How to load</h2><pre><code>{escape(HOW_TO)}</code></pre>
</main><script>{FILTER_JS}</script></body></html>"""


def publish_viewer() -> str:
    html = render_html(collect_viewer_data())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "index.html"
        path.write_text(html, encoding="utf-8")
        s3.upload_file(path, VIEWER_KEY, content_type="text/html; charset=utf-8")
    return VIEWER_KEY


def main() -> None:
    path = s3.download_file(VIEWER_KEY, refresh=True)
    print(f"Opening {path}")
    webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
