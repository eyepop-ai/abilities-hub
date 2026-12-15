"""Draws docs/modes-light.svg and docs/modes-dark.svg, the README's picture of the
two modes. Edit here and run `python docs/diagram.py`; the SVGs are generated.
GitHub shows an SVG as an image, so colours are fixed per theme and the font is the
system's."""
from pathlib import Path

THEMES = {
    "light": {"ink": "#10131a", "muted": "#5a6070", "panel": "#f6f7f9", "frame": "#d9dce3",
              "cloud": "#0b4f8a", "site": "#c1121f"},
    "dark": {"ink": "#e8eaf0", "muted": "#9aa1b2", "panel": "#161a21", "frame": "#2a2f3a",
             "cloud": "#6fb3f0", "site": "#ff7b84"},
}
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def box(x, y, w, h, title, sub="", stroke="ink", dashed=False, bold=True):
    cx = x + w / 2
    dash = ' stroke-dasharray="4 4"' if dashed else ""
    width = 2 if stroke != "ink" else 1.5
    lines = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{{panel}}" stroke="{{{stroke}}}" stroke-width="{width}"{dash}/>']
    if sub:
        lines.append(f'<text x="{cx}" y="{y + h / 2 - 3}" font-size="14" text-anchor="middle"{" font-weight=\"600\"" if bold else ""}>{title}</text>')
        lines.append(f'<text x="{cx}" y="{y + h / 2 + 15}" font-size="12" text-anchor="middle" fill="{{muted}}">{sub}</text>')
    else:
        lines.append(f'<text x="{cx}" y="{y + h / 2 + 5}" font-size="14" text-anchor="middle"{" font-weight=\"600\"" if bold else ""}>{title}</text>')
    return "\n".join(lines)


def arrow(points, dashed=False):
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    pts = " ".join(f"{x},{y}" for x, y in points)
    return f'<polyline points="{pts}" fill="none" stroke="{{ink}}" stroke-width="1.5" marker-end="url(#ar)"{dash}/>'


def label(x, y, text, anchor="start", muted=True):
    fill = ' fill="{muted}"' if muted else ""
    return f'<text x="{x}" y="{y}" font-size="12" text-anchor="{anchor}"{fill}>{text}</text>'


# Columns: inputs at 30, the app or runtime at 330, labels at 520, the shared column at 750.
BODY = [
    # lanes
    '<rect x="10" y="10" width="700" height="268" rx="10" fill="none" stroke="{frame}"/>',
    '<rect x="10" y="290" width="700" height="280" rx="10" fill="none" stroke="{frame}"/>',
    '<rect x="730" y="10" width="260" height="560" rx="10" fill="none" stroke="{frame}" stroke-dasharray="5 5"/>',
    '<text x="30" y="38" font-size="16" font-weight="600" fill="{cloud}">Client mode</text>',
    '<text x="30" y="55" font-size="12" fill="{muted}">EyePop\'s cloud runs the Pop</text>',
    '<text x="30" y="318" font-size="16" font-weight="600" fill="{site}">On-premise mode</text>',
    '<text x="30" y="335" font-size="12" fill="{muted}">an instance on site runs the Pop</text>',
    '<text x="860" y="38" font-size="16" font-weight="600" text-anchor="middle">Same in every mode</text>',

    # client mode
    box(30, 62, 170, 52, "Files, cameras", "videos, photos, a public URL"),
    box(330, 62, 180, 52, "client.py", "SDK connection", "cloud"),
    box(330, 138, 180, 52, "EyePop cloud", "pipeline API, media cache", "cloud"),
    box(30, 214, 170, 52, "Webcam", "in the browser"),
    box(330, 214, 180, 52, "/watch page", "Node SDK, WebRTC", "cloud"),
    arrow([(200, 88), (328, 88)]),
    arrow([(200, 240), (328, 240)]),
    arrow([(395, 114), (395, 136)]), arrow([(445, 138), (445, 116)]),
    arrow([(395, 214), (395, 192)]), arrow([(445, 190), (445, 212)]),
    label(520, 124, "Pop and media;"), label(520, 139, "selected + frames back"),
    label(520, 200, "webcam over WebRTC;"), label(520, 215, "predictions + frames back"),

    # on-premise mode
    box(30, 348, 170, 52, "eyepop CLI", "starts each stream", dashed=True, bold=False),
    box(330, 348, 180, 52, "receiver.py", "webhook, port 9099", "site"),
    box(30, 422, 170, 52, "Cameras on site", "RTSP, USB"),
    box(330, 422, 180, 52, "On-prem instance", "streams, media cache", "site"),
    box(30, 500, 170, 52, "Webcam", "in the browser"),
    box(330, 500, 180, 52, "/watch page", "WATCH_MODE=instance", "site"),
    arrow([(200, 374), (300, 374), (300, 436), (328, 436)], dashed=True),
    arrow([(200, 456), (328, 456)]),
    arrow([(200, 526), (328, 526)]),
    arrow([(395, 422), (395, 402)]), arrow([(445, 400), (445, 420)], dashed=True),
    arrow([(395, 500), (395, 476)]), arrow([(445, 474), (445, 498)]),
    label(520, 405, "selected + media_id;"), label(520, 420, "frame read back"),
    label(520, 484, "webcam over WebRTC;"), label(520, 499, "predictions + frames back"),

    # into the shared column
    arrow([(510, 78), (748, 78)]),
    arrow([(510, 250), (690, 250), (690, 92), (748, 92)]),
    arrow([(510, 362), (705, 362), (705, 106), (748, 106)]),
    arrow([(510, 540), (720, 540), (720, 120), (748, 120)]),
    label(600, 70, "selected faces", "middle", muted=False),
    label(600, 266, "POST /api/selected", "middle", muted=False),
    label(600, 354, "selected faces", "middle", muted=False),
    label(600, 556, "POST /api/selected", "middle", muted=False),

    # shared
    box(750, 66, 220, 64, "recognize.py", "match, sighting, thumbnail"),
    box(750, 250, 220, 56, "library.py", "SQLite: people, faces, sightings"),
    box(750, 430, 220, 56, "server.py", "library UI, localhost:8090"),
    arrow([(860, 130), (860, 248)]),
    arrow([(860, 430), (860, 308)]),
    label(868, 194, "writes"),
    label(868, 374, "reads, labels"),
]

DESCRIPTION = (
    "Two modes. Client mode: client.py sends videos, photos or a public camera to EyePop's cloud, and the "
    "/watch page in a browser streams a webcam to it over WebRTC; both get selected predictions and, from "
    "the media cache, face frames back. On-premise mode: the eyepop CLI starts streams on an on-premise "
    "instance, which runs the cameras and posts selected predictions with a media_id to receiver.py, which "
    "reads the face frame back from the instance; the /watch page can stream a webcam to the instance too. "
    "Every mode hands selected faces to recognize.py, which writes to library.py, which the server.py UI reads.")


def svg(theme: dict) -> str:
    body = "\n".join(BODY).replace("{", "{{").replace("}", "}}")
    for key in theme:  # undo the escaping of the theme's own placeholders
        body = body.replace("{{" + key + "}}", "{" + key + "}")
    body = body.format(**theme)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 580" width="1000" height="580" role="img" aria-label="{DESCRIPTION}">
<title>Face Familiarity: components and data flow in each mode</title>
<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{theme["ink"]}"/></marker></defs>
<g font-family="{FONT}" fill="{theme["ink"]}">
{body}
</g>
</svg>
'''


if __name__ == "__main__":
    here = Path(__file__).parent
    for name, theme in THEMES.items():
        (here / f"modes-{name}.svg").write_text(svg(theme))
