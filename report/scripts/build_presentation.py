"""Build public/presentation.html from report/slides.html.

report/slides.html is the presentation as given and is never edited. This
script writes a copy for the website with 2 loading changes, and no change to
text or styling:

  - every <img> loads only when its slide is within 1.5 screens of view
  - the 3.5 MB Plotly <script> is removed and replaced by a small stand-in that
    loads Plotly when the 3D chart nears the viewport, or once the page has
    loaded and the browser is idle, whichever comes first

Run from the repo root after changing slides.html:

    python3 report/scripts/build_presentation.py
"""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "report" / "slides.html"
OUT = ROOT / "public" / "presentation.html"

PLOTLY_TAG = re.compile(r'<script\s+src="(https://cdn\.plot\.ly/[^"]+)"></script>')

STUB = """<script>
/* Plotly stand-in (added by report/scripts/build_presentation.py). Queues
   Plotly.newPlot until the chart is near the viewport or the page is idle,
   then loads the real library, which replaces this object. */
(function () {
  var SRC = '%s';
  var loading = null;
  function loadPlotly() {
    if (!loading) loading = new Promise(function (resolve, reject) {
      var s = document.createElement('script');
      s.src = SRC;
      s.onload = function () { resolve(window.Plotly); };
      s.onerror = reject;
      document.head.appendChild(s);
    });
    return loading;
  }
  function whenNeeded(el) {
    return new Promise(function (resolve) {
      if (!el || !('IntersectionObserver' in window)) return resolve();
      var io = new IntersectionObserver(function (entries) {
        if (entries.some(function (e) { return e.isIntersecting; })) { io.disconnect(); resolve(); }
      }, { rootMargin: '100%% 0px 100%% 0px' });
      io.observe(el);
      function idle() {
        var later = window.requestIdleCallback || function (f) { setTimeout(f, 1500); };
        later(function () { io.disconnect(); resolve(); }, { timeout: 4000 });
      }
      if (document.readyState === 'complete') idle();
      else window.addEventListener('load', idle, { once: true });
    });
  }
  window.Plotly = {
    newPlot: function (id) {
      var args = arguments;
      var el = typeof id === 'string' ? document.getElementById(id) : id;
      return whenNeeded(el).then(loadPlotly).then(function (P) { return P.newPlot.apply(P, args); });
    },
    relayout: function () {
      var args = arguments;
      return loadPlotly().then(function (P) { return P.relayout.apply(P, args); });
    }
  };
})();
</script>"""


IMG_LOADER = """<script>
/* Image loader (added by report/scripts/build_presentation.py). Each <img> has
   its source in data-src; it is set when the image is within 1.5 screens of
   the viewport. */
(function () {
  var imgs = [].slice.call(document.querySelectorAll('img[data-src]'));
  function show(img) {
    if (img.dataset.src) { img.src = img.dataset.src; img.removeAttribute('data-src'); }
  }
  if (!('IntersectionObserver' in window)) { imgs.forEach(show); return; }
  var io = new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      if (e.isIntersecting) { show(e.target); io.unobserve(e.target); }
    });
  }, { rootMargin: '150% 0px 150% 0px' });
  imgs.forEach(function (img) { io.observe(img); });
})();
</script>"""


def build(html: str) -> str:
    match = PLOTLY_TAG.search(html)
    if not match:
        raise SystemExit("Plotly <script> tag not found in slides.html")
    html = html[:match.start()] + STUB % match.group(1) + html[match.end():]

    # Images: move src to data-src; IMG_LOADER sets it when the slide nears view.
    def defer_src(m: re.Match) -> str:
        return re.sub(r'\ssrc="', ' decoding="async" data-src="', m.group(0), count=1)

    html, n_img = re.subn(r"<img\b[^>]*>", defer_src, html, flags=re.I)
    if n_img == 0:
        raise SystemExit("no <img> tags found in slides.html")
    if "</body>" not in html:
        raise SystemExit("</body> not found in slides.html")
    html = html.replace("</body>", IMG_LOADER + "\n</body>", 1)

    banner = "<!-- Generated from report/slides.html by report/scripts/build_presentation.py. Do not edit. -->"
    doctype, sep, rest = html.partition("\n")
    return doctype + sep + banner + "\n" + rest


if __name__ == "__main__":
    OUT.write_text(build(SRC.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
