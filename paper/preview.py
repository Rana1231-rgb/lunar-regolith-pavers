"""Record the README still and animation with Pillow, Playwright and Chrome."""
from io import BytesIO
from math import cos, pi
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

DOCS = Path(__file__).resolve().parents[1] / "docs"


def frames():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport=dict(width=1060, height=780), reduced_motion="reduce")
        page.goto((DOCS / "index.html").as_uri() + "#deformation")
        page.evaluate("document.fonts.ready")
        page.add_style_tag(content="""
            #rotate,.timeline,.reading,.fehead .switch,.inspect{display:none}
            #deformation{background:#fff;padding:12px 8px}
            .fehead{margin:0 0 14px}.key{margin:12px 0 2px}
            .surface{padding:16px}.surface .frame{height:236px}
            .measures{font-size:12px}.measures output{font-size:13px}
        """)
        page.evaluate("""() => {
            $('.fehead').append($('#press'));
            $('#rotate').previousSibling.textContent='';
            $('.key span:last-child').textContent='Bending stress   /   4,500× vertical magnification';
        }""")
        panel = page.locator("#deformation")

        def shot(hold_ms):
            page.evaluate("""() => {
                const heading=$('.fehead h2');
                heading.textContent=pinned?'Element '+cellName(picked)+' · south edge':'Lunar regolith pavers';
                const out=$('#press');
                out.textContent='Footpad pressure   '+out.textContent;
            }""")
            return Image.open(BytesIO(panel.screenshot())).convert("RGB"), hold_ms

        # Keep the standalone still free of controls. The entire GIF links to the viewer.
        page.evaluate("showFE()")
        yield shot(0)
        page.add_style_tag(content="""
            #deformation{padding:15px 14px 12px}
            .fehead{gap:13px;margin-bottom:16px}
            .fehead h2{font:600 36px/1.1 Space;letter-spacing:-1.5px;margin-right:auto}
            .fehead>svg{width:48px;height:42px}
            .launch{display:flex;align-items:center;gap:13px;background:#164bb9;color:white;
                    border-radius:9px;padding:13px 24px;font:600 30px/1.15 Space;letter-spacing:-.8px}
            .launch svg{width:31px;height:31px}
            .key{justify-content:flex-start;gap:10px;margin:16px 3px 0}
            .key span{font-size:15px}.key output{margin-left:auto;font:500 16px Jet}
            .surface .frame{height:256px}
            .surface h3{font-size:21px}
            .surface .line>output{font-size:22px}
            .measures{font-size:14px}
            .measures output{font-size:15px}
        """)
        page.evaluate("""() => {
            const header=$('.fehead');
            header.prepend($('.site svg').cloneNode(true));
            $('.key').append($('#press'));
            header.insertAdjacentHTML('beforeend',
              '<span class="launch"><svg viewBox="0 0 32 32" fill="none" stroke="white" '+
              'stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">'+
              '<path d="M10 10 29 17 21 20 18 28Z" fill="white"/>'+
              '<path d="M3 3 6 6M1 11H5M11 1V5M16 6 19 3M3 19 6 16"/></svg>'+
              'Click to interact</span>');
        }""")
        for pressure in range(100, -1, -4):
            page.evaluate("v=>{loadStep.value=v;showFE()}", pressure)
            yield shot({100: 1200, 0: 400}.get(pressure, 80))
        for pressure in range(4, 101, 4):
            page.evaluate("v=>{loadStep.value=v;showFE()}", pressure)
            yield shot(650 if pressure == 100 else 80)

        # The last part moves only the camera. D1 remains the same material cell.
        page.evaluate("choose(3,true)")
        for step in range(41):
            fraction = (1 - cos(pi * step / 20)) / 2
            page.evaluate("""f=>orbit(startView.azimuth-1.15*f, startView.elevation+.58*f)""", fraction)
            yield shot({0: 850, 20: 850, 40: 650}.get(step, 70))
        browser.close()


if __name__ == "__main__":
    sequence = frames()
    still, _ = next(sequence)
    pictures, times = zip(*sequence)
    still.save(DOCS / "comparison.png")
    pictures[0].save(DOCS / "bending.gif", save_all=True, append_images=pictures[1:],
                     duration=list(times), loop=0, disposal=1, optimize=True)
