"""Open the generated page in headless Chrome, measure it and photograph it.

Used by the evaluation script and the tests: it is the only way to know what
the page actually looks like, as opposed to what the HTML says it should.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import urllib.parse
from pathlib import Path
from typing import Dict, List, Optional

CHROME = os.environ.get("CHROME_BIN", "google-chrome")

INJECT = """
<script>
(function(){
  function run(){
    var page=document.querySelector('main');
    if(!page){document.documentElement.setAttribute('data-boxes','%5B%5D');return;}
    var pr=page.getBoundingClientRect();
    var out=[];
    document.querySelectorAll('[data-el]').forEach(function(el){
      var r=el.getBoundingClientRect();
      out.push({id:el.getAttribute('data-el'),kind:el.getAttribute('data-kind'),
                x:r.left-pr.left,y:r.top-pr.top,w:r.width,h:r.height});
    });
    document.documentElement.setAttribute('data-boxes',encodeURIComponent(JSON.stringify(out)));
    document.documentElement.setAttribute('data-pagesize',page.offsetWidth+'x'+page.offsetHeight);
  }
  if(document.readyState==='complete'){setTimeout(run,60);}
  else{window.addEventListener('load',function(){setTimeout(run,60);});}
})();
</script>
"""


def _chrome(args: List[str], timeout: int = 90) -> str:
    cmd = [CHROME, "--headless=new", "--no-sandbox", "--disable-gpu",
           "--disable-dev-shm-usage", "--hide-scrollbars", "--force-device-scale-factor=1"] + args
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return result.stdout


def measure_html(html: str, width: int = 1280, height: int = 1500,
                 timeout: int = 90) -> Dict[str, object]:
    """Every element's box in CSS pixels, relative to the page element."""
    handle = tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8")
    handle.write(html.replace("</body>", INJECT + "</body>"))
    handle.close()
    try:
        dom = _chrome([f"--window-size={width},{height}", "--virtual-time-budget=4000",
                       "--dump-dom", f"file://{handle.name}"], timeout=timeout)
    finally:
        os.unlink(handle.name)
    match = re.search(r'data-boxes="([^"]*)"', dom)
    boxes = []
    if match:
        try:
            boxes = json.loads(urllib.parse.unquote(match.group(1)))
        except json.JSONDecodeError:
            boxes = []
    size = re.search(r'data-pagesize="(\d+)x(\d+)"', dom)
    return {
        "boxes": boxes,
        "page_width": int(size.group(1)) if size else 0,
        "page_height": int(size.group(2)) if size else 0,
    }


def screenshot(html: str, out_path: str | Path, width: int = 1280, height: int = 1500,
               timeout: int = 90) -> Optional[str]:
    handle = tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8")
    handle.write(html)
    handle.close()
    try:
        _chrome([f"--window-size={width},{height}", "--virtual-time-budget=2500",
                 f"--screenshot={out_path}", f"file://{handle.name}"], timeout=timeout)
    finally:
        os.unlink(handle.name)
    return str(out_path) if Path(out_path).exists() else None
