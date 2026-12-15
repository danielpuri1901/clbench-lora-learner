"""Copy the results that a running stage serves over HTTP into a local folder, before the app is stopped.

    python3 -I fetch_results.py https://<app host>/ results/phase2/stage1

Walks the index pages of "python -m http.server". Copies STATUS, the logs, slim/ (the traces the referee reads) and the
archive of the full traces. Skips clb_results/, the uncompressed full traces: they are in the archive.
The copied files are data from a remote run: read them with "python3 -I", never execute them.
"""
import re, sys, urllib.parse, urllib.request
from pathlib import Path

SKIP = re.compile(r"(^clb_results/$|^failed_traces/$|^\.)")


def links(html):
    return [urllib.parse.unquote(h) for h in re.findall(r'<a href="([^"?#]+)"', html) if not h.startswith(("/", "http", ".."))]


def fetch(url, folder, counts):
    with urllib.request.urlopen(url, timeout=60) as response:
        html = response.read().decode("utf-8", "replace")
    for link in links(html):
        if SKIP.search(link):
            continue
        target = folder / link
        if folder.resolve() not in target.resolve().parents:      # a link must not lead out of the folder
            continue
        if link.endswith("/"):
            fetch(urllib.parse.urljoin(url, urllib.parse.quote(link)), target, counts)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(urllib.parse.urljoin(url, urllib.parse.quote(link)), timeout=300) as response:
                data = response.read()
            target.write_bytes(data)
            counts[0] += 1
            counts[1] += len(data)


if __name__ == "__main__":
    base, dest = sys.argv[1].rstrip("/") + "/", Path(sys.argv[2])
    counts = [0, 0]
    fetch(base, dest, counts)
    print(f"copied {counts[0]} files, {counts[1] / 1e6:.1f} MB, to {dest}")
