#!/usr/bin/env python3
"""Tell search engines which pages of the documentation changed.

On 2026-12-31 a search index held one of the site's 165 pages, a routine's
reference from version 2.0.0, and none of the pages written for somebody who
is looking for something. IndexNow is how Bing, Yandex, Seznam, Naver and Yep
are told of a page instead of finding it: one request reaches them all.
Google takes no part in it, and reads the sitemap.

The key proves only that whoever sends the addresses can also put a file on
the site. It is served there for anyone to read, so it is no secret, and it
speaks for nothing outside https://ttm.github.io/music/.

Usage
-----
::

    python tools/indexnow.py --since v2.6.0 --dry-run   # say which pages
    python tools/indexnow.py --since v2.6.0             # and send them

The Docs workflow runs it after each deployment, with the commit the push
started from. IndexNow asks for changed pages only, so it sends the pages
whose own text changed, and not the reference, which follows the code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
HOST = "ttm.github.io"
SITE = f"https://{HOST}/music/"
ENDPOINT = "https://api.indexnow.org/indexnow"
KEY = "ff4d4b4e31680d0cbcd7696b30c040a7"


def address(page):
    """Where the page written in ``docs/<page>.rst`` is served."""
    name = Path(page).relative_to("docs").with_suffix("").as_posix()
    return SITE if name == "index" else f"{SITE}{name}.html"


def changed(since, root=ROOT):
    """The addresses of the pages whose text changed since a commit."""
    names = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=AM", since, "HEAD",
         "--", "docs/*.rst"],
        cwd=root, check=True, capture_output=True, text=True).stdout
    return [address(name) for name in names.splitlines()]


def notice(addresses):
    """The request that tells of the addresses."""
    body = {"host": HOST, "key": KEY, "keyLocation": f"{SITE}{KEY}.txt",
            "urlList": addresses}
    return urllib.request.Request(
        ENDPOINT, json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json; charset=utf-8"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--since", required=True,
                        help="the commit to compare the pages with")
    parser.add_argument("--dry-run", action="store_true",
                        help="say which pages, and send nothing")
    given = parser.parse_args(argv)
    addresses = changed(given.since)
    print("\n".join(addresses) or "No page's text changed.")
    if addresses and not given.dry_run:
        # An answer that is not a success raises, with its code.
        with urllib.request.urlopen(
                notice(addresses), timeout=30) as answer:
            print(f"IndexNow answered {answer.status}.")


if __name__ == "__main__":
    main()
