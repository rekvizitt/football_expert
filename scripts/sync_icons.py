"""Скачать логотипы клубов из кэшированных страниц SoFIFA.

Запуск из корня проекта (после `scripts/bootstrap.py`):

    python scripts/sync_icons.py

Скрипт читает `data/raw/sofifa/teams_*.html`, вытаскивает URL логотипов
(`cdn.sofifa.net/meta/team/<id>/60.png`) и сохраняет PNG в
`src/app/static/icons/<team>.png`. Имена файлов совпадают с каноническими
именами SoFIFA, которые использует приложение.

Cloudflare на CDN обходится TLS-impersonation с браузерными заголовками.
"""

import re
import sys
import time
from pathlib import Path

import tls_requests
from lxml import html

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOFIFA_DIR = PROJECT_ROOT / "data" / "raw" / "sofifa"
ICONS_DIR = PROJECT_ROOT / "src" / "app" / "static" / "icons"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/155.0.0.0 Safari/537.36"
    ),
    "Referer": "https://sofifa.com/",
    "Accept": "image/png,image/*;q=0.8,*/*;q=0.5",
}

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def sanitize_filename(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "-", name).strip()


def version_id(path: Path) -> int:
    match = re.search(r"_(\d+)\.html$", path.name)
    return int(match.group(1)) if match else 0


def download_logo(url: str, destination: Path) -> bool:
    try:
        response = tls_requests.get(url, headers=HEADERS, timeout=30)
        if response.status_code != 200:
            print(f"  HTTP {response.status_code}: {url}")
            return False
        if not response.content.startswith(PNG_MAGIC):
            print(f"  not PNG ({response.headers.get('content-type')}): {url}")
            return False
        destination.write_bytes(response.content)
        return True
    except Exception as e:
        print(f"  error {type(e).__name__}: {e}")
        return False


def main():
    files = sorted(
        SOFIFA_DIR.glob("teams_*.html"), key=version_id, reverse=True
    )
    if not files:
        print("Нет кэшированных страниц SoFIFA. Сначала запусти scripts/bootstrap.py.")
        return

    ICONS_DIR.mkdir(parents=True, exist_ok=True)
    seen = set()
    downloaded = skipped = failed = 0

    for path in files:
        try:
            tree = html.parse(path)
        except Exception as e:
            print(f"skip {path.name}: {e}")
            continue

        for row in tree.xpath("//table/tbody/tr"):
            names = row.xpath(".//td[2]//a/text()")
            if not names:
                continue
            team = names[0].strip()
            if not team or team in seen:
                continue
            seen.add(team)

            logos = [
                src
                for src in row.xpath(
                    ".//img[@data-src]/@data-src | .//img/@src"
                )
                if "cdn.sofifa.net/meta/team/" in src
            ]
            if not logos:
                skipped += 1
                continue

            destination = ICONS_DIR / f"{sanitize_filename(team)}.png"
            if destination.exists():
                skipped += 1
                continue

            print(f"{team} -> {destination.name}")
            if download_logo(logos[0], destination):
                downloaded += 1
            else:
                failed += 1
            time.sleep(0.2)

    print(
        f"\nГотово: скачано {downloaded}, пропущено {skipped}, ошибок {failed}"
    )


if __name__ == "__main__":
    main()
