"""SoFIFA reader with a persistent browser profile.

``soccerdata >= 2026.43.0`` умеет решать Cloudflare в headful-режиме, но
делает это наперегонки с загрузкой страницы: проверка может пройти до того,
как челлендж отрисуется, и тогда challenge-страница попадёт в кэш. Этот
модуль добавляет:

* постоянный профиль Chrome — Cloudflare решается один раз, cookies
  переиспользуются между запусками;
* явное ожидание, пока страница перестанет быть челленджем;
* выбор конкретного издания FIFA (FC25/FC26/FC27).
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pandas as pd
import soccerdata as sd

from src.logger import logger


class SoFIFAReader(sd.SoFIFA):
    """SoFIFA reader that keeps a reusable headful browser profile."""

    CHALLENGE_MARKERS = (
        "just a moment",
        "performing security verification",
        "checking your browser",
        "verify you are human",
        "cf-challenge",
        "ray id:",
        "please stand by",
    )

    @classmethod
    def _all_leagues(cls):
        # soccerdata ищет лиги по имени класса (``SoFIFA``). Подкласс
        # называется иначе, поэтому явно делегируем базовому классу.
        return sd.SoFIFA._all_leagues()

    def __init__(self, *args, user_data_dir=None, challenge_timeout=120, **kwargs):
        self._user_data_dir = str(user_data_dir) if user_data_dir else None
        self._challenge_timeout = challenge_timeout
        super().__init__(*args, **kwargs)

    def _init_webdriver(self):
        import seleniumbase as sb

        if hasattr(self, "_driver"):
            try:
                self._driver.quit()
            except Exception:
                pass

        return sb.Driver(
            uc=True,
            headless=getattr(self, "headless", False),
            binary_location=getattr(self, "path_to_browser", None),
            user_data_dir=self._user_data_dir,
        )

    # ------------------------------------------------------------------ #
    # Cloudflare
    # ------------------------------------------------------------------ #
    def _is_challenge(self) -> bool:
        try:
            source = (self._driver.page_source or "").lower()
        except Exception:
            return True
        return any(marker in source for marker in self.CHALLENGE_MARKERS)

    def _page_ready(self, url: str) -> bool:
        if self._is_challenge():
            return False
        try:
            if "/api/" in url:
                text = self._driver.execute_script(
                    "return document.body ? document.body.innerText : ''"
                )
                return bool(text)
            length = self._driver.execute_script(
                "return document.body ? document.body.innerText.length : 0"
            )
            return bool(length)
        except Exception:
            return False

    def _wait_for_page(self, url: str) -> bool:
        # Не вызываем solve_captcha: встроенный клик по координатам часто
        # попадает мимо (например, в ссылку Privacy), если окно не в фокусе.
        # Cloudflare обычно проходит сам за несколько секунд; если нет —
        # просим пользователя один раз кликнуть «Verify you are human».
        try:
            self._driver.bring_to_front()
        except Exception:
            pass

        deadline = time.time() + self._challenge_timeout
        start = time.time()
        warned = False
        while time.time() < deadline:
            if self._page_ready(url):
                return True
            if not warned and time.time() - start >= 8:
                logger.warning(
                    "Cloudflare challenge for %s is still visible. "
                    "If Chrome shows 'Verify you are human', click it once; "
                    "the script will keep waiting.",
                    url,
                )
                warned = True
            time.sleep(2)
        return False

    def _download_and_save(self, url, filepath=None, var=None):
        last_error = None
        for attempt in range(3):
            try:
                self._driver.get(url)
                if not self._wait_for_page(url):
                    raise RuntimeError("Cloudflare challenge did not clear")

                if var is None:
                    payload = self._validate_page(url).encode("utf-8")
                else:
                    if not isinstance(var, str):
                        raise NotImplementedError(
                            "Only implemented for single variables."
                        )
                    payload = json.dumps(
                        self._driver.execute_script("return " + var)
                    ).encode("utf-8")

                if not self.no_store and filepath is not None:
                    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
                    Path(filepath).write_bytes(payload)

                time.sleep(getattr(self, "rate_limit", 1))
                return io.BytesIO(payload)
            except Exception as e:
                last_error = e
                logger.warning(
                    "SoFIFA fetch failed for %s (attempt %d/3): %s",
                    url,
                    attempt + 1,
                    e,
                )
                time.sleep(2)

        raise ConnectionError(f"Could not download {url}: {last_error}")

    # ------------------------------------------------------------------ #
    # Лиги
    # ------------------------------------------------------------------ #
    def read_leagues(self) -> pd.DataFrame:
        """Сопоставить лиги SoFIFA с каноническими названиями.

        SoFIFA периодически переименовывает лиги под спонсоров
        («LaLiga EA Sports», «Serie A Enilive», «Ligue 1 McDonald's»).
        Сопоставляем по стране и префиксу названия, чтобы не путать
        первый дивизион со вторым.
        """
        import re

        from soccerdata.sofifa import SO_FIFA_API

        filepath = Path(self.data_dir) / "leagues.json"
        reader = self.get(SO_FIFA_API + "/api/league", filepath)
        response = json.load(reader)

        rows = []
        for node in response.get("data", []):
            for child in node.get("childs", []):
                rows.append(
                    {
                        "league_id": child.get("id"),
                        "nation": str(child.get("nationName", "")).strip().lower(),
                        "value": str(child.get("value", "")).strip(),
                    }
                )

        if not rows:
            logger.warning("SoFIFA returned no leagues")
            return pd.DataFrame(columns=["league_id"])

        def normalize(text: str) -> str:
            return re.sub(r"[^a-z0-9]", "", text.lower())

        def split_source(source: str):
            match = re.match(r"\[([^\]]+)\]\s*(.*)", source)
            if not match:
                return "", source
            return match.group(1).strip().lower(), match.group(2).strip()

        canonical_info = {}
        for canonical, source in self._all_leagues().items():
            nation, name = split_source(source)
            canonical_info[canonical] = (nation, normalize(name))

        def match(row):
            nation = row["nation"]
            value_norm = normalize(row["value"])
            candidates = [
                canonical
                for canonical, (canon_nation, canon_norm) in canonical_info.items()
                if canon_nation == nation
                and canon_norm
                and value_norm.startswith(canon_norm)
            ]
            if not candidates:
                return None
            # Самый специфичный префикс (например, «Bundesliga» важнее «B»).
            return max(candidates, key=lambda c: len(canonical_info[c][1]))

        frame = pd.DataFrame(rows)
        frame["league"] = frame.apply(match, axis=1)
        frame = frame.dropna(subset=["league"]).drop_duplicates("league")
        frame = frame.set_index("league")

        selected = [
            league for league in self._selected_leagues if league in frame.index
        ]
        missing = [
            league for league in self._selected_leagues if league not in frame.index
        ]
        if missing:
            logger.warning("SoFIFA: leagues not found in API: %s", missing)

        return frame.loc[selected].sort_index()

    # ------------------------------------------------------------------ #
    # Издание
    # ------------------------------------------------------------------ #
    def select_edition(self, edition: str):
        """Оставить только последнее обновление указанного издания FIFA."""
        versions = self.read_versions()
        subset = versions[
            versions["fifa_edition"].astype(str).str.upper() == edition.upper()
        ]
        if subset.empty:
            available = sorted(versions["fifa_edition"].dropna().unique())
            raise ValueError(
                f"SoFIFA edition {edition!r} not found. Available: {available}"
            )
        self.versions = subset.tail(1)
        return self.versions
