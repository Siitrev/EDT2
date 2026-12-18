"""Klient arXiv: wyszukiwanie publikacji oraz bezpieczne pobieranie PDF.

Zgodny z arxiv.py 4.x: pobieranie odbywa się przez ``Result.pdf_url``,
a nie przez usuniętą w 4.0 metodę ``Result.download_pdf``.
"""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class ArxivPaper:
    arxiv_id: str
    title: str
    authors: list[str]
    published: str
    pdf_url: str


class ArxivClient:
    """Wyszukuje publikacje przez API i pobiera ich PDF-y na dysk.

    ``arxiv`` jest importowany dopiero podczas wyszukiwania. Dzięki temu testy
    serwisu z wstrzykniętym klientem nie wymagają sieci ani działania API.
    """

    def search(self, query: str, max_results: int) -> list[ArxivPaper]:
        import arxiv

        client = arxiv.Client(page_size=50, delay_seconds=3, num_retries=3)
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        papers: list[ArxivPaper] = []
        for result in client.results(search):
            # Identyfikatory arXiv mogą zawierać wersję, np. 2401.01234v2.
            # Deduplikacja w bazie jest po identyfikatorze BEZ wersji.
            short_id = result.get_short_id()
            paper_id = re.sub(r"v\d+$", "", short_id)
            papers.append(
                ArxivPaper(
                    arxiv_id=paper_id,
                    title=" ".join(result.title.split()),
                    authors=[author.name for author in result.authors],
                    published=result.published.date().isoformat(),
                    pdf_url=result.pdf_url,
                )
            )
        return papers

    def download(self, paper: ArxivPaper, dest_dir: Path) -> Path:
        """Pobiera PDF do katalogu roboczego i zwraca ścieżkę.

        Plik tymczasowy jest atomowo przenoszony po ukończeniu transferu.
        Niepełne pliki są usuwane po błędzie; docelowy katalog nie zawiera
        przerwanych pobrań.
        """
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        parsed = urlsplit(paper.pdf_url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
            "arxiv.org", "www.arxiv.org", "export.arxiv.org"
        }:
            raise ValueError("Nieprawidłowy adres PDF arXiv")
        # ArXiv historycznie podawał także adresy HTTP; wymuszamy HTTPS.
        safe_url = urlunsplit(("https", parsed.netloc, parsed.path, parsed.query, ""))
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", paper.arxiv_id)
        if not safe_id or safe_id in {".", ".."}:
            raise ValueError("Nieprawidłowy identyfikator arXiv")
        destination = dest_dir / f"{safe_id}.pdf"
        request = Request(safe_url, headers={"User-Agent": "EDT2/0.1 (academic document import)"})

        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=dest_dir, suffix=".part", delete=False) as output:
                temporary_path = Path(output.name)
                with urlopen(request, timeout=60) as response:
                    while block := response.read(1024 * 1024):
                        output.write(block)
            os.replace(temporary_path, destination)
        except Exception:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise
        return destination
