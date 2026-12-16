# EDT — baza dokumentów, wyszukiwanie i NER

Aplikacja desktopowa (Tkinter) do budowy bazy dokumentów tekstowych (TXT, PDF, artykuły z arXiv), wyszukiwania trzema metodami — **słowa kluczowe**, **TF-IDF**, **semantyczne** — z porównaniem rankingów obok siebie oraz rozpoznawania encji nazwanych (NER).

## Wymagania

- Windows 10/11 (inne systemy powinny działać, ale nie były testowane)
- [uv](https://docs.astral.sh/uv/) — menedżer projektu; Pythona 3.12 doinstaluje sam
- Opcjonalnie karta NVIDIA z CUDA (torch instalowany w wersji `cu130`); bez GPU modele działają na CPU, wolniej

Instalacja `uv` (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## Instalacja

W katalogu projektu:

```powershell
uv sync
```

Tworzy `.venv` i instaluje wszystkie zależności z `uv.lock` (torch, spaCy z modelem `en_core_web_sm`, sentence-transformers, PyMuPDF, scikit-learn, matplotlib i inne). Pierwsza instalacja pobiera kilka GB.

## Uruchomienie

```powershell
uv run edt --fake
```

Tryb `--fake` uruchamia GUI na danych przykładowych w pamięci (`FakeService`) — bez bazy i modeli. Do pracy nad interfejsem.

Opcja `--delay 1.5` symuluje wolne operacje (sekundy na wywołanie), żeby sprawdzić zachowanie GUI w trakcie pracy.

```powershell
uv run edt
```

Docelowo uruchamia aplikację na prawdziwej bazie (`data/edt.db`). **Na razie** backend nie jest jeszcze gotowy i ten tryb również pokazuje dane przykładowe (informacja na pasku stanu).

## Widoki

- **Baza dokumentów** — lista dokumentów, dodawanie plików TXT/PDF, pobieranie z arXiv, otwieranie, usuwanie.
- **Wyszukiwarka** — jedno zapytanie; jedna metoda albo porównanie trzech: listy obok siebie, tabela pozycji z różnicami (Δ), liczba wspólnych dokumentów i współczynnik Jaccarda w top-k. Filtr wyników po encji lub typie encji. Przełącznik dopasowania po lematach dla słów kluczowych (frazy w `"..."`, operatory `AND`/`OR`).
- **Encje NER** — lista encji z filtrem typu i wyszukiwaniem, dokumenty z wybraną encją z fragmentami kontekstu, panel najczęstszych osób, organizacji i lokalizacji.
- **Statystyki** — liczba dokumentów, długości tekstów, najczęstsze terminy, rozkład typów encji.
- **Okno dokumentu** (dwuklik na liście) — metadane, tekst z kolorowo wyróżnionymi encjami, lista encji, porównanie spaCy z modelem HuggingFace.

## Architektura

```
src/edt/
  config.py          ustawienia (ścieżki, modele, parametry fragmentów)
  models.py          dataclassy wymieniane między logiką a GUI (kontrakt)
  service.py         AppService — interfejs (Protocol), jedyne wejście GUI do logiki
  fake_service.py    FakeService — implementacja na danych przykładowych
  storage/db.py      SQLite: dokumenty, fragmenty z embeddingami, encje
  ingest/            ekstrakcja tekstu z PDF/TXT, czyszczenie, podział na fragmenty (w toku)
  nlp/               spaCy: lematy i encje (w toku)
  search/            słowa kluczowe, TF-IDF, semantyczne, porównanie rankingów (planowane)
  gui/               Tkinter: app.py (okno główne), zakładki, okno dokumentu, runner
tests/               pytest
data/                baza i kopie dokumentów (tworzone automatycznie, poza repo)
```

Zasady:

- Moduły poza `edt/gui/` nie importują `tkinter`.
- GUI rozmawia z logiką wyłącznie przez `AppService` (`src/edt/service.py`) i typy z `src/edt/models.py`. Nowy widok najlepiej napisać najpierw na `FakeService`.
- Długie operacje (modele, indeksowanie, pobieranie) idą przez `BackgroundRunner` (`src/edt/gui/runner.py`) — jeden wątek roboczy, wyniki wracają do wątku Tk, okno nie zamarza:

  ```python
  self.app.runner.submit(lambda: self.app.service.stats(), self.show)
  ```

## Testy

```powershell
uv run pytest
```

Testy używają `en_core_web_sm` i nie pobierają modeli z sieci.

## Konfiguracja

| Zmienna | Domyślnie | Znaczenie |
|---|---|---|
| `EDT_DATA_DIR` | `<projekt>/data` | katalog bazy i kopii dokumentów |
| `EDT_SPACY_MODEL` | `en_core_web_sm` | model spaCy do NER i lematyzacji |

## Modele

- NER i lematyzacja: spaCy `en_core_web_sm`
- NER do porównania: HuggingFace `dslim/bert-base-NER` (pobierany przy pierwszym użyciu)
- Wyszukiwanie semantyczne: `intfloat/multilingual-e5-base` (pobierany przy pierwszym użyciu)

## Stan prac

- [x] Środowisko, kontrakt `AppService`, `FakeService`
- [x] Szkielet GUI (4 zakładki + okno dokumentu)
- [x] Baza SQLite
- [ ] Ekstrakcja tekstu PDF/TXT, czyszczenie, fragmenty
- [ ] Pipeline spaCy (lematy, encje)
- [ ] Dodawanie/usuwanie dokumentów na prawdziwej bazie, import z arXiv
- [ ] Wyszukiwanie: słowa kluczowe, TF-IDF, semantyczne, porównanie
- [ ] Encje: zapytania, porównanie z HuggingFace, filtr w wyszukiwarce
- [ ] Statystyki na prawdziwych danych
