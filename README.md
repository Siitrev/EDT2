# EDT2 - wyszukiwarka publikacji naukowych i analiza NER

Aplikacja desktopowa w Pythonie, przeznaczona do budowania lokalnego korpusu **anglojęzycznych** dokumentów naukowych i porównywania metod wyszukiwania. Pozwala importować dokumenty TXT/PDF z dysku oraz publikacje z arXiv, wyszukiwać je na trzy sposoby, analizować encje nazwane (NER) i przeglądać statystyki korpusu.

Interfejs użytkownika jest po polsku. Kod aplikacji znajduje się w pakiecie `edt` w katalogu `src/`.

## Funkcje

| Obszar | Możliwości |
| --- | --- |
| Baza dokumentów | Import TXT/PDF i arXiv, lista dokumentów, podgląd tekstu, usuwanie, pomijanie duplikatów. |
| Wyszukiwanie | Słowa kluczowe z `AND`/`OR` i frazami; TF-IDF; semantyczne z embeddingami E5. |
| Porównanie | Trzy rankingi dla tego samego zapytania, różnice pozycji, overlap@k i Jaccard@k. |
| Encje NER | spaCy: rozpoznawanie, normalizacja i agregacja encji; filtrowanie dokumentów; porównanie z modelem Hugging Face. |
| Statystyki | Długości dokumentów, 20 najczęstszych lematów, rozkład typów encji i liczby dokumentów według źródła. |

## Wymagania

- **Windows** z działającym Tkinterem (interfejs desktopowy); wymagany dostęp do środowiska graficznego.
- **Python 3.12** zarządzany przez **uv**. Projekt deklaruje zależności w `pyproject.toml`.
- Dostęp do internetu do instalacji pakietów, pierwszego pobrania modeli Hugging Face i importowania danych z arXiv.
- **GPU NVIDIA z CUDA jest opcjonalne.** Modele mogą działać na CPU; przy ograniczonej pamięci VRAM obliczenia embeddingów próbują zmniejszyć rozmiar partii, a następnie przejść na CPU. Duże modele i większe korpusy mogą wymagać dodatkowego czasu i pamięci.

Używane modele:

| Zastosowanie | Model |
| --- | --- |
| spaCy - lematyzacja i NER | `en_core_web_sm` (domyślny) |
| Embeddingi semantyczne | `intfloat/multilingual-e5-base` |
| Drugie NER, do porównań | `dslim/bert-base-NER` |

Model spaCy jest dodany do zależności projektu. Modele E5 i Hugging Face NER pobierane są przy pierwszym użyciu odpowiednich funkcji. Samo otwarcie pustej bazy nie wymaga pobrania E5. E5 może zostać użyty już podczas pierwszego importu dokumentu.

## Instalacja (CMD / Windows)

W katalogu repozytorium (tam, gdzie znajduje się `pyproject.toml`):

```cmd
uv --version
uv python install 3.12
uv sync --python 3.12
```

Polecenie `uv sync` tworzy lokalne środowisko `.venv` i instaluje zależności. Nie trzeba instalować ich drugi raz przez `pip`.

Sprawdzenie interfejsu Tkinter:

```cmd
uv run python -m tkinter
```

Powinno otworzyć się okno demonstracyjne. Jeżeli pojawi się błąd `Can't find a usable tk.tcl` lub brak plików `ttk`, problem dotyczy instalacji Pythona/Tcl/Tk, a nie algorytmów EDT. Spróbuj ponownie zainstalować wersję Pythona używaną przez `uv`, np.:

```cmd
uv python install --reinstall 3.12.16
uv run python -m tkinter
```

Przed ewentualną reinstalacją sprawdź wersję przez `uv run python --version`. W razie potrzeby dostosuj numer wersji w poleceniu reinstalacji.

## Uruchamianie

```cmd
uv run edt
```

To **tryb rzeczywisty**: dokumenty są przechowywane w SQLite i w katalogu `data/files/`. Okno pojawia się po ok. 2 s. spaCy inicjalizuje się w tle, a aplikacja może też uzupełnić brakujące embeddingi ze starszych danych. Biblioteki modelu E5 (`sentence-transformers`, `torch`) ładują się dopiero przy pierwszym imporcie dokumentu albo pierwszym wyszukiwaniu semantycznym, więc ta pierwsza operacja trwa dłużej.

Tryb demonstracyjny do pracy nad GUI, bez prawdziwych dokumentów:

```cmd
uv run edt --fake
```

Opcjonalnie zasymuluj opóźnienie odpowiedzi serwisu:

```cmd
uv run edt --fake --delay 0.5
```

### Cztery zakładki

**Baza dokumentów.** Przyciskiem **Dodaj pliki…** wybierz jeden lub kilka anglojęzycznych plików `.txt`/`.pdf`. Opcja **Pobierz z arXiv…** przyjmuje zapytanie i limit od 1 do 100 publikacji. Można podejrzeć metadane oraz tekst z podświetlonymi encjami lub usunąć dokument. Import zwraca podsumowanie: dodane, pominięte i błędy. Identyczny plik (SHA-256) lub ten sam identyfikator arXiv nie jest dodawany ponownie.

**Wyszukiwarka.** Wpisz zapytanie, ustaw `top-k` i opcjonalnie filtr encji. Każde wyszukiwanie uruchamia wszystkie trzy metody naraz: ich rankingi widać obok siebie, a pod nimi tabelę pozycji i metryki podobieństwa list. Checkbox „Dopasowanie po lematach” dotyczy wyłącznie wyszukiwania słów kluczowych.

**Encje NER.** Lista rozpoznanych encji z typami i licznościami, wyszukiwanie po nazwie i typie, lista dokumentów zawierających wybraną encję oraz najczęstsze encje. Dwuklik na dokumencie otwiera jego podgląd. W oknie pojedynczego dokumentu można uruchomić porównanie encji spaCy z modelem Hugging Face.

**Statystyki.** Informacje o liczbie dokumentów, sumie i rozkładzie długości, udziale źródeł oraz wykresy: histogram długości, top 20 terminów i liczności etykiet NER. Dla pustej bazy wyświetlany jest komunikat „Brak danych”.

## Przykładowe zapytania

```text
neural network
"neural network"
transformer AND attention
"deep learning" OR transformer
making language models cite their sources
```

- **Keyword** - dopasowuje słowa/frazy; spacje i `AND` oznaczają koniunkcję, wielkie `OR` tworzy alternatywę. Można szukać w oryginalnym tekście albo po lematach. Ocena to liczba trafień pasujących terminów.
- **TF-IDF** - pracuje na zlematyzowanym tekście bez stopwords; ranking powstaje na podstawie podobieństwa kosinusowego wektorów TF-IDF dokumentu i zapytania. Fragment kontekstu pochodzi z najlepiej dopasowanego chunka.
- **Semantic (E5)** - porównuje wektor zapytania z embeddingami fragmentów. E5 dostaje prefiks `query: ` dla zapytań i `passage: ` dla dokumentów; embeddingi są normalizowane do długości 1. Wynikiem dokumentu jest **największe** podobieństwo spośród jego fragmentów. Wartości E5 skupiają się zwykle w przedziale ok. 0,7-0,9 nawet dla luźno powiązanych tekstów, więc liczy się kolejność dokumentów, a nie sama liczba.

Orientacyjna interpretacja wyniku semantycznego (zmierzona na korpusie ok. 20 artykułów z arXiv):

| Wynik | Znaczenie |
| --- | --- |
| poniżej 0,80 | szum: tyle dostają nawet zapytania zupełnie niezwiązane z korpusem |
| 0,80-0,85 | słabe dopasowanie: fragment ogólnie z tej samej dziedziny |
| powyżej 0,85 | wyraźne dopasowanie: fragment dotyczy tematu zapytania |
| powyżej 0,95 | niemal identyczny tekst |

Progi zależą od korpusu i zapytania, więc traktuj je jako wskazówkę, nie stałą granicę.

Zapytanie bez treści (same stopwords lub operatory, np. `the of and`, `OR`, `AND OR`, sam cudzysłów) zwraca pustą listę we wszystkich trzech metodach.

Pole **Fragment** pod wynikami pokazuje kawałek dokumentu, za który metoda dała wynik: dla TF-IDF i semantyki najlepiej dopasowany fragment, dla słów kluczowych tekst wokół trafienia.

### Porównanie rankingów

Dla każdej pary metod i ich list wyników top-k:

- **overlap@k**: liczba wspólnych dokumentów `|A ∩ B|`;
- **Jaccard@k**: `|A ∩ B| / |A ∪ B|`, a gdy oba zbiory są puste, `0`;
- **różnica pozycji**: różnica numerów miejsc danego dokumentu w dwóch listach (gdy dokumentu nie ma w jednej z list, jej pozycja jest pusta).

Wyniki łączone są po identyfikatorze dokumentu, a nie po tytule.

## Przetwarzanie dokumentów i NER

1. PDF jest odczytywany przez **PyMuPDF** z warstwy tekstowej; TXT w UTF-8 (z fallbackiem CP1252). **OCR nie jest implementowany**. Skany bez warstwy tekstowej, puste lub zbyt krótkie pliki są odrzucane z komunikatem; pozostałe pliki w partii nadal mogą zostać dodane.
2. Czyszczenie usuwa artefakty końców linii i łączy wyrazy rozdzielone znakiem `-` na końcu wiersza. Bibliografia jest usuwana, żeby tytuły i autorzy cytowanych prac nie wpływały na wyszukiwanie i listę encji:
   - od ostatniego nagłówka w osobnej linii w drugiej połowie tekstu do końca: `References`, `Bibliography`, `References and Notes`, `Literature Cited`, także numerowane (`7 References`, `VII. REFERENCES`);
   - bez takiego nagłówka (np. artykuły APS/REVTeX): wycinana jest seria co najmniej 5 kolejnych pozycji `[1] [2] [3]…` zaczynających linie, a tekst po niej (np. suplement) zostaje.
3. Tekst jest dzielony na **fragmenty po 200 słów z krokiem 150** (z nakładaniem się fragmentów), z zachowaniem offsetów znaków.
4. spaCy tworzy lematy pełne i przefiltrowane oraz encje z offsetami. Nazwy encji normalizowane są do `lemma_key`: małe litery, lematy, bez formy dzierżawczej, wiodącego `the` i końcowego `et al.` (np. `Google's` i `Google` to ta sama encja, `Stanley et al.` to `stanley`). Pomijane są encje-śmieci typowe dla artykułów naukowych, które `en_core_web_sm` myli z osobami lub organizacjami: `Fig.`, `et al.`, `Eq.`, `Vol.`, `Phys.`, `Table` itp. oraz krótkie skróty wielkimi literami rozpoznane jako osoba (np. `RL`).
5. Dokument, chunki, lematy i encje trafiają do SQLite, a kopia oryginalnego pliku do `data/files/`. Embeddingi chunków są zapisywane jako wektory `float32` w SQLite. Po zmianie korpusu indeks TF-IDF i indeks semantyczny są aktualizowane.

Porównanie NER sprowadza wybrane typy spaCy do wspólnych etykiet `PER`, `ORG`, `LOC`, `MISC` i porównuje **nakładające się zakresy znaków o tym samym typie**. Model Hugging Face przyjmuje maksymalnie 512 tokenów, więc tekst jest dzielony na bloki według tokenów jego tokenizera (do ok. 500 tokenów, cięcie na granicy słowa), a podsłowa są sklejane w całe wyrazy (`aggregation_strategy="first"`). To porównanie zgodności predykcji, nie automatyczna ocena jakości względem ręcznie oznaczonego zbioru. Wyniki modelu Hugging Face **nie są zapisywane do bazy**.

## Struktura projektu

```text
EDT2/
├── pyproject.toml               # konfiguracja uv i zależności
├── README.md                    # ten plik
├── docs/                        # dokumentacja i specyfikacje
├── src/
│   └── edt/
│       ├── config.py            # ustawienia i ścieżki
│       ├── models.py            # dataclassy, typy i kontrakty danych
│       ├── service.py           # AppService (Protocol), RealService
│       ├── fake_service.py      # serwis demonstracyjny
│       ├── storage/db.py        # SQLite: dokumenty, fragmenty, encje
│       ├── ingest/              # ekstrakcja, czyszczenie, chunking, arXiv
│       ├── nlp/                 # spaCy oraz HF NER
│       ├── search/              # keyword, TF-IDF, E5, porównanie
│       ├── stats.py             # statystyki korpusu
│       └── gui/                 # Tkinter: okno i cztery zakładki
├── tests/                       # pytest, fixtures, testy modułów
└── data/                        # dane robocze (ignorowane przez Git)
    ├── edt.db                   # lokalna baza SQLite
    └── files/                   # kopie źródłowych TXT/PDF
```

Pliki z `data/`, `.venv/` i pamięci podręcznych nie powinny trafiać do repozytorium. **Uwaga:** nie usuwaj `data/`, jeśli chcesz zachować zaimportowany korpus.

Tekst, lematy i encje są zapisywane w bazie w momencie importu. Po zmianach w czyszczeniu tekstu lub NER stare dokumenty nie są przeliczane automatycznie: żeby zobaczyć efekt, usuń je i zaimportuj ponownie (albo użyj nowego katalogu `EDT_DATA_DIR`).

### Architektura i rozszerzanie

```text
GUI Tkinter (src/edt/gui/) → AppService (Protocol w service.py)
                               ├── RealService → Database (SQLite)
                               │              → ingest / nlp / search / stats
                               └── FakeService → dane przykładowe
```

`AppService` oddziela interfejs od przetwarzania dokumentów. Dzięki temu GUI nie zależy bezpośrednio od bazy danych ani implementacji modeli, a `FakeService` pozwala rozwijać ekrany bez pobierania modeli. Długie operacje serwisu są przekazywane do jednego wątku `BackgroundRunner`; wyniki wracają do wątku Tkintera.

Aby dodać nową zakładkę GUI, utwórz moduł w `src/edt/gui/`, zarejestruj widok w `MainWindow` (`gui/app.py`) i korzystaj z `AppService` przez `BackgroundRunner`. Rozszerzenia logiki powinny znajdować się poza `gui/`; moduły `storage`, `ingest`, `nlp`, `search` i `stats` nie powinny importować `tkinter`.

## Ustawienia i dane

Domyślnie pliki są zapisywane w katalogu projektu `data/`:

```text
data/edt.db
data/files/
```

Obsługiwane zmienne środowiskowe:

| Zmienna | Znaczenie |
| --- | --- |
| `EDT_SPACY_MODEL` | Model spaCy; domyślnie `en_core_web_sm`. Wybrany model musi być zainstalowany. |
| `EDT_DATA_DIR` | Alternatywny katalog na bazę i kopie plików; domyślnie `data/` w projekcie. |

Przykład w **CMD** przed uruchomieniem programu:

```cmd
set EDT_SPACY_MODEL=en_core_web_sm
set EDT_DATA_DIR=C:\Temp\edt2-data
uv run edt
```

Aby wrócić do domyślnych wartości w tym samym oknie CMD:

```cmd
set EDT_SPACY_MODEL=
set EDT_DATA_DIR=
```

## Testowanie

Uruchom wszystkie testy:

```cmd
uv run pytest
```

Przykładowe testy określonych modułów:

```cmd
uv run pytest tests/test_ingest.py -v
uv run pytest tests/test_keyword.py -v
uv run pytest tests/test_tfidf.py -v
uv run pytest tests/test_semantic.py -v
uv run pytest tests/test_compare.py -v
uv run pytest tests/test_entities.py -v
uv run pytest tests/test_stats.py -v
uv run pytest tests/test_review_fixes.py -v
```

Testy embeddingów używają `FakeEmbedder`, a testy arXiv klienta testowego, dzięki czemu nie wymagają pobierania modeli ani połączenia z API. Zaliczenie testów automatycznych **nie zastępuje sprawdzenia aplikacji** z rzeczywistymi modelami i oknem GUI.
