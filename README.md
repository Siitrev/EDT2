# EDT2 — wyszukiwarka publikacji naukowych i analiza NER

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
| spaCy — lematyzacja i NER | `en_core_web_sm` (domyślny) |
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

To **tryb rzeczywisty**: dokumenty są przechowywane w SQLite i w katalogu `data/files/`. Podczas uruchamiania spaCy inicjalizuje się w tle, a aplikacja może też uzupełnić brakujące embeddingi ze starszych danych. Pierwsze uruchomienie na większym korpusie może trwać dłużej.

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

**Wyszukiwarka.** Wpisz zapytanie, wybierz metodę lub porównanie trzech metod, ustaw `top-k` i — opcjonalnie — filtr encji. W trybie porównania dostępne są rankingi, tabela pozycji i metryki podobieństwa list. Checkbox „Dopasowanie po lematach” dotyczy wyłącznie wyszukiwania słów kluczowych.

**Encje NER.** Lista rozpoznanych encji z typami i licznościami, wyszukiwanie po nazwie i typie, lista dokumentów zawierających wybraną encję oraz najczęstsze encje. Wybrany filtr można przekazać do Wyszukiwarki. W oknie pojedynczego dokumentu można uruchomić porównanie encji spaCy z modelem Hugging Face.

**Statystyki.** Informacje o liczbie dokumentów, sumie i rozkładzie długości, udziale źródeł oraz wykresy: histogram długości, top 20 terminów i liczności etykiet NER. Dla pustej bazy wyświetlany jest komunikat „Brak danych”.

## Przykładowe zapytania

```text
neural network
"neural network"
transformer AND attention
"deep learning" OR transformer
making language models cite their sources
```

- **Keyword** — dopasowuje słowa/frazy; spacje i `AND` oznaczają koniunkcję, wielkie `OR` tworzy alternatywę. Można szukać w oryginalnym tekście albo po lematach. Ocena to liczba trafień pasujących terminów.
- **TF-IDF** — pracuje na zlematyzowanym tekście bez stopwords; ranking powstaje na podstawie podobieństwa kosinusowego wektorów TF-IDF dokumentu i zapytania. Fragment kontekstu pochodzi z najlepiej dopasowanego chunka.
- **Semantic (E5)** — porównuje wektor zapytania z embeddingami fragmentów. E5 dostaje prefiks `query: ` dla zapytań i `passage: ` dla dokumentów; embeddingi są normalizowane do długości 1. Wynikiem dokumentu jest **największe** podobieństwo spośród jego fragmentów.

### Porównanie rankingów

Dla każdej pary metod i ich list wyników top-k:

- **overlap@k**: liczba wspólnych dokumentów `|A ∩ B|`;
- **Jaccard@k**: `|A ∩ B| / |A ∪ B|`, a gdy oba zbiory są puste — `0`;
- **różnica pozycji**: różnica numerów miejsc danego dokumentu w dwóch listach (gdy dokumentu nie ma w jednej z list, jej pozycja jest pusta).

Wyniki łączone są po identyfikatorze dokumentu, a nie po tytule.

## Przetwarzanie dokumentów i NER

1. PDF jest odczytywany przez **PyMuPDF** z warstwy tekstowej; TXT w UTF-8 (z fallbackiem CP1252). **OCR nie jest implementowany**. Skany bez warstwy tekstowej, puste lub zbyt krótkie pliki są odrzucane z komunikatem; pozostałe pliki w partii nadal mogą zostać dodane.
2. Czyszczenie usuwa artefakty końców linii i łączy wyrazy rozdzielone znakiem `-` na końcu wiersza. Jeśli na końcu występuje odpowiedni nagłówek `References`/`Bibliography` w drugiej połowie tekstu, bibliografia jest obcinana.
3. Tekst jest dzielony na **fragmenty po 200 słów z krokiem 150** (z nakładaniem się fragmentów), z zachowaniem offsetów znaków.
4. spaCy tworzy lematy pełne i przefiltrowane oraz encje z offsetami. Nazwy encji normalizowane są do `lemma_key` (np. forma dzierżawcza i rodzajnik mogą zostać usunięte).
5. Dokument, chunki, lematy i encje trafiają do SQLite, a kopia oryginalnego pliku do `data/files/`. Embeddingi chunków są zapisywane jako wektory `float32` w SQLite. Po zmianie korpusu indeks TF-IDF i indeks semantyczny są aktualizowane.

Porównanie NER sprowadza wybrane typy spaCy do wspólnych etykiet `PER`, `ORG`, `LOC`, `MISC` i porównuje **nakładające się zakresy znaków o tym samym typie**. To porównanie zgodności predykcji, nie automatyczna ocena jakości względem ręcznie oznaczonego zbioru. Wyniki modelu Hugging Face **nie są zapisywane do bazy**.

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
```

Testy embeddingów używają `FakeEmbedder`, a testy arXiv — klienta testowego, dzięki czemu nie wymagają pobierania modeli ani połączenia z API. Zaliczenie testów automatycznych **nie zastępuje testu ręcznego** z rzeczywistymi modelami i oknem aplikacji.

## Końcowa lista kontrolna — test ręczny (Task 15)

Test wykonuj **na osobnej, pustej bazie**, aby nie utracić wcześniejszych danych. Najprościej w nowym oknie CMD wybrać tymczasowy katalog przez `EDT_DATA_DIR`, a potem uruchomić aplikację:

```cmd
set EDT_DATA_DIR=%TEMP%\edt2-final-check
uv run edt
```

Przed testem upewnij się, że wskazany katalog nie zawiera ważnych danych; jeśli był już używany, wybierz nową nazwę. Następnie przejdź przez następujący scenariusz:

- [ ] **Start:** otwiera się okno EDT2, zakładka Statystyki pokazuje „Brak danych”, a GUI pozostaje responsywne.
- [ ] **arXiv:** pobierz **30** prac dla zapytania `retrieval augmented generation`. Sprawdź liczbę dodanych/pominiętych/błędów, listę dokumentów i możliwość podglądu tekstu.
- [ ] **Pliki z dysku:** dodaj **1 anglojęzyczny TXT i 1 anglojęzyczny PDF** z warstwą tekstową (po co najmniej 50 znaków). Sprawdź metadane i podświetlone encje.
- [ ] **Duplikaty:** ponów import tego samego TXT lub arXiv ID. Dokument powinien zostać pominięty, bez utworzenia kolejnej pozycji.
- [ ] **Trzy zapytania:** przetestuj słowo `transformer`, frazę `"neural network"` oraz opis `making language models cite their sources`; w trybie porównania sprawdź trzy listy, tabelę pozycji, overlap@k i Jaccard@k.
- [ ] **Filtr NER:** ustaw typ encji `ORG` (ewentualnie wybierz występującą encję w zakładce Encje NER) i sprawdź, czy wyniki wyszukiwania ograniczają się do pasujących dokumentów.
- [ ] **Okno dokumentu:** otwórz dokument z podświetlonymi encjami, wybierz „Porównaj z HuggingFace NER” i sprawdź zestawienie. Przy pierwszym użyciu model może zostać pobrany.
- [ ] **Statystyki:** sprawdź histogram długości dokumentów, 20 najczęstszych terminów, rozkład typów encji i liczniki źródeł.
- [ ] **Usuwanie:** usuń dokument, odśwież statystyki i ponów wyszukiwanie. Usunięty dokument nie powinien wrócić do wyników.
- [ ] **Responsywność:** podczas pobierania dokumentów, przetwarzania NLP i generowania embeddingów okno nie powinno się trwale zawiesić.

Wynik tego testu trzeba potwierdzić na komputerze z działającym GUI, połączeniem internetowym i docelowymi modelami. Pobranie 30 prac może częściowo się nie udać z przyczyn sieciowych; wtedy w raporcie powinny pojawić się błędy poszczególnych pozycji, a już zaimportowane dokumenty powinny pozostać w bazie.

## Ograniczenia

- Aplikacja przetwarza **dokumenty anglojęzyczne**; używanie modeli wielojęzycznych nie oznacza przetestowanej obsługi innych języków.
- PDF-y skanowane bez warstwy tekstowej wymagają wcześniejszego OCR w zewnętrznym narzędziu.
- Trwała baza i kopie dokumentów są lokalne; nie ma synchronizacji między komputerami.
- TF-IDF i semantyka przebudowują indeksy w pamięci na podstawie SQLite. Większy korpus zużyje więcej pamięci RAM, a generowanie embeddingów może potrwać.
- Modele statystyczne NER mogą przypisywać tej samej nazwie różne etykiety zależnie od kontekstu; porównanie spaCy/HF jest analizą zgodności, nie ręcznie zweryfikowaną miarą jakości.
