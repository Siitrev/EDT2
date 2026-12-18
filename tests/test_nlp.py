"""Task 6: lemmatization and NER with exact source offsets (offline tests)."""

from __future__ import annotations

from edt.ingest.chunker import make_chunks
from edt.nlp.pipeline import MAX_BLOCK_CHARS, NlpPipeline, _iter_text_blocks, normalize_entity


def test_pipeline_loads_model_lazily():
    pipeline = NlpPipeline("en_core_web_sm")
    assert pipeline.model_name == "en_core_web_sm"
    assert pipeline._nlp is None


def test_entities_offsets_match_text(nlp):
    text = "Google researchers in London worked with Microsoft and Alice Smith in 2024."
    analysis = nlp.analyze(text, make_chunks(text))
    assert analysis.entities
    assert all(text[e.start:e.end] == e.text for e in analysis.entities)
    assert all(e.start < e.end and e.model == "spacy" for e in analysis.entities)
    assert any(e.label in {"ORG", "GPE", "PERSON"} for e in analysis.entities)


def test_normalize_possessive_and_article(nlp):
    company = nlp.nlp("Google's")
    place = nlp.nlp("the United States")
    assert normalize_entity(company[:]) == "google"
    assert normalize_entity(place[:]) == "united states"
    assert nlp.normalize_entity(place[:]) == "united states"


def test_lemmas_filtered_drops_stopwords(nlp):
    text = "The networks were trained."
    result = nlp.analyze(text, make_chunks(text))
    assert "network" in result.lemmas_filtered.split()
    assert "train" in result.lemmas_filtered.split()
    assert "the" in result.lemmas_all.split()
    assert "the" not in result.lemmas_filtered.split()
    assert "were" not in result.lemmas_filtered.split()


def test_block_split_offsets(nlp):
    text = ("Researchers study language models and search systems.\n\n" * 270)
    text += "Alice Smith founded Google in London."
    blocks = list(_iter_text_blocks(text))
    assert len(text) > 12_000
    assert len(blocks) >= 3
    assert max(map(lambda b: len(b[0]), blocks)) <= MAX_BLOCK_CHARS
    assert "".join(block for block, _ in blocks) == text
    assert all(text[pos:pos + len(block)] == block for block, pos in blocks)

    result = nlp.analyze(text, make_chunks(text))
    assert result.entities
    google = [e for e in result.entities if e.text == "Google"]
    assert google
    assert google[-1].start > 12_000
    assert all(text[e.start:e.end] == e.text for e in result.entities)


def test_chunk_lemmas_count_equals_chunks(nlp):
    text = " ".join("network" for _ in range(450))
    chunks = make_chunks(text)
    result = nlp.analyze(text, chunks)
    assert len(chunks) == 3
    assert len(result.chunk_lemmas) == len(chunks)
    assert [len(pair[0].split()) for pair in result.chunk_lemmas] == [200, 200, 150]
    assert all(pair[0] == pair[1] for pair in result.chunk_lemmas)


def test_lemmatize_query(nlp):
    all_lemmas, filtered = nlp.lemmatize_query("The networks were trained")
    assert "the" in all_lemmas
    assert "network" in filtered
    assert "train" in filtered
    assert "the" not in filtered
    assert "were" not in filtered


def test_empty_document_and_query(nlp):
    result = nlp.analyze("", [])
    assert result.lemmas_all == ""
    assert result.lemmas_filtered == ""
    assert result.entities == []
    assert result.chunk_lemmas == []
    assert nlp.lemmatize_query("") == ([], [])


def test_overlap_token_is_assigned_to_both_chunks(nlp):
    text = " ".join(["network"] * 450)
    chunks = make_chunks(text, words=200, stride=150)
    result = nlp.analyze(text, chunks)
    assert len(result.lemmas_all.split()) == 450
    assert len(result.chunk_lemmas[0][0].split()) == 200
    assert len(result.chunk_lemmas[1][0].split()) == 200
    assert len(result.chunk_lemmas[2][0].split()) == 150
    assert sum(len(all_.split()) for all_, _ in result.chunk_lemmas) == 550


def test_block_split_handles_long_word_without_losing_chars():
    text = "x" * (MAX_BLOCK_CHARS + 27)
    blocks = list(_iter_text_blocks(text))
    assert len(blocks) == 2
    assert "".join(b for b, _ in blocks) == text
    assert [len(b) for b, _ in blocks] == [MAX_BLOCK_CHARS, 27]
