from __future__ import annotations

import numpy as np

from thumbwalk.corpus import Corpus
from tests.conftest import EMBEDDING_DIM, N_CLUSTERS, N_OUTLIERS, POINTS_PER_CLUSTER, write_synthetic_corpus_dir


def test_shapes_and_alignment(synthetic_corpus: Corpus) -> None:
    n_items = POINTS_PER_CLUSTER * N_CLUSTERS + N_OUTLIERS
    assert len(synthetic_corpus) == n_items
    assert synthetic_corpus.embeddings.shape == (n_items, EMBEDDING_DIM)
    assert synthetic_corpus.embedding_dim == EMBEDDING_DIM
    assert len(synthetic_corpus.ids) == n_items
    assert len(synthetic_corpus.paths) == n_items
    assert synthetic_corpus.kmeans_labels.shape == (n_items,)
    assert synthetic_corpus.hdbscan_labels.shape == (n_items,)
    for arr in synthetic_corpus.complexity.values():
        assert arr.shape == (n_items,)


def test_id_row_roundtrip(synthetic_corpus: Corpus) -> None:
    for row in range(len(synthetic_corpus)):
        item_id = synthetic_corpus.id_at(row)
        assert synthetic_corpus.row(item_id) == row


def test_hdbscan_outliers_present(synthetic_corpus: Corpus) -> None:
    n_outliers = int(np.sum(synthetic_corpus.hdbscan_labels == -1))
    assert n_outliers == N_OUTLIERS


def test_kneighbors_excludes_self(synthetic_corpus: Corpus) -> None:
    rows, distances = synthetic_corpus.kneighbors(0, k=5)
    assert 0 not in rows
    assert len(rows) == 5
    assert np.all(np.diff(distances) >= 0)  # sorted ascending


def test_load_round_trip(tmp_path) -> None:
    corpus_dir = write_synthetic_corpus_dir(tmp_path)
    loaded = Corpus.load(corpus_dir)

    n_items = POINTS_PER_CLUSTER * N_CLUSTERS + N_OUTLIERS
    assert len(loaded) == n_items
    assert loaded.ids[0] == "item_0000"
    assert loaded.manifest["embedder"] == "synthetic"
    np.testing.assert_array_equal(loaded.kmeans_labels.shape, (n_items,))
    np.testing.assert_array_equal(loaded.hdbscan_labels.shape, (n_items,))
    assert set(loaded.complexity.keys()) == {"entropy", "jpeg_ratio", "edge_density"}
    assert len(loaded.channels) == n_items
    assert loaded.popularity.shape == (n_items,)


def test_channels_default_to_one_per_item_when_absent() -> None:
    corpus = Corpus(
        embeddings=np.random.default_rng(0).normal(size=(5, 4)).astype(np.float32),
        ids=[f"item_{i}" for i in range(5)],
        paths=[f"/fake/{i}.jpg" for i in range(5)],
        kmeans_labels=np.zeros(5, dtype=int),
        hdbscan_labels=np.zeros(5, dtype=int),
        complexity={},
        manifest={},
    )
    assert corpus.channels == corpus.ids
    assert corpus.n_channels == 5
    np.testing.assert_array_equal(corpus.popularity, np.ones(5))


def test_rows_of_channel_groups_shared_channel() -> None:
    corpus = Corpus(
        embeddings=np.random.default_rng(0).normal(size=(4, 4)).astype(np.float32),
        ids=[f"item_{i}" for i in range(4)],
        paths=[f"/fake/{i}.jpg" for i in range(4)],
        kmeans_labels=np.zeros(4, dtype=int),
        hdbscan_labels=np.zeros(4, dtype=int),
        complexity={},
        manifest={},
        channels=["a", "b", "a", "b"],
    )
    np.testing.assert_array_equal(corpus.rows_of_channel("a"), np.array([0, 2]))
    np.testing.assert_array_equal(corpus.rows_of_channel("b"), np.array([1, 3]))
    assert corpus.n_channels == 2


def _tiny_corpus(pixels=None) -> Corpus:
    return Corpus(
        embeddings=np.random.default_rng(0).normal(size=(4, 4)).astype(np.float32),
        ids=[f"item_{i}" for i in range(4)],
        paths=[f"/fake/{i}.jpg" for i in range(4)],
        kmeans_labels=np.zeros(4, dtype=int),
        hdbscan_labels=np.zeros(4, dtype=int),
        complexity={},
        manifest={},
        pixels=pixels,
    )


def test_pixels_are_optional_and_absent_by_default() -> None:
    corpus = _tiny_corpus()
    assert corpus.has_pixels is False
    assert corpus.pixels is None
    with np.testing.assert_raises(ValueError):
        corpus.pixels_by_row(0)


def test_pixels_round_trip_and_accessors(tmp_path) -> None:
    pixels = np.linspace(0.0, 1.0, 4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8)
    corpus = _tiny_corpus(pixels=pixels)

    assert corpus.has_pixels is True
    assert corpus.pixel_shape == (8, 8)
    np.testing.assert_allclose(corpus.pixels_by_row(2), pixels[2])

    corpus.save(tmp_path)
    assert (tmp_path / "pixels.npy").exists()
    reloaded = Corpus.load(tmp_path)
    assert reloaded.has_pixels is True
    np.testing.assert_allclose(reloaded.pixels_by_row(2), pixels[2])


def test_pixels_length_must_match_n_items() -> None:
    with np.testing.assert_raises(ValueError):
        _tiny_corpus(pixels=np.zeros((3, 8, 8), dtype=np.float32))
