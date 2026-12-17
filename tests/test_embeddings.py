from pathlib import Path

import numpy as np
import pytest

from src import embeddings
from src.ingestion import sample_frames


def test_cosine_matches_once_per_unordered_pair_without_self_matches():
    vectors = {
        "c.mp4": np.array([0, 2]),
        "b.mp4": np.array([6, 8]),
        "a.mp4": np.array([3, 4]),
    }
    pairs = embeddings.find_duplicates(vectors)
    assert len(pairs) == 1
    assert (pairs[0].video_a, pairs[0].video_b) == ("a.mp4", "b.mp4")
    assert pairs[0].match_type == "candidate"
    assert pairs[0].cosine_similarity == pytest.approx(1.0)
    assert embeddings.find_duplicates({"only": vectors["a.mp4"]}) == []
    assert embeddings.find_duplicates({}) == []


def test_similarity_must_strictly_exceed_threshold():
    vectors = {"a": np.array([1, 0]), "b": np.array([3, 4])}
    assert embeddings.find_duplicates(vectors, threshold=0.6) == []
    (pair,) = embeddings.find_duplicates(vectors, threshold=0.59)
    assert pair.cosine_similarity == pytest.approx(0.6)


def test_exact_copy_is_one_pair_even_if_the_embeddings_match():
    hashes = {"a": "same", "b": "same", "c": "different"}
    vectors = {"a": np.array([1, 2]), "b": np.array([1, 2])}
    (pair,) = embeddings.find_duplicates(vectors, hashes=hashes)
    assert (pair.video_a, pair.video_b, pair.match_type) == ("a", "b", "exact_copy")
    assert pair.cosine_similarity == pytest.approx(1.0)
    (offline_pair,) = embeddings.find_duplicates({}, hashes=hashes)
    assert offline_pair.match_type == "exact_copy"
    assert offline_pair.cosine_similarity is None


@pytest.mark.parametrize("invalid", [[0, 0], [np.nan, 1], [1, np.inf]])
def test_invalid_embeddings_do_not_produce_a_similarity(invalid):
    with pytest.raises(ValueError, match="embedding"):
        embeddings.find_duplicates({"a": np.array(invalid), "b": np.array([1, 0])})


def test_video_embedding_streams_batches_and_weights_frames_equally():
    batches = []

    def encode(frames):
        batches.append(len(frames))
        return np.stack(frames)

    video = embeddings.VideoEmbedding(encode, batch_size=2)
    video.add(np.array([1.0, 0.0]))
    video.add(np.array([1.0, 0.0]))
    assert batches == [2]
    video.add(np.array([0.0, 1.0]))
    vector = video.finish()
    assert batches == [2, 1]
    np.testing.assert_allclose(vector, np.array([2, 1]) / np.sqrt(5))
    assert np.linalg.norm(vector) == pytest.approx(1.0)


def test_empty_video_has_no_embedding():
    video = embeddings.VideoEmbedding(lambda frames: pytest.fail("Empty inference batch"))
    assert video.finish() is None


def test_missing_weights_never_trigger_implicit_download(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    assert embeddings.load_encoder() is None


def test_cached_pretrained_resnet_detects_the_clean_copy():
    if not embeddings.weights_path().is_file():
        pytest.skip("Pretrained ResNet-18 weights are not cached")
    encoder = embeddings.load_encoder()
    videos = Path(__file__).resolve().parents[1] / "data/test"
    vectors = {}
    for name in ("clean.mp4", "duplicate.mp4"):
        video = embeddings.VideoEmbedding(encoder)
        for _, frame in sample_frames(videos / name, rate=0.1):
            video.add(frame)
        vector = video.finish()
        assert vector.shape == (512,)
        assert np.linalg.norm(vector) == pytest.approx(1)
        vectors[name] = vector
    (pair,) = embeddings.find_duplicates(vectors)
    assert (pair.video_a, pair.video_b) == ("clean.mp4", "duplicate.mp4")
    assert pair.cosine_similarity == pytest.approx(1)
