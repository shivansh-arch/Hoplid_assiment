import math

import numpy as np
import pytest

from aiml.retrieval.chunking import chunk_markdown
from aiml.retrieval.embed import HashingEmbedder
from aiml.retrieval.fusion import rrf
from aiml.retrieval.hybrid import HybridRetriever
from aiml.retrieval.lexical import BM25Index
from aiml.retrieval.metrics import aggregate_to_docs, mrr, ndcg_at_k, recall_at_k
from aiml.retrieval.text import redact_pii, tokenize
from aiml.retrieval.types import Chunk, Hit, matches
from aiml.retrieval.vectorstore import InMemoryVectorStore


def test_ndcg_matches_hand_computed():
    # grades in rank order [2, 0, 1]: DCG = 3 + 0 + 0.5 ; IDCG = 3 + 1/log2(3)
    ranked = ["a", "b", "c"]
    grades = {"a": 2, "b": 0, "c": 1}
    expected = 3.5 / (3 + 1 / math.log2(3))
    assert ndcg_at_k(ranked, grades, 3) == pytest.approx(expected)
    assert ndcg_at_k(["a", "c", "b"], grades, 3) == pytest.approx(1.0)


def test_recall_and_mrr():
    assert recall_at_k(["x", "a", "y", "b"], {"a", "b"}, 2) == 0.5
    assert mrr(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert mrr(["x"], {"a"}) == 0.0


def test_rrf_rewards_agreement():
    fused = dict(rrf([["solo", "both"], ["other", "both"]], k=60))
    # "both" is 2nd in two lists (2/62); "solo" is 1st in only one (1/61).
    assert fused["both"] > fused["solo"]


def test_rrf_is_deterministic_on_ties():
    assert [d for d, _ in rrf([["b"], ["a"]])] == ["a", "b"]


def test_tokenizer_keeps_cpp_and_csharp():
    toks = tokenize("Skilled in C++, C#, C and .NET; built Node.js apps")
    assert {"c++", "c#", "c", ".net", "node.js"} <= set(toks)


def test_pii_stripped_before_indexing():
    text = "Name: Jane Doe\nEmail: jane.doe@example.com Phone: +1 555 010 1234\nSee https://jane.dev"
    clean = redact_pii(text)
    assert "jane.doe@example.com" not in clean and "555 010 1234" not in clean
    assert "Jane Doe" not in clean and "https://jane.dev" not in clean


def test_aggregate_takes_max_per_doc():
    hits = [Hit("r1:0", "r1", 0.4, "dense"), Hit("r1:1", "r1", 0.9, "dense"), Hit("r2:0", "r2", 0.5, "dense")]
    agg = aggregate_to_docs(hits)
    assert [h.doc_id for h in agg] == ["r1", "r2"]
    assert agg[0].score == 0.9


def test_chunker_keeps_numbered_procedure_and_table_whole():
    md = ("## Seal replacement\nIntro paragraph.\n\n1. Isolate the pump.\n2. Drain the casing.\n"
          "3. Replace the seal.\n\n| Torque | Value |\n|---|---|\n| Bolt | 45 Nm |\n")
    chunks = chunk_markdown("M1", md, "Pump manual", {"doc_type": "manual"}, max_chars=60)
    texts = [c.text for c in chunks]
    assert any("1. Isolate" in t and "3. Replace" in t for t in texts)  # list not split
    assert any("| Bolt | 45 Nm |" in t and "| Torque" in t for t in texts)  # table not split
    assert all(t.startswith("Pump manual > Seal replacement") for t in texts)  # heading path carried
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_filters():
    md = {"status": "current", "doc_type": "manual", "acl": ["security"]}
    assert matches(md, {"status": "current"})
    assert matches(md, {"doc_type": {"in": ["manual", "policy"]}})
    assert not matches(md, {"acl": {"any": ["all", "ops"]}})


def _store_with(chunks):
    emb = HashingEmbedder()
    store = InMemoryVectorStore(emb.dim)
    store.upsert(chunks, emb.embed_documents([c.text for c in chunks]))
    return emb, store


def test_vector_store_upsert_is_idempotent_and_delete_works(tmp_path):
    chunks = [Chunk(f"d{i}:0", f"d{i}", f"text about pumps {i}", {"status": "current"}) for i in range(3)]
    emb = HashingEmbedder()
    store = InMemoryVectorStore(emb.dim, persist_dir=tmp_path)
    store.upsert(chunks, emb.embed_documents([c.text for c in chunks]))
    store.upsert(chunks, emb.embed_documents([c.text for c in chunks]))  # same ids again
    assert store.count() == 3
    assert store.delete_doc("d1") == 1
    reloaded = InMemoryVectorStore(emb.dim, persist_dir=tmp_path)  # persisted atomically, reload works
    assert reloaded.count() == 2 and {c.doc_id for c in reloaded.all_chunks()} == {"d0", "d2"}


def test_dense_search_prefilters():
    chunks = [Chunk("a:0", "a", "pump seal torque", {"acl": ["all"]}),
              Chunk("b:0", "b", "pump seal torque secret", {"acl": ["security"]})]
    emb, store = _store_with(chunks)
    hits = store.search(emb.embed_query("pump seal torque"), k=5, filters={"acl": {"any": ["all"]}})
    assert [h.doc_id for h in hits] == ["a"]


def test_hybrid_returns_union_of_lexical_and_dense():
    chunks = [Chunk("a:0", "a", "Kubernetes cluster operations", {}),
              Chunk("b:0", "b", "k8s cluster upgrades", {}),
              Chunk("c:0", "c", "baking bread", {})]
    emb, store = _store_with(chunks)
    bm25 = BM25Index()
    bm25.build(chunks)
    hits = HybridRetriever(store, bm25, emb).search("kubernetes cluster", k=3, mode="hybrid")
    assert hits[0].doc_id == "a"  # matched by both retrievers
    assert all(np.isfinite(h.score) for h in hits)


def test_qdrant_adapter_matches_in_memory_behaviour():
    pytest.importorskip("qdrant_client")
    from aiml.retrieval.vectorstore import QdrantVectorStore

    emb = HashingEmbedder()
    store = QdrantVectorStore(emb.dim, collection="t", path=":memory:")
    chunks = [Chunk("a:0", "a", "pump seal torque", {"acl": ["all"], "status": "current"}),
              Chunk("b:0", "b", "pump seal torque secret", {"acl": ["security"], "status": "current"})]
    store.upsert(chunks, emb.embed_documents([c.text for c in chunks]))
    store.upsert(chunks, emb.embed_documents([c.text for c in chunks]))  # idempotent (deterministic ids)
    assert store.count() == 2
    hits = store.search(emb.embed_query("pump seal torque"), 5, {"acl": {"any": ["all"]}, "status": "current"})
    assert [h.doc_id for h in hits] == ["a"]
    assert store.delete_doc("a") == 1 and store.count() == 1


# ---- scaling fixes: vectorised filters, sparse BM25, atomic replace, batched persistence --------------------
def test_filter_index_agrees_with_matches_on_random_metadata():
    import random

    from aiml.retrieval.types import FilterIndex, matches

    rng = random.Random(7)
    values = ["all", "ops", "security", None, 3]
    metas = []
    for _ in range(300):
        m = {"status": rng.choice(["current", "superseded", None]),
             "doc_type": rng.choice(["manual", "policy", "incident"]),
             "acl": rng.sample(["all", "ops", "security"], rng.randint(0, 3))}
        if rng.random() < 0.2:
            m["acl"] = rng.choice(["ops", "all"])          # scalar where a list is usual
        if rng.random() < 0.1:
            del m["status"]                                 # missing field
        metas.append(m)
    index = FilterIndex(metas)
    for _ in range(200):
        f = {}
        if rng.random() < 0.6:
            f["status"] = rng.choice(["current", "superseded", None])
        if rng.random() < 0.5:
            f["doc_type"] = {"in": rng.sample(["manual", "policy", "incident", "x"], rng.randint(1, 3))}
        if rng.random() < 0.7:
            f["acl"] = {"any": rng.sample(values, rng.randint(1, 3))}
        expected = np.array([matches(m, f) for m in metas])
        assert (index.mask(f) == expected).all(), f


def test_filter_index_falls_back_for_unhashable_filter_values():
    from aiml.retrieval.types import FilterIndex, matches

    metas = [{"tags": ["x"]}, {"tags": "x"}, {}]
    f = {"tags": ["x"]}  # equality against a list: can't be a dict key, so the exact row check is used
    assert FilterIndex(metas).mask(f).tolist() == [matches(m, f) for m in metas] == [True, False, False]


def test_sparse_bm25_scores_match_rank_bm25():
    rank_bm25 = pytest.importorskip("rank_bm25")
    from aiml.retrieval.text import tokenize

    texts = ["pump seal torque 45 Nm", "replace the pump seal", "chiller alarm E101 means low flow",
             "pump pump pump bearing noise", "edge gateway reboot procedure", "seal kit part number",
             "the the the", ""]
    chunks = [Chunk(f"c{i}", f"d{i}", t, {}) for i, t in enumerate(texts)]
    bm25 = BM25Index()
    bm25.build(chunks)
    reference = rank_bm25.BM25Okapi([tokenize(t) for t in texts])
    for q in ["pump seal", "pump pump seal", "alarm E101", "unknown words", "the"]:
        assert np.allclose(bm25.scores(q), reference.get_scores(tokenize(q))), q


def test_replace_doc_swaps_chunks_atomically():
    import threading

    emb = HashingEmbedder()
    store = InMemoryVectorStore(emb.dim)
    old = [Chunk(f"d:v1:{i}", "d", f"old pump text {i}", {"status": "current"}) for i in range(3)]
    store.upsert(old, emb.embed_documents([c.text for c in old]))
    new = [Chunk(f"d:v2:{i}", "d", f"new pump text {i}", {"status": "current"}) for i in range(2)]
    q = emb.embed_query("pump text")
    seen: list[set[str]] = []
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            seen.append({h.chunk_id for h in store.search(q, k=10)})

    t = threading.Thread(target=reader)
    t.start()
    for _ in range(50):  # swap back and forth while the reader searches
        assert store.replace_doc("d", new, emb.embed_documents([c.text for c in new])) == 3
        assert store.replace_doc("d", old, emb.embed_documents([c.text for c in old])) == 2
    stop.set()
    t.join()
    old_ids, new_ids = {c.chunk_id for c in old}, {c.chunk_id for c in new}
    assert seen and all(s in (old_ids, new_ids) for s in seen)  # never empty, never a mix
    assert {c.chunk_id for c in store.all_chunks()} == old_ids


def test_batch_writes_snapshot_once(tmp_path, monkeypatch):
    emb = HashingEmbedder()
    store = InMemoryVectorStore(emb.dim, persist_dir=tmp_path)
    saves = []
    original = store._save
    monkeypatch.setattr(store, "_save", lambda: (saves.append(1), original())[1])
    with store.batch():
        for i in range(20):
            c = [Chunk(f"d{i}:0", f"d{i}", f"text {i}", {})]
            store.upsert(c, emb.embed_documents([x.text for x in c]))
        store.delete_doc("d3")
    assert len(saves) == 1
    assert InMemoryVectorStore(emb.dim, persist_dir=tmp_path).count() == 19


def test_qdrant_replace_doc_removes_only_stale_chunks():
    pytest.importorskip("qdrant_client")
    from aiml.retrieval.vectorstore import QdrantVectorStore

    emb = HashingEmbedder()
    store = QdrantVectorStore(emb.dim, collection="r", path=":memory:")
    old = [Chunk(f"d:v1:{i}", "d", f"old {i}", {}) for i in range(3)] + [Chunk("e:v1:0", "e", "other", {})]
    store.upsert(old, emb.embed_documents([c.text for c in old]))
    new = [Chunk("d:v1:0", "d", "kept id, new text", {}), Chunk("d:v2:9", "d", "brand new", {})]
    assert store.replace_doc("d", new, emb.embed_documents([c.text for c in new])) == 2
    assert {c.chunk_id for c in store.all_chunks()} == {"d:v1:0", "d:v2:9", "e:v1:0"}
