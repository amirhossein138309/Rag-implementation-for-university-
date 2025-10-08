import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from utils import get_db
from detect_lang import detect_language
from Scripts.normalize import normalize_fa
from bson.objectid import ObjectId

FAISS_PATH = './faiss_index.bin'
MAPPING_PATH = './faiss_mappings.json'
EMBED_MODEL = 'paraphrase-multilingual-mpnet-base-v2'
RERANKER = 'cross-encoder/ms-marco-MiniLM-L-6-v2'


SIMILARITY_THRESHOLD = 0.3  

_embedder = SentenceTransformer(EMBED_MODEL)
_reranker = CrossEncoder(RERANKER)


def _load_index():
    index = faiss.read_index(FAISS_PATH)
    with open(MAPPING_PATH, 'r', encoding='utf-8') as f:
        ids = json.load(f)
    return index, ids


def search_and_rerank(query: str, top_k: int = 5, pre_k: int = 50):
    lang = detect_language(query)
    if lang == 'fa':
        q = normalize_fa(query)
    else:
        q = query

    q_emb = _embedder.encode(q)
    q_emb = np.array([q_emb]).astype('float32')
    faiss.normalize_L2(q_emb)

    index, ids = _load_index()
    D, I = index.search(q_emb, pre_k)
    idxs = I[0].tolist()

    db = get_db()
    candidates = []
    for idx in idxs:
        if idx < 0 or idx >= len(ids):
            continue
        doc_id = ids[idx]
        doc = db.papers.find_one({'_id': ObjectId(doc_id)})
        if doc:
            candidates.append(doc)

    if not candidates:
        return []

    pairs = [(q, (c.get('abstract') or c.get('title') or '')) for c in candidates]
    scores = _reranker.predict(pairs)

    ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])

    filtered = [(doc, score) for doc, score in ranked if score >= SIMILARITY_THRESHOLD]

    final = filtered[:top_k]

    results = []
    for doc, score in final:
        results.append({
            'id': str(doc['_id']),
            'title': doc.get('title'),
            'abstract': doc.get('abstract'),
            'authors': doc.get('authors'),
            'language': doc.get('language'),
            'score': float(score)
        })
    return results


if __name__ == '__main__':
    q = "deep learning for medical image analysis"
    res = search_and_rerank(q, top_k=5)
    for r in res:
        print(f"{r['title']} | {r['authors']} | score={r['score']:.4f}")
