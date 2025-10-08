import faiss
import numpy as np
import json
from utils import get_db

FAISS_PATH = './faiss_index.bin'
MAPPING_PATH = './faiss_mappings.json'


def build_index():
    db = get_db()
    docs = list(db.papers.find({'embedding': {'$exists': True}}))
    if not docs:
        print('No documents with embeddings found in MongoDB.')
        return

    embeddings = np.array([doc['embedding'] for doc in docs]).astype('float32')
    faiss.normalize_L2(embeddings)

    d = embeddings.shape[1]
    print (d)
    print (embeddings.shape[0])
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)

    faiss.write_index(index, FAISS_PATH)

    ids = [str(doc['_id']) for doc in docs]
    with open(MAPPING_PATH, 'w', encoding='utf-8') as f:
        json.dump(ids, f, ensure_ascii=False)

    print(f'Built FAISS index with {len(ids)} vectors. Saved to {FAISS_PATH}')


if __name__ == '__main__':
    build_index()