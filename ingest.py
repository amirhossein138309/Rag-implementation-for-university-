import json
import logging
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from utils import get_db
from detect_lang import detect_language
from Scripts.normalize import normalize_fa

MODEL_NAME = 'paraphrase-multilingual-mpnet-base-v2'

def ingest(json_path: str = 'data/papers.json') -> None:

    model = SentenceTransformer(MODEL_NAME)
    db = get_db()
    collection = db.papers

    with open(json_path, 'r', encoding='utf-8') as f:
        papers = json.load(f)

    for url, p in tqdm(papers.items(), desc="Ingesting"):
        try:
            title = p.get('title', '')
            abstract = p.get('abstract', '')
            combined = f"{title}. {abstract}"

            lang = detect_language(combined)

            if lang == 'fa':
                title = normalize_fa(title)
                abstract = normalize_fa(abstract)
                combined = f"{title}. {abstract}"

            emb = model.encode(combined)

            doc = {
                'url': url,
                'title': title,
                'abstract': abstract,
                'authors': p.get('authors', []),
                'language': lang,
                'embedding': emb.tolist()
            }

            collection.insert_one(doc)

            # print(f"✅ Saved: {title[:60]}... | Lang={lang} | Emb.len={len(emb)}")

        except Exception as e:
            print(f"⚠️ Error at {url}: {e}")
            logging.error(f"Error at {url}: {e}")

    print('✅ Ingest finished.')
    logging.info("Ingest finished successfully.")


if __name__ == '__main__':
    ingest()
