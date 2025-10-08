from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0


def detect_language(text: str) -> str:
    try:
        lang = detect(text)
        if lang.startswith('fa'):
            return 'fa'
        return 'en'
    except Exception:
        for ch in text:
            if '\u0600' <= ch <= '\u06FF':
                return 'fa'
        return 'en'