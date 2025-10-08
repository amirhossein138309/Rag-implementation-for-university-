import re


def normalize_fa(text: str) -> str:
    """یک نرمال‌سازی ساده برای متون فارسی:
    - تعویض کلمات عربی-فارسی مشابه
    - حذف نیم‌فاصله (ZWNJ) یا تبدیل آن به فاصله
    - فشرده کردن فاصله‌ها
    """
    if not text:
        return text
    text = text.replace('ي', 'ی').replace('ك', 'ک')
    text = text.replace('\u200c', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text