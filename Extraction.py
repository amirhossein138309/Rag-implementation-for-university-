import json
import asyncio
import aiohttp
from bs4 import BeautifulSoup
import async_timeout

def get_all_links(data):
    links = []
    if isinstance(data, dict):
        for value in data.values():
            links.extend(get_all_links(value))
    elif isinstance(data, list):
        for item in data:
            links.extend(get_all_links(item))
    elif isinstance(data, str):
        if data.startswith('https://profdoc.um.ac.ir/paper-abstract-') and data.endswith('.html'):
            links.append(data)
    return links

async def fetch_page(session, link):
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'}
        async with async_timeout.timeout(10): 
            async with session.get(link, headers=headers) as response:
                response.raise_for_status()
                return await response.text()
    except Exception:
        return None

async def process_link(session, link, index, total_links):
    print(f"{index}/{total_links}")
    try:
        html = await fetch_page(session, link)
        if not html:
            return link, {'rtl_texts': [], 'title': '', 'authors': [], 'abstract': ''}

        
        soup = BeautifulSoup(html, 'html.parser')
        p_tags = soup.find_all('p', attrs={'style': 'text-align:right; direction:rtl'})
        rtl_texts = [p.get_text(strip=True) for p in p_tags]

        title = ""
        h4_tags = soup.find_all('h4')
        for h4 in h4_tags:
            title_span = h4.find('span', attrs={'dir': 'rtl'})
            if title_span:
                title = title_span.get_text(strip=True)
                break

        authors = []
        authors_span = soup.find('span', string='Authors')
        if authors_span:
            next_siblings = authors_span.find_all_next('a', href=lambda href: href and 'list-writer-' in href)
            authors = [a.get_text(strip=True) for a in next_siblings]

        abstract = ""
        abstract_h4 = soup.find('h4', string='Abstract')
        if abstract_h4:
            abstract_div = abstract_h4.find_next('div', attrs={'style': 'color:#555555;line-height:20pt'})
            if abstract_div:
                abstract_p = abstract_div.find('p', attrs={'style': 'text-align:left; direction:ltr'})
                if abstract_p:
                    abstract = abstract_p.get_text(strip=True)
        authors_str = ", ".join(authors) if authors else "نامشخص"
        title_str = title if title else "عنوان نامشخص"
        print(f"👨‍🏫 {authors_str} — 📝 {title_str}")

        return link, {
            'rtl_texts': rtl_texts,
            'title': title,
            'authors': authors,
            'abstract': abstract
        }

    except Exception:
        return link, {'rtl_texts': [], 'title': '', 'authors': [], 'abstract': ''}

async def main():
    with open('professors_norm.json', 'r', encoding='utf-8') as f:
        input_data = json.load(f)

    article_links = get_all_links(input_data)
    total_links = len(article_links)

    results = {}

    async with aiohttp.ClientSession() as session:
        tasks = [process_link(session, link, i + 1, total_links) for i, link in enumerate(article_links)]
        concurrency_limit = asyncio.Semaphore(10) 
        async def limited_task(task):
            async with concurrency_limit:
                return await task
        results_list = await asyncio.gather(*[limited_task(task) for task in tasks], return_exceptions=True)

        
        for item in results_list:
            if isinstance(item, Exception):
                continue
            link, result = item
            results[link] = result

            authors_str = ", ".join(result['authors']) if result['authors'] else "نامشخص"
            title_str = result['title'] if result['title'] else "عنوان نامشخص"
            print(f"👨‍🏫 {authors_str} — 📝 {title_str}")

    with open('output.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print("\n✅ Extraction complete. Results saved to 'output.json'.")

if __name__ == "__main__":
    asyncio.run(main())
