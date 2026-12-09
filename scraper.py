"""Collect a small set of public agricultural HTML pages and linked PDFs."""
import ssl
import certifi
import hashlib, json, logging, os, re, time, urllib.robotparser
from collections import deque
from urllib.parse import urljoin, urlparse, urldefrag
import fitz
import requests
from bs4 import BeautifulSoup
import truststore
truststore.inject_into_ssl()

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
SKIP = (".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".zip", ".rar",
        ".mp4", ".mp3", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx")

def clean_text(value):
    value = value.replace("\xa0", " ")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n\s*\n+", "\n\n", value)
    return value.strip()

def allowed(url, domains):
    p = urlparse(url)
    host = (p.hostname or "").lower()
    return p.scheme in ("http", "https") and any(host == d or host.endswith("." + d) for d in domains)


def get_robot_parser(start_url, user_agent, timeout=25):
    p = urlparse(start_url)
    robots_url = f"{p.scheme}://{p.netloc}/robots.txt"

    parser = urllib.robotparser.RobotFileParser()
    parser.set_url(robots_url)

    try:
        response = requests.get(
            robots_url,
            headers={"User-Agent": user_agent},
            timeout=timeout,
            verify=certifi.where()
        )
        response.raise_for_status()

        parser.parse(response.text.splitlines())
        logging.info("Successfully checked %s", robots_url)
        return parser

    except Exception as exc:
        logging.warning(
            "Cannot check %s (%s); skipping this host.",
            robots_url, exc
        )
        return None


def extract_pdf(content):
    with fitz.open(stream=content, filetype="pdf") as pdf:
        return clean_text("\n\n".join(page.get_text("text") for page in pdf))

def make_record(name, title, url, kind, text):
    fingerprint = hashlib.sha256((url + text[:1000]).encode("utf-8")).hexdigest()
    return {"id": fingerprint, "source_name": name, "title": title,
            "source_url": url, "document_type": kind, "text": text}

def scrape_site(site, cfg):
    name, domains = site["name"], site["allowed_domains"]
    start = site["start_url"]
    robots = get_robot_parser(
    start,
    cfg["user_agent"],
    cfg["timeout_seconds"]
)
    if robots is None:
        return []
    session = requests.Session()
    session.headers["User-Agent"] = cfg["user_agent"]
    queue, seen, pdf_seen, records = deque([start]), set(), set(), []
    pdf_count = 0
    while queue and len(seen) < cfg["max_pages_per_site"]:
        url = urldefrag(queue.popleft())[0]
        if url in seen or not allowed(url, domains):
            continue
        seen.add(url)
        if not robots.can_fetch(cfg["user_agent"], url):
            logging.info("Robots.txt disallows %s", url)
            continue
        try:
            logging.info("[%s] %s", name, url)
            response = session.get(url, timeout=cfg["timeout_seconds"], allow_redirects=True)
            response.raise_for_status()
            final_url = urldefrag(response.url)[0]
            content_type = response.headers.get("Content-Type", "").lower()
            is_pdf = "application/pdf" in content_type or final_url.lower().endswith(".pdf")
            if is_pdf:
                if final_url in pdf_seen or pdf_count >= cfg["max_pdfs_per_site"]:
                    continue
                pdf_seen.add(final_url)
                text = extract_pdf(response.content)
                if len(text) >= 100:
                    records.append(make_record(name, os.path.basename(urlparse(final_url).path) or "PDF", final_url, "pdf", text))
                    pdf_count += 1
                time.sleep(cfg["request_delay_seconds"])
                continue
            if "text/html" not in content_type:
                continue
            soup = BeautifulSoup(response.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "form"]):
                tag.decompose()
            title = soup.title.get_text(" ", strip=True) if soup.title else final_url
            main = soup.find("main") or soup.find("article") or soup.body or soup
            body_text = clean_text(main.get_text("\n", strip=True))
            if len(body_text) >= 200:
                records.append(make_record(name, title, final_url, "html", body_text))
            for a in soup.find_all("a", href=True):
                link = urldefrag(urljoin(final_url, a["href"]))[0]
                if not allowed(link, domains):
                    continue
                path = urlparse(link).path.lower()
                if path.endswith(".pdf"):
                    if link not in pdf_seen and pdf_count < cfg["max_pdfs_per_site"]:
                        queue.append(link)
                elif not path.endswith(SKIP) and link not in seen:
                    queue.append(link)
        except requests.RequestException as exc:
            logging.warning("Request failed for %s: %s", url, exc)
        except Exception as exc:
            logging.warning("Could not process %s: %s", url, exc)
        time.sleep(cfg["request_delay_seconds"])
    return records

def main():
    with open("config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    os.makedirs(cfg["output_dir"], exist_ok=True)
    collected = []
    for site in cfg["sites"]:
        collected.extend(scrape_site(site, cfg))
    unique = {item["id"]: item for item in collected}
    out = os.path.join(cfg["output_dir"], "agriculture_documents.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for item in unique.values():
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logging.info("Saved %d unique documents to %s", len(unique), out)

if __name__ == "__main__":
    main()
