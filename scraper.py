import os
import json
import time
import hashlib
import requests
from urllib.parse import urljoin, urlparse, urldefrag
from urllib.robotparser import RobotFileParser
from pathlib import Path
from bs4 import BeautifulSoup
from tqdm import tqdm

# Konfiguration
ROOT_URL = "https://www.riksbank.se"

# Vi kör whitelist-strategi för HTML för att få bra kvalitet på datan
# Men för PDF:er (som ofta ligger under globalassets) tillåter vi bredare
ALLOWED_SECTIONS = [
    "https://www.riksbank.se/sv/penningpolitik/",
    "https://www.riksbank.se/sv/finansiell-stabilitet/",
    "https://www.riksbank.se/sv/press-och-publicerat/",
    "https://www.riksbank.se/sv/betalningar-och-kontanter/",
    "https://www.riksbank.se/sv/kunskapscentrum/",
    "https://www.riksbank.se/sv/om-riksbanken/" # Bra info om organisationen
]

STOP_PREFIXES = [
    "https://www.riksbank.se/sv/statistik/",
    "https://www.riksbank.se/en/statistics/",
    "https://www.riksbank.se/sv/sok/",
    "https://www.riksbank.se/sv/kalender/",
    "https://www.riksbank.se/sv/om-riksbanken/lediga-jobb/", # Irrelevant för RAG
    # OBS: globalassets borttaget härifrån för att tillåta PDF:er
]

ALLOWED_DOMAINS = ["www.riksbank.se"]
USER_AGENT = "RiksbankRAG-Educational/1.0"
RAW_FILES_DIR = Path("raw_files")
STATE_FILE = RAW_FILES_DIR / "crawler_state.json"
INDEX_FILE = RAW_FILES_DIR / "index.jsonl"

# Inställningar
DELAY = 0.2            
MAX_PAGES = 20000        
MAX_RETRIES = 3         # Vid 429/503 fel

class RiksbankScraper:
    def __init__(self):
        self.visited = set()
        self.queue = []
        self.robot_parser = RobotFileParser()
        self.stats = {
            'html': 0,
            'pdf': 0,
            'bytes': 0,
            'errors': 0,
            'skipped': 0
        }
        self.setup_directories()
        self.load_state()
        self.setup_robots_txt()

    def setup_directories(self):
        RAW_FILES_DIR.mkdir(exist_ok=True)

    def setup_robots_txt(self):
        robots_url = urljoin(ROOT_URL, "/robots.txt")
        print(f"Läser robots.txt från {robots_url}...")
        self.robot_parser.set_url(robots_url)
        try:
            self.robot_parser.read()
        except Exception as e:
            print(f"Kunde inte läsa robots.txt: {e}. Fortsätter försiktigt.")

    def load_state(self):
        if STATE_FILE.exists():
            try:
                with open(STATE_FILE, 'r', encoding='utf-8') as f:
                    state = json.load(f)
                    self.visited = set(state.get('visited', []))
                    self.queue = state.get('queue', [])
                    self.stats = state.get('stats', self.stats)
                print(f"Återupptog session: {len(self.visited)} besökta, {len(self.queue)} i kö.")
            except Exception as e:
                print(f"Kunde inte ladda state-fil: {e}. Startar om.")
                self.queue = [ROOT_URL]
        else:
            self.queue = [ROOT_URL]

    def save_state(self):
        state = {
            'visited': list(self.visited),
            'queue': self.queue,
            'stats': self.stats
        }
        with open(STATE_FILE, 'w', encoding='utf-8') as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

    def can_fetch(self, url):
        try:
            return self.robot_parser.can_fetch(USER_AGENT, url)
        except:
            return True

    def is_valid_url(self, url):
        # Ta bort fragment (#...)
        url, _ = urldefrag(url)
        parsed = urlparse(url)
        
        # 1. Kolla domän
        if parsed.netloc not in ALLOWED_DOMAINS:
            return False
        
        # 2. PDF-undantag: Alltid tillåtet om det är en PDF (även i globalassets)
        if url.lower().endswith('.pdf'):
            # Men kolla ändå explicita stopp-prefix som statistik som vi verkligen inte vill ha
            # T.ex. om det finns statistik-rapporter som PDF kanske vi vill skippa dem?
            # Kravet var "inte statistik", så vi kollar STOP_PREFIXES även för PDF
            for prefix in STOP_PREFIXES:
                if url.startswith(prefix):
                    return False
            return True

        # 3. Kolla stopp-prefix (Blacklist)
        for prefix in STOP_PREFIXES:
            if url.startswith(prefix):
                return False

        # 4. Kolla tillåtna sektioner (Whitelist) för HTML
        # Vi tillåter ROOT_URL för att kunna starta
        if url == ROOT_URL or url == ROOT_URL + "/":
            return True
            
        is_allowed = False
        for section in ALLOWED_SECTIONS:
            if url.startswith(section):
                is_allowed = True
                break
        
        if not is_allowed:
            return False
        
        return True

    def get_file_hash(self, url):
        return hashlib.md5(url.encode('utf-8')).hexdigest()

    def save_raw_file(self, url, content, content_type, status_code):
        file_hash = self.get_file_hash(url)
        
        # Bestäm filändelse
        ext = ".html"
        if "pdf" in content_type.lower():
            ext = ".pdf"
            self.stats['pdf'] += 1
        elif "image" in content_type.lower():
            return None # Vi sparar inte bilder just nu
        else:
            self.stats['html'] += 1
        
        self.stats['bytes'] += len(content)

        filename = f"{file_hash}{ext}"
        file_path = RAW_FILES_DIR / filename
        
        # Spara filen
        mode = 'wb' if isinstance(content, bytes) else 'w'
        with open(file_path, mode) as f:
            if mode == 'w':
                f.write(content)
            else:
                f.write(content)
                
        # Spara metadata till index (append)
        metadata = {
            "url": url,
            "file_path": str(file_path),
            "content_type": content_type,
            "timestamp": time.time(),
            "status_code": status_code,
            "size_bytes": len(content)
        }
        
        with open(INDEX_FILE, 'a', encoding='utf-8') as f:
            f.write(json.dumps(metadata, ensure_ascii=False) + "\n")
            
        return file_path

    def run(self):
        print(f"🚀 Startar skrapning av {ROOT_URL}")
        print(f"   Sparar både HTML och PDF")
        print(f"   Max sidor: {MAX_PAGES}")
        print(f"   Delay: {DELAY}s")
        
        try:
            # Initialisera tqdm
            pbar = tqdm(total=MAX_PAGES, unit="sidor")
            pbar.update(len(self.visited))
            
            while self.queue and len(self.visited) < MAX_PAGES:
                url = self.queue.pop(0)
                
                # Normalisera URL
                url, _ = urldefrag(url)
                
                if url in self.visited:
                    continue
                    
                if not self.is_valid_url(url):
                    self.visited.add(url)
                    self.stats['skipped'] += 1
                    continue

                if not self.can_fetch(url):
                    # pbar.write(f"Skippar {url} (robots.txt)")
                    self.visited.add(url)
                    self.stats['skipped'] += 1
                    continue

                # Uppdatera beskrivning med nuvarande filtyp gissning
                is_pdf = url.lower().endswith('.pdf')
                type_icon = "📄" if is_pdf else "🌐"
                short_url = url.replace("https://www.riksbank.se", "")
                if len(short_url) > 40:
                    short_url = "..." + short_url[-37:]
                
                pbar.set_description(f"{type_icon} {short_url}")

                # Retry loop
                retries = 0
                while retries < MAX_RETRIES:
                    try:
                        headers = {"User-Agent": USER_AGENT}
                        response = requests.get(url, headers=headers, timeout=15)
                        
                        if response.status_code == 429 or response.status_code == 503:
                            # Rate limit hit
                            wait_time = (retries + 1) * 5
                            pbar.write(f"⚠️  Rate limit (429/503). Väntar {wait_time}s...")
                            time.sleep(wait_time)
                            retries += 1
                            continue
                        
                        response.raise_for_status()
                        
                        content_type = response.headers.get('Content-Type', '').lower()
                        
                        # Spara fil
                        self.save_raw_file(url, response.content, content_type, response.status_code)
                        
                        # Om HTML, leta länkar
                        if "text/html" in content_type:
                            try:
                                soup = BeautifulSoup(response.content, 'html.parser')
                                new_links = 0
                                for link in soup.find_all('a', href=True):
                                    href = link['href']
                                    full_url = urljoin(url, href)
                                    full_url, _ = urldefrag(full_url)
                                    
                                    # Lägg till i kön om den är giltig och inte besökt/kötad
                                    if (full_url not in self.visited and 
                                        full_url not in self.queue):
                                        # Vi kollar validitet här för att spara minne i kön, 
                                        # men vi kollar igen när vi poppar för säkerhets skull
                                        if self.is_valid_url(full_url):
                                            self.queue.append(full_url)
                                            new_links += 1
                            except Exception as e:
                                pbar.write(f"Fel vid länkparsning: {e}")

                        break # Success, bryt retry loop

                    except Exception as e:
                        pbar.write(f"❌ Fel vid {url}: {e}")
                        self.stats['errors'] += 1
                        break
                
                self.visited.add(url)
                pbar.update(1)
                
                # Uppdatera snygg status
                data_mb = self.stats['bytes'] / (1024 * 1024)
                pbar.set_postfix({
                    'HTML': self.stats['html'],
                    'PDF': self.stats['pdf'],
                    'MB': f"{data_mb:.1f}",
                    'Q': len(self.queue)
                })
                
                # Spara state ibland
                if len(self.visited) % 20 == 0:
                    self.save_state()
                    
                time.sleep(DELAY)

            pbar.close()

        except KeyboardInterrupt:
            print("\n🛑 Avbryter... sparar state.")
        finally:
            self.save_state()
            print("\n📊 Skrapning avslutad (eller avbruten).")
            print(f"   HTML-sidor: {self.stats['html']}")
            print(f"   PDF-filer:  {self.stats['pdf']}")
            print(f"   Totalt data: {self.stats['bytes'] / (1024*1024):.2f} MB")
            print(f"   Fel:        {self.stats['errors']}")
            print(f"   Kvar i kö:  {len(self.queue)}")

if __name__ == "__main__":
    scraper = RiksbankScraper()
    scraper.run()
