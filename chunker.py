import json
from pathlib import Path
from typing import List, Dict, Any, Protocol

# ==========================================
# 1. CHUNKING - INTRODUKTION
# ==========================================
#
# I detta steg ska vi ta våra råa textfiler (från skrapningen) och
# dela upp dem i mindre "chunks" som är lämpliga för vår LLM.
#
# Målet är att skapa chunks som:
# 1. Inte är för långa (rymms i context window)
# 2. Är semantiskt sammanhållna (innehåller en komplett tanke/stycke)
# 3. Har bra metadata (så vi vet var de kommer ifrån)
#
# Vi ska implementera tre olika strategier för detta.

# Konstanter för chunking (dessa kan ni justera)
CHUNK_SIZE = 1000  # Max antal tecken eller tokens per chunk
OVERLAP = 200      # Antal tecken som överlappar mellan chunks
DATA_DIR = Path("data")
RAW_FILES_DIR = Path("raw_files")
OUTPUT_FILE = DATA_DIR / "chunks/chunks.jsonl"

# ==========================================
# 2. ÖNSKAT RESULTATFORMAT (SCHEMA)
# ==========================================
# Varje chunk som sparas SKA följa detta JSON-format:
# {
#    "chunk_id": "doc_001",         # Unikt ID för chunken
#    "text": "...",                 # Själva textinnehållet
#    "metadata": {
#      "source_url": "https://...", # URL till källan
#      "source_title": "...",       # Titel på dokumentet
#      "section": "...",            # (Optional) Vilken sektion/rubrik
#      "strategy": "...",           # Vilken strategi som användes (t.ex. "structural_html")
#      "previous_chunk_id": "...",  # (Optional) ID på föregående chunk (för kontext)
#      "next_chunk_id": "...",      # (Optional) ID på nästa chunk
#      "token_count": 150           # Antal tokens/tecken
#    }
# }
#
# Detta format säkerställer att vi har all info vi behöver senare.

class ChunkingStrategy(Protocol):
    """Interface som alla era chunkers bör följa."""
    def chunk(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        ...

class SlidingWindowChunker:
    """
    Strategi 1: Sliding Window (Naiv)
    
    Denna strategi behandlar texten som en lång sträng och klipper den
    i bitar med fast storlek och ett visst överlapp.
    
    Algorithm:
    1. Starta vid index 0
    2. Ta en bit text av längden CHUNK_SIZE
    3. Spara som chunk
    4. Flytta start-indexet framåt med (CHUNK_SIZE - OVERLAP)
    5. Repetera tills texten är slut
    
    Fördelar: Enkel, garanterar att inget missas.
    Nackdelar: Bryter meningar/stycken mitt i, ignorerar dokumentstruktur.
    """
    def chunk(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        # TODO: Implementera sliding window logik här
        # Se till att resultatet matchar schemat ovan!
        raise NotImplementedError("Implementera Sliding Window-strategin!")

class StructuralHtmlChunker:
    """
    Strategi 2: Strukturell HTML (Hierarkisk)
    
    Denna strategi använder HTML-taggar för att bestämma var chunks ska börja och sluta.
    Vi vill respektera dokumentets naturliga struktur (Rubriker, stycken).
    
    Algorithm (Förenklad):
    1. Parsa HTML (t.ex. med BeautifulSoup)
    2. Identifiera sektioner baserat på rubriker (h1, h2, h3)
    3. Gruppera textinnehåll (p, li) under närmaste rubrik
    4. Om en sektion blir för stor (> CHUNK_SIZE), dela upp den (t.ex. med sliding window)
    5. Spara metadata om vilken sektion/rubrik texten tillhörde
    
    Tips:
    - H1 kan ses som dokumentets titel/kontext
    - H2/H3 är undersektioner som kan bli egna chunks
    """
    def chunk(self, html_content: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        # TODO: Implementera strukturell chunking här
        # Tips: Använd BeautifulSoup för att traversera trädet
        # Se till att resultatet matchar schemat ovan!
        raise NotImplementedError("Implementera Strukturell HTML-strategin!")

class SemanticChunker:
    """
    Strategi 3: Semantisk Chunking (Avancerat / Extrauppgift)
    
    Istället för att räkna tecken eller taggar, använder vi meningens betydelse.
    Vi vill bryta när ämnet förändras.
    
    Algorithm:
    1. Dela upp texten i meningar.
    2. (Valfritt) Skapa embeddings för varje mening.
    3. Jämför likhet mellan intilliggande meningar.
    4. Om likheten sjunker under en tröskel -> Starta ny chunk.
    
    Alternativ (enklare): 
    Bryt vid naturliga paragrafer (\n\n) men slå ihop dem om de är för små,
    tills ni når CHUNK_SIZE.
    """
    def chunk(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        # TODO: Implementera semantisk/smart chunking här
        # Se till att resultatet matchar schemat ovan!
        raise NotImplementedError("Implementera Semantisk Chunking!")

def main():
    # 1. Läs index.jsonl för att hitta alla nedladdade filer
    # 2. Loopa igenom filerna
    # 3. För varje fil:
    #    - Kontrollera om filen redan är chunkad (Idempotens!)
    #      Tips: Läs in redan gjorda chunks och kolla om filnamnet/urlen redan finns där.
    #      Om den finns, hoppa över. Detta sparar tid om skriptet kraschar eller körs om.
    #    - Bestäm vilken strategi som passar 
    #    - Kör chunking
    #    - Spara resultatet i chunks.jsonl
    
    print("Startar chunker...")
    
    # Exempel på hur loopen kan se ut:
    # with open(RAW_FILES_DIR / "index.jsonl", "r") as f:
    #     for line in f:
    #         item = json.loads(line)
    #         ...
    
    pass

if __name__ == "__main__":
    main()
