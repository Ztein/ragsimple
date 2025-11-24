import pytest
from scraper import RiksbankScraper, ALLOWED_SECTIONS, STOP_PREFIXES

# En mockad scraper för att testa is_valid_url
class MockScraper(RiksbankScraper):
    def __init__(self):
        # Ingen setup
        pass

def test_is_valid_url_whitelist():
    scraper = MockScraper()
    
    # Valid section
    assert scraper.is_valid_url(ALLOWED_SECTIONS[0] + "sida") == True
    
    # Root is valid
    assert scraper.is_valid_url("https://www.riksbank.se") == True
    assert scraper.is_valid_url("https://www.riksbank.se/") == True

    # Invalid section (inte i whitelist)
    assert scraper.is_valid_url("https://www.riksbank.se/sv/okand-sektion/sida") == False

def test_is_valid_url_pdf_exception():
    scraper = MockScraper()
    
    # PDF utanför whitelist ska vara godkänd (om den inte är i stop-list)
    # T.ex. globalassets som vi tog bort från STOP_PREFIXES
    pdf_url = "https://www.riksbank.se/globalassets/dokument.pdf"
    assert scraper.is_valid_url(pdf_url) == True
    
    # PDF i förbjuden sektion (statistik) ska fortfarande vara blockad
    stats_pdf = STOP_PREFIXES[0] + "rapport.pdf"
    assert scraper.is_valid_url(stats_pdf) == False

def test_is_valid_url_domain():
    scraper = MockScraper()
    assert scraper.is_valid_url("https://www.google.com/file.pdf") == False
