import asyncio
import aiohttp
from bs4 import BeautifulSoup
import logging
from typing import List, Dict, Optional
from datetime import datetime
import json

from scraper.google_jobs import GoogleJobsScraper
from scraper.proxies import ProxyManager

logger = logging.getLogger(__name__)

class JobScraper:
    def __init__(self):
        self.google_scraper = GoogleJobsScraper()
        self.proxy_manager = ProxyManager()
        self.session = None
    
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def scrape_google_jobs(self, keywords: List[str], location: str = "remote") -> List[Dict]:
        """
        Scrape jobs from Google Jobs
        """
        try:
            jobs = await self.google_scraper.scrape(keywords, location)
            logger.info(f"Scraped {len(jobs)} jobs from Google")
            return jobs
        except Exception as e:
            logger.error(f"Error scraping Google Jobs: {e}")
            return []
    
    async def scrape_indeed(self, keywords: List[str], location: str = "remote") -> List[Dict]:
        """
        Scrape jobs from Indeed
        """
        jobs = []
        for keyword in keywords:
            try:
                url = f"https://www.indeed.com/jobs?q={keyword}&l={location}"
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
                }
                
                async with self.session.get(url, headers=headers) as response:
                    if response.status == 200:
                        html = await response.text()
                        soup = BeautifulSoup(html, 'html.parser')
                        
                        # Parse Indeed job cards (simplified)
                        job_cards = soup.find_all('div', class_='job_seen_beacon')
                        3
                        for card in job_cards:
                            try:
                                title_elem = card.find('h2', class_='jobTitle')
                                company_elem = card.find('span', class_='companyName')
                                location_elem = card.find('div', class_='companyLocation')
                                
                                if title_elem and company_elem:
                                    job = {
                                        "title": title_elem.text.strip(),
                                        "company": company_elem.text.strip(),
                                        "location": location_elem.text.strip() if location_elem else location,
                                        "description": self._extract_description(card),
                                        "source": "indeed",
                                        "url": self._build_indeed_url(card),
                                        "posted_date": datetime.utcnow(),
                                        "salary_min": None,
                                        "salary_max": None,
                                        "salary_currency": "USD"
                                    }
                                    jobs.append(job)
                            except Exception as e:
                                logger.error(f"Error parsing Indeed job card: {e}")
                                continue
            except Exception as e:
                logger.error(f"Error scraping Indeed for {keyword}: {e}")
                continue
        
        return jobs
    
    def _extract_description(self, soup_element) -> str:
        """Extract job description from HTML element"""
        try:
            # Try to find description in various possible locations
            desc_elem = soup_element.find('div', class_='job-snippet')
            if desc_elem:
                return desc_elem.text.strip()
            
            return "Description not available"
        except:
            return "Description not available"
    
    def _build_indeed_url(self, soup_element) -> str:
        """Build full URL for Indeed job"""
        try:
            link_elem = soup_element.find('a', class_='jcs-JobTitle')
            if link_elem and link_elem.get('href'):
                return f"https://indeed.com{link_elem['href']}"
        except:
            pass
        return "https://indeed.com"
    
    async def scrape_multiple_sources(self, keywords: List[str], location: str = "remote") -> List[Dict]:
        """
        Scrape jobs from multiple sources concurrently
        """
        tasks = [
            self.scrape_google_jobs(keywords, location),
            self.scrape_indeed(keywords, location)
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        all_jobs = []
        for result in results:
            if isinstance(result, list):
                all_jobs.extend(result)
        
        # Remove duplicates based on URL
        unique_jobs = []
        seen_urls = set()
        
        for job in all_jobs:
            if job['url'] not in seen_urls:
                seen_urls.add(job['url'])
                unique_jobs.append(job)
        
        logger.info(f"Total unique jobs scraped: {len(unique_jobs)}")
        return unique_jobs

# Singleton instance
job_scraper = JobScraper()