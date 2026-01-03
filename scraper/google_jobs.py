import asyncio
import aiohttp
from bs4 import BeautifulSoup
import json
import logging
from typing import List, Dict, Optional
from datetime import datetime
import re
from urllib.parse import quote

logger = logging.getLogger(__name__)

class GoogleJobsScraper:
    def __init__(self):
        self.base_url = "https://www.google.com/search"
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
            "Accept-Encoding": "gzip, deflate",
            "DNT": "1",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1"
        }
    
    async def scrape(self, keywords: List[str], location: str = "remote") -> List[Dict]:
        """Scrape jobs from Google Jobs"""
        all_jobs = []
        
        async with aiohttp.ClientSession(headers=self.headers) as session:
            for keyword in keywords:
                try:
                    jobs = await self._scrape_keyword(session, keyword, location)
                    all_jobs.extend(jobs)
                    logger.info(f"Found {len(jobs)} jobs for keyword: {keyword}")
                    
                    # Rate limiting
                    await asyncio.sleep(2)
                    
                except Exception as e:
                    logger.error(f"Error scraping for keyword {keyword}: {e}")
                    continue
        
        return all_jobs
    
    async def _scrape_keyword(self, session: aiohttp.ClientSession, keyword: str, location: str) -> List[Dict]:
        """Scrape jobs for a specific keyword"""
        query = f"{keyword} jobs"
        if location and location.lower() != "remote":
            query += f" in {location}"
        
        params = {
            "q": query,
            "ibp": "htl;jobs",
            "hl": "en"
        }
        
        try:
            async with session.get(self.base_url, params=params) as response:
                if response.status != 200:
                    logger.error(f"Failed to fetch page: {response.status}")
                    return []
                
                html = await response.text()
                return await self._parse_html(html, keyword)
                
        except Exception as e:
            logger.error(f"Error fetching page: {e}")
            return []
    
    async def _parse_html(self, html: str, keyword: str) -> List[Dict]:
        """Parse HTML and extract job listings"""
        soup = BeautifulSoup(html, 'html.parser')
        jobs = []
        
        # Find job containers
        job_containers = soup.find_all('div', class_='g')
        
        for container in job_containers:
            try:
                job = await self._extract_job_data(container)
                if job:
                    job['search_keyword'] = keyword
                    jobs.append(job)
            except Exception as e:
                logger.error(f"Error parsing job container: {e}")
                continue
        
        return jobs
    
    async def _extract_job_data(self, container) -> Optional[Dict]:
        """Extract job data from container"""
        try:
            # Extract title
            title_elem = container.find('div', class_='BjJfJf')
            if not title_elem:
                return None
            
            title = title_elem.text.strip()
            
            # Extract company
            company_elem = container.find('div', class_='vNEEBe')
            company = company_elem.text.strip() if company_elem else "Unknown Company"
            
            # Extract location
            location_elem = container.find('div', class_='Qk80Jf')
            location = location_elem.text.strip() if location_elem else "Remote"
            
            # Extract description/snippet
            desc_elem = container.find('div', class_='Va3FIb')
            description = desc_elem.text.strip() if desc_elem else ""
            
            # Extract salary if available
            salary_elem = container.find('div', class_='dJ8lOd')
            salary_text = salary_elem.text.strip() if salary_elem else ""
            salary_min, salary_max, currency = self._parse_salary(salary_text)
            
            # Extract job type
            job_type = self._extract_job_type(description, title)
            
            # Extract experience level
            experience_level = self._extract_experience_level(description, title)
            
            # Extract URL
            link_elem = container.find('a', class_='pMhGee')
            url = link_elem['href'] if link_elem else ""
            
            # Clean URL
            if url and 'url?q=' in url:
                url = url.split('url?q=')[1].split('&')[0]
            
            job_data = {
                "title": title,
                "company": company,
                "location": location,
                "description": description,
                "source": "google_jobs",
                "url": url,
                "posted_date": datetime.utcnow(),
                "salary_min": salary_min,
                "salary_max": salary_max,
                "salary_currency": currency,
                "job_type": job_type,
                "experience_level": experience_level,
                "remote_ok": self._is_remote(location, description)
            }
            
            return job_data
            
        except Exception as e:
            logger.error(f"Error extracting job data: {e}")
            return None
    
    def _parse_salary(self, salary_text: str) -> tuple:
        """Parse salary from text"""
        if not salary_text:
            return None, None, "USD"
        
        # Patterns for salary
        patterns = [
            r'\$([\d,]+)\s*-\s*\$([\d,]+)',
            r'\$([\d,]+)\s*to\s*\$([\d,]+)',
            r'(\d+[kK])\s*-\s*(\d+[kK])',
            r'\$([\d,]+)',
            r'(\d+[kK])'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, salary_text, re.IGNORECASE)
            if match:
                groups = match.groups()
                if len(groups) == 2:
                    # Range salary
                    min_salary = self._parse_salary_number(groups[0])
                    max_salary = self._parse_salary_number(groups[1])
                    return min_salary, max_salary, "USD"
                elif len(groups) == 1:
                    # Single salary
                    salary = self._parse_salary_number(groups[0])
                    return salary, salary * 1.2, "USD"
        
        return None, None, "USD"
    
    def _parse_salary_number(self, salary_str: str) -> float:
        """Parse salary string to number"""
        try:
            salary_str = salary_str.lower().replace('k', '000').replace(',', '')
            return float(salary_str)
        except:
            return 0.0
    
    def _extract_job_type(self, description: str, title: str) -> str:
        """Extract job type from description and title"""
        text = f"{title} {description}".lower()
        
        job_types = {
            "full-time": ["full time", "full-time", "fulltime"],
            "part-time": ["part time", "part-time", "parttime"],
            "contract": ["contract", "contractor", "contract basis"],
            "internship": ["internship", "intern", "trainee"],
            "temporary": ["temporary", "temp", "fixed term"],
            "freelance": ["freelance", "freelancer", "gig"],
            "remote": ["remote", "work from home", "wfh", "virtual"],
            "hybrid": ["hybrid", "part remote", "flexible"]
        }
        
        for job_type, keywords in job_types.items():
            if any(keyword in text for keyword in keywords):
                return job_type
        
        return "full-time"
    
    def _extract_experience_level(self, description: str, title: str) -> str:
        """Extract experience level"""
        text = f"{title} {description}".lower()
        
        levels = {
            "entry-level": ["entry level", "junior", "graduate", "0-2 years", "1-3 years"],
            "mid-level": ["mid level", "mid-level", "3-5 years", "4-7 years"],
            "senior": ["senior", "lead", "principal", "5+ years", "7+ years"],
            "executive": ["executive", "director", "vp", "vice president", "head of"]
        }
        
        for level, keywords in levels.items():
            if any(keyword in text for keyword in keywords):
                return level
        
        return "mid-level"
    
    def _is_remote(self, location: str, description: str) -> bool:
        """Check if job is remote"""
        text = f"{location} {description}".lower()
        remote_keywords = ["remote", "work from home", "wfh", "virtual", "anywhere"]
        return any(keyword in text for keyword in remote_keywords)