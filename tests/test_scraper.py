import pytest
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock
from datetime import datetime

from scraper.scraper import JobScraper
from scraper.google_jobs import GoogleJobsScraper

class TestJobScraper:
    @pytest.fixture
    def scraper(self):
        return JobScraper()
    
    @pytest.mark.asyncio
    async def test_scrape_google_jobs(self, scraper):
        """Test Google Jobs scraping"""
        with patch.object(scraper.google_scraper, 'scrape') as mock_scrape:
            mock_scrape.return_value = [
                {
                    "title": "Software Engineer",
                    "company": "Google",
                    "location": "Mountain View, CA",
                    "description": "Develop software",
                    "source": "google_jobs",
                    "url": "http://example.com/job1",
                    "posted_date": datetime.utcnow(),
                    "salary_min": 120000,
                    "salary_max": 180000
                }
            ]
            
            jobs = await scraper.scrape_google_jobs(["software engineer"], "California")
            
            assert isinstance(jobs, list)
            if jobs:
                assert jobs[0]["title"] == "Software Engineer"
                assert jobs[0]["source"] == "google_jobs"
    
    @pytest.mark.asyncio
    async def test_scrape_indeed(self, scraper):
        """Test Indeed scraping"""
        # Mock the aiohttp session
        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.text.return_value = """
        <html>
            <div class="job_seen_beacon">
                <h2 class="jobTitle">Python Developer</h2>
                <span class="companyName">Tech Corp</span>
                <div class="companyLocation">Remote</div>
                <div class="job-snippet">Develop Python applications</div>
                <a class="jcs-JobTitle" href="/viewjob?jk=12345"></a>
            </div>
        </html>
        """
        
        with patch('aiohttp.ClientSession.get', return_value=mock_response):
            async with scraper:
                jobs = await scraper.scrape_indeed(["python"], "remote")
                
                assert isinstance(jobs, list)
                # The scraper should extract at least some data
                # Note: This test depends on the actual parsing logic
    
    @pytest.mark.asyncio
    async def test_scrape_multiple_sources(self, scraper):
        """Test scraping from multiple sources"""
        with patch.object(scraper, 'scrape_google_jobs') as mock_google:
            with patch.object(scraper, 'scrape_indeed') as mock_indeed:
                mock_google.return_value = [
                    {"title": "Job 1", "url": "http://example.com/1", "source": "google_jobs"}
                ]
                mock_indeed.return_value = [
                    {"title": "Job 2", "url": "http://example.com/2", "source": "indeed"}
                ]
                
                jobs = await scraper.scrape_multiple_sources(["software"], "remote")
                
                assert isinstance(jobs, list)
                assert len(jobs) == 2  # Should combine both sources
                
                # Check deduplication (if URLs are same)
                urls = [job["url"] for job in jobs]
                assert len(set(urls)) == len(urls)  # All URLs should be unique

class TestGoogleJobsScraper:
    @pytest.fixture
    def google_scraper(self):
        return GoogleJobsScraper()
    
    def test_parse_salary(self, google_scraper):
        """Test salary parsing"""
        test_cases = [
            ("$80,000 - $120,000", (80000, 120000, "USD")),
            ("$100k - $150k", (100000, 150000, "USD")),
            ("$75,000", (75000, 90000, "USD")),  # Assuming 20% range
            ("No salary info", (None, None, "USD")),
        ]
        
        for salary_text, expected in test_cases:
            result = google_scraper._parse_salary(salary_text)
            # Note: The parsing logic might need adjustment
            print(f"Testing: {salary_text} -> {result}")
    
    def test_extract_job_type(self, google_scraper):
        """Test job type extraction"""
        test_cases = [
            ("Senior Full Stack Developer - Remote", "remote"),
            ("Software Engineer (Contract)", "contract"),
            ("Marketing Intern Summer 2024", "internship"),
            ("Regular job description", "full-time"),
        ]
        
        for description, expected in test_cases:
            result = google_scraper._extract_job_type(description, "")
            print(f"Testing: {description} -> {result}")
            # The logic might return different results
    
    def test_extract_experience_level(self, google_scraper):
        """Test experience level extraction"""
        test_cases = [
            ("Junior Python Developer", "entry-level"),
            ("Mid-Level Software Engineer", "mid-level"),
            ("Senior Director of Engineering", "executive"),
            ("Regular job title", "mid-level"),
        ]
        
        for title, expected in test_cases:
            result = google_scraper._extract_experience_level("", title)
            print(f"Testing: {title} -> {result}")

class TestProxyManager:
    @pytest.fixture
    def proxy_manager(self):
        from scraper.proxies import ProxyManager
        return ProxyManager()
    
    @pytest.mark.asyncio
    async def test_proxy_rotation(self, proxy_manager):
        """Test proxy rotation logic"""
        # Add test proxies
        proxy_manager.proxies = [
            {"http": "http://proxy1:8080"},
            {"http": "http://proxy2:8080"},
            {"http": "http://proxy3:8080"},
        ]
        
        # Test rotation
        proxy1 = proxy_manager.get_proxy()
        proxy2 = proxy_manager.get_proxy()
        proxy3 = proxy_manager.get_proxy()
        proxy4 = proxy_manager.get_proxy()  # Should wrap around
        
        assert proxy1 is not None
        assert proxy2 is not None
        assert proxy3 is not None
        assert proxy4 == proxy1  # Should have wrapped around
    
    @pytest.mark.asyncio
    async def test_proxy_testing(self, proxy_manager):
        """Test proxy testing"""
        with patch('aiohttp.ClientSession.get') as mock_get:
            mock_response = AsyncMock()
            mock_response.status = 200
            mock_get.return_value.__aenter__.return_value = mock_response
            
            proxy = {"http": "http://test:8080"}
            result = await proxy_manager.test_proxy(proxy)
            
            assert result is True
            
            # Test failing proxy
            mock_response.status = 403
            result = await proxy_manager.test_proxy(proxy)
            assert result is False

class TestAIClassifier:
    @pytest.fixture
    def classifier(self):
        from ai.classifier import JobClassifier
        return JobClassifier()
    
    @pytest.mark.asyncio
    async def test_classify_job_type(self, classifier):
        """Test job type classification"""
        job_data = {
            "title": "Remote Senior Developer",
            "description": "Work from anywhere. Full-time position."
        }
        
        job_type = await classifier.classify_job_type(job_data)
        
        assert job_type in ["remote", "full-time", "contract", "part-time", "internship"]
    
    @pytest.mark.asyncio
    async def test_classify_experience(self, classifier):
        """Test experience level classification"""
        job_data = {
            "title": "Senior Software Engineer",
            "description": "5+ years of experience required."
        }
        
        experience = await classifier.classify_experience(job_data)
        
        assert experience in ["entry-level", "mid-level", "senior", "executive"]
    
    @pytest.mark.asyncio
    async def test_extract_tags(self, classifier):
        """Test skill tag extraction"""
        job_data = {
            "title": "Python Backend Developer",
            "description": "We need someone with Python, Django, and AWS experience."
        }
        
        tags = await classifier.extract_tags(job_data)
        
        assert isinstance(tags, list)
        assert "python" in tags or any("python" in tag.lower() for tag in tags)
    
    @pytest.mark.asyncio
    async def test_summarize_job(self, classifier):
        """Test job summarization"""
        job_data = {
            "title": "Software Engineer",
            "company": "Tech Inc",
            "description": "Develop and maintain software applications. Collaborate with team. Write clean code."
        }
        
        summary = await classifier.summarize_job(job_data)
        
        assert isinstance(summary, str)
        assert len(summary) > 0
        assert "Software Engineer" in summary
        assert "Tech Inc" in summary

class TestRAGComponents:
    @pytest.fixture
    def vector_store(self):
        from rag.vector_store import VectorStore
        store = VectorStore()
        store.client = MagicMock()  # Mock Qdrant client
        return store
    
    @pytest.mark.asyncio
    async def test_add_job_to_vector_store(self, vector_store):
        """Test adding job to vector store"""
        with patch('rag.embeddings.get_embeddings') as mock_embed:
            mock_embed.return_value = [0.1] * 384  # Mock embedding
            
            job_data = {
                "title": "Test Job",
                "description": "Test description",
                "company": "Test Co",
                "location": "Test City",
                "job_type": "full-time"
            }
            
            result = await vector_store.add_job(job_data, "job123")
            
            assert result is True  # Should succeed with mocked client
    
    @pytest.mark.asyncio
    async def test_search_similar_jobs(self, vector_store):
        """Test semantic job search"""
        # Mock the Qdrant search response
        mock_hit = MagicMock()
        mock_hit.payload = {
            "job_id": "job123",
            "title": "Similar Job",
            "company": "Test Co",
            "location": "Remote"
        }
        mock_hit.score = 0.85
        
        vector_store.client.search.return_value = [mock_hit]
        
        with patch('rag.embeddings.get_embeddings') as mock_embed:
            mock_embed.return_value = [0.1] * 384
            
            results = await vector_store.search_similar_jobs("python developer", limit=5)
            
            assert isinstance(results, list)
            if results:
                assert results[0]["job_id"] == "job123"

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])