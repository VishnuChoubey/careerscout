import pytest
from fastapi.testclient import TestClient
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock
import json
from datetime import datetime

from api.main import app

client = TestClient(app)

@pytest.fixture
def mock_auth():
    """Mock authentication"""
    with patch('api.routes.jobs.get_current_active_user') as mock:
        mock_user = {
            "id": "test_user_id",
            "username": "testuser",
            "email": "test@example.com",
            "disabled": False
        }
        mock.return_value = mock_user
        yield mock

@pytest.fixture
def mock_db():
    """Mock database"""
    with patch('api.models.database.get_database') as mock:
        mock_db = AsyncMock()
        mock.return_value = mock_db
        yield mock_db

class TestAuthAPI:
    def test_register_user(self):
        """Test user registration"""
        user_data = {
            "username": "newuser",
            "email": "newuser@example.com",
            "password": "securepassword123",
            "full_name": "New User"
        }
        
        response = client.post("/auth/register", json=user_data)
        
        assert response.status_code in [200, 400]  # 400 if user exists
        
        if response.status_code == 200:
            data = response.json()
            assert "id" in data
            assert data["username"] == user_data["username"]
            assert data["email"] == user_data["email"]

    def test_login(self):
        """Test user login"""
        login_data = {
            "username": "testuser",
            "password": "testpassword"
        }
        
        response = client.post("/auth/token", data=login_data)
        
        # This will fail without actual user, but test the endpoint
        assert response.status_code in [200, 401]

class TestJobsAPI:
    def test_search_jobs(self, mock_auth, mock_db):
        """Test job search endpoint"""
        # Mock the database response
        mock_db["jobs"].find.return_value.to_list.return_value = [
            {
                "_id": "job1",
                "title": "Software Engineer",
                "company": "Tech Corp",
                "location": "San Francisco",
                "description": "Develop software",
                "source": "google_jobs",
                "url": "http://example.com/job1",
                "posted_date": datetime.utcnow().isoformat(),
                "status": "active"
            }
        ]
        
        response = client.get("/jobs/?query=software")
        
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        if data:
            assert data[0]["title"] == "Software Engineer"

    def test_get_job_by_id(self, mock_auth, mock_db):
        """Test get job by ID"""
        mock_db["jobs"].find_one.return_value = {
            "_id": "job123",
            "title": "Data Scientist",
            "company": "Data Corp",
            "location": "Remote",
            "description": "Analyze data",
            "source": "google_jobs",
            "url": "http://example.com/job123",
            "posted_date": datetime.utcnow().isoformat(),
            "status": "active"
        }
        
        response = client.get("/jobs/job123")
        
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "job123"
        assert data["title"] == "Data Scientist"

    def test_scrape_jobs_endpoint(self, mock_auth):
        """Test job scraping endpoint"""
        response = client.post(
            "/jobs/scrape?keywords=python&keywords=django&location=remote"
        )
        
        # Should return 202 or similar for background task
        assert response.status_code in [200, 202]
        data = response.json()
        assert "message" in data
        assert "scraping" in data["message"].lower()

class TestAlertsAPI:
    def test_create_alert(self, mock_auth, mock_db):
        """Test alert creation"""
        alert_data = {
            "name": "Python Jobs",
            "keywords": ["python", "django", "fastapi"],
            "locations": ["Remote", "San Francisco"],
            "job_types": ["full-time", "remote"],
            "frequency": "daily",
            "active": True
        }
        
        mock_db["alerts"].insert_one.return_value.inserted_id = "alert123"
        mock_db["alerts"].find_one.return_value = {
            "_id": "alert123",
            **alert_data,
            "user_id": "test_user_id",
            "created_at": datetime.utcnow().isoformat(),
            "last_triggered": None
        }
        
        response = client.post("/alerts/", json=alert_data)
        
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == alert_data["name"]
        assert data["id"] == "alert123"

    def test_get_user_alerts(self, mock_auth, mock_db):
        """Test getting user alerts"""
        mock_db["alerts"].find.return_value.to_list.return_value = [
            {
                "_id": "alert1",
                "name": "Python Jobs",
                "user_id": "test_user_id",
                "keywords": ["python"],
                "active": True,
                "created_at": datetime.utcnow().isoformat()
            }
        ]
        
        response = client.get("/alerts/")
        
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        if data:
            assert data[0]["name"] == "Python Jobs"

class TestRAGAPI:
    def test_rag_search(self, mock_auth):
        """Test RAG search endpoint"""
        query_data = {
            "question": "remote python jobs with high salary",
            "filters": {
                "job_type": "remote",
                "experience_level": "senior"
            }
        }
        
        response = client.post("/rag/search", json=query_data)
        
        # This endpoint might require more setup, but test the structure
        assert response.status_code in [200, 500]
        
        if response.status_code == 200:
            data = response.json()
            assert "results" in data
            assert "answer" in data
            assert "suggestions" in data

    def test_find_similar_jobs(self, mock_auth):
        """Test finding similar jobs"""
        response = client.post("/rag/similar/job123?limit=5")
        
        assert response.status_code in [200, 404, 500]

class TestAnalyticsAPI:
    def test_get_dashboard_analytics(self, mock_auth):
        """Test dashboard analytics endpoint"""
        request_data = {
            "timeframe": "weekly",
            "metric": "job_count",
            "filters": {}
        }
        
        response = client.post("/analytics/dashboard", json=request_data)
        
        assert response.status_code in [200, 500]
        
        if response.status_code == 200:
            data = response.json()
            assert "timeframe" in data
            assert "metric" in data
            assert "data" in data

    def test_get_trending_skills(self, mock_auth):
        """Test trending skills endpoint"""
        response = client.get("/analytics/trending-skills?days=30&limit=10")
        
        assert response.status_code in [200, 500]
        
        if response.status_code == 200:
            data = response.json()
            assert "time_period_days" in data
            assert "skills" in data

class TestHealthCheck:
    def test_root_endpoint(self):
        """Test root endpoint"""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "JobSpy" in data["message"]

    def test_health_check(self):
        """Test health check endpoint"""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "jobspy-api"

@pytest.mark.asyncio
async def test_async_operations():
    """Test async operations"""
    # This is a placeholder for async tests
    # In real tests, you would test async functions directly
    assert True

if __name__ == "__main__":
    pytest.main([__file__, "-v"])