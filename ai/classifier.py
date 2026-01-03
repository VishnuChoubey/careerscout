import numpy as np
from typing import List, Dict, Any
import logging
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
import re

logger = logging.getLogger(__name__)

class JobClassifier:
    def __init__(self):
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.job_types = [
            "full-time", "part-time", "contract", "internship", 
            "temporary", "freelance", "remote", "hybrid"
        ]
        self.experience_levels = [
            "entry-level", "mid-level", "senior", "executive"
        ]
        self.skills_keywords = {
            "python": ["python", "django", "flask", "numpy", "pandas"],
            "javascript": ["javascript", "node.js", "react", "vue", "angular"],
            "java": ["java", "spring", "hibernate"],
            "cloud": ["aws", "azure", "gcp", "cloud"],
            "devops": ["docker", "kubernetes", "ci/cd", "jenkins"],
            "data": ["sql", "nosql", "mongodb", "postgresql", "data analysis"],
            "ai_ml": ["machine learning", "deep learning", "tensorflow", "pytorch"]
        }
    
    async def classify_job_type(self, job_data: Dict[str, Any]) -> str:
        """
        Classify job type based on description and title
        """
        text = f"{job_data.get('title', '')} {job_data.get('description', '')}".lower()
        
        for job_type in self.job_types:
            if job_type in text:
                return job_type
        
        # Default classification based on keywords
        if any(word in text for word in ["full time", "full-time"]):
            return "full-time"
        elif "part" in text and "time" in text:
            return "part-time"
        elif "contract" in text:
            return "contract"
        elif "intern" in text:
            return "internship"
        elif "remote" in text:
            return "remote"
        
        return "full-time"  # Default
    
    async def classify_experience(self, job_data: Dict[str, Any]) -> str:
        """
        Classify experience level
        """
        text = f"{job_data.get('title', '')} {job_data.get('description', '')}".lower()
        
        # Check for explicit mentions
        for level in self.experience_levels:
            if level in text:
                return level
        
        # Pattern matching for experience years
        year_patterns = [
            (r"\d+\+?\s*years?", "senior"),
            (r"senior", "senior"),
            (r"mid[-\s]level", "mid-level"),
            (r"junior", "entry-level"),
            (r"entry[-\s]level", "entry-level"),
            (r"executive", "executive"),
            (r"director", "executive"),
            (r"vp\b", "executive"),
            (r"vice president", "executive")
        ]
        
        for pattern, level in year_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return level
        
        # Fallback based on salary range
        salary_min = job_data.get("salary_min")
        if salary_min:
            if salary_min > 150000:
                return "senior"
            elif salary_min > 80000:
                return "mid-level"
        
        return "mid-level"  # Default
    
    async def extract_tags(self, job_data: Dict[str, Any]) -> List[str]:
        """
        Extract relevant tags/skills from job description
        """
        text = job_data.get('description', '').lower()
        title = job_data.get('title', '').lower()
        combined_text = f"{title} {text}"
        
        tags = set()
        
        # Extract technical skills
        for skill_category, keywords in self.skills_keywords.items():
            for keyword in keywords:
                if keyword in combined_text:
                    tags.add(skill_category)
                    break
        
        # Extract other common tags
        common_tags = [
            "backend", "frontend", "fullstack", "mobile", "web",
            "devops", "security", "testing", "qa", "database",
            "ai", "machine learning", "data science", "analytics",
            "management", "leadership", "agile", "scrum"
        ]
        
        for tag in common_tags:
            if tag in combined_text:
                tags.add(tag)
        
        # Extract programming languages
        languages = ["python", "java", "javascript", "c++", "c#", "go", "rust", "ruby", "php", "swift", "kotlin"]
        for lang in languages:
            if lang in combined_text:
                tags.add(lang)
        
        # Extract frameworks and tools
        tools = ["react", "angular", "vue", "django", "spring", "node", "docker", "kubernetes"]
        for tool in tools:
            if tool in combined_text:
                tags.add(tool)
        
        return list(tags)[:10]  # Limit to 10 tags
    
    async def summarize_job(self, job_data: Dict[str, Any]) -> str:
        """
        Generate AI summary of job description
        """
        description = job_data.get('description', '')
        title = job_data.get('title', '')
        company = job_data.get('company', '')
        
        # Simple extractive summarization (can be replaced with transformer model)
        sentences = description.split('.')
        if len(sentences) > 3:
            # Take first few sentences and last sentence
            summary_sentences = sentences[:2] + sentences[-1:]
            summary = '. '.join(summary_sentences) + '.'
        else:
            summary = description
        
        # Add metadata to summary
        summary = f"{title} at {company}. {summary}"
        
        return summary[:500]  # Limit length
    
    async def calculate_salary_estimate(self, job_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate estimated salary based on job details
        """
        title = job_data.get('title', '').lower()
        experience = await self.classify_experience(job_data)
        location = job_data.get('location', '').lower()
        
        # Base salaries by role (simplified - would use ML model in production)
        role_patterns = {
            "software engineer": {"entry": 80000, "mid": 110000, "senior": 150000},
            "data scientist": {"entry": 90000, "mid": 120000, "senior": 160000},
            "devops engineer": {"entry": 85000, "mid": 115000, "senior": 155000},
            "product manager": {"entry": 95000, "mid": 130000, "senior": 170000},
            "designer": {"entry": 70000, "mid": 95000, "senior": 130000}
        }
        
        base_salary = 80000  # Default
        
        for role, salaries in role_patterns.items():
            if role in title:
                if "entry" in experience:
                    base_salary = salaries["entry"]
                elif "senior" in experience:
                    base_salary = salaries["senior"]
                else:
                    base_salary = salaries["mid"]
                break
        
        # Location adjustment
        if "san francisco" in location or "bay area" in location:
            base_salary *= 1.3
        elif "new york" in location or "nyc" in location:
            base_salary *= 1.25
        elif "london" in location:
            base_salary *= 1.2
        elif "remote" in location:
            base_salary *= 0.9
        
        return {
            "estimated_min": int(base_salary * 0.8),
            "estimated_max": int(base_salary * 1.2),
            "currency": "USD",
            "confidence": 0.7
        }