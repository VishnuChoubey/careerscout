from pydantic import BaseModel, Field, EmailStr
from datetime import datetime
from typing import List, Optional, Dict, Any
from enum import Enum

class JobSource(str, Enum):
    GOOGLE_JOBS = "google_jobs"
    INDEED = "indeed"
    LINKEDIN = "linkedin"
    GLASSDOOR = "glassdoor"
    CUSTOM = "custom"

class JobStatus(str, Enum):
    ACTIVE = "active"
    EXPIRED = "expired"
    FILLED = "filled"
    REMOVED = "removed"

class UserBase(BaseModel):
    username: str
    email: EmailStr
    full_name: Optional[str] = None

class UserCreate(UserBase):
    password: str

class User(UserBase):
    id: str
    disabled: Optional[bool] = False
    created_at: datetime
    preferences: Optional[Dict[str, Any]] = {}
    
    class Config:
        from_attributes = True

class Token(BaseModel):
    access_token: str
    token_type: str

class JobBase(BaseModel):
    title: str
    company: str
    location: str
    description: str
    source: JobSource
    url: str
    posted_date: datetime
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_currency: Optional[str] = "USD"
    job_type: Optional[str] = None
    experience_level: Optional[str] = None
    remote_ok: Optional[bool] = False

class JobCreate(JobBase):
    pass

class Job(JobBase):
    id: str
    status: JobStatus = JobStatus.ACTIVE
    ai_summary: Optional[str] = None
    ai_tags: List[str] = []
    embedding_id: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        from_attributes = True

class AlertBase(BaseModel):
    name: str
    keywords: List[str]
    locations: List[str] = []
    job_types: List[str] = []
    experience_levels: List[str] = []
    frequency: str = "daily"
    active: bool = True

class AlertCreate(AlertBase):
    pass

class Alert(AlertBase):
    id: str
    user_id: str
    last_triggered: Optional[datetime] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        from_attributes = True

class SearchQuery(BaseModel):
    query: str
    location: Optional[str] = None
    radius: Optional[int] = 50
    job_type: Optional[str] = None
    experience_level: Optional[str] = None
    remote_ok: Optional[bool] = None
    page: int = 1
    limit: int = 20

class RAGQuery(BaseModel):
    question: str
    conversation_history: Optional[List[Dict]] = []
    filters: Optional[Dict[str, Any]] = {}

class AnalyticsTimeframe(str, Enum):
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    YEARLY = "yearly"

class AnalyticsRequest(BaseModel):
    timeframe: AnalyticsTimeframe = AnalyticsTimeframe.WEEKLY
    metric: str = "job_count"
    filters: Optional[Dict[str, Any]] = {}