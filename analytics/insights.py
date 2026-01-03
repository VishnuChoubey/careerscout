import logging
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
import json

from api.models.database import get_database

logger = logging.getLogger(__name__)

class InsightsGenerator:
    def __init__(self):
        self.cache_duration = timedelta(hours=2)
        self.cache = {}
    
    async def generate_market_insights(
        self, 
        location: Optional[str] = None,
        industry: Optional[str] = None,
        days: int = 30
    ) -> Dict[str, Any]:
        """
        Generate comprehensive market insights
        """
        try:
            db = await get_database()
            
            # Build query
            query = {
                "status": "active",
                "posted_date": {"$gte": datetime.utcnow() - timedelta(days=days)}
            }
            
            if location:
                query["location"] = {"$regex": location, "$options": "i"}
            
            # Get jobs
            cursor = db["jobs"].find(query)
            jobs = await cursor.to_list(length=1000)
            
            if not jobs:
                return {"message": "No data available for the specified criteria"}
            
            # Convert to DataFrame for analysis
            df = pd.DataFrame(jobs)
            
            # Generate insights
            insights = {
                "summary": await self._generate_summary_insights(df, location, days),
                "trends": await self._analyze_trends(df),
                "salary_analysis": await self._analyze_salaries(df),
                "skill_analysis": await self._analyze_skills(df),
                "companies": await self._analyze_companies(df),
                "predictions": await self._generate_predictions(df),
                "recommendations": await self._generate_recommendations(df)
            }
            
            return insights
            
        except Exception as e:
            logger.error(f"❌ Error generating market insights: {e}")
            return {"error": "Failed to generate insights", "details": str(e)}
    
    async def generate_company_insights(self, company_name: str) -> Dict[str, Any]:
        """
        Generate insights for a specific company
        """
        try:
            db = await get_database()
            
            # Get company jobs
            query = {
                "company": {"$regex": company_name, "$options": "i"},
                "status": "active",
                "posted_date": {"$gte": datetime.utcnow() - timedelta(days=180)}
            }
            
            cursor = db["jobs"].find(query)
            jobs = await cursor.to_list(length=500)
            
            if not jobs:
                return {"message": f"No data available for {company_name}"}
            
            df = pd.DataFrame(jobs)
            
            insights = {
                "company_overview": await self._analyze_company_overview(df, company_name),
                "hiring_patterns": await self._analyze_hiring_patterns(df),
                "role_distribution": await self._analyze_role_distribution(df),
                "salary_benchmarks": await self._analyze_company_salaries(df),
                "skill_requirements": await self._analyze_company_skills(df),
                "growth_trends": await self._analyze_company_growth(df)
            }
            
            return insights
            
        except Exception as e:
            logger.error(f"❌ Error generating company insights: {e}")
            return {"error": "Failed to generate company insights"}
    
    async def generate_skill_insights(self, skill: str) -> Dict[str, Any]:
        """
        Generate insights for a specific skill
        """
        try:
            db = await get_database()
            
            # Find jobs with this skill
            query = {
                "ai_tags": skill,
                "status": "active",
                "posted_date": {"$gte": datetime.utcnow() - timedelta(days=90)}
            }
            
            cursor = db["jobs"].find(query)
            jobs = await cursor.to_list(length=500)
            
            if not jobs:
                return {"message": f"No data available for skill: {skill}"}
            
            df = pd.DataFrame(jobs)
            
            insights = {
                "skill_demand": await self._analyze_skill_demand(df, skill),
                "salary_impact": await self._analyze_skill_salary_impact(df, skill),
                "related_skills": await self._analyze_related_skills(db, skill),
                "industry_distribution": await self._analyze_skill_industries(df),
                "geographic_distribution": await self._analyze_skill_locations(df),
                "future_outlook": await self._predict_skill_trend(db, skill)
            }
            
            return insights
            
        except Exception as e:
            logger.error(f"❌ Error generating skill insights: {e}")
            return {"error": "Failed to generate skill insights"}
    
    async def generate_career_path_insights(
        self, 
        current_role: str,
        target_role: str
    ) -> Dict[str, Any]:
        """
        Generate insights for career path from current role to target role
        """
        try:
            db = await get_database()
            
            # Get jobs for both roles
            current_query = {
                "title": {"$regex": current_role, "$options": "i"},
                "status": "active"
            }
            
            target_query = {
                "title": {"$regex": target_role, "$options": "i"},
                "status": "active"
            }
            
            current_jobs = await db["jobs"].find(current_query).to_list(length=200)
            target_jobs = await db["jobs"].find(target_query).to_list(length=200)
            
            if not current_jobs or not target_jobs:
                return {"message": "Insufficient data for career path analysis"}
            
            current_df = pd.DataFrame(current_jobs)
            target_df = pd.DataFrame(target_jobs)
            
            insights = {
                "current_role_analysis": await self._analyze_role(current_df, current_role),
                "target_role_analysis": await self._analyze_role(target_df, target_role),
                "skill_gap": await self._analyze_skill_gap(current_df, target_df),
                "salary_progression": await self._analyze_salary_progression(current_df, target_df),
                "common_transition_paths": await self._analyze_transition_paths(db, current_role, target_role),
                "recommended_actions": await self._generate_career_path_recommendations(
                    current_df, target_df, current_role, target_role
                )
            }
            
            return insights
            
        except Exception as e:
            logger.error(f"❌ Error generating career path insights: {e}")
            return {"error": "Failed to generate career path insights"}
    
    async def _generate_summary_insights(
        self, 
        df: pd.DataFrame, 
        location: Optional[str],
        days: int
    ) -> Dict[str, Any]:
        """Generate summary insights"""
        total_jobs = len(df)
        
        # Calculate key metrics
        remote_percentage = (df['remote_ok'].sum() / total_jobs * 100) if 'remote_ok' in df.columns else 0
        
        avg_salary = None
        if 'salary_min' in df.columns and df['salary_min'].notna().any():
            avg_salary = df['salary_min'].mean()
        
        # Most common job types
        job_type_dist = df['job_type'].value_counts().head(3).to_dict() if 'job_type' in df.columns else {}
        
        # Experience level distribution
        exp_dist = df['experience_level'].value_counts().to_dict() if 'experience_level' in df.columns else {}
        
        return {
            "total_jobs_analyzed": total_jobs,
            "time_period_days": days,
            "location": location or "All locations",
            "key_metrics": {
                "remote_opportunity_percentage": round(remote_percentage, 1),
                "average_salary": round(avg_salary, 0) if avg_salary else None,
                "most_common_job_type": max(job_type_dist.items(), key=lambda x: x[1])[0] if job_type_dist else "N/A"
            },
            "job_type_distribution": job_type_dist,
            "experience_distribution": exp_dist,
            "market_activity_level": self._calculate_activity_level(total_jobs, days)
        }
    
    async def _analyze_trends(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze market trends"""
        if 'posted_date' not in df.columns or len(df) < 2:
            return {"trend_analysis": "Insufficient data for trend analysis"}
        
        # Convert to datetime and sort
        df['posted_date'] = pd.to_datetime(df['posted_date'])
        df = df.sort_values('posted_date')
        
        # Weekly trends
        df['week'] = df['posted_date'].dt.isocalendar().week
        weekly_trends = df.groupby('week').size().to_dict()
        
        # Identify growth/decline
        if len(weekly_trends) >= 2:
            weeks = list(weekly_trends.keys())
            recent = weekly_trends[weeks[-1]]
            previous = weekly_trends[weeks[-2]]
            
            growth = ((recent - previous) / previous * 100) if previous > 0 else 100
            trend_direction = "growing" if growth > 5 else "declining" if growth < -5 else "stable"
        else:
            growth = 0
            trend_direction = "insufficient data"
        
        # Emerging job types
        if 'job_type' in df.columns:
            job_type_trends = df.groupby(['week', 'job_type']).size().unstack(fill_value=0)
            emerging_types = job_type_trends.iloc[-1].nlargest(3).to_dict()
        else:
            emerging_types = {}
        
        return {
            "weekly_trends": weekly_trends,
            "market_momentum": {
                "direction": trend_direction,
                "growth_rate_percent": round(growth, 1),
                "confidence": "high" if len(weekly_trends) >= 4 else "medium" if len(weekly_trends) >= 2 else "low"
            },
            "emerging_job_types": emerging_types,
            "seasonal_patterns": await self._detect_seasonal_patterns(df)
        }
    
    async def _analyze_salaries(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze salary trends and distributions"""
        if 'salary_min' not in df.columns or df['salary_min'].isna().all():
            return {"salary_analysis": "Salary data not available"}
        
        # Filter out rows without salary
        salary_df = df[df['salary_min'].notna()].copy()
        
        if len(salary_df) == 0:
            return {"salary_analysis": "No salary data available"}
        
        # Basic statistics
        stats = {
            "average": round(salary_df['salary_min'].mean(), 0),
            "median": round(salary_df['salary_min'].median(), 0),
            "p25": round(salary_df['salary_min'].quantile(0.25), 0),
            "p75": round(salary_df['salary_min'].quantile(0.75), 0),
            "min": round(salary_df['salary_min'].min(), 0),
            "max": round(salary_df['salary_max'].max(), 0) if 'salary_max' in salary_df.columns else None
        }
        
        # By experience level
        salary_by_exp = {}
        if 'experience_level' in salary_df.columns:
            exp_groups = salary_df.groupby('experience_level')['salary_min'].agg(['mean', 'count'])
            salary_by_exp = {
                exp: {
                    "average_salary": round(row['mean'], 0),
                    "sample_size": int(row['count'])
                }
                for exp, row in exp_groups.iterrows()
            }
        
        # By job type
        salary_by_type = {}
        if 'job_type' in salary_df.columns:
            type_groups = salary_df.groupby('job_type')['salary_min'].agg(['mean', 'count'])
            salary_by_type = {
                job_type: {
                    "average_salary": round(row['mean'], 0),
                    "sample_size": int(row['count'])
                }
                for job_type, row in type_groups.iterrows()
            }
        
        # Salary clusters
        clusters = await self._cluster_salaries(salary_df['salary_min'].values)
        
        return {
            "overall_statistics": stats,
            "by_experience_level": salary_by_exp,
            "by_job_type": salary_by_type,
            "salary_clusters": clusters,
            "premium_skills": await self._identify_premium_skills(salary_df)
        }
    
    async def _analyze_skills(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze skill trends and demand"""
        if 'ai_tags' not in df.columns:
            return {"skill_analysis": "Skill data not available"}
        
        # Flatten tags
        all_tags = []
        for tags in df['ai_tags'].dropna():
            if isinstance(tags, list):
                all_tags.extend(tags)
        
        if not all_tags:
            return {"skill_analysis": "No skill tags available"}
        
        # Skill frequency
        from collections import Counter
        skill_counts = Counter(all_tags)
        top_skills = dict(skill_counts.most_common(20))
        
        # Skill combinations
        skill_combinations = await self._analyze_skill_combinations(df)
        
        # Emerging skills (skills with increasing frequency)
        emerging_skills = await self._identify_emerging_skills(df)
        
        # Skill salaries
        skill_salaries = await self._calculate_skill_salaries(df)
        
        return {
            "most_demanded_skills": top_skills,
            "skill_combinations": skill_combinations,
            "emerging_skills": emerging_skills,
            "average_salaries_by_skill": skill_salaries,
            "skill_clusters": await self._cluster_skills(df)
        }
    
    async def _analyze_companies(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze company hiring patterns"""
        if 'company' not in df.columns:
            return {"company_analysis": "Company data not available"}
        
        # Company activity
        company_activity = df['company'].value_counts().head(15).to_dict()
        
        # Company characteristics
        company_insights = {}
        for company in list(company_activity.keys())[:10]:
            company_jobs = df[df['company'] == company]
            
            insights = {
                "job_count": len(company_jobs),
                "average_salary": round(company_jobs['salary_min'].mean(), 0) if 'salary_min' in company_jobs.columns else None,
                "remote_percentage": round((company_jobs['remote_ok'].sum() / len(company_jobs) * 100), 1) if 'remote_ok' in company_jobs.columns else None,
                "common_roles": company_jobs['title'].value_counts().head(3).to_dict() if 'title' in company_jobs.columns else {},
                "skill_focus": self._extract_company_skills(company_jobs)
            }
            
            company_insights[company] = insights
        
        return {
            "most_active_companies": company_activity,
            "company_insights": company_insights,
            "hiring_intensity": await self._calculate_hiring_intensity(df)
        }
    
    async def _generate_predictions(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate market predictions"""
        if len(df) < 10:
            return {"predictions": "Insufficient data for predictions"}
        
        # Simple prediction based on trends
        predictions = {
            "short_term_outlook": await self._predict_short_term_outlook(df),
            "skill_demand_forecast": await self._forecast_skill_demand(df),
            "salary_trend_forecast": await self._forecast_salary_trend(df),
            "risk_factors": await self._identify_risk_factors(df),
            "opportunity_areas": await self._identify_opportunity_areas(df)
        }
        
        return predictions
    
    async def _generate_recommendations(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Generate actionable recommendations"""
        recommendations = []
        
        # Job seeker recommendations
        if len(df) > 0:
            # Skill recommendations
            top_skills = df.explode('ai_tags')['ai_tags'].value_counts().head(5)
            if len(top_skills) > 0:
                recommendations.append({
                    "audience": "job_seekers",
                    "category": "skill_development",
                    "recommendation": f"Focus on developing these top skills: {', '.join(top_skills.index.tolist())}",
                    "priority": "high"
                })
            
            # Location recommendations
            if 'location' in df.columns:
                hot_locations = df['location'].value_counts().head(3)
                if len(hot_locations) > 0:
                    recommendations.append({
                        "audience": "job_seekers",
                        "category": "location_strategy",
                        "recommendation": f"Consider opportunities in these active locations: {', '.join(hot_locations.index.tolist())}",
                        "priority": "medium"
                    })
            
            # Remote work recommendations
            remote_percentage = (df['remote_ok'].sum() / len(df) * 100) if 'remote_ok' in df.columns else 0
            if remote_percentage > 30:
                recommendations.append({
                    "audience": "job_seekers",
                    "category": "work_arrangement",
                    "recommendation": "Remote opportunities are abundant. Consider remote roles for more options.",
                    "priority": "medium"
                })
        
        # Employer recommendations
        avg_salary = df['salary_min'].mean() if 'salary_min' in df.columns and df['salary_min'].notna().any() else None
        if avg_salary:
            recommendations.append({
                "audience": "employers",
                "category": "compensation",
                "recommendation": f"Competitive salary benchmark: ${avg_salary:,.0f}",
                "priority": "high"
            })
        
        # Add market-specific recommendations
        market_health = self._calculate_activity_level(len(df), 30)
        if market_health == "high":
            recommendations.append({
                "audience": "all",
                "category": "market_timing",
                "recommendation": "Market is highly active. Good time for job changes and hiring.",
                "priority": "high"
            })
        
        return recommendations
    
    def _calculate_activity_level(self, job_count: int, days: int) -> str:
        """Calculate market activity level"""
        jobs_per_day = job_count / days if days > 0 else 0
        
        if jobs_per_day > 50:
            return "very high"
        elif jobs_per_day > 20:
            return "high"
        elif jobs_per_day > 10:
            return "moderate"
        elif jobs_per_day > 5:
            return "low"
        else:
            return "very low"
    
    async def _cluster_salaries(self, salaries: np.ndarray) -> List[Dict]:
        """Cluster salaries into ranges"""
        if len(salaries) < 10:
            return []
        
        # Reshape for KMeans
        X = salaries.reshape(-1, 1)
        
        # Determine optimal number of clusters (max 4)
        n_clusters = min(4, len(set(salaries)))
        
        if n_clusters < 2:
            return []
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        kmeans.fit(X)
        
        clusters = []
        for i in range(n_clusters):
            cluster_salaries = salaries[kmeans.labels_ == i]
            if len(cluster_salaries) > 0:
                clusters.append({
                    "cluster": i + 1,
                    "salary_range": {
                        "min": round(float(cluster_salaries.min()), 0),
                        "max": round(float(cluster_salaries.max()), 0),
                        "average": round(float(cluster_salaries.mean()), 0)
                    },
                    "percentage": round(len(cluster_salaries) / len(salaries) * 100, 1),
                    "description": self._describe_salary_cluster(cluster_salaries.mean())
                })
        
        return clusters
    
    def _describe_salary_cluster(self, avg_salary: float) -> str:
        """Describe a salary cluster"""
        if avg_salary < 50000:
            return "Entry-level positions"
        elif avg_salary < 80000:
            return "Mid-level positions"
        elif avg_salary < 120000:
            return "Senior positions"
        else:
            return "Executive/Highly specialized positions"
    
    async def _identify_premium_skills(self, df: pd.DataFrame) -> List[Dict]:
        """Identify skills that command premium salaries"""
        if 'ai_tags' not in df.columns or 'salary_min' not in df.columns:
            return []
        
        skill_salaries = {}
        for _, row in df.iterrows():
            if isinstance(row.get('ai_tags'), list) and pd.notna(row.get('salary_min')):
                for skill in row['ai_tags']:
                    if skill not in skill_salaries:
                        skill_salaries[skill] = []
                    skill_salaries[skill].append(row['salary_min'])
        
        # Calculate average salary per skill
        premium_skills = []
        for skill, salaries in skill_salaries.items():
            if len(salaries) >= 5:  # Require minimum sample size
                avg_salary = np.mean(salaries)
                premium_skills.append({
                    "skill": skill,
                    "average_salary": round(avg_salary, 0),
                    "sample_size": len(salaries),
                    "premium_level": "high" if avg_salary > df['salary_min'].mean() * 1.2 else "medium"
                })
        
        # Sort by average salary
        premium_skills.sort(key=lambda x: x["average_salary"], reverse=True)
        
        return premium_skills[:10]
    
    async def _analyze_skill_combinations(self, df: pd.DataFrame) -> List[Dict]:
        """Analyze common skill combinations"""
        if 'ai_tags' not in df.columns:
            return []
        
        skill_combinations = {}
        for tags in df['ai_tags'].dropna():
            if isinstance(tags, list) and len(tags) >= 2:
                # Sort to ensure consistent ordering
                sorted_tags = sorted(tags)
                # Create pairs
                for i in range(len(sorted_tags)):
                    for j in range(i + 1, len(sorted_tags)):
                        pair = (sorted_tags[i], sorted_tags[j])
                        skill_combinations[pair] = skill_combinations.get(pair, 0) + 1
        
        # Convert to list of dictionaries
        combinations = [
            {
                "skill1": pair[0],
                "skill2": pair[1],
                "frequency": count,
                "prevalence_percentage": round(count / len(df) * 100, 1)
            }
            for pair, count in sorted(skill_combinations.items(), key=lambda x: x[1], reverse=True)[:10]
        ]
        
        return combinations
    
    async def _identify_emerging_skills(self, df: pd.DataFrame) -> List[Dict]:
        """Identify emerging skills (increasing in frequency)"""
        if 'posted_date' not in df.columns or 'ai_tags' not in df.columns:
            return []
        
        # Split data into two time periods
        df['posted_date'] = pd.to_datetime(df['posted_date'])
        midpoint = df['posted_date'].median()
        
        early_period = df[df['posted_date'] < midpoint]
        late_period = df[df['posted_date'] >= midpoint]
        
        if len(early_period) == 0 or len(late_period) == 0:
            return []
        
        # Count skills in each period
        early_skills = Counter()
        late_skills = Counter()
        
        for tags in early_period['ai_tags'].dropna():
            if isinstance(tags, list):
                early_skills.update(tags)
        
        for tags in late_period['ai_tags'].dropna():
            if isinstance(tags, list):
                late_skills.update(tags)
        
        # Calculate growth
        emerging = []
        all_skills = set(early_skills.keys()) | set(late_skills.keys())
        
        for skill in all_skills:
            early_count = early_skills.get(skill, 0)
            late_count = late_skills.get(skill, 0)
            
            if early_count > 0 and late_count > 0:
                growth = (late_count - early_count) / early_count * 100
                if growth > 50:  # More than 50% growth
                    emerging.append({
                        "skill": skill,
                        "early_period_count": early_count,
                        "late_period_count": late_count,
                        "growth_percentage": round(growth, 1)
                    })
        
        emerging.sort(key=lambda x: x["growth_percentage"], reverse=True)
        return emerging[:10]
    
    async def _calculate_skill_salaries(self, df: pd.DataFrame) -> List[Dict]:
        """Calculate average salaries for skills"""
        if 'ai_tags' not in df.columns or 'salary_min' not in df.columns:
            return []
        
        skill_data = {}
        for _, row in df.iterrows():
            if isinstance(row.get('ai_tags'), list) and pd.notna(row.get('salary_min')):
                for skill in row['ai_tags']:
                    if skill not in skill_data:
                        skill_data[skill] = []
                    skill_data[skill].append(row['salary_min'])
        
        # Calculate averages
        skill_salaries = []
        for skill, salaries in skill_data.items():
            if len(salaries) >= 3:  # Minimum sample size
                skill_salaries.append({
                    "skill": skill,
                    "average_salary": round(np.mean(salaries), 0),
                    "sample_size": len(salaries),
                    "salary_range": {
                        "min": round(min(salaries), 0),
                        "max": round(max(salaries), 0)
                    }
                })
        
        skill_salaries.sort(key=lambda x: x["average_salary"], reverse=True)
        return skill_salaries[:15]
    
    async def _cluster_skills(self, df: pd.DataFrame) -> List[Dict]:
        """Cluster skills using job descriptions"""
        if 'description' not in df.columns or len(df) < 10:
            return []
        
        # Use TF-IDF for text clustering
        vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
        try:
            X = vectorizer.fit_transform(df['description'].fillna(''))
            
            # Perform clustering
            n_clusters = min(5, len(df))
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(X)
            
            # Analyze clusters
            cluster_analysis = []
            for i in range(n_clusters):
                cluster_jobs = df[clusters == i]
                if len(cluster_jobs) > 0:
                    # Extract common skills
                    all_skills = []
                    for tags in cluster_jobs['ai_tags'].dropna():
                        if isinstance(tags, list):
                            all_skills.extend(tags)
                    
                    top_skills = Counter(all_skills).most_common(5)
                    
                    cluster_analysis.append({
                        "cluster_id": i,
                        "job_count": len(cluster_jobs),
                        "common_roles": cluster_jobs['title'].value_counts().head(3).to_dict() if 'title' in cluster_jobs.columns else {},
                        "top_skills": [skill for skill, _ in top_skills],
                        "average_salary": round(cluster_jobs['salary_min'].mean(), 0) if 'salary_min' in cluster_jobs.columns else None,
                        "remote_percentage": round((cluster_jobs['remote_ok'].sum() / len(cluster_jobs) * 100), 1) if 'remote_ok' in cluster_jobs.columns else None
                    })
            
            return cluster_analysis
            
        except Exception as e:
            logger.error(f"Error in skill clustering: {e}")
            return []
    
    async def _calculate_hiring_intensity(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate hiring intensity metrics"""
        if 'posted_date' not in df.columns:
            return {"intensity": "unknown"}
        
        df['posted_date'] = pd.to_datetime(df['posted_date'])
        df = df.sort_values('posted_date')
        
        # Calculate daily posting rate
        date_range = (df['posted_date'].max() - df['posted_date'].min()).days + 1
        daily_rate = len(df) / date_range if date_range > 0 else 0
        
        # Identify peak days
        df['day_of_week'] = df['posted_date'].dt.day_name()
        peak_days = df['day_of_week'].value_counts().head(2).to_dict()
        
        return {
            "daily_posting_rate": round(daily_rate, 1),
            "peak_posting_days": peak_days,
            "intensity_level": "high" if daily_rate > 20 else "medium" if daily_rate > 10 else "low",
            "consistency": "consistent" if daily_rate > 5 else "sporadic"
        }
    
    def _extract_company_skills(self, company_df: pd.DataFrame) -> List[str]:
        """Extract top skills for a company"""
        if 'ai_tags' not in company_df.columns:
            return []
        
        all_skills = []
        for tags in company_df['ai_tags'].dropna():
            if isinstance(tags, list):
                all_skills.extend(tags)
        
        from collections import Counter
        return [skill for skill, _ in Counter(all_skills).most_common(5)]
    
    async def _detect_seasonal_patterns(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect seasonal patterns in job postings"""
        if 'posted_date' not in df.columns:
            return {"seasonal_analysis": "No date data available"}
        
        df['month'] = pd.to_datetime(df['posted_date']).dt.month
        monthly_counts = df.groupby('month').size().to_dict()
        
        # Identify peak months
        if monthly_counts:
            peak_month = max(monthly_counts.items(), key=lambda x: x[1])
            slow_month = min(monthly_counts.items(), key=lambda x: x[1])
            
            return {
                "monthly_distribution": monthly_counts,
                "peak_season": self._month_to_season(peak_month[0]),
                "slow_season": self._month_to_season(slow_month[0]),
                "seasonality_strength": "strong" if max(monthly_counts.values()) > min(monthly_counts.values()) * 2 else "moderate"
            }
        
        return {"seasonal_analysis": "Insufficient data"}
    
    def _month_to_season(self, month: int) -> str:
        """Convert month number to season"""
        if month in [12, 1, 2]:
            return "Winter"
        elif month in [3, 4, 5]:
            return "Spring"
        elif month in [6, 7, 8]:
            return "Summer"
        else:
            return "Fall"
    
    async def _predict_short_term_outlook(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Predict short-term market outlook"""
        if len(df) < 4:
            return {"outlook": "Insufficient data for prediction"}
        
        # Simple trend-based prediction
        df['posted_date'] = pd.to_datetime(df['posted_date'])
        df = df.sort_values('posted_date')
        
        # Calculate weekly trend
        df['week'] = df['posted_date'].dt.isocalendar().week
        weekly_counts = df.groupby('week').size()
        
        if len(weekly_counts) >= 2:
            recent_trend = list(weekly_counts)[-2:]
            trend_direction = "up" if recent_trend[1] > recent_trend[0] else "down"
            
            return {
                "direction": trend_direction,
                "confidence": "medium",
                "factors": ["Current posting trend", "Market momentum"],
                "timeframe": "next_4_weeks"
            }
        
        return {"outlook": "Stable", "confidence": "low"}
    
    async def _forecast_skill_demand(self, df: pd.DataFrame) -> List[Dict]:
        """Forecast skill demand trends"""
        if 'ai_tags' not in df.columns or 'posted_date' not in df.columns:
            return []
        
        # Split into time periods
        df['posted_date'] = pd.to_datetime(df['posted_date'])
        periods = np.array_split(df, min(3, len(df)))
        
        if len(periods) < 2:
            return []
        
        skill_trends = {}
        for i, period in enumerate(periods):
            period_skills = Counter()
            for tags in period['ai_tags'].dropna():
                if isinstance(tags, list):
                    period_skills.update(tags)
            
            for skill, count in period_skills.items():
                if skill not in skill_trends:
                    skill_trends[skill] = []
                skill_trends[skill].append(count)
        
        # Identify growing skills
        growing_skills = []
        for skill, counts in skill_trends.items():
            if len(counts) >= 2:
                if counts[-1] > counts[0] * 1.5:  # 50% growth
                    growth_rate = (counts[-1] - counts[0]) / counts[0] * 100
                    growing_skills.append({
                        "skill": skill,
                        "growth_rate_percent": round(growth_rate, 1),
                        "current_demand": counts[-1],
                        "trend": "growing"
                    })
        
        growing_skills.sort(key=lambda x: x["growth_rate_percent"], reverse=True)
        return growing_skills[:10]
    
    async def _forecast_salary_trend(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Forecast salary trends"""
        if 'salary_min' not in df.columns or 'posted_date' not in df.columns:
            return {"forecast": "Insufficient salary data"}
        
        df['posted_date'] = pd.to_datetime(df['posted_date'])
        df = df.sort_values('posted_date')
        
        # Calculate monthly average salaries
        df['month'] = df['posted_date'].dt.to_period('M')
        monthly_avg = df.groupby('month')['salary_min'].mean()
        
        if len(monthly_avg) >= 2:
            recent_trend = list(monthly_avg)[-2:]
            growth = (recent_trend[1] - recent_trend[0]) / recent_trend[0] * 100
            
            return {
                "current_trend": "increasing" if growth > 0 else "decreasing",
                "growth_rate_percent": round(growth, 1),
                "projected_3_month_change": round(growth * 3, 1),
                "confidence": "high" if len(monthly_avg) >= 3 else "medium"
            }
        
        return {"forecast": "Stable", "confidence": "low"}
    
    async def _identify_risk_factors(self, df: pd.DataFrame) -> List[Dict]:
        """Identify potential risk factors in the market"""
        risks = []
        
        # Check for concentration risk
        if 'company' in df.columns:
            company_concentration = df['company'].value_counts().head(3).sum() / len(df)
            if company_concentration > 0.5:
                risks.append({
                    "type": "company_concentration",
                    "description": "High dependence on few companies",
                    "severity": "high",
                    "mitigation": "Diversify across more employers"
                })
        
        # Check for skill obsolescence risk
        if 'ai_tags' in df.columns:
            legacy_skills = self._identify_legacy_skills(df)
            if legacy_skills:
                risks.append({
                    "type": "skill_obsolescence",
                    "description": f"Declining demand for skills: {', '.join(legacy_skills[:3])}",
                    "severity": "medium",
                    "mitigation": "Upskill to emerging technologies"
                })
        
        # Check for geographic concentration
        if 'location' in df.columns:
            location_concentration = df['location'].value_counts().head(3).sum() / len(df)
            if location_concentration > 0.7:
                risks.append({
                    "type": "geographic_concentration",
                    "description": "Limited geographic diversity in opportunities",
                    "severity": "medium",
                    "mitigation": "Consider remote or relocate"
                })
        
        return risks
    
    def _identify_legacy_skills(self, df: pd.DataFrame) -> List[str]:
        """Identify legacy/declining skills"""
        # This is a simplified implementation
        # In production, you would analyze trends over time
        legacy_keywords = ["flash", "vb", "vb.net", "perl", "cobol", "fortran"]
        
        if 'ai_tags' not in df.columns:
            return []
        
        all_skills = []
        for tags in df['ai_tags'].dropna():
            if isinstance(tags, list):
                all_skills.extend(tags)
        
        from collections import Counter
        skill_counts = Counter(all_skills)
        
        legacy_skills = []
        for skill in skill_counts:
            if any(legacy in skill.lower() for legacy in legacy_keywords):
                legacy_skills.append(skill)
        
        return legacy_skills[:5]
    
    async def _identify_opportunity_areas(self, df: pd.DataFrame) -> List[Dict]:
        """Identify opportunity areas in the market"""
        opportunities = []
        
        # High demand, low supply areas
        if 'ai_tags' in df.columns and 'salary_min' in df.columns:
            skill_demand = Counter()
            for tags in df['ai_tags'].dropna():
                if isinstance(tags, list):
                    skill_demand.update(tags)
            
            # Identify niche skills with high salaries
            niche_threshold = len(df) * 0.1  # Appears in less than 10% of jobs
            for skill, count in skill_demand.items():
                if count < niche_threshold and count > 0:
                    # Get average salary for this skill
                    skill_salaries = []
                    for _, row in df.iterrows():
                        if isinstance(row.get('ai_tags'), list) and skill in row['ai_tags'] and pd.notna(row.get('salary_min')):
                            skill_salaries.append(row['salary_min'])
                    
                    if skill_salaries:
                        avg_salary = np.mean(skill_salaries)
                        if avg_salary > df['salary_min'].mean() * 1.3:  # 30% premium
                            opportunities.append({
                                "area": skill,
                                "type": "niche_skill",
                                "demand_level": "moderate",
                                "salary_premium_percent": round((avg_salary / df['salary_min'].mean() - 1) * 100, 1),
                                "opportunity_size": "small_but_lucrative"
                            })
        
        # Remote work opportunities
        if 'remote_ok' in df.columns:
            remote_percentage = df['remote_ok'].sum() / len(df)
            if remote_percentage > 0.3:
                remote_salary = df[df['remote_ok']]['salary_min'].mean() if 'salary_min' in df.columns else None
                onsite_salary = df[~df['remote_ok']]['salary_min'].mean() if 'salary_min' in df.columns else None
                
                salary_comparison = ""
                if remote_salary and onsite_salary:
                    comparison = (remote_salary / onsite_salary - 1) * 100
                    salary_comparison = f"Salary comparison: {round(comparison, 1)}%"
                
                opportunities.append({
                    "area": "remote_work",
                    "type": "work_arrangement",
                    "demand_level": "high",
                    "availability_percent": round(remote_percentage * 100, 1),
                    "salary_insight": salary_comparison
                })
        
        return opportunities[:5]

# Global instance
insights_generator = InsightsGenerator()