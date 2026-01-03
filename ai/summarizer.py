import logging
from typing import List, Dict, Any
from langchain.chains.summarize import load_summarize_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain.llms import OpenAI
from langchain.chat_models import ChatOpenAI
import os

logger = logging.getLogger(__name__)

class JobSummarizer:
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        self.model_name = model_name
        self.llm = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=200,
            length_function=len,
        )
    
    def initialize(self):
        """Initialize the summarizer model"""
        try:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                logger.warning("OpenAI API key not found. Using simple summarization.")
                return
            
            self.llm = ChatOpenAI(
                temperature=0.3,
                model_name=self.model_name,
                openai_api_key=api_key
            )
            logger.info(f"✅ Summarizer model '{self.model_name}' initialized")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize summarizer: {e}")
            self.llm = None
    
    async def summarize_job_description(self, job_data: Dict[str, Any]) -> str:
        """
        Generate a concise summary of a job description
        """
        try:
            description = job_data.get("description", "")
            title = job_data.get("title", "")
            company = job_data.get("company", "")
            
            if not description:
                return f"{title} position at {company}"
            
            # If no LLM available, use simple summarization
            if not self.llm:
                return self._simple_summarize(description, title, company)
            
            # Prepare text for summarization
            full_text = f"Job Title: {title}\nCompany: {company}\n\nJob Description:\n{description}"
            
            # Split text if too long
            texts = self.text_splitter.split_text(full_text)
            docs = [Document(page_content=t) for t in texts]
            
            # Create summarization chain
            chain = load_summarize_chain(
                self.llm,
                chain_type="map_reduce",
                verbose=False
            )
            
            # Generate summary
            summary = chain.run(docs)
            
            # Format summary
            formatted_summary = self._format_summary(summary, title, company)
            
            return formatted_summary
            
        except Exception as e:
            logger.error(f"❌ Error summarizing job: {e}")
            return self._simple_summarize(
                job_data.get("description", ""),
                job_data.get("title", ""),
                job_data.get("company", "")
            )
    
    def _simple_summarize(self, description: str, title: str, company: str) -> str:
        """Simple extractive summarization"""
        # Take first 3 sentences
        sentences = description.split('. ')
        if len(sentences) > 3:
            summary = '. '.join(sentences[:3]) + '.'
        else:
            summary = description
        
        return f"{title} at {company}: {summary[:300]}"
    
    def _format_summary(self, summary: str, title: str, company: str) -> str:
        """Format the generated summary"""
        # Remove redundant information
        summary = summary.replace(f"Job Title: {title}", "")
        summary = summary.replace(f"Company: {company}", "")
        
        # Clean up
        summary = summary.strip()
        if summary.startswith(":"):
            summary = summary[1:].strip()
        
        # Add title and company if not present
        if title.lower() not in summary.lower():
            summary = f"{title} at {company}: {summary}"
        
        # Limit length
        if len(summary) > 500:
            summary = summary[:497] + "..."
        
        return summary
    
    async def generate_bullet_points(self, job_data: Dict[str, Any]) -> List[str]:
        """
        Generate key bullet points from job description
        """
        try:
            description = job_data.get("description", "")
            
            if not self.llm or not description:
                return self._extract_key_phrases(description)
            
            # Prompt for bullet points
            prompt = f"""
            Extract the 5 most important responsibilities and requirements from this job description.
            Return them as concise bullet points.
            
            Job Description:
            {description[:2000]}
            
            Bullet Points:
            1. """
            
            response = await self.llm.apredict(prompt)
            
            # Parse bullet points
            bullet_points = []
            lines = response.split('\n')
            for line in lines:
                line = line.strip()
                if line and (line.startswith('-') or line[0].isdigit() and line[1] in ['.', ')']):
                    # Clean the bullet point
                    if line.startswith('-'):
                        clean_line = line[1:].strip()
                    else:
                        # Remove number prefix
                        clean_line = line[line.find(' '):].strip()
                    
                    if clean_line:
                        bullet_points.append(clean_line)
            
            # Limit to 5 points
            bullet_points = bullet_points[:5]
            
            # If LLM failed, fall back to extraction
            if not bullet_points:
                bullet_points = self._extract_key_phrases(description)
            
            return bullet_points
            
        except Exception as e:
            logger.error(f"❌ Error generating bullet points: {e}")
            return self._extract_key_phrases(job_data.get("description", ""))
    
    def _extract_key_phrases(self, text: str) -> List[str]:
        """Extract key phrases using simple rules"""
        if not text:
            return []
        
        # Common patterns for responsibilities and requirements
        patterns = [
            r"\b(?:must have|required|requirements):?\s*(.+?)(?=\n|\.|;)",
            r"\b(?:responsibilities|duties):?\s*(.+?)(?=\n|\.|;)",
            r"\b(?:looking for|seeking).+?(?=\n|\.|;)",
            r"\b(?:experience with|proficient in|knowledge of).+?(?=\n|\.|;)",
        ]
        
        import re
        key_phrases = []
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
            for match in matches:
                phrases = re.split(r'[,;]', match)
                for phrase in phrases:
                    phrase = phrase.strip()
                    if phrase and len(phrase) > 10 and len(phrase) < 150:
                        key_phrases.append(phrase)
        
        # Deduplicate and limit
        unique_phrases = []
        seen = set()
        for phrase in key_phrases:
            if phrase.lower() not in seen:
                seen.add(phrase.lower())
                unique_phrases.append(phrase)
        
        return unique_phrases[:5]
    
    async def compare_jobs(self, job1: Dict[str, Any], job2: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compare two jobs and highlight differences
        """
        comparison = {
            "similarity_score": 0.0,
            "key_differences": [],
            "common_requirements": []
        }
        
        try:
            # Simple comparison based on tags and description
            tags1 = set(job1.get("ai_tags", []))
            tags2 = set(job2.get("ai_tags", []))
            
            # Calculate similarity
            common_tags = tags1.intersection(tags2)
            all_tags = tags1.union(tags2)
            
            if all_tags:
                similarity = len(common_tags) / len(all_tags)
                comparison["similarity_score"] = round(similarity, 2)
            
            # Find differences
            unique_to_job1 = tags1 - tags2
            unique_to_job2 = tags2 - tags1
            
            if unique_to_job1:
                comparison["key_differences"].append(
                    f"Job 1 requires: {', '.join(list(unique_to_job1)[:3])}"
                )
            
            if unique_to_job2:
                comparison["key_differences"].append(
                    f"Job 2 requires: {', '.join(list(unique_to_job2)[:3])}"
                )
            
            # Find common requirements
            if common_tags:
                comparison["common_requirements"] = list(common_tags)[:5]
            
            # Compare salaries
            salary1_min = job1.get("salary_min")
            salary1_max = job1.get("salary_max")
            salary2_min = job2.get("salary_min")
            salary2_max = job2.get("salary_max")
            
            if salary1_min and salary2_min:
                salary_diff = salary2_min - salary1_min
                if abs(salary_diff) > 10000:
                    if salary_diff > 0:
                        comparison["key_differences"].append(
                            f"Job 2 offers ${salary_diff:,.0f} more minimum salary"
                        )
                    else:
                        comparison["key_differences"].append(
                            f"Job 1 offers ${abs(salary_diff):,.0f} more minimum salary"
                        )
            
            return comparison
            
        except Exception as e:
            logger.error(f"❌ Error comparing jobs: {e}")
            return comparison

# Global instance
job_summarizer = JobSummarizer()