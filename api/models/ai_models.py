"""
AI Model Interfaces and Management for JobSpy API
Centralized AI model configuration, loading, and inference
"""

import logging
from typing import List, Dict, Any, Optional, Union
import asyncio
from datetime import datetime
import numpy as np
from pydantic import BaseModel, Field
import json

# Import AI components
from ai.classifier import JobClassifier
from ai.summarizer import JobSummarizer
from ai.recommender import JobRecommender
from rag.embeddings import EmbeddingModel
from rag.retriever import RAGRetriever

logger = logging.getLogger(__name__)


class AIModelConfig(BaseModel):
    """Configuration for AI models"""
    model_name: str
    model_type: str  # "classification", "summarization", "embedding", "recommendation"
    version: str = "1.0.0"
    enabled: bool = True
    parameters: Dict[str, Any] = Field(default_factory=dict)
    performance_metrics: Optional[Dict[str, float]] = None


class ModelInferenceRequest(BaseModel):
    """Request for model inference"""
    model_type: str
    input_data: Union[str, Dict[str, Any], List[Dict[str, Any]]]
    parameters: Optional[Dict[str, Any]] = None


class ModelInferenceResponse(BaseModel):
    """Response from model inference"""
    model_type: str
    result: Any
    confidence: Optional[float] = None
    processing_time_ms: float
    model_version: str
    metadata: Optional[Dict[str, Any]] = None


class ModelPerformanceMetrics(BaseModel):
    """Performance metrics for AI models"""
    inference_count: int = 0
    total_processing_time_ms: float = 0.0
    avg_processing_time_ms: float = 0.0
    error_count: int = 0
    last_used: Optional[datetime] = None
    cache_hit_rate: Optional[float] = None


class AIModelManager:
    """
    Central manager for all AI models in the system.
    Handles loading, caching, and inference across different model types.
    """
    
    def __init__(self):
        self.models = {}
        self.configs = {}
        self.performance_metrics = {}
        self.model_cache = {}  # Simple in-memory cache
        self.cache_ttl = 3600  # Cache TTL in seconds (1 hour)
        self.cache_timestamps = {}
        
        # Initialize default configurations
        self._initialize_default_configs()
        
        logger.info("AI Model Manager initialized")
    
    def _initialize_default_configs(self):
        """Initialize default model configurations"""
        default_configs = {
            "job_classifier": AIModelConfig(
                model_name="job_classifier_v1",
                model_type="classification",
                version="1.0.0",
                enabled=True,
                parameters={
                    "confidence_threshold": 0.7,
                    "max_tags": 10,
                    "use_salary_estimation": True
                }
            ),
            "job_summarizer": AIModelConfig(
                model_name="job_summarizer_v1",
                model_type="summarization",
                version="1.0.0",
                enabled=True,
                parameters={
                    "max_summary_length": 500,
                    "use_llm": False,  # Set to True if OpenAI API key available
                    "extract_bullet_points": True
                }
            ),
            "job_recommender": AIModelConfig(
                model_name="job_recommender_v1",
                model_type="recommendation",
                version="1.0.0",
                enabled=True,
                parameters={
                    "diversity_factor": 0.3,
                    "max_recommendations": 10,
                    "consider_user_history": True
                }
            ),
            "text_embedder": AIModelConfig(
                model_name="all-MiniLM-L6-v2",
                model_type="embedding",
                version="1.0.0",
                enabled=True,
                parameters={
                    "embedding_dim": 384,
                    "max_seq_length": 256,
                    "normalize": True
                }
            ),
            "rag_retriever": AIModelConfig(
                model_name="rag_retriever_v1",
                model_type="retrieval",
                version="1.0.0",
                enabled=True,
                parameters={
                    "top_k": 10,
                    "score_threshold": 0.7,
                    "hybrid_search_weight": 0.7
                }
            )
        }
        
        self.configs.update(default_configs)
        
        # Initialize performance metrics
        for model_name in default_configs:
            self.performance_metrics[model_name] = ModelPerformanceMetrics()
    
    async def initialize_models(self):
        """Initialize all AI models asynchronously"""
        logger.info("Initializing AI models...")
        
        initialization_tasks = []
        
        # Job Classifier
        if self.configs["job_classifier"].enabled:
            initialization_tasks.append(self._initialize_classifier())
        
        # Job Summarizer
        if self.configs["job_summarizer"].enabled:
            initialization_tasks.append(self._initialize_summarizer())
        
        # Job Recommender
        if self.configs["job_recommender"].enabled:
            initialization_tasks.append(self._initialize_recommender())
        
        # Text Embedder
        if self.configs["text_embedder"].enabled:
            initialization_tasks.append(self._initialize_embedder())
        
        # RAG Retriever
        if self.configs["rag_retriever"].enabled:
            initialization_tasks.append(self._initialize_retriever())
        
        # Run all initializations concurrently
        results = await asyncio.gather(*initialization_tasks, return_exceptions=True)
        
        # Check for initialization errors
        for model_name, result in zip(self.configs.keys(), results):
            if isinstance(result, Exception):
                logger.error(f"Failed to initialize {model_name}: {result}")
                self.configs[model_name].enabled = False
            else:
                logger.info(f"✅ {model_name} initialized successfully")
        
        logger.info(f"AI models initialization complete. {len([m for m in self.configs.values() if m.enabled])} models enabled.")
    
    async def _initialize_classifier(self):
        """Initialize job classifier"""
        try:
            classifier = JobClassifier()
            # Warm up the classifier with a sample job
            sample_job = {
                "title": "Software Engineer",
                "description": "Develop software applications using Python and JavaScript.",
                "company": "Tech Corp",
                "location": "San Francisco"
            }
            await classifier.classify_job_type(sample_job)
            
            self.models["job_classifier"] = classifier
            return True
        except Exception as e:
            logger.error(f"Error initializing classifier: {e}")
            raise
    
    async def _initialize_summarizer(self):
        """Initialize job summarizer"""
        try:
            summarizer = JobSummarizer()
            summarizer.initialize()  # Initialize LLM if available
            
            self.models["job_summarizer"] = summarizer
            return True
        except Exception as e:
            logger.error(f"Error initializing summarizer: {e}")
            raise
    
    async def _initialize_recommender(self):
        """Initialize job recommender"""
        try:
            recommender = JobRecommender()
            
            self.models["job_recommender"] = recommender
            return True
        except Exception as e:
            logger.error(f"Error initializing recommender: {e}")
            raise
    
    async def _initialize_embedder(self):
        """Initialize text embedder"""
        try:
            from rag.embeddings import embedding_model
            await embedding_model.initialize()
            
            self.models["text_embedder"] = embedding_model
            return True
        except Exception as e:
            logger.error(f"Error initializing embedder: {e}")
            raise
    
    async def _initialize_retriever(self):
        """Initialize RAG retriever"""
        try:
            from rag.retriever import rag_retriever
            
            self.models["rag_retriever"] = rag_retriever
            return True
        except Exception as e:
            logger.error(f"Error initializing retriever: {e}")
            raise
    
    def get_cache_key(self, model_name: str, input_data: Any) -> str:
        """Generate cache key for model inference"""
        import hashlib
        input_str = json.dumps(input_data, sort_keys=True) if isinstance(input_data, (dict, list)) else str(input_data)
        key_str = f"{model_name}:{input_str}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    async def infer(self, request: ModelInferenceRequest) -> ModelInferenceResponse:
        """
        Perform inference using the specified model type.
        
        Args:
            request: Model inference request
            
        Returns:
            Model inference response
        """
        start_time = datetime.now()
        
        try:
            # Map model_type to internal model name
            model_mapping = {
                "classification": "job_classifier",
                "summarization": "job_summarizer",
                "recommendation": "job_recommender",
                "embedding": "text_embedder",
                "retrieval": "rag_retriever"
            }
            
            model_name = model_mapping.get(request.model_type)
            if not model_name:
                raise ValueError(f"Unknown model type: {request.model_type}")
            
            # Check if model is enabled
            if not self.configs.get(model_name, AIModelConfig(enabled=False)).enabled:
                raise ValueError(f"Model {model_name} is disabled")
            
            # Check cache
            cache_key = self.get_cache_key(model_name, request.input_data)
            cached_result = self._get_from_cache(cache_key)
            
            if cached_result:
                logger.debug(f"Cache hit for {model_name}")
                processing_time = (datetime.now() - start_time).total_seconds() * 1000
                return ModelInferenceResponse(
                    model_type=request.model_type,
                    result=cached_result,
                    processing_time_ms=processing_time,
                    model_version=self.configs[model_name].version,
                    metadata={"cache_hit": True}
                )
            
            # Perform inference
            result = await self._perform_inference(model_name, request.input_data, request.parameters)
            
            # Update cache
            self._add_to_cache(cache_key, result)
            
            # Update performance metrics
            processing_time = (datetime.now() - start_time).total_seconds() * 1000
            self._update_metrics(model_name, processing_time, False)
            
            # Prepare response
            response = ModelInferenceResponse(
                model_type=request.model_type,
                result=result,
                processing_time_ms=processing_time,
                model_version=self.configs[model_name].version,
                metadata={"cache_hit": False}
            )
            
            # Add confidence if available
            if isinstance(result, dict) and "confidence" in result:
                response.confidence = result["confidence"]
            elif model_name == "job_classifier" and isinstance(result, dict):
                # Estimate confidence for classifier
                response.confidence = self._estimate_classifier_confidence(result)
            
            logger.info(f"Inference completed for {model_name} in {processing_time:.2f}ms")
            
            return response
            
        except Exception as e:
            logger.error(f"Error during inference for {request.model_type}: {e}")
            
            # Update error metrics
            if model_name in self.performance_metrics:
                self.performance_metrics[model_name].error_count += 1
            
            raise
    
    async def _perform_inference(self, model_name: str, input_data: Any, parameters: Optional[Dict] = None):
        """Perform actual model inference"""
        model = self.models.get(model_name)
        if not model:
            raise ValueError(f"Model {model_name} not loaded")
        
        # Merge default parameters with provided parameters
        config_params = self.configs[model_name].parameters.copy()
        if parameters:
            config_params.update(parameters)
        
        # Route to appropriate model method
        if model_name == "job_classifier":
            return await self._classify_job(input_data, config_params)
        elif model_name == "job_summarizer":
            return await self._summarize_job(input_data, config_params)
        elif model_name == "job_recommender":
            return await self._recommend_jobs(input_data, config_params)
        elif model_name == "text_embedder":
            return await self._generate_embeddings(input_data, config_params)
        elif model_name == "rag_retriever":
            return await self._retrieve_jobs(input_data, config_params)
        else:
            raise ValueError(f"Unsupported model: {model_name}")
    
    async def _classify_job(self, job_data: Dict, parameters: Dict) -> Dict:
        """Classify a job using the classifier model"""
        classifier = self.models["job_classifier"]
        
        results = {}
        
        # Classify job type
        job_type = await classifier.classify_job_type(job_data)
        results["job_type"] = job_type
        
        # Classify experience level
        experience_level = await classifier.classify_experience(job_data)
        results["experience_level"] = experience_level
        
        # Extract tags/skills
        tags = await classifier.extract_tags(job_data)
        results["tags"] = tags[:parameters.get("max_tags", 10)]
        
        # Generate summary
        summary = await classifier.summarize_job(job_data)
        results["summary"] = summary
        
        # Calculate salary estimate if enabled
        if parameters.get("use_salary_estimation", True):
            salary_estimate = await classifier.calculate_salary_estimate(job_data)
            results["salary_estimate"] = salary_estimate
        
        # Calculate confidence based on extracted information
        confidence = self._calculate_classification_confidence(results)
        results["confidence"] = confidence
        
        return results
    
    async def _summarize_job(self, job_data: Dict, parameters: Dict) -> Dict:
        """Summarize a job using the summarizer model"""
        summarizer = self.models["job_summarizer"]
        
        results = {}
        
        # Generate summary
        summary = await summarizer.summarize_job_description(job_data)
        results["summary"] = summary
        
        # Generate bullet points if enabled
        if parameters.get("extract_bullet_points", True):
            bullet_points = await summarizer.generate_bullet_points(job_data)
            results["key_points"] = bullet_points
        
        # Limit summary length if specified
        max_length = parameters.get("max_summary_length", 500)
        if len(results["summary"]) > max_length:
            results["summary"] = results["summary"][:max_length] + "..."
        
        return results
    
    async def _recommend_jobs(self, user_data: Dict, parameters: Dict) -> List[Dict]:
        """Recommend jobs for a user"""
        recommender = self.models["job_recommender"]
        
        user_id = user_data.get("user_id")
        limit = parameters.get("max_recommendations", 10)
        consider_history = parameters.get("consider_user_history", True)
        
        if not user_id:
            raise ValueError("user_id is required for job recommendations")
        
        recommendations = await recommender.recommend_jobs_for_user(
            user_id=user_id,
            limit=limit,
            consider_history=consider_history
        )
        
        return recommendations
    
    async def _generate_embeddings(self, text_data: Union[str, List[str]], parameters: Dict) -> Union[List[float], List[List[float]]]:
        """Generate embeddings for text"""
        embedder = self.models["text_embedder"]
        
        if isinstance(text_data, str):
            # Single text
            embedding = await embedder.embed_text(text_data)
            
            # Normalize if requested
            if parameters.get("normalize", True):
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm
            
            return embedding.tolist()
        
        elif isinstance(text_data, list):
            # Batch of texts
            embeddings = await embedder.embed_batch(text_data)
            
            # Normalize if requested
            if parameters.get("normalize", True):
                for i, emb in enumerate(embeddings):
                    norm = np.linalg.norm(emb)
                    if norm > 0:
                        embeddings[i] = emb / norm
            
            return [emb.tolist() for emb in embeddings]
        
        else:
            raise ValueError("text_data must be str or List[str]")
    
    async def _retrieve_jobs(self, query_data: Dict, parameters: Dict) -> List[Dict]:
        """Retrieve jobs using RAG"""
        retriever = self.models["rag_retriever"]
        
        query = query_data.get("query", "")
        filters = query_data.get("filters", {})
        top_k = parameters.get("top_k", 10)
        
        if not query:
            raise ValueError("query is required for job retrieval")
        
        # Use hybrid search
        results = await retriever.hybrid_search(
            query=query,
            keyword_filters=filters,
            semantic_weight=parameters.get("hybrid_search_weight", 0.7)
        )
        
        # Apply score threshold
        score_threshold = parameters.get("score_threshold", 0.7)
        filtered_results = [
            result for result in results 
            if result.get("similarity_score", 0) >= score_threshold
        ]
        
        return filtered_results[:top_k]
    
    def _get_from_cache(self, cache_key: str) -> Optional[Any]:
        """Get result from cache"""
        if cache_key in self.cache_timestamps:
            # Check if cache entry is still valid
            timestamp = self.cache_timestamps[cache_key]
            age = (datetime.now() - timestamp).total_seconds()
            
            if age < self.cache_ttl:
                return self.model_cache.get(cache_key)
            else:
                # Remove expired cache entry
                del self.model_cache[cache_key]
                del self.cache_timestamps[cache_key]
        
        return None
    
    def _add_to_cache(self, cache_key: str, result: Any):
        """Add result to cache"""
        self.model_cache[cache_key] = result
        self.cache_timestamps[cache_key] = datetime.now()
        
        # Simple cache eviction if cache gets too large
        if len(self.model_cache) > 1000:
            # Remove oldest entries
            sorted_timestamps = sorted(self.cache_timestamps.items(), key=lambda x: x[1])
            for key, _ in sorted_timestamps[:100]:
                del self.model_cache[key]
                del self.cache_timestamps[key]
    
    def _update_metrics(self, model_name: str, processing_time: float, cache_hit: bool):
        """Update performance metrics for a model"""
        if model_name not in self.performance_metrics:
            self.performance_metrics[model_name] = ModelPerformanceMetrics()
        
        metrics = self.performance_metrics[model_name]
        metrics.inference_count += 1
        metrics.total_processing_time_ms += processing_time
        metrics.avg_processing_time_ms = metrics.total_processing_time_ms / metrics.inference_count
        metrics.last_used = datetime.now()
        
        # Update cache hit rate
        if cache_hit:
            if metrics.cache_hit_rate is None:
                metrics.cache_hit_rate = 1.0
            else:
                metrics.cache_hit_rate = (metrics.cache_hit_rate * (metrics.inference_count - 1) + 1) / metrics.inference_count
        else:
            if metrics.cache_hit_rate is None:
                metrics.cache_hit_rate = 0.0
            else:
                metrics.cache_hit_rate = metrics.cache_hit_rate * (metrics.inference_count - 1) / metrics.inference_count
    
    def _estimate_classifier_confidence(self, classification_results: Dict) -> float:
        """Estimate confidence for classification results"""
        confidence = 0.5  # Base confidence
        
        # Boost confidence based on extracted information
        if classification_results.get("tags") and len(classification_results["tags"]) >= 3:
            confidence += 0.2
        
        if classification_results.get("job_type") and classification_results["job_type"] != "full-time":
            confidence += 0.1
        
        if classification_results.get("experience_level") and classification_results["experience_level"] != "mid-level":
            confidence += 0.1
        
        if classification_results.get("salary_estimate"):
            confidence += 0.1
        
        return min(confidence, 1.0)
    
    def _calculate_classification_confidence(self, results: Dict) -> float:
        """Calculate confidence score for classification results"""
        # This is a simplified confidence calculation
        # In production, you might use model probabilities or other metrics
        
        confidence_factors = []
        
        # Factor 1: Job type classification
        if results.get("job_type"):
            confidence_factors.append(0.3)
        
        # Factor 2: Experience level classification
        if results.get("experience_level"):
            confidence_factors.append(0.3)
        
        # Factor 3: Number of tags extracted
        tags = results.get("tags", [])
        if len(tags) >= 5:
            confidence_factors.append(0.2)
        elif len(tags) >= 3:
            confidence_factors.append(0.1)
        else:
            confidence_factors.append(0.05)
        
        # Factor 4: Salary estimation (if available)
        if results.get("salary_estimate"):
            confidence_factors.append(0.2)
        
        # Calculate weighted average
        if confidence_factors:
            confidence = sum(confidence_factors) / len(confidence_factors)
        else:
            confidence = 0.5
        
        return min(confidence, 1.0)
    
    def get_model_status(self) -> Dict[str, Dict]:
        """Get status of all AI models"""
        status = {}
        
        for model_name, config in self.configs.items():
            metrics = self.performance_metrics.get(model_name, ModelPerformanceMetrics())
            
            status[model_name] = {
                "enabled": config.enabled,
                "loaded": model_name in self.models,
                "version": config.version,
                "type": config.model_type,
                "performance": metrics.dict(),
                "config": config.parameters
            }
        
        return status
    
    def update_model_config(self, model_name: str, config_updates: Dict) -> bool:
        """Update configuration for a specific model"""
        if model_name not in self.configs:
            return False
        
        # Update config parameters
        current_config = self.configs[model_name]
        
        if "enabled" in config_updates:
            current_config.enabled = config_updates["enabled"]
        
        if "parameters" in config_updates:
            current_config.parameters.update(config_updates["parameters"])
        
        if "version" in config_updates:
            current_config.version = config_updates["version"]
        
        logger.info(f"Updated configuration for model: {model_name}")
        return True
    
    def clear_cache(self, model_name: Optional[str] = None):
        """Clear model cache"""
        if model_name:
            # Clear cache for specific model by finding keys with model prefix
            keys_to_remove = [k for k in self.model_cache.keys() if k.startswith(f"{model_name}:")]
            for key in keys_to_remove:
                del self.model_cache[key]
                del self.cache_timestamps[key]
            logger.info(f"Cleared cache for model: {model_name}")
        else:
            # Clear all cache
            self.model_cache.clear()
            self.cache_timestamps.clear()
            logger.info("Cleared all model cache")
    
    async def warm_up_models(self):
        """Warm up models with sample data to reduce cold start latency"""
        logger.info("Warming up AI models...")
        
        warm_up_tasks = []
        
        # Sample data for warm-up
        sample_job = {
            "title": "Senior Software Engineer",
            "description": "Develop and maintain scalable web applications using Python, Django, and React. Collaborate with cross-functional teams to design and implement new features.",
            "company": "Example Tech Inc.",
            "location": "Remote",
            "salary_min": 120000,
            "salary_max": 180000
        }
        
        sample_query = {
            "query": "python developer jobs with machine learning",
            "filters": {"job_type": "full-time"}
        }
        
        # Warm up classifier
        if "job_classifier" in self.models:
            warm_up_tasks.append(
                self.models["job_classifier"].classify_job_type(sample_job)
            )
        
        # Warm up summarizer
        if "job_summarizer" in self.models:
            warm_up_tasks.append(
                self.models["job_summarizer"].summarize_job_description(sample_job)
            )
        
        # Warm up embedder
        if "text_embedder" in self.models:
            warm_up_tasks.append(
                self.models["text_embedder"].embed_text("warm up")
            )
        
        # Warm up retriever
        if "rag_retriever" in self.models:
            warm_up_tasks.append(
                self.models["rag_retriever"].retrieve_relevant_jobs(
                    query=sample_query["query"],
                    filters=sample_query["filters"],
                    top_k=2
                )
            )
        
        # Run warm-up tasks concurrently
        try:
            await asyncio.gather(*warm_up_tasks)
            logger.info("✅ AI models warmed up successfully")
        except Exception as e:
            logger.warning(f"Some models failed to warm up: {e}")


# Global instance
ai_model_manager = AIModelManager()


# Utility functions for common AI operations
async def classify_job_with_ai(job_data: Dict) -> Dict:
    """
    High-level function to classify a job using AI models.
    
    Args:
        job_data: Job information dictionary
        
    Returns:
        Classification results
    """
    request = ModelInferenceRequest(
        model_type="classification",
        input_data=job_data
    )
    
    response = await ai_model_manager.infer(request)
    return response.result


async def summarize_job_with_ai(job_data: Dict) -> str:
    """
    High-level function to summarize a job description.
    
    Args:
        job_data: Job information dictionary
        
    Returns:
        Job summary
    """
    request = ModelInferenceRequest(
        model_type="summarization",
        input_data=job_data
    )
    
    response = await ai_model_manager.infer(request)
    return response.result.get("summary", "")


async def recommend_jobs_with_ai(user_data: Dict) -> List[Dict]:
    """
    High-level function to get job recommendations for a user.
    
    Args:
        user_data: User information including user_id
        
    Returns:
        List of recommended jobs
    """
    request = ModelInferenceRequest(
        model_type="recommendation",
        input_data=user_data
    )
    
    response = await ai_model_manager.infer(request)
    return response.result


async def get_embeddings_for_text(text: str) -> List[float]:
    """
    High-level function to get embeddings for text.
    
    Args:
        text: Input text
        
    Returns:
        Text embeddings
    """
    request = ModelInferenceRequest(
        model_type="embedding",
        input_data=text
    )
    
    response = await ai_model_manager.infer(request)
    return response.result


async def search_jobs_with_rag(query_data: Dict) -> List[Dict]:
    """
    High-level function to search jobs using RAG.
    
    Args:
        query_data: Query and filters
        
    Returns:
        List of relevant jobs
    """
    request = ModelInferenceRequest(
        model_type="retrieval",
        input_data=query_data
    )
    
    response = await ai_model_manager.infer(request)
    return response.result


# API endpoints for AI model management (can be added to routes)
class AIModelAPI:
    """API endpoints for AI model management"""
    
    @staticmethod
    async def get_model_status():
        """Get status of all AI models"""
        return ai_model_manager.get_model_status()
    
    @staticmethod
    async def update_model_config(model_name: str, config: Dict):
        """Update model configuration"""
        success = ai_model_manager.update_model_config(model_name, config)
        if success:
            return {"message": f"Configuration updated for {model_name}"}
        else:
            return {"error": f"Model {model_name} not found"}
    
    @staticmethod
    async def clear_model_cache(model_name: Optional[str] = None):
        """Clear model cache"""
        ai_model_manager.clear_cache(model_name)
        return {"message": "Cache cleared successfully"}
    
    @staticmethod
    async def warm_up_models():
        """Warm up all AI models"""
        await ai_model_manager.warm_up_models()
        return {"message": "Models warmed up successfully"}
    
    @staticmethod
    async def batch_classify_jobs(jobs: List[Dict]) -> List[Dict]:
        """Batch classify multiple jobs"""
        results = []
        for job in jobs:
            try:
                classification = await classify_job_with_ai(job)
                results.append({
                    "job_id": job.get("id", "unknown"),
                    "classification": classification,
                    "success": True
                })
            except Exception as e:
                results.append({
                    "job_id": job.get("id", "unknown"),
                    "error": str(e),
                    "success": False
                })
        return results