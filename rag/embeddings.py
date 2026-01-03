import numpy as np
from sentence_transformers import SentenceTransformer
import logging
from typing import List, Union
import asyncio
from functools import lru_cache

logger = logging.getLogger(__name__)

class EmbeddingModel:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = None
        self.embedding_dim = 384  # Default for all-MiniLM-L6-v2
        self.max_seq_length = 256
    
    async def initialize(self):
        """Initialize the embedding model"""
        try:
            self.model = SentenceTransformer(self.model_name)
            # Set max sequence length for efficiency
            self.model.max_seq_length = self.max_seq_length
            logger.info(f"✅ Embedding model '{self.model_name}' loaded")
            
            # Warm up the model
            await self.embed_text("warm up")
            
        except Exception as e:
            logger.error(f"❌ Failed to load embedding model: {e}")
            raise
    
    async def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text"""
        if not self.model:
            await self.initialize()
        
        try:
            # Preprocess text
            text_clean = self._preprocess_text(text)
            
            # Generate embedding
            embedding = self.model.encode(text_clean)
            
            # Normalize to unit length for cosine similarity
            embedding = embedding / np.linalg.norm(embedding)
            
            return embedding
            
        except Exception as e:
            logger.error(f"❌ Error generating embedding: {e}")
            # Return zero vector as fallback
            return np.zeros(self.embedding_dim)
    
    async def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Generate embeddings for a batch of texts"""
        if not self.model:
            await self.initialize()
        
        try:
            # Preprocess all texts
            texts_clean = [self._preprocess_text(text) for text in texts]
            
            # Generate embeddings in batch
            embeddings = self.model.encode(texts_clean)
            
            # Normalize each embedding
            embeddings = [emb / np.linalg.norm(emb) for emb in embeddings]
            
            return embeddings
            
        except Exception as e:
            logger.error(f"❌ Error generating batch embeddings: {e}")
            return [np.zeros(self.embedding_dim) for _ in texts]
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess text before embedding"""
        if not text:
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove excessive whitespace
        text = ' '.join(text.split())
        
        # Truncate if too long
        words = text.split()
        if len(words) > 100:
            text = ' '.join(words[:100]) + "..."
        
        return text
    
    def get_embedding_dim(self) -> int:
        """Get embedding dimension"""
        return self.embedding_dim

# Global instance
embedding_model = EmbeddingModel()

@lru_cache(maxsize=1000)
async def get_embeddings(text: str) -> np.ndarray:
    """Get embeddings for text with caching"""
    return await embedding_model.embed_text(text)

async def initialize_embeddings():
    """Initialize embedding model"""
    await embedding_model.initialize()