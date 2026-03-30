"""Module for interfacing with LLMs and Embeddings."""

import logging
import config
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

logger = logging.getLogger(__name__)

def create_watsonx_embedding():
    """Returns a local HuggingFace embedding model (Privacy-First)."""
    logger.info(f"Initializing Local Embedding: {config.EMBEDDING_MODEL_ID}")
    return HuggingFaceEmbedding(model_name=config.EMBEDDING_MODEL_ID)

def create_watsonx_llm(**kwargs):
    """Initializes the Groq LLM (High-Speed Cloud)."""
    logger.info(f"Initializing Groq LLM: {config.LLM_MODEL_ID}")
    
    # We use kwargs.get to safely grab temperature if it's passed, 
    # otherwise we use the default from config.
    temp = kwargs.get('temperature', config.TEMPERATURE)
    
    return Groq(
        model=config.LLM_MODEL_ID, 
        api_key=config.GROQ_API_KEY,
        temperature=temp
    )

def change_llm_model(new_model_id: str) -> None:
    """Updates the model ID in the global config."""
    config.LLM_MODEL_ID = new_model_id
    logger.info(f"Changed LLM model to: {new_model_id}")