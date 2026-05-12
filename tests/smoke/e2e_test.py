import asyncio
import logging
import os
import sys
from dotenv import load_dotenv

# Configure logging for tests
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Add the app directory to the path so we can import the pipeline
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from app.pipelines.databricks_rag import Pipeline

async def run_e2e_test():
    logger.info("🚀 Starting Live E2E Test for Cord-19 Scientific Assistant...")
    
    # 1. Initialize Pipeline
    pipe = Pipeline()
    
    # 2. Setup Valves (using .env values)
    load_dotenv()
    pipe.valves.DATABRICKS_HOST = os.getenv("DATABRICKS_HOST", "")
    pipe.valves.DATABRICKS_CLIENT_ID = os.getenv("DATABRICKS_CLIENT_ID", "")
    pipe.valves.DATABRICKS_CLIENT_SECRET = os.getenv("DATABRICKS_CLIENT_SECRET", "")
    pipe.valves.DATABRICKS_INDEX = os.getenv("DATABRICKS_INDEX", "")
    pipe.valves.OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    
    # Ensure credentials are present
    if not all([pipe.valves.DATABRICKS_CLIENT_ID, pipe.valves.DATABRICKS_CLIENT_SECRET, pipe.valves.DATABRICKS_INDEX]):
        logger.error("❌ Error: Missing Databricks credentials in .env file.")
        return

    # 3. Test Connection/Initialization
    logger.info("📡 Initializing Databricks and Vector Search clients...")
    if not pipe.initialize_clients():
        logger.error("❌ Error: Failed to initialize clients. Check your credentials and connectivity.")
        return
    logger.info("✅ Clients initialized successfully.")

    # 4. Define Test Query
    test_query = "What are the primary symptoms of COVID-19 according to recent studies?"
    logger.info(f"\n❓ User Question: {test_query}")

    # 5. Execute Pipeline (Live)
    logger.info("🧠 Processing (HyDE -> Retrieval -> Reasoning)... This may take a minute.")
    try:
        # We simulate the messages format expected by Open WebUI
        messages = [{"role": "user", "content": test_query}]
        body = {"stream": False}
        
        # Run the pipe
        response = pipe.pipe(test_query, messages, body)
        
        logger.info("\n✨ FINAL RESPONSE:\n")
        logger.info("-" * 50)
        logger.info(response)
        logger.info("-" * 50)
        
        if "<thinking>" in response and "</thinking>" in response:
            logger.info("\n✅ Verification: Response contains Chain-of-Thought reasoning tags.")
        else:
            logger.warning("\n⚠️ Warning: Response missing reasoning tags. Check Ollama model instructions.")
            
        if "References" in response or "Sources" in response:
            logger.info("✅ Verification: Response contains citations/references.")
        else:
            logger.warning("⚠️ Warning: Response might be missing citations. Verify context retrieval.")

    except Exception as e:
        logger.error(f"❌ Error during pipeline execution: {str(e)}")

if __name__ == "__main__":
    asyncio.run(run_e2e_test())
