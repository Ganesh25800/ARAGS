from functools import lru_cache
from sentence_transformers import CrossEncoder
from langchain_ollama import ChatOllama
from modules.time_caleculate.caleculate_time import calculate_total_time_taken
from core.config import Settings
import time
import torch
settings = Settings()


@lru_cache(maxsize=1)
def get_cross_encoder():

    if torch.cuda.is_available():
        device = "cuda"

    elif torch.backends.mps.is_available():
        device = "mps"

    else:
        device = "cpu"

    print(f"Cross Encoder running on: {device}")

    model = CrossEncoder(
        "cross-encoder/ettin-reranker-68m-v1",
        device=device,
        max_length=512
    )

    return model

@lru_cache(maxsize=1)
def get_gemma_model() -> ChatOllama:

    return ChatOllama(
        model = "qwen2.5:3b",
        base_url="http://127.0.0.1:11434",
        temperature = 0.0,
        keep_alive=-1,
        num_ctx=settings.gemma_model_context,
        num_predict=512
    )

def wake_gemma_model():

    start = time.perf_counter()

    llm = get_gemma_model()

    end1 = time.perf_counter()

    print(f"\nTotal Time Taken To Load Gemma Model : {calculate_total_time_taken(start,end1)}")

    response = llm.invoke("Reply with 'Gemma model started...'")

    end2 = time.perf_counter()

    print(response.content + f" in {calculate_total_time_taken(end1,end2)}\n")
