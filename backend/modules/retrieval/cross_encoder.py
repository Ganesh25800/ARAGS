from sentence_transformers import CrossEncoder
from modules.time_caleculate.caleculate_time import calculate_total_time_taken
from modules.retrieval.cache_model import get_cross_encoder

import time

def start_cross_encoder(query, chunks):

    start = time.perf_counter()

    model = get_cross_encoder()

    end1 = time.perf_counter()

    print(f"Time taken to load croass encoder model : {calculate_total_time_taken(start,end1)}")

    pairs = [
        (query, chunk["payload"]["text"])
        for chunk in chunks
    ]

    scores = model.predict(pairs,batch_size=8)

    for chunk, score in zip(chunks, scores):
        chunk["cross_encoder"] = float(score)

    cross_encoder_chunks = sorted(
        chunks,
        key = lambda chunk : chunk["cross_encoder"],
        reverse=True
    )

    for rank, chunk in enumerate(cross_encoder_chunks, start=1):
        chunk["cross_encoder_score"] = rank

    return cross_encoder_chunks[:10]

