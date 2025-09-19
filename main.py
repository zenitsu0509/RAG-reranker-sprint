from fastapi import FastAPI
from pydantic import BaseModel
from search import Search
import numpy as np

class AskRequest(BaseModel):
    q: str
    k: int = 10
    mode: str = 'hybrid' # 'baseline' or 'hybrid'

class Context(BaseModel):
    text: str
    source: str
    score: float

class AskResponse(BaseModel):
    answer: str | None
    contexts: list[Context]
    reranker_used: bool

app = FastAPI()
search_engine = Search()

# Simple extractive answer function
def get_extractive_answer(query, contexts, threshold=0.1):
    if not contexts or contexts[0].score < threshold:
        return None, "Could not find a confident answer. The most relevant context score is below the threshold."

    # For simplicity, we'll treat the text of the top-ranked context as the answer.
    # A more advanced approach would be to use a proper QA model.
    top_context = contexts[0]
    
    # A simple check to see if the query words are in the context
    query_words = set(query.lower().split())
    context_words = set(top_context.text.lower().split())
    if len(query_words.intersection(context_words)) / len(query_words) < 0.5:
         return None, "The top context does not seem to contain a direct answer to the question."

    return top_context.text, None


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if request.mode == 'baseline':
        results = search_engine.vector_search(request.q, request.k)
        reranker_used = False
    else:
        results = search_engine.hybrid_search(request.q, request.k)
        reranker_used = True

    contexts = []
    for id, score in results:
        chunk = search_engine.get_chunk_details(id)
        if chunk:
            contexts.append(Context(
                text=chunk['text'],
                source=chunk['source'],
                score=score
            ))

    answer, reason_for_abstaining = get_extractive_answer(request.q, contexts)

    if not answer:
        return AskResponse(answer=reason_for_abstaining, contexts=contexts, reranker_used=reranker_used)

    return AskResponse(answer=answer, contexts=contexts, reranker_used=reranker_used)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
