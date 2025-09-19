import requests
import json

def run_evaluation():
    questions = [
        "What is the purpose of a risk assessment?",
        "What are the key principles of machine guarding?",
        "How does ISO 13849-1 relate to functional safety?",
        "What are the hazards associated with industrial robots?",
        "What is a 'safety-related part of a control system'?",
        "Explain the concept of 'Performance Level' (PL).",
        "What are the requirements for emergency stop functions?",
        "How can human error be minimized in machine operation?"
    ]

    base_url = "http://127.0.0.1:8000"
    
    results = []

    for q in questions:
        print(f"--- Query: {q} ---")
        
        # Baseline
        payload_baseline = {"q": q, "mode": "baseline"}
        response_baseline = requests.post(f"{base_url}/ask", json=payload_baseline)
        data_baseline = response_baseline.json()
        
        # Hybrid
        payload_hybrid = {"q": q, "mode": "hybrid"}
        response_hybrid = requests.post(f"{base_url}/ask", json=payload_hybrid)
        data_hybrid = response_hybrid.json()
        
        results.append({
            "question": q,
            "baseline": {
                "answer": data_baseline['answer'],
                "top_context_score": data_baseline['contexts'][0]['score'] if data_baseline['contexts'] else None,
                "top_context_source": data_baseline['contexts'][0]['source'] if data_baseline['contexts'] else None,
            },
            "hybrid": {
                "answer": data_hybrid['answer'],
                "top_context_score": data_hybrid['contexts'][0]['score'] if data_hybrid['contexts'] else None,
                "top_context_source": data_hybrid['contexts'][0]['source'] if data_hybrid['contexts'] else None,
            }
        })

        print("Baseline Answer:", data_baseline['answer'][:100] + "..." if data_baseline['answer'] else "N/A")
        print("Hybrid Answer:", data_hybrid['answer'][:100] + "..." if data_hybrid['answer'] else "N/A")
        print("\n")

    # Print summary table
    print("\n--- Evaluation Summary ---")
    print(f"{'Question':<50} | {'Baseline Score':<15} | {'Hybrid Score':<15} | {'Improvement'}")
    print("-" * 100)
    for res in results:
        baseline_score = res['baseline']['top_context_score'] or 0
        hybrid_score = res['hybrid']['top_context_score'] or 0
        improvement = "Yes" if hybrid_score > baseline_score else "No"
        print(f"{res['question']:<50} | {baseline_score:<15.4f} | {hybrid_score:<15.4f} | {improvement}")

if __name__ == "__main__":
    run_evaluation()
