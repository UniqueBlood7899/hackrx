import requests
import json
import base64
import os
from pathlib import Path

def calculate_accuracy(questions, answers, expected_patterns=None):
    """Calculate accuracy based on expected answer patterns for Newton's Principia"""
    if not expected_patterns:
        # Define expected patterns for Newton's Principia questions
        expected_patterns = {
            "quantity of motion": ["mass", "velocity", "momentum", "body", "force"],
            "three laws": ["first law", "second law", "third law", "inertia", "action", "reaction"],
            "kepler's second law": ["equal areas", "equal times", "radius vector", "central force"],
            "inverse square": ["inverse", "square", "distance", "proportion", "gravity"],
            "universal": ["universal", "all masses", "every body", "attraction", "gravitation"],
            "perturbation": ["perturbation", "planets", "orbit", "influence", "attraction"],
            "mathematical tools": ["geometry", "calculus", "fluxions", "geometric", "method"]
        }
    
    correct = 0
    total = len(questions)
    
    print("\n" + "="*70)
    print("ACCURACY ANALYSIS")
    print("="*70)
    
    for i, (question, answer) in enumerate(zip(questions, answers)):
        question_lower = question.lower()
        answer_lower = answer.lower()
        
        # Check if answer contains expected patterns
        found_match = False
        matching_patterns = []
        
        for pattern_key, patterns in expected_patterns.items():
            if pattern_key in question_lower:
                for pattern in patterns:
                    if pattern in answer_lower:
                        found_match = True
                        matching_patterns.append(pattern)
                        break
                break
        
        if found_match:
            correct += 1
            print(f"✅ Q{i+1}: CORRECT - Found: {', '.join(matching_patterns)}")
        else:
            print(f"❌ Q{i+1}: INCORRECT - Expected patterns not found")
            
        # Show first 100 chars of answer for review
        print(f"   Answer preview: {answer[:100]}...")
        print("-" * 70)
    
    accuracy = (correct / total) * 100
    print(f"\n📊 FINAL ACCURACY: {correct}/{total} = {accuracy:.2f}%")
    print("="*70)
    return accuracy

def test_with_local_pdf():
    """Test the API with the local PDF file"""
    
    # API endpoint
    url = "http://localhost:8000/hackrx/run"
    
    # Path to your local PDF
    pdf_path = "principia_newton.pdf"
    
    if not os.path.exists(pdf_path):
        print(f"❌ PDF file not found: {pdf_path}")
        print("Available files:")
        for file in os.listdir('.'):
            if file.endswith('.pdf'):
                print(f"  - {file}")
        return
    
    print("🚀 Testing API endpoint with Newton's Principia...")
    print(f"📄 PDF file: {pdf_path}")
    
    # Test questions specific to Newton's Principia
    payload = {
        "documents": "http://localhost:8080/" + pdf_path.replace(" ", "%20"),
        "questions": [
            "How does Newton define 'quantity of motion' and how is it distinct from 'force'?",
            "According to Newton, what are the three laws of motion and how do they apply in celestial mechanics?",
            "How does Newton derive Kepler's Second Law (equal areas in equal times) from his laws of motion and gravitation?",
            "How does Newton demonstrate that gravity is inversely proportional to the square of the distance between two masses?",
            "What is Newton's argument for why gravitational force must act on all masses universally?",
            "How does Newton explain the perturbation of planetary orbits due to other planets?",
            "What mathematical tools did Newton use in Principia that were precursors to calculus, and why didn't he use standard calculus notation?"
        ]
    }
    
    try:
        print("📤 Sending request to API...")
        response = requests.post(url, json=payload, timeout=180)
        
        if response.status_code == 200:
            result = response.json()
            print("✅ SUCCESS! API Response:")
            print(f"📊 Received {len(result['answers'])} answers\n")
            
            # Display results
            for i, (question, answer) in enumerate(zip(payload['questions'], result['answers']), 1):
                print(f"❓ Question {i}: {question}")
                print(f"💡 Answer: {answer}")
                print("-" * 90)
            
            # Calculate accuracy
            accuracy = calculate_accuracy(payload['questions'], result['answers'])
            
        else:
            print(f"❌ ERROR: Status Code {response.status_code}")
            print(f"Response: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("🔌 Connection error. Make sure the FastAPI server is running on http://localhost:8000")
        print("Run: python3 main.py")
    except Exception as e:
        print(f"💥 Error: {str(e)}")

def test_with_competition_url():
    """Test with the actual competition URL - Newton's Principia"""

    url = "http://localhost:8000/hackrx/run"

    payload = {
        "documents": "https://hackrx.blob.core.windows.net/assets/principia_newton.pdf?sv=2023-01-03&st=2025-07-28T07%3A20%3A32Z&se=2026-07-29T07%3A20%3A00Z&sr=b&sp=r&sig=V5I1QYyigoxeUMbnUKsdEaST99F5%2FDfo7wpKg9XXF5w%3D",
        "questions": [
            "How does Newton define 'quantity of motion' and how is it distinct from 'force'?",
            "According to Newton, what are the three laws of motion and how do they apply in celestial mechanics?",
            "How does Newton derive Kepler's Second Law (equal areas in equal times) from his laws of motion and gravitation?",
            "How does Newton demonstrate that gravity is inversely proportional to the square of the distance between two masses?",
            "What is Newton's argument for why gravitational force must act on all masses universally?",
            "How does Newton explain the perturbation of planetary orbits due to other planets?",
            "What mathematical tools did Newton use in Principia that were precursors to calculus, and why didn't he use standard calculus notation?"
        ]
    }
    
    try:
        print("\n" + "="*70)
        
        response = requests.post(url, json=payload, timeout=300)  # 5 minute timeout for large document
        
        if response.status_code == 200:
            result = response.json()
            print("✅ SUCCESS!")
            
            for i, (q, a) in enumerate(zip(payload['questions'], result['answers']), 1):
                print(f"\n❓ Q{i}: {q}")
                print(f"💡 A{i}: {a}")
                print("-" * 90)
            
            # Calculate accuracy for Principia
            accuracy = calculate_accuracy(payload['questions'], result['answers'])
                
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"💥 Error: {e}")

def test_health_endpoint():
    """Test the health check endpoint"""
    try:
        response = requests.get("http://localhost:8000/health")
        if response.status_code == 200:
            health_data = response.json()
            print("🏥 Health Check:")
            print(json.dumps(health_data, indent=2))
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"💥 Health check error: {str(e)}")
        return False

if __name__ == "__main__":
    print("🧪 Testing General-Purpose LLM-Powered Query-Retrieval System")
    print("\n" + "="*70)
    
    # Test health first
    if test_health_endpoint():
        print("\n" + "="*70)
        
        choice = input("Choose test option:\n1. Competition URL (Newton's Principia - recommended)\n2. Local PDF (needs HTTP server)\nEnter 1 or 2: ")
        
        if choice == "1":
            test_with_competition_url()
        else:
            print("\n📝 For local PDF testing, run these commands in separate terminals:")
            print("Terminal 1: python3 main.py")
            print("Terminal 2: python3 -m http.server 8080")
            print("Terminal 3: python3 test_local_pdf.py")
            print("\nOr just test with the competition URL (option 1) - recommended!")
            
            proceed = input("\nProceed with local PDF test anyway? (y/n): ")
            if proceed.lower() == 'y':
                test_with_local_pdf()
    else:
        print("❌ Server is not responding. Please start the server first:")
        print("   python3 main.py")