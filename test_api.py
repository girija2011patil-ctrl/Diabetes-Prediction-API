import requests

# URL of your running API
url = "http://127.0.0.1:5000/predict"

# Sample inputs: 8 features each
samples = [
    [6,148,72,35,0,33.6,0.627,50],
    [1,85,66,29,0,26.6,0.351,31],
    [8,183,64,0,0,23.3,0.672,32],
    [0,137,40,35,168,43.1,2.288,33]
]

for i, features in enumerate(samples, 1):
    payload = {"features": features}
    try:
        response = requests.post(url, json=payload)
        if response.status_code == 200:
            result = response.json()
            print(f"Sample {i}: Prediction={result['prediction']}, Probability={result['probability']}")
        else:
            print(f"Sample {i}: Error {response.status_code} - {response.text}")
    except Exception as e:
        print(f"Sample {i}: Exception occurred - {e}")