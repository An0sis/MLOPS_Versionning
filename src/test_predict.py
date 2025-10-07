import requests

url = "http://localhost:8000/predict"

def test_predict():
    payload = {
        "data": [[5.1, 3.5, 1.4, 0.2]]
    }
    res = requests.post(url, json=payload)
    
    assert res.status_code == 200
    
    data = res.json()
    
    assert "predictions" in data
    assert isinstance(data["predictions"], list)
    assert "model_used" in data

def test_predict_multiple():
    payload = {
        "data": [
            [5.1, 3.5, 1.4, 0.2],
            [6.2, 3.4, 5.4, 2.3]
        ]
    }
    res = requests.post(url, json=payload)
    
    assert res.status_code == 200
    
    data = res.json()
    
    assert len(data["predictions"]) == 2
    assert "probabilities" in data

if __name__ == "__main__":
    test_predict()
    test_predict_multiple()
    print("All tests passed")
