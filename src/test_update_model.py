import requests

url_predict = "http://localhost:8000/predict"
url_update = "http://localhost:8000/update-model"
url_accept = "http://localhost:8000/accept-next-model"

def test_update_model():
    payload = {
        "version": "1",
        "name": "iris_model"
    }
    res = requests.post(url_update, json=payload)
    
    assert res.status_code == 200
    
    data = res.json()
    
    assert "new_model" in data
    assert "new_version" in data
    assert data["new_version"] == "1"

def test_predict_after_update():
    payload = {
        "data": [[5.1, 3.5, 1.4, 0.2]]
    }
    res = requests.post(url_predict, json=payload)
    
    assert res.status_code == 200
    
    data = res.json()
    
    assert "predictions" in data
    assert "model_used" in data

def test_accept_next_model():
    res = requests.post(url_accept)
    
    assert res.status_code == 200
    
    data = res.json()
    
    assert "message" in data

if __name__ == "__main__":
    test_update_model()
    test_predict_after_update()
    test_accept_next_model()
    print("All tests passed")
