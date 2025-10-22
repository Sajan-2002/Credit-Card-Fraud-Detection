"""
Simple test script to verify the web API is working
"""
import requests
import json

BASE_URL = "http://127.0.0.1:8080"

def test_model_info():
    """Test model info endpoint"""
    try:
        response = requests.get(f"{BASE_URL}/api/model_info")
        if response.status_code == 200:
            data = response.json()
            print("✅ Model Info API working")
            print(f"   Model Ready: {data['model_info']['is_ready']}")
            return True
        else:
            print(f"❌ Model Info API failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Model Info API error: {e}")
        return False

def test_single_prediction():
    """Test single prediction endpoint"""
    try:
        # Sample transaction data
        transaction = {
            "Time": 0,
            "V1": -1.359807,
            "V2": -0.072781,
            "V3": 2.536347,
            "V4": 1.378155,
            "V5": -0.338321,
            "V6": 0.462388,
            "V7": 0.239599,
            "V8": 0.098698,
            "V9": 0.363787,
            "V10": 0.090794,
            "V11": -0.551600,
            "V12": -0.617801,
            "V13": -0.991390,
            "V14": -0.311169,
            "V15": 1.468177,
            "V16": -0.470401,
            "V17": 0.207971,
            "V18": 0.025791,
            "V19": 0.403993,
            "V20": 0.251412,
            "V21": -0.018307,
            "V22": 0.277838,
            "V23": -0.110474,
            "V24": 0.066928,
            "V25": 0.128539,
            "V26": -0.189115,
            "V27": 0.133558,
            "V28": -0.021053,
            "Amount": 149.62
        }
        
        response = requests.post(
            f"{BASE_URL}/api/predict",
            json=transaction,
            headers={'Content-Type': 'application/json'}
        )
        
        if response.status_code == 200:
            data = response.json()
            if data['success']:
                prediction = data['prediction']
                print("✅ Single Prediction API working")
                print(f"   Fraud Probability: {prediction['fraud_probability']:.4f}")
                print(f"   Is Fraud: {prediction['is_fraud']}")
                print(f"   Processing Time: {prediction['processing_time_ms']:.2f}ms")
                return True
            else:
                print(f"❌ Prediction failed: {data['error']}")
                return False
        else:
            print(f"❌ Prediction API failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Prediction API error: {e}")
        return False

def test_statistics():
    """Test statistics endpoint"""
    try:
        response = requests.get(f"{BASE_URL}/api/statistics?days=7")
        if response.status_code == 200:
            data = response.json()
            if data['success']:
                stats = data['statistics']
                print("✅ Statistics API working")
                print(f"   Total Predictions: {stats['total_predictions']}")
                print(f"   Fraud Rate: {stats['fraud_rate']:.4f}")
                return True
            else:
                print(f"❌ Statistics failed: {data.get('error', 'Unknown error')}")
                return False
        else:
            print(f"❌ Statistics API failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Statistics API error: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Testing Credit Card Fraud Detection Web API")
    print("=" * 50)
    
    tests = [
        ("Model Info", test_model_info),
        ("Single Prediction", test_single_prediction),
        ("Statistics", test_statistics)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n🔍 Testing {test_name}...")
        if test_func():
            passed += 1
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Web API is working correctly.")
        print(f"🌐 Access the web interface at: {BASE_URL}")
    else:
        print("⚠️  Some tests failed. Check the web application logs.")

if __name__ == "__main__":
    main()