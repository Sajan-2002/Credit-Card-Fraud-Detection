"""
Test script to verify file upload functionality
"""
import requests
import json

def test_file_upload():
    """Test file upload via web interface"""
    url = "http://127.0.0.1:8080/api/batch_predict"
    
    try:
        # Upload the sample file
        with open('sample_transactions.csv', 'rb') as f:
            files = {'file': f}
            response = requests.post(url, files=files)
        
        if response.status_code == 200:
            data = response.json()
            if data['success']:
                print("✅ File upload successful!")
                print(f"📊 Results:")
                print(f"   Total Transactions: {data['summary']['total_transactions']}")
                print(f"   Fraud Detected: {data['summary']['fraud_predictions']}")
                print(f"   Fraud Rate: {data['summary']['fraud_rate']:.2%}")
                print(f"   Avg Probability: {data['summary']['average_fraud_probability']:.6f}")
                
                print(f"\n🔍 Sample Predictions:")
                for i, result in enumerate(data['results'][:3], 1):
                    status = "FRAUD ⚠️" if result['is_fraud'] else "SAFE ✅"
                    print(f"   Transaction {i}: {result['fraud_probability']:.4%} → {status}")
                
                return True
            else:
                print(f"❌ Upload failed: {data['error']}")
                return False
        else:
            print(f"❌ HTTP Error: {response.status_code}")
            print(f"Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Testing File Upload Functionality")
    print("=" * 40)
    
    if test_file_upload():
        print("\n🎉 File upload is working correctly!")
        print("🌐 You can now upload datasets via the web interface:")
        print("   http://127.0.0.1:8080/predict")
    else:
        print("\n⚠️ File upload test failed. Check the web application.")