"""
Helper script to download the dataset from Kaggle.
Note: You need to have kaggle API credentials set up.
Alternatively, manually download from: https://www.kaggle.com/datasets/aljarah/xAPI-Edu-Data
"""

import os
import subprocess
import sys

def download_kaggle_dataset():
    """Download dataset using Kaggle API."""
    dataset = "aljarah/xAPI-Edu-Data"
    output_dir = "."
    
    try:
        print(f"Downloading dataset: {dataset}")
        subprocess.run([
            "kaggle", "datasets", "download", "-d", dataset, "-p", output_dir
        ], check=True)
        
        # Unzip if needed
        zip_file = "xAPI-Edu-Data.zip"
        if os.path.exists(zip_file):
            import zipfile
            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                zip_ref.extractall(output_dir)
            os.remove(zip_file)
            print("Dataset extracted successfully!")
        
        print("✅ Dataset downloaded successfully!")
        return True
        
    except subprocess.CalledProcessError:
        print("❌ Error: Kaggle CLI not found or not configured.")
        print("\nTo use Kaggle API:")
        print("1. Install: pip install kaggle")
        print("2. Get API token from: https://www.kaggle.com/account")
        print("3. Place kaggle.json in ~/.kaggle/ (or C:\\Users\\<username>\\.kaggle\\ on Windows)")
        return False
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("Dataset Download Helper")
    print("=" * 60)
    print("\nManual Download Option:")
    print("Visit: https://www.kaggle.com/datasets/aljarah/xAPI-Edu-Data")
    print("Download the CSV file and save it as 'xAPI-Edu-Data.csv'")
    print("\n" + "=" * 60)
    
    response = input("\nDo you want to try downloading via Kaggle API? (y/n): ")
    if response.lower() == 'y':
        download_kaggle_dataset()
    else:
        print("\nPlease download the dataset manually and place it in the project directory.")

