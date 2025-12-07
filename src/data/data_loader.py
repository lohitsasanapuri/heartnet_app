import os
import subprocess
import sys
import argparse

def download_data(output_dir="data/raw"):
    """
    Downloads the PhysioNet Challenge 2016 dataset from AWS S3.
    Uses the AWS CLI commands found in the original notebook.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")

    s3_url = "s3://physionet-open/challenge-2016/1.0.0/"
    
    print(f"Downloading data from {s3_url} to {output_dir}...")
    
    # Construct the command
    # Using --no-sign-request to access public bucket without credentials if possible, 
    # though the original notebook might have had creds configured. 
    # The physionet bucket is generally public.
    command = [
        "aws", "s3", "cp", 
        s3_url, 
        output_dir, 
        "--recursive",
        "--no-sign-request" 
    ]
    
    try:
        subprocess.run(command, check=True)
        print("Download completed successfully.")
    except subprocess.CalledProcessError as e:
        print(f"Error during download: {e}")
        print("Ensure 'aws' CLI is installed and accessible.")
    except FileNotFoundError:
        print("Error: 'aws' CLI not found. Please install the AWS CLI.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Heart Sound Dataset")
    parser.add_argument("--output", type=str, default="data/raw", help="Output directory for raw data")
    args = parser.parse_args()
    
    download_data(args.output)
