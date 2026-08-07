import os
import sys

import requests
from dotenv import load_dotenv

load_dotenv()

api_id = os.getenv("CME_API_ID")
api_password = os.getenv("CME_API_PASSWORD")
dataset_code = os.getenv("CME_DATASET_CODE", "BASPLS_CBOT")

token_url = os.getenv(
    "CME_OAUTH_TOKEN_URL",
    "https://auth.cmegroup.com/as/token.oauth2",
)
list_url = os.getenv(
    "CME_LIST_API_URL",
    "https://datamine.new.cmegroup.com/api/list_entitlements_files",
)

if not api_id or not api_password:
    print("FAIL: CME_API_ID or CME_API_PASSWORD is missing from .env")
    sys.exit(1)

print(f"Credentials loaded: yes")
print(f"API ID length: {len(api_id)}")
print(f"Password length: {len(api_password)}")
print(f"Dataset: {dataset_code}")

token_response = requests.post(
    token_url,
    data={"grant_type": "client_credentials"},
    auth=(api_id, api_password),
    timeout=30,
)

if token_response.status_code != 200:
    print(f"FAIL: OAuth returned HTTP {token_response.status_code}")
    try:
        error = token_response.json()
        print("OAuth error:", error.get("error", "unknown"))
        print("Description:", error.get("error_description", "not provided"))
    except Exception:
        print("CME returned a non-JSON error response.")
    sys.exit(2)

token = token_response.json().get("access_token")

if not token:
    print("FAIL: OAuth succeeded but no access_token was returned.")
    sys.exit(3)

print("PASS: API ID and password are valid.")

list_response = requests.get(
    list_url,
    headers={
        "Authorization": f"Bearer {token}",
        "User-Agent": "AICrops-CME-Credential-Test/1.0",
    },
    params={
        "dataset_code": dataset_code,
        "limit": 10,
        "offset": 0,
    },
    timeout=30,
)

if list_response.status_code != 200:
    print(f"FAIL: File-list API returned HTTP {list_response.status_code}")
    if list_response.status_code == 403:
        print("Credentials work, but this API ID may not have the dataset entitlement.")
    sys.exit(4)

payload = list_response.json()
datasets = payload.get("data", [])

print("PASS: File-list API works.")
print(f"Dataset records returned: {len(datasets)}")

file_count = sum(len(item.get("files", [])) for item in datasets)
print(f"Files returned on this page: {file_count}")

for item in datasets:
    print(
        "Dataset:",
        item.get("dataset_code"),
        "| Period:",
        item.get("period_date"),
        "| Files:",
        len(item.get("files", [])),
    )