"""Sample application for synthetic repo testing."""
import os

def get_config():
    """Load application configuration."""
    return {
        "database_url": os.getenv("DATABASE_URL", "sqlite:///app.db"),
        "api_key": os.getenv("API_KEY", ""),
        "debug": os.getenv("DEBUG", "false").lower() == "true",
    }

def process_data(data: list) -> dict:
    """Process input data and return results."""
    results = {"count": len(data), "processed": []}
    for item in data:
        results["processed"].append({"value": item, "status": "ok"})
    return results

if __name__ == "__main__":
    config = get_config()
    print(f"Running with config: {config}")
