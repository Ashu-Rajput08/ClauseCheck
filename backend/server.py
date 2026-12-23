"""Start the packaged web service after validating its private inputs."""
import os

import uvicorn
from backend import settings
from validation import EDITION

if __name__ == "__main__":
    settings.prepare(EDITION)
    uvicorn.run("backend.main:app", host=os.getenv("BIND_HOST", "127.0.0.1"),
                port=int(os.getenv("PORT", "8001")), access_log=False)
