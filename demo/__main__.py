"""Starts the demo's server on this machine only: .venv/bin/python -m demo"""

import uvicorn

from demo.app import create_app

if __name__ == "__main__":
    # 127.0.0.1 only: the demo is never offered to another machine (rule B1).
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)
