"""python -m serving.api: start the API and dashboard with configs/serving.yaml."""

import os

import uvicorn
import yaml

from serving.api.app import CONFIG, create_app

cfg = yaml.safe_load(CONFIG.read_text())
host = os.environ.get("FACEBLIND_HOST", cfg["host"])  # 0.0.0.0 inside the server's container
print(f"Dashboard: http://{host}:{cfg['port']}/")
uvicorn.run(create_app(cfg), host=host, port=cfg["port"])
