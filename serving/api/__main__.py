"""python -m serving.api: start the API and dashboard with configs/serving.yaml."""

import uvicorn
import yaml

from serving.api.app import CONFIG, create_app

cfg = yaml.safe_load(CONFIG.read_text())
print(f"Dashboard: http://{cfg['host']}:{cfg['port']}/")
uvicorn.run(create_app(cfg), host=cfg["host"], port=cfg["port"])
