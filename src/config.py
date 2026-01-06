import yaml
from pathlib import Path

class Config:
    def __init__(self, config_path="config.yaml"):
        # Resolve config path relative to the project root if needed, 
        # but defaulting to CWD for now.
        self.path = Path(config_path)
        with open(self.path, 'r') as f:
            self.data = yaml.safe_load(f)

    @property
    def paths(self):
        return self.data['paths']

    @property
    def params(self):
        return self.data['params']

    @property
    def processing(self):
        return self.data['processing']

# Global instance for easy import
# Use relative path assuming execution from project root
cfg = Config("config.yaml")
