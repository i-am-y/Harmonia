"""Central path inventory without silently moving existing research data."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StoragePaths:
    runtime: Path
    memory: Path
    knowledge: Path | None
    index: Path
    artifacts: Path | None

    @classmethod
    def from_config(cls, config):
        resolve = lambda p: Path(p).expanduser().resolve() if p else None
        return cls(resolve(config.runtime_dir), resolve(config.memory_dir),
                   resolve(config.kb_dir), resolve(config.kb_index_dir),
                   resolve(config.artifact_root))

    def inventory(self):
        return {k: {'path': str(v) if v else None,
                    'exists': v.exists() if v else False,
                    'rebuildable': k == 'index'} for k, v in vars(self).items()}
