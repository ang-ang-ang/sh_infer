"""Stateless HTTP predictions from RGB views and SH joint state."""
import threading
import uuid
import numpy as np
from .observation import decode
from .service_http import RGB, serve, service_args
from .settings import check_assets, read_config


class ModelService:
    routes = {"/predict": RGB}

    def __init__(self, policy=None):
        self.policy = policy
        self.lock = threading.Lock()
        self.health = {"role": "model", "dry_run": policy is None, "instance": uuid.uuid4().hex}

    def handle(self, path, data):
        obs_id, images, state = decode(data)
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("A prediction is already in progress")
        try:
            if self.policy is None:
                actions, elapsed = np.tile(state, (48, 1)), 0.0
            else:
                actions, elapsed = self.policy.predict(images, state)
            return {"id": obs_id, "instance": self.health["instance"], "actions": actions.tolist(), "inference_s": elapsed}
        finally:
            self.lock.release()

    def close(self):
        pass


def main():
    args = service_args("model", 8765).parse_args()
    policy = None
    if not args.dry_run:
        from .model_bridge import SHPolicy
        config = read_config(args.config)
        check_assets(config)
        policy = SHPolicy(config)
    serve(ModelService(policy), args)


if __name__ == "__main__":
    main()
