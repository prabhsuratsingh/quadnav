"""Minimal run logger: CSV per stream plus TensorBoard scalars."""

import csv
import json
import os
import time


class Logger:
    def __init__(self, run_dir, config=None, tensorboard=True):
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        if config is not None:
            with open(os.path.join(run_dir, "config.json"), "w") as f:
                json.dump(config, f, indent=2, default=str)
        self._files, self._writers = {}, {}
        self.tb = None
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.tb = SummaryWriter(os.path.join(run_dir, "tb"))
        self.start = time.time()

    def log(self, stream, step, **values):
        row = {"step": step, "time": round(time.time() - self.start, 1), **values}
        if stream not in self._writers:
            f = open(os.path.join(self.run_dir, f"{stream}.csv"), "w", newline="")
            self._files[stream] = f
            self._writers[stream] = csv.DictWriter(f, fieldnames=list(row.keys()), extrasaction="ignore")
            self._writers[stream].writeheader()
        self._writers[stream].writerow(row)
        self._files[stream].flush()
        if self.tb is not None:
            for k, v in values.items():
                if isinstance(v, (int, float)):
                    self.tb.add_scalar(f"{stream}/{k}", v, step)

    def close(self):
        for f in self._files.values():
            f.close()
        if self.tb is not None:
            self.tb.close()
