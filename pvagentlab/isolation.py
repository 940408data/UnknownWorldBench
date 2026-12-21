"""Run one isolated numerical worker per trajectory, with no host volumes."""
import json
import subprocess
import tempfile
from pathlib import Path


class Worker:
    def __enter__(self):
        source = Path(__file__).with_name("policy.py").read_text(encoding="utf-8")
        self.process = subprocess.Popen([
            "docker", "run", "--rm", "-i", "--network=none", "--read-only",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534",
            "--pids-limit=32", "--memory=192m", "--cpus=1", "uwb-policy:1",
            "python", "-I", "-B", "-u", "-c", source],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        return self

    def call(self, request):
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("isolated worker stopped")
        return json.loads(line)

    def __exit__(self, *args):
        self.process.stdin.close()
        self.process.stdout.close()
        if self.process.wait(timeout=45) and args[0] is None:
            raise RuntimeError("worker exited with error")


def verify(csv_path):
    if not Path(csv_path).is_file():
        raise FileNotFoundError(csv_path)
    with tempfile.TemporaryDirectory() as tmp, Worker() as worker:
        paths = {"pv_csv": str(Path(csv_path).resolve())}
        for key in ["private_world", "other_trajectory"]:
            file = Path(tmp, key)
            file.write_text("sentinel")
            paths[key] = str(file.resolve())
        result = worker.call({"probe": paths})
    if not all(result.values()):
        raise RuntimeError(result)
    return result
