"""Rebuild a validated Astra scoring stream from archived assistant content."""

import argparse
import hashlib
import json
from pathlib import Path


def replay(raw_path, report_path, out):
    report = json.loads(report_path.read_bytes())
    seen = set()
    with raw_path.open(encoding="utf-8") as stream:
        rows = []
        for line in stream:
            raw = json.loads(line)
            obj = json.loads(raw["content"])
            job = raw["job_id"]
            if job in seen or obj["job_id"] != job:
                raise ValueError("Repeated or inconsistent job ID")
            seen.add(job)
            rows.append(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
    data = "".join(rows).encode()
    if len(seen) != report["valid_judgments"] or hashlib.sha256(data).hexdigest() != report["responses_sha256"]:
        raise ValueError("The reconstructed scoring stream differs from the report")
    with out.open("xb") as stream:
        stream.write(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    replay(args.raw, args.report, args.out)
