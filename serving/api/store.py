"""A copy of every finished job in S3, so results outlive the server (a new disk, the GPU switch).

The raw upload is never copied. S3 deletes copies after 30 days (privacy): the bucket's rules.
"""

from __future__ import annotations

from pathlib import Path


class S3Store:
    def __init__(self, bucket: str, prefix: str = "jobs/"):
        import boto3  # in the `serving` extra; the server's role gives the rights

        self.s3, self.bucket, self.prefix = boto3.client("s3"), bucket, prefix

    def save(self, job_id: str, folder: Path, skip: set[str]) -> None:
        for f in folder.iterdir():
            if f.is_file() and f.name not in skip and not f.name.endswith(".tmp"):
                self.s3.upload_file(str(f), self.bucket, f"{self.prefix}{job_id}/{f.name}")

    def delete(self, job_id: str) -> None:
        for key in self._keys(f"{self.prefix}{job_id}/"):
            self.s3.delete_object(Bucket=self.bucket, Key=key)

    def restore(self, root: Path) -> list[str]:
        """Download the jobs this server doesn't have (a new server starts empty)."""
        restored = set()
        for key in self._keys(self.prefix):
            job_id, name = key[len(self.prefix) :].split("/", 1)
            target = root / job_id / name
            if not (root / job_id / "job.json").exists() or target.exists():
                restored.add(job_id)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                self.s3.download_file(self.bucket, key, str(target))
        return sorted(restored)

    def _keys(self, prefix: str):
        pages = self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix)
        for page in pages:
            yield from (o["Key"] for o in page.get("Contents", []))
