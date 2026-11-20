"""Stage pinned research inputs from the experiment bucket."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from uuid import uuid4

from universetuner.qft.archive import bucket_path


def probe(client, uri: str) -> None:
    bucket, prefix = bucket_path(uri)
    blob = client.bucket(bucket).blob(f"{prefix}/_preflight/{uuid4().hex}")
    value = b"UniverseTuner GCS preflight\n"
    blob.upload_from_string(value, if_generation_match=0, checksum="crc32c")
    generation = int(blob.generation)
    try:
        if blob.download_as_bytes(if_generation_match=generation) != value:
            raise IOError(f"Read-back failed for {uri}")
    finally:
        blob.delete(if_generation_match=generation)


def download_snapshot(client, uri: str, directory: Path, count: int) -> None:
    import base64
    import google_crc32c

    bucket, prefix = bucket_path(uri)
    prefix += "/"
    blobs = [blob for blob in client.list_blobs(bucket, prefix=prefix) if not blob.name.endswith("/")]
    if len(blobs) != count:
        raise ValueError(f"Expected {count} files in {uri}, found {len(blobs)}")
    directory.mkdir(parents=True, exist_ok=True)

    def download(blob):
        name = PurePosixPath(blob.name.removeprefix(prefix))
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(f"Invalid object path in {uri}: {blob.name}")
        path = directory.joinpath(*name.parts)
        if path.is_file() and path.stat().st_size == blob.size:
            crc = google_crc32c.Checksum()
            with path.open("rb") as file:
                for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
                    crc.update(chunk)
            if base64.b64encode(crc.digest()).decode() == blob.crc32c:
                return
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.part")
        try:
            blob.download_to_filename(str(temporary), if_generation_match=blob.generation, checksum="crc32c")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=12) as pool:
        for _ in pool.map(download, blobs):
            pass
    print(f"Verified {count} files from {uri} in {directory}", flush=True)
