"""viam:<org_id>/<model_name>@<version>: download a Viam registry ML model package (viam-sdk 0.85).

Ported from viam-lerobot-training's model/viam_package.py. Viam training jobs set API_KEY / API_KEY_ID: an
org-scoped key with the submitter's permissions. Messages never carry the URL or headers: they hold credentials.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

PREFIX = "viam:"


def parse_ref(value: str) -> tuple[str, str, str]:
    org, slash, rest = value.removeprefix(PREFIX).partition("/")
    name, at, version = rest.partition("@")
    if not (value.startswith(PREFIX) and org and slash and name and at and version):
        raise SystemExit(f"{value!r}: expected viam:<org_id>/<model_name>@<version>")
    return org, name, version


async def _package_url(org: str, name: str, version: str, key: str, key_id: str) -> tuple[str, dict]:
    from viam.app.viam_client import ViamClient
    from viam.proto.app.packages import GetPackageRequest, PackageServiceStub, PackageType
    from viam.rpc.dial import DialOptions

    client = await ViamClient.create_from_dial_options(DialOptions.with_api_key(key, key_id))
    try:
        stub = PackageServiceStub(client._channel)  # private attrs: the SDK has no packages client
        r = await stub.GetPackage(GetPackageRequest(id=f"{org}/{name}", version=version,
                                                    type=PackageType.PACKAGE_TYPE_ML_MODEL, include_url=True),
                                  metadata=client._metadata)
        return r.package.url, {"Authorization": client._metadata["authorization"]}  # the URL needs the token too
    finally:
        client.close()


def download_package(value: str, dest: Path) -> Path:
    """Download and unpack a viam:<org>/<name>@<version> ML model package; returns the unpack folder."""
    org, name, version = parse_ref(value)
    key, key_id = os.environ.get("API_KEY"), os.environ.get("API_KEY_ID")
    if not (key and key_id):
        raise SystemExit("a viam:... package reference needs API_KEY and API_KEY_ID (Viam training jobs set them)")
    try:
        url, headers = asyncio.run(_package_url(org, name, version, key, key_id))
    except Exception as exc:  # noqa: BLE001 - any lookup failure stops the job before training
        raise SystemExit(f"cannot look up package {org}/{name}@{version}: {exc}") from exc
    if not url:
        raise SystemExit(f"package {org}/{name}@{version} returned no download URL")
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "package.tar.gz"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f)
        with tarfile.open(archive) as tf:
            tf.extractall(dest / "pkg", filter="data")
    except (OSError, tarfile.TarError) as exc:
        raise SystemExit(f"cannot download or unpack {value}: {exc}") from exc
    archive.unlink()
    return dest / "pkg"
