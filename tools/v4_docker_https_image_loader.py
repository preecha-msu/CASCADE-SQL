import json
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import requests

IMAGES = [
    ("library/python", "3.11-slim", "python:3.11-slim"),
    ("library/postgres", "16-alpine", "postgres:16-alpine"),
    ("library/mysql", "8.0", "mysql:8.0"),
    ("owasp/modsecurity-crs", "nginx-alpine", "owasp/modsecurity-crs:nginx-alpine"),
]

ACCEPT_HEADERS = (
    "application/vnd.oci.image.index.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.v2+json"
)


def image_exists_locally(tag: str) -> bool:
    p = subprocess.run(["docker", "image", "inspect", tag], capture_output=True)
    return p.returncode == 0


def get_hub_token(sess: requests.Session, repo: str) -> str:
    url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
    with sess.get(url, timeout=30) as r:
        r.raise_for_status()
        return r.json()["token"]


def download_blob(sess: requests.Session, repo: str, digest: str, token: str, dest: Path) -> int:
    url = f"https://registry-1.docker.io/v2/{repo}/blobs/{digest}"
    with sess.get(url, headers={"Authorization": f"Bearer {token}"}, allow_redirects=False, timeout=30) as r0:
        if r0.status_code in (301, 302, 303, 307, 308):
            redirect_url = r0.headers["Location"]
            req_ctx = sess.get(redirect_url, stream=True, timeout=180)
        else:
            r0.raise_for_status()
            req_ctx = sess.get(url, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=180)

    total = 0
    with req_ctx as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    total += len(chunk)
    return total


def pull_via_windows_https_and_load(repo: str, ref: str, local_tag: str) -> None:
    if image_exists_locally(local_tag):
        print(f"  [OK] {local_tag} มีอยู่ใน Local Docker Store แล้ว (ข้ามการดาวน์โหลด)", flush=True)
        return

    print(f"  [DL] กำลังดึง {local_tag} ผ่าน Windows HTTPS API -> docker load...", flush=True)
    with requests.Session() as sess:
        token = get_hub_token(sess, repo)
        tok_ts = time.monotonic()

        m_url = f"https://registry-1.docker.io/v2/{repo}/manifests/{ref}"
        with sess.get(m_url, headers={"Authorization": f"Bearer {token}", "Accept": ACCEPT_HEADERS}, timeout=30) as mr:
            mr.raise_for_status()
            m_data = mr.json()

        if "manifests" in m_data:
            candidates = [
                m for m in m_data["manifests"]
                if m.get("platform", {}).get("architecture") == "amd64"
                and m.get("platform", {}).get("os") == "linux"
                and m.get("annotations", {}).get("vnd.docker.reference.type") != "attestation-manifest"
            ]
            if not candidates:
                raise RuntimeError(f"No linux/amd64 manifest found for {local_tag}")
            amd64_digest = candidates[0]["digest"]
            with sess.get(
                f"https://registry-1.docker.io/v2/{repo}/manifests/{amd64_digest}",
                headers={"Authorization": f"Bearer {token}", "Accept": ACCEPT_HEADERS},
                timeout=30,
            ) as mr2:
                mr2.raise_for_status()
                m_data = mr2.json()

        cfg_digest = m_data["config"]["digest"]
        layers = m_data["layers"]

        with tempfile.TemporaryDirectory(prefix="cascade_oci_") as tmpd:
            tmp_path = Path(tmpd)
            cfg_file = tmp_path / "config.json"
            download_blob(sess, repo, cfg_digest, token, cfg_file)

            layer_names = []
            dl_bytes = 0
            for idx, lyr in enumerate(layers):
                if time.monotonic() - tok_ts > 180:
                    token = get_hub_token(sess, repo)
                    tok_ts = time.monotonic()
                lname = f"layer_{idx:03d}.tar.gz"
                lpath = tmp_path / lname
                dl_bytes += download_blob(sess, repo, lyr["digest"], token, lpath)
                layer_names.append(lname)

            manifest_json = [{"Config": "config.json", "RepoTags": [local_tag], "Layers": layer_names}]
            mf_path = tmp_path / "manifest.json"
            mf_path.write_text(json.dumps(manifest_json), encoding="utf-8")

            tar_out = tmp_path / "image_bundle.tar"
            with tarfile.open(tar_out, "w") as tf:
                tf.add(cfg_file, arcname="config.json")
                tf.add(mf_path, arcname="manifest.json")
                for lname in layer_names:
                    tf.add(tmp_path / lname, arcname=lname)

            print(f"       ดาวน์โหลดครบ {dl_bytes / (1024*1024):.1f} MiB ({len(layer_names)} layers) -> กำลังนำเข้า docker load...", flush=True)
            p = subprocess.run(["docker", "load", "-i", str(tar_out)], capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"docker load failed for {local_tag}: {p.stderr}")

    if not image_exists_locally(local_tag):
        raise RuntimeError(f"Image {local_tag} still missing after docker load!")
    print(f"  [OK] นำเข้า {local_tag} สำเร็จสมบูรณ์!", flush=True)


def main() -> None:
    for repo, ref, tag in IMAGES:
        pull_via_windows_https_and_load(repo, ref, tag)


if __name__ == "__main__":
    main()