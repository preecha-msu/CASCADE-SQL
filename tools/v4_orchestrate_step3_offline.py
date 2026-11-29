import hashlib
import json
import py_compile
import subprocess
import sys
import tarfile
import tempfile
import time
import zlib
from pathlib import Path

import ipaddress
import socket
import ssl
import urllib.parse

_ORIG_GETADDRINFO = socket.getaddrinfo
_DOH_CACHE: dict[str, str] = {}


def _resolve_via_doh_ip(hostname: str) -> str:
    if hostname in _DOH_CACHE:
        return _DOH_CACHE[hostname]

    endpoints = [
        ("8.8.8.8", "dns.google", f"/resolve?name={urllib.parse.quote(hostname)}&type=A"),
        ("1.1.1.1", "cloudflare-dns.com", f"/dns-query?name={urllib.parse.quote(hostname)}&type=A"),
    ]
    ctx = ssl.create_default_context()
    for ip_addr, sni_host, path_q in endpoints:
        try:
            raw_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            raw_sock.settimeout(8.0)
            raw_sock.connect((ip_addr, 443))
            with ctx.wrap_socket(raw_sock, server_hostname=sni_host) as tls_sock:
                req = (
                    f"GET {path_q} HTTP/1.1\r\n"
                    f"Host: {sni_host}\r\n"
                    f"Accept: application/dns-json\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii")
                tls_sock.sendall(req)
                chunks = []
                while True:
                    buf = tls_sock.recv(8192)
                    if not buf:
                        break
                    chunks.append(buf)
            raw_resp = b"".join(chunks).decode("utf-8", errors="replace")
            body = raw_resp.split("\r\n\r\n", 1)[-1]
            # Handle chunked encoding if present by locating outermost JSON braces
            j_start, j_end = body.find("{"), body.rfind("}")
            if j_start != -1 and j_end != -1:
                data = json.loads(body[j_start : j_end + 1])
                for ans in data.get("Answer", []):
                    if ans.get("type") == 1 and ans.get("data"):
                        ip_found = str(ans["data"]).strip()
                        _DOH_CACHE[hostname] = ip_found
                        return ip_found
        except Exception:
            continue
    raise socket.gaierror(11002, f"DoH resolution failed for {hostname}")


def _patched_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if not host or host in ("localhost", "127.0.0.1", "::1"):
        return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)
    try:
        ipaddress.ip_address(str(host))
        return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)
    except ValueError:
        pass
    try:
        return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)
    except socket.gaierror:
        ip_v4 = _resolve_via_doh_ip(str(host))
        return _ORIG_GETADDRINFO(ip_v4, port, socket.AF_INET, type, proto, flags)


socket.getaddrinfo = _patched_getaddrinfo

import requests

ROOT = Path(__file__).resolve().parents[1]
WHEEL_DIR = ROOT / ".docker_wheels"

REQUIRED_IMAGES = [
    ("library/python", "3.11-slim", "python:3.11-slim"),
    ("library/postgres", "16-alpine", "postgres:16-alpine"),
    ("library/mysql", "8.0", "mysql:8.0"),
    ("owasp/modsecurity-crs", "nginx-alpine", "owasp/modsecurity-crs:nginx-alpine"),
]

PKGS = [
    "numpy==1.26.4",
    "onnxruntime==1.19.2",
    "sqlglot==25.29.0",
    "fastapi==0.115.5",
    "uvicorn==0.32.1",
    "pydantic==2.9.2",
    "psycopg2-binary==2.9.10",
    "pymysql==1.1.1",
    "cryptography==43.0.3",
]

ACCEPT_MANIFEST = (
    "application/vnd.oci.image.index.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.v2+json"
)


def run_checked(cmd: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, errors="replace", timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDOUT:\n{p.stdout[-1000:]}\nSTDERR:\n{p.stderr[-1000:]}")
    return p


def has_local_image(tag: str) -> bool:
    p = subprocess.run(["docker", "image", "inspect", tag], capture_output=True)
    return p.returncode == 0


def hub_token(sess: requests.Session, repo: str) -> str:
    r = sess.get(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull", timeout=30)
    r.raise_for_status()
    return r.json()["token"]


def open_blob_stream(sess: requests.Session, repo: str, digest: str, token: str) -> requests.Response:
    url = f"https://registry-1.docker.io/v2/{repo}/blobs/{digest}"
    r0 = sess.get(url, headers={"Authorization": f"Bearer {token}"}, allow_redirects=False, timeout=30)
    if r0.status_code in (301, 302, 303, 307, 308):
        loc = r0.headers["Location"]
        r0.close()
        resp = sess.get(loc, stream=True, timeout=300)
        resp.raise_for_status()
        return resp
    r0.raise_for_status()
    resp = sess.get(url, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=300)
    resp.raise_for_status()
    return resp


def download_and_gunzip_layer(sess: requests.Session, repo: str, digest: str, media_type: str, token: str, out_tar: Path) -> int:
    is_gzip = ("gzip" in media_type.lower())
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS) if is_gzip else None
    written = 0
    with open_blob_stream(sess, repo, digest, token) as resp, out_tar.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 256):
            if not chunk:
                continue
            data = dec.decompress(chunk) if dec is not None else chunk
            if data:
                f.write(data)
                written += len(data)
        if dec is not None:
            tail = dec.flush()
            if tail:
                f.write(tail)
                written += len(tail)
    return written


def ensure_image_via_windows_https(repo: str, ref: str, local_tag: str) -> None:
    if has_local_image(local_tag):
        print(f"   [OK] Local image verified: {local_tag}", flush=True)
        return

    print(f"   [DL] Fetching {local_tag} over Windows HTTPS -> standard docker-save tar...", flush=True)
    with requests.Session() as sess:
        token = hub_token(sess, repo)
        tok_time = time.monotonic()

        mr = sess.get(
            f"https://registry-1.docker.io/v2/{repo}/manifests/{ref}",
            headers={"Authorization": f"Bearer {token}", "Accept": ACCEPT_MANIFEST},
            timeout=30,
        )
        mr.raise_for_status()
        m_data = mr.json()

        if "manifests" in m_data:
            cands = [
                m for m in m_data["manifests"]
                if m.get("platform", {}).get("architecture") == "amd64"
                and m.get("platform", {}).get("os") == "linux"
                and m.get("annotations", {}).get("vnd.docker.reference.type") != "attestation-manifest"
            ]
            if not cands:
                raise RuntimeError(f"No linux/amd64 manifest for {local_tag}")
            mr2 = sess.get(
                f"https://registry-1.docker.io/v2/{repo}/manifests/{cands[0]['digest']}",
                headers={"Authorization": f"Bearer {token}", "Accept": ACCEPT_MANIFEST},
                timeout=30,
            )
            mr2.raise_for_status()
            m_data = mr2.json()

        cfg_digest = m_data["config"]["digest"]
        cfg_hex = cfg_digest.split(":")[-1]
        layers = m_data["layers"]

        with tempfile.TemporaryDirectory(prefix="oci_load_") as tmpd:
            tp = Path(tmpd)
            cfg_name = f"{cfg_hex}.json"
            cfg_path = tp / cfg_name
            with open_blob_stream(sess, repo, cfg_digest, token) as cr:
                cfg_bytes = cr.content
                cfg_path.write_bytes(cfg_bytes)

            layer_files = []
            total_uncompressed = 0
            for idx, lyr in enumerate(layers):
                if time.monotonic() - tok_time > 180:
                    token = hub_token(sess, repo)
                    tok_time = time.monotonic()
                lname = f"layer_{idx:03d}.tar"
                lpath = tp / lname
                mt = lyr.get("mediaType", "application/vnd.oci.image.layer.v1.tar+gzip")
                for _att in range(4):
                    try:
                        total_uncompressed += download_and_gunzip_layer(sess, repo, lyr["digest"], mt, token, lpath)
                        break
                    except Exception:
                        if _att == 3:
                            raise
                        time.sleep(2.0)
                        token = hub_token(sess, repo)
                        tok_time = time.monotonic()
                layer_files.append(lname)

            manifest_obj = [{
                "Config": cfg_name,
                "RepoTags": [local_tag],
                "Layers": layer_files,
            }]
            mf_path = tp / "manifest.json"
            mf_path.write_text(json.dumps(manifest_obj), encoding="utf-8")

            bundle_tar = tp / "bundle.tar"
            with tarfile.open(bundle_tar, "w") as tf:
                tf.add(cfg_path, arcname=cfg_name)
                tf.add(mf_path, arcname="manifest.json")
                for lname in layer_files:
                    tf.add(tp / lname, arcname=lname)

            print(f"        Unpacked {total_uncompressed / (1024*1024):.1f} MiB ({len(layer_files)} layers) -> importing via docker load...", flush=True)
            load_res = run_checked(["docker", "load", "-i", str(bundle_tar)], timeout=600)
            print(f"        {load_res.stdout.strip()}", flush=True)

            # Fallback explicit tag if containerd loaded by sha256 ID
            if not has_local_image(local_tag):
                run_checked(["docker", "tag", f"sha256:{cfg_hex}", local_tag], timeout=30)

    if not has_local_image(local_tag):
        imgs = subprocess.run(["docker", "images"], capture_output=True, text=True).stdout
        raise RuntimeError(f"Failed to verify {local_tag} after load! Current docker images:\n{imgs}")
    print(f"   [OK] Verified {local_tag} in Docker store!", flush=True)


def build_cascade_v4_image_offline() -> None:
    cname = "cascade_v4_offline_builder"
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)

    print("[2/3] Assembling cascade-sql-v4-proxy:4.0.0 100% offline from local python:3.11-slim + 27 wheels...", flush=True)
    run_checked(["docker", "run", "-d", "--network", "none", "--name", cname, "python:3.11-slim", "sleep", "600"])
    try:
        run_checked(["docker", "exec", cname, "mkdir", "-p",
                     "/tmp/wheels",
                     "/app/02_models_colab/src/ast_gnn",
                     "/app/02_models_colab/src/cascade_router",
                     "/app/02_models_colab/exported_onnx",
                     "/app/03_cloud_testbed/cascade_sql_proxy/app"])
        run_checked(["docker", "cp", f"{WHEEL_DIR}/.", f"{cname}:/tmp/wheels/"])
        run_checked(["docker", "exec", cname, "pip", "install", "--no-cache-dir", "--no-index", "--find-links=/tmp/wheels", *PKGS])
        run_checked(["docker", "exec", cname, "rm", "-rf", "/tmp/wheels"])

        for rel_p in [
            "02_models_colab/src/ast_gnn/feature_extractor_stage2.py",
            "02_models_colab/src/cascade_router/cascade_production_engine_v4.py",
            "02_models_colab/exported_onnx/stage1_cnn_bilstm_int8.onnx",
            "02_models_colab/exported_onnx/stage2_ast_verifier_int8.onnx",
            "02_models_colab/exported_onnx/router_thresholds.json",
            "03_cloud_testbed/cascade_sql_proxy/app/cloudrun_server_v4.py",
        ]:
            run_checked(["docker", "cp", str(ROOT / rel_p), f"{cname}:/app/{rel_p}"])

        run_checked([
            "docker", "exec", cname, "python", "-c",
            "import sys; sys.path.insert(0, '/app/02_models_colab/src/cascade_router'); "
            "from cascade_production_engine_v4 import CascadeSQLProductionEngineV4; "
            "e = CascadeSQLProductionEngineV4(); "
            "assert e.inspect_single_query_timed('SELECT 1;', 'postgresql')['pred'] == 0"
        ])

        run_checked([
            "docker", "commit",
            "--change", "ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080 CASCADE_LAZY_STAGE2=1 CASCADE_TAU_LOW=0.02 CASCADE_TAU_HIGH=0.65 CASCADE_TAU_STAGE2=0.50 CASCADE_MICRO_GATE=1 CASCADE_FP_MITIGATIONS=1",
            "--change", "WORKDIR /app",
            "--change", "EXPOSE 8080",
            "--change", 'CMD ["sh", "-c", "uvicorn cloudrun_server_v4:app --app-dir /app/03_cloud_testbed/cascade_sql_proxy/app --host 0.0.0.0 --port ${PORT:-8080} --workers ${WEB_CONCURRENCY:-1} --no-access-log --log-level warning"]',
            cname,
            "cascade-sql-v4-proxy:4.0.0",
        ])
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)

    assert has_local_image("cascade-sql-v4-proxy:4.0.0")
    print("   [OK] Image cascade-sql-v4-proxy:4.0.0 verified in local Docker store!", flush=True)


def patch_step3_benchmark_script() -> None:
    s3 = ROOT / "tools" / "v4_step3_docker_multidb_and_crs_benchmark.py"
    txt = s3.read_text(encoding="utf-8")
    txt = txt.replace('env["DOCKER_BUILDKIT"] = "0"', 'env["DOCKER_BUILDKIT"] = "1"')
    txt = txt.replace('env["COMPOSE_DOCKER_CLI_BUILD"] = "0"', 'env["COMPOSE_DOCKER_CLI_BUILD"] = "1"')
    # Replace any docker build call with local image inspect check
    import re
    txt = re.sub(
        r'run_cmd\(\["docker",\s*"build"[^\]]*\],\s*timeout=600\)',
        'run_cmd(["docker", "image", "inspect", "cascade-sql-v4-proxy:4.0.0"], timeout=30)',
        txt,
    )
    if '"--pull", "never"' not in txt:
        txt = txt.replace(
            '["docker", "compose", "-f", "docker-compose.v4.yml", "up", "-d"]',
            '["docker", "compose", "-f", "docker-compose.v4.yml", "up", "-d", "--pull", "never"]',
        )
    s3.write_text(txt, encoding="utf-8", newline="\n")
    py_compile.compile(str(s3), doraise=True)


def main() -> None:
    print("[1/3] Ensuring all 4 base Docker images exist locally via Windows HTTPS...", flush=True)
    for repo, ref, tag in REQUIRED_IMAGES:
        ensure_image_via_windows_https(repo, ref, tag)

    build_cascade_v4_image_offline()
    patch_step3_benchmark_script()

    print("[3/3] Executing 5-Container Live Multi-DB & Official CRS Benchmark...", flush=True)
    p = subprocess.run(
        [sys.executable, "-W", "ignore::ResourceWarning", "-u", str(ROOT / "tools" / "v4_step3_docker_multidb_and_crs_benchmark.py")],
        cwd=str(ROOT),
    )
    if p.returncode != 0:
        sys.exit(p.returncode)


if __name__ == "__main__":
    main()