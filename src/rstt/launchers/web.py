import shutil
import socket
import subprocess
from pathlib import Path

import uvicorn

HOST = "0.0.0.0"
PORT = 8000
CERT_DIR = Path(__file__).resolve().parents[3] / ".certs"
CERT_FILE = CERT_DIR / "localhost.pem"
KEY_FILE = CERT_DIR / "localhost-key.pem"


def resolve_local_ip() -> str:
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("8.8.8.8", 80))
        return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        probe.close()


def ensure_https_cert() -> tuple[Path, Path, str]:
    openssl_path = shutil.which("openssl")
    if not openssl_path:
        raise RuntimeError("openssl is required to generate a local HTTPS certificate.")

    CERT_DIR.mkdir(exist_ok=True)

    local_ip = resolve_local_ip()
    hostname = socket.gethostname()

    if CERT_FILE.exists() and KEY_FILE.exists():
        return CERT_FILE, KEY_FILE, local_ip

    config_path = CERT_DIR / "openssl-san.cnf"
    config_path.write_text(
        "\n".join(
            [
                "[req]",
                "default_bits = 2048",
                "prompt = no",
                "default_md = sha256",
                "x509_extensions = v3_req",
                "distinguished_name = dn",
                "",
                "[dn]",
                "C = HK",
                "ST = HK",
                "L = HK",
                "O = RSTT",
                f"CN = {hostname}",
                "",
                "[v3_req]",
                "subjectAltName = @alt_names",
                "",
                "[alt_names]",
                "DNS.1 = localhost",
                f"DNS.2 = {hostname}",
                "IP.1 = 127.0.0.1",
                f"IP.2 = {local_ip}",
            ]
        ),
        encoding="utf-8",
    )

    command = [
        openssl_path,
        "req",
        "-x509",
        "-nodes",
        "-days",
        "825",
        "-newkey",
        "rsa:2048",
        "-keyout",
        str(KEY_FILE),
        "-out",
        str(CERT_FILE),
        "-config",
        str(config_path),
    ]
    subprocess.run(command, check=True)
    return CERT_FILE, KEY_FILE, local_ip


def main():
    cert_file, key_file, local_ip = ensure_https_cert()
    print(f"HTTPS server starting on https://localhost:{PORT}")
    print(f"LAN access URL: https://{local_ip}:{PORT}")
    print("If your phone warns about the certificate, you need to trust the self-signed cert first.")
    uvicorn.run(
        "rstt.web.api:app",
        host=HOST,
        port=PORT,
        reload=False,
        ssl_certfile=str(cert_file),
        ssl_keyfile=str(key_file),
    )


if __name__ == "__main__":
    main()
