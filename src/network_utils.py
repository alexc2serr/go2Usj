"""
Utilidades de red y generación automática de certificados SSL autofirmados (HTTPS).
Usa `ifaddr` (0.1 ms, sin subprocesos) y prioriza la interfaz física Wi-Fi real del portátil.
"""

import datetime
import ipaddress
import logging
import socket
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger("unitree.network")


@lru_cache(maxsize=1)
def get_local_lan_ips() -> List[str]:
    """
    Detecta instantáneamente las direcciones IPv4 reales de la tarjeta Wi-Fi / LAN del portátil,
    priorizando la interfaz Wi-Fi y descartando adaptadores virtuales (VirtualBox 192.168.56.1, WSL, APIPA).
    """
    wifi_ips: List[str] = []
    other_lan_ips: List[str] = []

    try:
        import ifaddr

        for adapter in ifaddr.get_adapters():
            nice = (adapter.nice_name or "").lower()
            name = (adapter.name or "").lower()
            combined_name = f"{nice} {name}"
            if any(v in combined_name for v in ("virtualbox", "vethernet", "wsl", "vmware", "loopback", "bluetooth")):
                continue

            for ip_obj in adapter.ips:
                if not isinstance(ip_obj.ip, str):
                    continue
                ip = ip_obj.ip.strip()
                if ip.startswith(("127.", "169.254.")) or ip == "192.168.56.1":
                    continue
                if any(w in combined_name for w in ("wi-fi", "wifi", "wireless", "wlan", "killer")):
                    if ip not in wifi_ips:
                        wifi_ips.append(ip)
                else:
                    if ip not in other_lan_ips:
                        other_lan_ips.append(ip)
    except Exception:
        pass

    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = str(info[4][0])
            if (
                ip
                and not ip.startswith(("127.", "169.254."))
                and ip != "192.168.56.1"
                and ip not in wifi_ips
                and ip not in other_lan_ips
            ):
                other_lan_ips.append(ip)
    except Exception:
        pass

    combined = wifi_ips + other_lan_ips
    return combined if combined else ["127.0.0.1"]


def ensure_self_signed_cert(cert_dir: Path) -> Tuple[Path, Path]:
    """
    Genera un certificado TLS autofirmado (`cert.pem` y `key.pem`) usando `cryptography`
    con SubjectAlternativeName para `localhost` y todas las IPs Wi-Fi/LAN del portátil.
    """
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "cert.pem"
    key_path = cert_dir / "key.pem"

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    lan_ips = get_local_lan_ips()
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COUNTRY_NAME, "ES"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Unitree Go2 Voice AI Local"),
            x509.NameAttribute(NameOID.COMMON_NAME, lan_ips[0]),
        ]
    )

    san_entries: List[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
    ]
    for ip_str in lan_ips:
        try:
            san_entries.append(x509.IPAddress(ipaddress.IPv4Address(ip_str)))
        except ValueError:
            pass

    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(private_key, hashes.SHA256())
    )

    key_path.write_bytes(
        private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path
