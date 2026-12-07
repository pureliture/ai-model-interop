"""TLS verification helpers shared by JetBrains HTTP clients."""

from __future__ import annotations

import os
import ssl


def build_tls_verify() -> ssl.SSLContext | bool:
    """Build an httpx TLS verify value without ever disabling verification."""
    ssl_cert_file = (os.getenv("SSL_CERT_FILE") or "").strip()
    ssl_cert_dir = (os.getenv("SSL_CERT_DIR") or "").strip()
    if ssl_cert_file or ssl_cert_dir:
        try:
            import certifi

            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()
        ctx.load_verify_locations(cafile=ssl_cert_file or None, capath=ssl_cert_dir or None)
        return ctx

    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return True
