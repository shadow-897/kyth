"""
One-command launcher for the kyth Web Product.
Binds both IPv4 (127.0.0.1) and IPv6 (::1) loopback interfaces on port 8000
so both http://localhost:8000 and http://127.0.0.1:8000 respond instantly on Windows.
"""

import socket
from typing import List
import uvicorn


def _bind_loopback_sockets(port: int = 8000) -> List[socket.socket]:
    sockets: List[socket.socket] = []

    # IPv4 loopback
    try:
        s4 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s4.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s4.bind(("127.0.0.1", port))
        s4.listen(128)
        sockets.append(s4)
    except OSError:
        pass

    # IPv6 loopback
    try:
        s6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        s6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        s6.bind(("::1", port))
        s6.listen(128)
        sockets.append(s6)
    except OSError:
        pass

    return sockets


if __name__ == "__main__":
    bound_sockets = _bind_loopback_sockets(8000)
    if bound_sockets:
        config = uvicorn.Config("dashboard.server:app", host="127.0.0.1", port=8000, log_level="info")
        server = uvicorn.Server(config)
        print("Serving kyth at http://localhost:8000 and http://127.0.0.1:8000")
        server.run(sockets=bound_sockets)
    else:
        uvicorn.run("dashboard.server:app", host="127.0.0.1", port=8000, reload=False)
