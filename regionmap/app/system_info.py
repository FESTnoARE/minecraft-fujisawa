"""Host system discovery and firewall guidance for the dashboard."""

import ipaddress
import platform
import socket


def discover_lan_addresses():
    """Return sorted private IPv4 addresses, tolerating unavailable interfaces."""
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    sock = None
    try:
        # UDP connect selects the outbound interface without sending a packet.
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("192.0.2.1", 9))
        ips.add(sock.getsockname()[0])
    except OSError:
        pass
    finally:
        if sock is not None:
            sock.close()

    return sorted(
        ip for ip in ips
        if ipaddress.ip_address(ip).is_private and not ip.startswith("127.")
    )


def get_system_info(cfg):
    """Build the public system-information response for the setup screen."""
    lan = discover_lan_addresses()
    networks = sorted({
        str(ipaddress.ip_network(ip + "/24", strict=False)) for ip in lan
    }) or ["192.168.0.0/24"]
    osname = platform.system()

    if osname == "Windows":
        firewall = [
            "初回起動時の「Windows セキュリティの重要な警告」で、プライベート ネットワークだけを許可してください。",
            "許可し忘れた場合: 管理者の PowerShell で次を実行:",
            "New-NetFirewallRule -DisplayName RegionMap-BDS-TCP -Direction Inbound -Protocol TCP -LocalPort 19132 -Profile Private -Action Allow",
            "New-NetFirewallRule -DisplayName RegionMap-BDS-UDP -Direction Inbound -Protocol UDP -LocalPort 7551,19140-19149 -Profile Private -Action Allow",
            f"New-NetFirewallRule -DisplayName RegionMap-Web -Direction Inbound -Protocol TCP -LocalPort {cfg.port} -Profile Private -Action Allow",
        ]
    else:
        network = networks[0]
        firewall = [
            f"sudo ufw allow from {network} to any port 19132 proto tcp",
            f"sudo ufw allow from {network} to any port 7551 proto udp",
            f"sudo ufw allow from {network} to any port 19140:19149 proto udp",
            f"sudo ufw allow from {network} to any port {cfg.port} proto tcp",
            "sudo ufw enable",
        ]

    return {
        "os": osname,
        "lan_ips": lan,
        "networks": networks,
        "port": cfg.port,
        "firewall": firewall,
    }
