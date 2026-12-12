from types import SimpleNamespace

from regionmap.app import system_info


def test_system_info_builds_linux_firewall_commands(monkeypatch):
    monkeypatch.setattr(system_info, "discover_lan_addresses", lambda: ["192.168.1.23"])
    monkeypatch.setattr(system_info.platform, "system", lambda: "Linux")

    result = system_info.get_system_info(SimpleNamespace(port=8765))

    assert result == {
        "os": "Linux",
        "lan_ips": ["192.168.1.23"],
        "networks": ["192.168.1.0/24"],
        "port": 8765,
        "firewall": [
            "sudo ufw allow from 192.168.1.0/24 to any port 19132 proto tcp",
            "sudo ufw allow from 192.168.1.0/24 to any port 7551 proto udp",
            "sudo ufw allow from 192.168.1.0/24 to any port 19140:19149 proto udp",
            "sudo ufw allow from 192.168.1.0/24 to any port 8765 proto tcp",
            "sudo ufw enable",
        ],
    }


def test_system_info_uses_fallback_network_when_no_lan_addresses(monkeypatch):
    monkeypatch.setattr(system_info, "discover_lan_addresses", lambda: [])
    monkeypatch.setattr(system_info.platform, "system", lambda: "Linux")

    result = system_info.get_system_info(SimpleNamespace(port=9000))

    assert result["lan_ips"] == []
    assert result["networks"] == ["192.168.0.0/24"]
    assert "192.168.0.0/24" in result["firewall"][0]


def test_system_info_builds_windows_firewall_commands(monkeypatch):
    monkeypatch.setattr(system_info, "discover_lan_addresses", lambda: [])
    monkeypatch.setattr(system_info.platform, "system", lambda: "Windows")

    result = system_info.get_system_info(SimpleNamespace(port=8765))

    assert result["os"] == "Windows"
    assert any("LocalPort 8765" in command for command in result["firewall"])
    assert any("プライベート ネットワーク" in command for command in result["firewall"])


def test_discover_lan_addresses_ignores_socket_failures(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("network unavailable")

    monkeypatch.setattr(system_info.socket, "getaddrinfo", fail)
    monkeypatch.setattr(system_info.socket, "socket", fail)

    assert system_info.discover_lan_addresses() == []
