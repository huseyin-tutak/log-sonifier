# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `1.0.x` | Yes |
| `< 1.0` | No |

## Reporting a Vulnerability

If you discover a security issue (for example, in regex evaluation, network listeners, or the web bridge), please avoid posting exploit details in a public issue. Instead, report it privately via GitHub Security Advisories or email the maintainer directly.

### Hardening Notes for Operators
- `--listen` and `--web` bind to `127.0.0.1` by default; expose on `0.0.0.0` only inside trusted networks or over an SSH tunnel.
- Custom TOML regex patterns are compiled directly with Python's `re` module; avoid untrusted regex files containing catastrophic backtracking patterns.
