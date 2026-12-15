---
name: ipv6-packet-analysis
description: Use when parsing IPv6 PCAPs, designing IPv6 traffic features, handling ICMPv6/Neighbor Discovery, or validating IPv6-specific claims
---

# IPv6 traffic analysis

- Confirm that the input really contains IPv6 packets/flows; do not label generic IP features as IPv6-specific.
- Treat the IPv6 base header and extension-header chain separately. Record parsing failures and unsupported chains rather than silently discarding them.
- When relevant, inspect traffic class, flow label, payload length, next-header chain, hop limit, fragmentation metadata, and packet/flow timing/size statistics.
- Handle ICMPv6 type/code and Neighbor Discovery messages with protocol-aware parsing. Distinguish Router Solicitation/Advertisement and Neighbor Solicitation/Advertisement; do not infer maliciousness from one field alone.
- Avoid feature extraction that leaks labels, capture filenames, host identity, or experiment scenario IDs.
- Preserve packet-to-flow provenance when aggregating so split strategies can avoid related observations crossing partitions.
- Validate extracted features against a small set of known, authorized lab captures and protocol references.
- Keep packet crafting, flood generation, and active probing outside Colab and limited to the authorized isolated lab.
- Document which IPv6 mechanisms are actually represented in the dataset. Do not claim coverage for attack types absent from the data.
