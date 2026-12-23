# Parali Watch on the Azure VM

Live since 23 Dec 2026 at <https://parali.sasmit.me> (also <https://parali.4-240-122-194.sslip.io>), next to two other apps on a VM
with 887 MB RAM. It serves the 2025 season replay from the data in this repository.

- **Memory:** about 170 MB in use after start-up and 12 parallel bulletin requests. The container is
  capped at 420 MB so that running out of memory stops this app, not its neighbours.
- **Off here:** live mode (`PARALI_LIVE=0`, the rebuild needs more memory), the unreported-burns layer
  and bulletin approval. Field reports are open and are lost when the container is recreated.
- **HTTPS:** a Caddy site block proxies the host name to `127.0.0.1:8088`.

Deploys are manual. From the repository root, send the code, then build and restart on the VM:

```bash
git archive HEAD -- . ':!models/burn_scars' ':!docs' ':!tests' | gzip | ssh <vm> 'rm -rf ~/parali/src && mkdir -p ~/parali/src && tar -xz -C ~/parali/src'
ssh <vm> 'cd ~/parali && cp src/deploy/vm/docker-compose.yml . && docker build -t parali-watch:latest src && docker compose up -d'
```

To add a domain: create an A record to the VM's IP, wait until it resolves, then add the name to the
same Caddy site block and run `sudo systemctl reload caddy`.
