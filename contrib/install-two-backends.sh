#!/usr/bin/env bash
# One Ollama per GPU, gateway routing per model. Run from ~/ollama-gateway with sudo rights:
#   bash contrib/install-two-backends.sh
# Restarts ollama and the gateway (in-flight generations are dropped). Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
sudo install -m 644 contrib/ollama-b.service /etc/systemd/system/ollama-b.service
sudo install -d /etc/systemd/system/ollama.service.d /etc/systemd/system/ollama-gateway.service.d
sudo install -m 644 contrib/ollama-gpu-pin.conf /etc/systemd/system/ollama.service.d/gpu-pin.conf
sudo install -m 644 contrib/gateway-backends.conf /etc/systemd/system/ollama-gateway.service.d/backends.conf
sudo systemctl daemon-reload
sudo systemctl enable --now ollama-b.service
sudo systemctl restart ollama.service
sudo systemctl restart ollama-gateway.service
sleep 4
echo "--- backends"
for p in 11435 11436; do printf "  :%s  " "$p"; curl -s -m 5 "http://127.0.0.1:$p/api/version" || echo "(no answer)"; echo; done
echo "--- gateway"
curl -s -m 5 http://127.0.0.1:11434/api/version; echo
echo "--- GPUs (each backend should sit on its own card once a model is loaded)"
nvidia-smi --query-gpu=index,pci.bus_id,memory.used --format=csv
echo
sudo sed -i "s/systemctl stop ollama.service$/systemctl stop ollama.service ollama-b.service/" /usr/local/bin/disk-guard.sh && echo "disk-guard now stops both instances"
