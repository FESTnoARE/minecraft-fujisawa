#!/bin/bash
# Start the Bedrock server in a detached screen session named "mc".
cd "$(dirname "$0")/server" || exit 1
mkdir -p ../logs
screen -dmS mc -L -Logfile "../logs/server-$(date +%Y%m%d-%H%M%S).log" bash -c 'LD_LIBRARY_PATH=. ./bedrock_server'
echo "started. attach: screen -r mc  (detach: Ctrl+A then D)"
