#!/bin/bash
# Gracefully stop the Bedrock server (saves the world).
screen -S mc -p 0 -X stuff "stop$(printf '\r')"
while screen -list | grep -q '\.mc\s'; do sleep 1; done
echo "stopped."
