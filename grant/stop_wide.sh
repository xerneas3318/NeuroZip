#!/usr/bin/env bash
cd "$(dirname "$0")/.."
until grep -q "sub-02 s0\] done" logs/rd_wide.log; do sleep 30; done
pkill -f "tag _wide"
