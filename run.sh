#!/bin/sh
set -eu
cd "$(dirname "$0")"
for script in witness exact reversal audit analysis check figures
do
    python "code/$script.py"
done
