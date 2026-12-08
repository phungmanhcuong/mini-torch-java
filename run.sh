#!/bin/sh
# Runs one example: ./run.sh FitLine | Xor | Digits [file to save the weights in]
# (builds the code first when needed)
cd "$(dirname "$0")" || exit 1
[ -d target/classes ] || mvn -q -DskipTests compile || exit 1
example="${1:-Digits}"
[ $# -gt 0 ] && shift
exec java --add-modules jdk.incubator.vector -cp target/classes "minitorch.examples.$example" "$@"
