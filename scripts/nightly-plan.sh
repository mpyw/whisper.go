#!/usr/bin/env bash
# Decide what the nightly workflow does, as key=value lines for
# $GITHUB_OUTPUT. It changes nothing.
#
#   wasm     the whisper.go-wasm version to release with, such as v0.1.2
#   bump     true if go.mod does not require that version yet
#   version  the whisper.go version to release, or empty if there is none to do
set -euo pipefail

cd "$(dirname "$0")/.."

module=github.com/mpyw/whisper.go-wasm
newest() { grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sort -V | tail -1; }
required() { sed -nE "s|^(require )?[[:space:]]*$module (v[^ ]+).*|\2|p"; }

latest="$(GOWORK=off go list -m -versions -f '{{join .Versions "\n"}}' "$module" | newest)"
main="$(required < go.mod)"
released="$(git ls-remote --tags --refs origin 'v*' | sed 's|.*refs/tags/||' | newest)"
git fetch -q --depth 1 origin "refs/tags/$released"
inside="$(git show FETCH_HEAD:go.mod | required)"
for v in "$latest" "$main" "$released" "$inside"; do
  [[ -n "$v" ]] || { echo "a version is missing: latest '$latest', main '$main', released '$released' with '$inside'" >&2; exit 1; }
done

# Never back to an older version than main requires.
wasm="$(printf '%s\n' "$latest" "$main" | newest)"
bump=false
[[ "$wasm" == "$main" ]] || bump=true
version=
[[ "$wasm" == "$inside" ]] || version="${released%.*}.$((${released##*.} + 1))"

echo "wasm=$wasm"
echo "bump=$bump"
echo "version=$version"
echo "whisper.go-wasm: latest $latest, main $main, $released has $inside" >&2
