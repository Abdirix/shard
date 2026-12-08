#!/usr/bin/env bash

set -euo pipefail

output_directory="${1:-certs}"
mkdir -p "$output_directory"

create_certificate() {
    local name="$1"
    local authority="$2"
    local authority_key="$3"

    openssl req -new -newkey rsa:2048 -nodes \
        -keyout "$output_directory/$name.key" \
        -out "$output_directory/$name.csr" \
        -subj "/CN=$name" >/dev/null 2>&1
    printf 'subjectAltName=DNS:%s\nextendedKeyUsage=serverAuth,clientAuth\n' "$name" \
        >"$output_directory/$name.ext"
    openssl x509 -req -days 30 -sha256 \
        -in "$output_directory/$name.csr" \
        -CA "$authority" \
        -CAkey "$authority_key" \
        -CAcreateserial \
        -extfile "$output_directory/$name.ext" \
        -out "$output_directory/$name.crt" >/dev/null 2>&1
    rm "$output_directory/$name.csr" "$output_directory/$name.ext"
}

openssl req -x509 -newkey rsa:2048 -nodes -days 30 -sha256 \
    -keyout "$output_directory/ca.key" \
    -out "$output_directory/ca.crt" \
    -subj '/CN=Shard Development CA' >/dev/null 2>&1

openssl req -x509 -newkey rsa:2048 -nodes -days 30 -sha256 \
    -keyout "$output_directory/untrusted-ca.key" \
    -out "$output_directory/untrusted-ca.crt" \
    -subj '/CN=Untrusted Shard Development CA' >/dev/null 2>&1

create_certificate shard-coordinator "$output_directory/ca.crt" "$output_directory/ca.key"
create_certificate worker-one "$output_directory/ca.crt" "$output_directory/ca.key"
create_certificate worker-two "$output_directory/ca.crt" "$output_directory/ca.key"
create_certificate worker-three "$output_directory/ca.crt" "$output_directory/ca.key"
create_certificate worker-four "$output_directory/ca.crt" "$output_directory/ca.key"
create_certificate worker-five "$output_directory/ca.crt" "$output_directory/ca.key"
create_certificate worker-six "$output_directory/ca.crt" "$output_directory/ca.key"
create_certificate untrusted-worker \
    "$output_directory/untrusted-ca.crt" \
    "$output_directory/untrusted-ca.key"

chmod 600 "$output_directory"/*.key
printf 'Development certificates written to %s\n' "$output_directory"
