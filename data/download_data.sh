#!/usr/bin/env bash
# Downloads the two public Hausa datasets used in this project into data/.
#   MasakhaNEWS (Adelani et al., 2023)   https://github.com/masakhane-io/masakhane-news  (CC BY-NC 4.0)
#   Hausa VOA topics (Hedderich et al., 2020) https://github.com/uds-lsv/transfer-distant-transformer-african
set -e
cd "$(dirname "$0")"
tmp=$(mktemp -d)
git clone --depth 1 -q https://github.com/masakhane-io/masakhane-news.git "$tmp/mn"
mkdir -p masakhanews_hau && cp "$tmp"/mn/data/hau/{train,dev,test}.tsv "$tmp"/mn/data/hau/labels.txt masakhanews_hau/
git clone --depth 1 -q https://github.com/uds-lsv/transfer-distant-transformer-african.git "$tmp/voa"
mkdir -p voa_hausa
cp "$tmp"/voa/data/hausa_newsclass/train_clean.tsv voa_hausa/train.tsv
cp "$tmp"/voa/data/hausa_newsclass/{dev,test}.tsv voa_hausa/
rm -rf "$tmp"
echo "Data ready in $(pwd)"
