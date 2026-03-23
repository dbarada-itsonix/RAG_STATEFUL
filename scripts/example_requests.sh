#!/usr/bin/env bash
# Example requests for local testing
BASE=http://localhost:8002

echo "Running ingest request..."
curl -s -X POST "$BASE/api/v1/ingest" \
  -H "Content-Type: application/json" \
  -d '{"force_reingest": false}' | jq .

echo "\nRunning query request..."
curl -s -X POST "$BASE/api/v1/query" \
  -H "Content-Type: application/json" \
  -d '{"message":"What are the main takeaways?","user_id":"default"}' | jq .
