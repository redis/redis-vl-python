#!/usr/bin/env bash
# Pull the Redis image the tests use, once per job, retrying transient registry
# failures. Without this, every pytest-xdist worker's `redis_container` fixture
# ran its own `docker compose pull` at the same moment, and one worker's failed
# pull errored every test that worker went on to run. The jobs that call this
# set REDISVL_TEST_SKIP_PULL=1 so the fixture uses the image pulled here.
set -euo pipefail

image="${REDIS_IMAGE:-redis:8.4}"
for attempt in 1 2 3; do
  if docker pull "$image"; then
    exit 0
  fi
  if [ "$attempt" -lt 3 ]; then
    echo "docker pull $image failed (attempt $attempt of 3); retrying" >&2
    sleep $((attempt * 15))
  fi
done
echo "::error title=Redis image pull failed::Could not pull $image after 3 attempts."
exit 1
