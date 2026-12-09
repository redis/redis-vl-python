#!/usr/bin/env bash
# Pull the Redis image the tests use, once per job, retrying transient registry
# failures. Without this, every pytest-xdist worker's `redis_container` fixture
# ran its own `docker compose pull` at the same moment, and one worker's failed
# pull errored every test that worker went on to run. The jobs that call this
# set REDISVL_TEST_SKIP_PULL=1 so the fixture uses the image pulled here.
#
# Pulls through tests/docker-compose.yml, so the image (REDIS_IMAGE, or the
# compose file's default) is the one the fixture starts. Run it from the
# repository root. It lives beside the run-service-tests action so that the
# fork-PR workflow's trusted checkout of .github/actions includes it.
set -euo pipefail

for attempt in 1 2 3; do
  if docker compose -f tests/docker-compose.yml pull; then
    exit 0
  fi
  if [ "$attempt" -lt 3 ]; then
    echo "Redis image pull failed (attempt $attempt of 3); retrying" >&2
    sleep $((attempt * 15))
  fi
done
echo "::error title=Redis image pull failed::Could not pull the Redis test image after 3 attempts."
exit 1
